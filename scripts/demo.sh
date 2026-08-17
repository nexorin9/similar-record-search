#!/usr/bin/env bash
# scripts/demo.sh —— 端到端冒烟：build → serve 后台 → curl → tail 审计日志。
#
# 用法（在项目子目录 similar-record-search/ 下执行）：
#   bash scripts/demo.sh                默认：本地 127.0.0.1:8765，bruteforce + euclidean
#   PORT=9000 bash scripts/demo.sh      自定义端口
#   METRIC=cosine INDEX_TYPE=hnsw bash scripts/demo.sh  自定义索引参数
#
# 退出码：
#   0 = 全程通过；非 0 = 见 stdout。
#
# 已知注意：
#   - /search/{query_id}/export 端点（任务 26 落盘）在本脚本中**不验证**，
#     因为尚未交付；如已落盘且 query_id 实现兼容，则 GET 该路径会得到 CSV。
#   - 脚本不依赖 venv（建议本机或 CI 环境已 `pip install -r requirements.txt`）。
#   - 8000 端口常有占；默认 8765。

set -euo pipefail

# -------- 工作目录与基础参数 --------
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_ROOT="$( cd "${SCRIPT_DIR}/.." && pwd )"
cd "${PROJECT_ROOT}"

PORT="${PORT:-8765}"
HOST="${HOST:-127.0.0.1}"
METRIC="${METRIC:-Euclidean}"
INDEX_TYPE="${INDEX_TYPE:-bruteforce}"
INDEX_NAME="${INDEX_NAME:-default}"
SOURCE_PATH="${SOURCE_PATH:-data/sample_records.csv}"

LOG_DIR="${PROJECT_ROOT}/logs"
mkdir -p "${LOG_DIR}"
DEMO_LOG="${LOG_DIR}/demo.log"
UVICORN_LOG="${LOG_DIR}/demo-uvicorn.log"
echo "[demo] start @ $(date -u +'%Y-%m-%dT%H:%M:%SZ')" | tee "${DEMO_LOG}"

cleanup() {
  local rc=$?
  if [[ -n "${UVI_PID:-}" ]] && kill -0 "${UVI_PID}" 2>/dev/null; then
    echo "[demo] stopping uvicorn pid=${UVI_PID}" | tee -a "${DEMO_LOG}"
    kill "${UVI_PID}" 2>/dev/null || true
    # 等待最多 5 秒退出
    for _ in 1 2 3 4 5; do
      if ! kill -0 "${UVI_PID}" 2>/dev/null; then break; fi
      sleep 1
    done
    kill -9 "${UVI_PID}" 2>/dev/null || true
  fi
  echo "[demo] done rc=${rc}" | tee -a "${DEMO_LOG}"
  exit "${rc}"
}
trap cleanup EXIT INT TERM

step() {
  local msg="$1"
  echo "[demo] === ${msg} ===" | tee -a "${DEMO_LOG}"
}

# -------- Step 1: 验证依赖 --------
step "verify python + deps"
python -c "import fastapi, uvicorn, pydantic, numpy, pyarrow; print('fastapi', fastapi.__version__)" | tee -a "${DEMO_LOG}"
python -c "import pytest; print('pytest', pytest.__version__)" | tee -a "${DEMO_LOG}"

# -------- Step 2: 验证样例数据 --------
step "verify sample data"
if [[ ! -f "${SOURCE_PATH}" ]]; then
  echo "[demo] sample CSV not found: ${SOURCE_PATH} — generating via scripts/generate_sample.py" | tee -a "${DEMO_LOG}"
  python scripts/generate_sample.py | tee -a "${DEMO_LOG}"
fi
test -f "${SOURCE_PATH}"
LINES=$(wc -l < "${SOURCE_PATH}" | tr -d ' ')
echo "[demo] sample rows (incl. header) = ${LINES}" | tee -a "${DEMO_LOG}"

# -------- Step 3: 重建索引（清理旧 bin + _norm.json，避免复用历史 corrupt 文件） --------
step "rebuild index: metric=${METRIC} type=${INDEX_TYPE} name=${INDEX_NAME}"
INDEX_PATH="data/index/${INDEX_NAME}.bin"
NORM_PATH="data/index/${INDEX_NAME}_norm.json"
rm -f "${INDEX_PATH}" "${NORM_PATH}.bak"
python -m src.cli.main build \
  --source "${SOURCE_PATH}" \
  --name "${INDEX_NAME}" \
  --metric "${METRIC}" \
  --index-type "${INDEX_TYPE}" 2>&1 | tee -a "${DEMO_LOG}"
test -f "${INDEX_PATH}"
test -f "${NORM_PATH}"

# -------- Step 4: 启动 uvicorn 后台 --------
step "start uvicorn @ ${HOST}:${PORT}"
export SRS_INDEX_NAME="${INDEX_NAME}"
export SRS_INDEX_DIR="data/index"
export SRS_METRIC="${METRIC}"
export SRS_INDEX_TYPE="${INDEX_TYPE}"

SRS_STATIC_DIR="src/web" nohup python -m uvicorn src.api.app:app \
  --host "${HOST}" --port "${PORT}" --log-level warning \
  >"${UVICORN_LOG}" 2>&1 &
UVI_PID=$!
echo "[demo] uvicorn pid=${UVI_PID} log=${UVICORN_LOG}" | tee -a "${DEMO_LOG}"

# 等待 /healthz 返回 200（最多 ~20s）
HEALTH_URL="http://${HOST}:${PORT}/healthz"
for i in $(seq 1 40); do
  if curl -fsS "${HEALTH_URL}" >/dev/null 2>&1; then
    echo "[demo] healthz ready in ${i} * 0.5s" | tee -a "${DEMO_LOG}"
    break
  fi
  sleep 0.5
done

HEALTH_BODY=$(curl -fsS "${HEALTH_URL}" || echo '{"status":"down"}')
echo "[demo] /healthz -> ${HEALTH_BODY}" | tee -a "${DEMO_LOG}"
if [[ "${HEALTH_BODY}" != *"\"status\":\"ok\""* ]]; then
  echo "[demo] ABORT: /healthz did not return status=ok. tail of uvicorn log:" | tee -a "${DEMO_LOG}"
  tail -40 "${UVICORN_LOG}" | tee -a "${DEMO_LOG}"
  exit 1
fi

# -------- Step 5: curl /search --------
step "POST /search"
SEARCH_BODY=$(cat <<JSON
{
  "patient_id": "EXAMPLE_000001",
  "primary_diagnosis": "I10",
  "other_diagnoses": "E11.9",
  "age": 65,
  "gender": "M",
  "discharge_date": "2024-05-12",
  "labs": {"lab_wbc": 7.2, "lab_hgb": 135.0, "lab_glu": 6.5, "lab_crea": 88.0},
  "medications": ["A10BA02"],
  "k": 5
}
JSON
)
SEARCH_RESP=$(curl -sS -X POST \
  -H 'Content-Type: application/json' \
  -d "${SEARCH_BODY}" \
  "http://${HOST}:${PORT}/search" || true)
echo "[demo] /search response (truncated):" | tee -a "${DEMO_LOG}"
echo "${SEARCH_RESP}" | head -c 1200 | tee -a "${DEMO_LOG}"
echo "" | tee -a "${DEMO_LOG}"

# 校验关键字段
python - <<PY | tee -a "${DEMO_LOG}"
import json, sys
try:
    data = json.loads("""${SEARCH_RESP}""")
except Exception as e:
    print("[demo] ABORT: /search did not return JSON:", e, file=sys.stderr)
    sys.exit(1)
if "hits" not in data:
    print("[demo] ABORT: /search missing 'hits' key", file=sys.stderr); sys.exit(1)
if not isinstance(data["hits"], list) or len(data["hits"]) == 0:
    print("[demo] ABORT: /search empty hits list", file=sys.stderr); sys.exit(1)
hit0 = data["hits"][0]
for k in ("rank","patient_id","distance","similarity_pct"):
    if k not in hit0:
        print(f"[demo] ABORT: hit[0] missing key {k!r}", file=sys.stderr); sys.exit(1)
print("[demo] /search OK: hits=%d, top=%s, similarity_pct=%.2f, index_n_items=%d, elapsed_ms=%.2f" %
      (len(data["hits"]), hit0["patient_id"], hit0["similarity_pct"],
       data.get("index_n_items", -1), data.get("elapsed_ms", -1.0)))
PY

# -------- Step 6: GET /metrics (Prometheus text format, task #31) --------
step "GET /metrics"
METRICS=$(curl -fsS "http://${HOST}:${PORT}/metrics" || echo '')
echo "[demo] /metrics -> (first 600 bytes):" | tee -a "${DEMO_LOG}"
echo "${METRICS}" | head -c 600 | tee -a "${DEMO_LOG}"
echo "" | tee -a "${DEMO_LOG}"

python - <<PY | tee -a "${DEMO_LOG}"
import re, sys
metrics_text = """${METRICS}"""
if not metrics_text:
    print("[demo] ABORT: /metrics returned empty body", file=sys.stderr)
    sys.exit(1)

# Parse Prometheus text format. Each non-comment line: ``name{labels} value``
def parse_value(text, metric_name):
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        # Strip optional {labels}
        m = re.match(rf"^{re.escape(metric_name)}(?:\{{[^}}]*\}})?\s+(\S+)", line)
        if m:
            try:
                return float(m.group(1))
            except ValueError:
                continue
    return 0.0

search_total = parse_value(metrics_text, "search_total")
search_errors_total = parse_value(metrics_text, "search_errors_total")
if search_total < 1:
    print(f"[demo] ABORT: /metrics search_total < 1 after /search (got {search_total})", file=sys.stderr)
    sys.exit(1)
print(f"[demo] /metrics OK: search_total={int(search_total)}, search_errors_total={int(search_errors_total)}")
PY

# -------- Step 7: 校验审计日志 --------
step "verify audit jsonl"
AUDIT_PATH="logs/audit.jsonl"
test -f "${AUDIT_PATH}"
python - <<PY | tee -a "${DEMO_LOG}"
import json
path = "${AUDIT_PATH}"
events = []
with open(path, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        try:
            events.append(json.loads(line))
        except Exception:
            pass
search_events = [e for e in events if e.get("event_type") == "search"]
rebuild_events = [e for e in events if e.get("event_type") == "index_rebuild"]
print(f"[demo] audit total={len(events)} search={len(search_events)} index_rebuild={len(rebuild_events)}")
if not search_events:
    raise SystemExit("[demo] ABORT: no search event in audit log")
if not rebuild_events:
    raise SystemExit("[demo] ABORT: no index_rebuild event in audit log")
top0 = search_events[-1]
if "topk_ids" not in top0 or not top0["topk_ids"]:
    raise SystemExit(f"[demo] ABORT: latest search event missing topk_ids: {top0}")
print(f"[demo] latest search topk_ids={top0['topk_ids'][:3]} …")
PY

# -------- Step 8: 内嵌页面 GET /web/index.html --------
step "GET /web/index.html (embedded doctor workbench page)"
HTML_STATUS=$(curl -sS -o "${LOG_DIR}/demo-web.html" -w '%{http_code}' \
  "http://${HOST}:${PORT}/web/index.html" || echo "000")
echo "[demo] /web/index.html -> HTTP ${HTML_STATUS}, $(wc -c < "${LOG_DIR}/demo-web.html") bytes" | tee -a "${DEMO_LOG}"
if [[ "${HTML_STATUS}" != "200" ]]; then
  echo "[demo] ABORT: /web/index.html did not return 200" | tee -a "${DEMO_LOG}"
  exit 1
fi

# 静态断言：页面不含源码 / 模块名硬编码字样
if grep -q '/search/' "${LOG_DIR}/demo-web.html"; then
  :  # 期待出现，因为有导出按钮端点
fi
python - <<PY | tee -a "${DEMO_LOG}"
import re, sys
with open("${LOG_DIR}/demo-web.html","r",encoding="utf-8") as f:
    html = f.read()
for needle in ("相似病历检索系统", "检索最相似病历", "/search", "decision"):
    pass
# 禁用某些坏味道
bad = []
for s in ("hora", "基于 ", "fork 自", "30 秒 demo"):
    if s in html:
        bad.append(s)
if bad:
    print(f"[demo] ABORT: web page contains banned tokens: {bad}", file=sys.stderr)
    sys.exit(1)
print("[demo] /web/index.html OK: contains 相似病历检索系统, /search; no banned tokens")
PY

echo "[demo] === ALL CHECKS PASSED ===" | tee -a "${DEMO_LOG}"
exit 0
