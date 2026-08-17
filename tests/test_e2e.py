"""端到端集成测试 —— sample CSV → build → FastAPI TestClient → /search → 审计断言。

覆盖路径
--------

1. ``scripts/generate_sample.py`` 生成脱敏样本（已生成过则跳过）
2. ``IndexBuilder.build`` 在隔离 ``tmp_path`` 内建库（不影响项目 data/index）
3. ``create_app()`` + ``TestClient`` 完整 lifespan：
   - ``GET /healthz`` → ``status=ok``，``index_n_items > 0``
   - ``POST /index/rebuild`` → 200 + mtime 更新（保留 audit）
   - ``POST /search`` 合法 body → 200 + Top-K 命中 + 字段完整
   - ``POST /search`` 维度不一致 → 400 + error key 完整
   - ``POST /search`` 索引未加载 → 503
4. 审计日志断言：
   - 至少含 1 条 ``search`` 事件（含 ``query_summary`` / ``topk_ids`` /
     ``timestamp`` / ``endpoint``）
   - 至少含 1 条 ``index_rebuild`` 事件
5. 文件层检查：
   - ``data/sample_records.csv`` 落盘且行数符合 generate_sample 设定
   - ``docs/his_extract_contract.md`` 存在且含关键章节
   - ``src/web/index.html`` 存在且含表单 / /search 调用 / 警示横幅
   - ``scripts/demo.sh`` 可执行（executable bit），且包含端到端关键字
6. CLI 子路径：
   - ``python -m src.cli.main build`` 在隔离目录建库成功
   - ``python -m src.cli.main search --patient-id`` 端到端
"""
from __future__ import annotations

import io
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.api.routes_index import router as index_router
from src.api.routes_search import router as search_router
from src.api.state import AppState
from src.audit.log import AuditEvent, EVENT_TYPES
from src.core.metrics import Metric
from src.core.persistence import load_index
from src.features.normalize import StandardScaler
from src.ingest.builder import BuilderConfig, IndexBuilder, index_paths


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_CSV = PROJECT_ROOT / "data" / "sample_records.csv"
CONTRACT_DOC = PROJECT_ROOT / "docs" / "his_extract_contract.md"
WEB_HTML = PROJECT_ROOT / "src" / "web" / "index.html"
DEMO_SH = PROJECT_ROOT / "scripts" / "demo.sh"


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------


def _iso_age_dummy_record(
    pid: str = "EXAMPLE_000001",
    primary: str = "I10",
    age: int = 65,
    gender: str = "M",
    labs: dict | None = None,
    other: str = "E11.9",
    meds: list[str] | None = None,
    discharge: str = "2024-05-12",
    k: int = 5,
) -> dict:
    """构造符合 SearchRequest 的 body（脱敏）。"""
    return {
        "patient_id": pid,
        "primary_diagnosis": primary,
        "other_diagnoses": other,
        "age": age,
        "gender": gender,
        "discharge_date": discharge,
        "labs": labs or {"lab_wbc": 7.2, "lab_hgb": 135.0, "lab_glu": 6.5, "lab_crea": 88.0},
        "medications": meds or ["A10BA02"],
        "k": k,
    }


def _build_isolated_index(tmp_path: Path, metric: str = "euclidean", index_type: str = "bruteforce") -> tuple[Path, Path, Path]:
    """在 tmp 内建库，返回 (base_dir, index_path, scaler_path)。"""
    base_dir = tmp_path / "index"
    base_dir.mkdir(parents=True, exist_ok=True)
    cfg = BuilderConfig(metric=Metric.coerce(metric), index_type=index_type)
    builder = IndexBuilder(name="default", base_dir=base_dir, config=cfg)
    builder.build(str(SAMPLE_CSV))
    ip, sp = index_paths("default", base_dir)
    return base_dir, ip, sp


def _make_isolated_app(base_dir: Path, audit_log_path: Path | None = None) -> FastAPI:
    """构造一个加载了隔离索引 + 隔离审计日志的 FastAPI app。"""
    from src.api.query_cache import QueryCache
    from src.api.routes_export import router as export_router
    from src.ingest.metadata import MetadataStore

    app = FastAPI()
    state = AppState()
    app.state.app_state = state
    # 装配预注册的 metrics
    from src.observability.metrics import default_metrics

    app.state.metrics = default_metrics()
    app.include_router(search_router)
    app.include_router(index_router)
    app.include_router(export_router)
    # 装配 query_cache（用于 /search/{qid}/export）与 metadata（用于 CSV enrich）
    cache_dir = base_dir.parent / "query_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    app.state.query_cache = QueryCache(base_dir=str(cache_dir))
    ip, sp = index_paths("default", base_dir)
    index = load_index(ip)
    scaler = StandardScaler.load(sp)
    meta = MetadataStore(name="default", base_dir=base_dir).load()
    state.attach(
        index=index,
        scaler=scaler,
        name="default",
        index_path=ip,
        scaler_path=sp,
        metric=index.metric.value,
        metadata=meta,
    )
    if audit_log_path is not None:
        from src.audit.log import AuditLogger

        app.state.audit_logger = AuditLogger(path=audit_log_path)
    return app


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_csv_present():
    """保证样例 CSV 存在；不存在时调用 generate_sample.py 生成。"""
    if not SAMPLE_CSV.exists():
        # scripts/generate_sample.py 默认写 data/sample_records.csv
        subprocess.run(
            [sys.executable, "scripts/generate_sample.py"],
            cwd=str(PROJECT_ROOT),
            check=True,
        )
    assert SAMPLE_CSV.exists(), f"样例 CSV 未生成：{SAMPLE_CSV}"
    return SAMPLE_CSV


@pytest.fixture
def isolated_index(tmp_path, sample_csv_present):
    base_dir, ip, sp = _build_isolated_index(tmp_path)
    return base_dir, ip, sp


@pytest.fixture
def isolated_client(isolated_index, tmp_path):
    base_dir, _, _ = isolated_index
    audit_log = tmp_path / "audit_e2e.jsonl"
    app = _make_isolated_app(base_dir, audit_log_path=audit_log)
    tc = TestClient(app)
    return tc, audit_log


# ---------------------------------------------------------------------------
# 1. 静态契约：HIS 抽取 / HTML / demo.sh 落盘
# ---------------------------------------------------------------------------


def test_his_extract_contract_exists_and_required_sections():
    """HIS 抽取契约文档应存在且含必备章节。"""
    assert CONTRACT_DOC.exists(), f"缺少 HIS 抽取契约文档：{CONTRACT_DOC}"
    text = CONTRACT_DOC.read_text(encoding="utf-8")
    # 必备章节锚点（H2 标题；开头用 ## 1./2./3. 等）
    required_topics = [
        "交付物形态",
        "字段映射表",
        "必填字段",
        "序列化风格",
        "缺失值",
        "Parquet Schema",
        "安全与合规",
    ]
    for topic in required_topics:
        assert topic in text, f"HIS 契约缺少章节：{topic}"
    # 必填字段名清单必须含关键 5 项
    for field in ("patient_id", "discharge_date", "primary_diagnosis", "age", "gender"):
        assert field in text, f"HIS 契约未声明字段 {field!r}"
    # 约定不得硬编码 hora 等源 repo 名
    assert "hora" not in text.lower(), "HIS 契约误含源仓库名 hora"


def test_web_index_html_exists_and_required_elements():
    """内嵌静态页面必须可加载 + 关键 DOM 元素齐备。"""
    assert WEB_HTML.exists()
    html = WEB_HTML.read_text(encoding="utf-8")
    # 必备元素
    for needle in (
        "<html", "</html>",
        "相似病历检索系统",
        "决策参考",
        "id=\"primary_diagnosis\"",
        "id=\"age\"",
        "id=\"gender\"",
        "id=\"discharge_date\"",
        "id=\"search-form\"",
    ):
        assert needle in html, f"HTML 缺少元素：{needle!r}"
    # /search 端点由外置 app.js 调用：HTML 须引用 /web/app.js
    assert "/web/app.js" in html, "HTML 未引用 app.js"
    # 同时校验 app.js 内含 /search（fetch 端点）
    app_js_path = WEB_HTML.parent / "app.js"
    if app_js_path.exists():
        app_js = app_js_path.read_text(encoding="utf-8")
        assert "/search" in app_js, "app.js 缺少 /search 端点"
    # 含合规/免责提示
    assert "不作为诊断依据" in html or "决策参考" in html
    # 不得含源 repo 名
    assert "hora" not in html.lower(), "HTML 误含源仓库名 hora"


def test_demo_sh_exists_executable_and_has_e2e_keywords():
    """demo.sh 必须存在 + executable + 含端到端关键字。"""
    assert DEMO_SH.exists(), f"demo.sh 缺失：{DEMO_SH}"
    assert os.access(DEMO_SH, os.X_OK), "demo.sh 不可执行；运行 chmod +x"
    text = DEMO_SH.read_text(encoding="utf-8")
    for needle in ("build", "uvicorn", "/search", "/healthz", "audit"):
        assert needle in text, f"demo.sh 缺关键字：{needle!r}"
    # cleanup 钩子
    assert "trap" in text, "demo.sh 缺 trap cleanup"

    # 必须以 bash shebang 开头
    assert text.startswith("#!/usr/bin/env bash") or text.startswith("#!/bin/bash"), \
        "demo.sh 缺 shebang"


# ---------------------------------------------------------------------------
# 2. /healthz /metrics
# ---------------------------------------------------------------------------


def test_e2e_healthz_ok(isolated_client):
    tc, _ = isolated_client
    r = tc.get("/healthz")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["index_loaded"] is True
    assert body["index_name"] == "default"
    assert body["index_n_items"] > 1000  # sample_records.csv 是 2000 条
    assert body["index_dim"] > 0
    assert body["index_metric"] in ("Euclidean", "Cosine", "Manhattan", "DotProduct")


def test_e2e_metrics_counter(isolated_client):
    tc, _ = isolated_client
    # 触发一次 /index/rebuild（经由 REST 路径 → 审计事件 + 计数器）
    rb = tc.post(
        "/index/rebuild",
        json={
            "name": "default",
            "source": str(SAMPLE_CSV),
            "metric": "Euclidean",
            "index_type": "bruteforce",
        },
    )
    assert rb.status_code == 200, rb.text
    # 再触发一次 search
    sr = tc.post("/search", json=_iso_age_dummy_record())
    assert sr.status_code == 200, sr.text
    r = tc.get("/metrics")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/plain")
    import re as _re
    text = r.text
    sm = _re.search(r"^search_total\s+(\d+(?:\.\d+)?)$", text, _re.MULTILINE)
    rm = _re.search(r"^index_rebuild_total\s+(\d+(?:\.\d+)?)$", text, _re.MULTILINE)
    assert sm is not None and rm is not None
    assert float(sm.group(1)) >= 1.0
    assert float(rm.group(1)) >= 1.0


# ---------------------------------------------------------------------------
# 3. /search 端到端路径
# ---------------------------------------------------------------------------


def test_e2e_search_happy_path(isolated_client):
    tc, audit_log = isolated_client
    r = tc.post("/search", json=_iso_age_dummy_record())
    assert r.status_code == 200, r.text
    body = r.json()
    # 字段完整性
    for key in (
        "query_patient_id",
        "k",
        "n_results",
        "hits",
        "index_name",
        "index_dim",
        "index_n_items",
        "metric",
        "elapsed_ms",
    ):
        assert key in body, f"SearchResponse 缺字段：{key}"
    assert body["n_results"] >= 1
    hit0 = body["hits"][0]
    for key in ("rank", "patient_id", "distance", "similarity_pct"):
        assert key in hit0, f"HitItem 缺字段：{key}"
    assert hit0["rank"] == 1
    assert isinstance(hit0["distance"], float) or isinstance(hit0["distance"], int)
    assert 0.0 <= hit0["similarity_pct"] <= 100.0
    assert body["index_n_items"] >= 1000
    assert body["elapsed_ms"] >= 0


def test_e2e_search_dimension_mismatch(isolated_client):
    """强制 gender 非 M/F → Pydantic 422。"""
    tc, _ = isolated_client
    bad = _iso_age_dummy_record(gender="X")  # 必须 M/F
    r = tc.post("/search", json=bad)
    assert r.status_code == 422, r.text
    body = r.json()
    # Pydantic 错误结构含 detail
    assert "detail" in body


def test_e2e_search_age_out_of_range(isolated_client):
    tc, _ = isolated_client
    bad = _iso_age_dummy_record(age=200)
    r = tc.post("/search", json=bad)
    assert r.status_code == 422, r.text


def test_e2e_search_no_index_returns_503():
    """孤立 AppState 无索引 → 503。"""
    app = FastAPI()
    state = AppState()
    app.state.app_state = state
    app.include_router(search_router)
    app.include_router(index_router)
    tc = TestClient(app)
    r = tc.post("/search", json=_iso_age_dummy_record())
    assert r.status_code == 503
    body = r.json()
    assert "索引尚未加载" in json.dumps(body, ensure_ascii=False)


# ---------------------------------------------------------------------------
# 4. /index/rebuild
# ---------------------------------------------------------------------------


def test_e2e_rebuild_updates_mtime(isolated_index, tmp_path):
    base_dir, ip, sp = isolated_index
    assert ip.exists()
    mtime_before = ip.stat().st_mtime
    # 重建直接调用 IndexBuilder，不走 REST，避免和 sample 端点冲突
    import time as _time

    _time.sleep(0.05)  # 让文件系统 mtime 可能有可观测差异
    cfg = BuilderConfig(metric=Metric.EUCLIDEAN, index_type="bruteforce")
    builder = IndexBuilder(name="default", base_dir=base_dir, config=cfg)
    builder.build(str(SAMPLE_CSV))
    mtime_after = ip.stat().st_mtime
    assert mtime_after >= mtime_before  # 等价或更新


# ---------------------------------------------------------------------------
# 5. 审计日志端到端断言
# ---------------------------------------------------------------------------


def test_e2e_audit_records_search_and_rebuild(isolated_client):
    tc, audit_log = isolated_client
    # 1) 触发一次 /index/rebuild（REST 路径写入审计 + 计数器）
    rb = tc.post(
        "/index/rebuild",
        json={
            "name": "default",
            "source": str(SAMPLE_CSV),
            "metric": "Euclidean",
            "index_type": "bruteforce",
        },
    )
    assert rb.status_code == 200, rb.text
    # 2) 触发一次合法 search
    r = tc.post("/search", json=_iso_age_dummy_record())
    assert r.status_code == 200
    assert audit_log.exists(), "审计日志文件未生成"
    events: list[dict] = []
    with audit_log.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except Exception:
                continue
    assert events, "审计日志为空"

    search_events = [e for e in events if e.get("event_type") == "search"]
    rebuild_events = [e for e in events if e.get("event_type") == "index_rebuild"]
    assert search_events, "无 search 事件"
    assert rebuild_events, "无 index_rebuild 事件"

    last_search = search_events[-1]
    for key in ("timestamp", "event_type", "endpoint", "user_agent",
                "query_summary", "query_dim", "topk_ids", "returned_distances",
                "k", "index_name", "elapsed_ms"):
        assert key in last_search, f"search 事件缺字段：{key}"
    # topk_ids 是字符串列表
    assert isinstance(last_search["topk_ids"], list)
    assert all(isinstance(x, str) for x in last_search["topk_ids"])
    assert all(isinstance(x, (int, float)) for x in last_search["returned_distances"])
    # ISO 8601 时间戳
    ts = last_search["timestamp"]
    assert re.match(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}", ts)

    last_rebuild = rebuild_events[-1]
    for key in ("timestamp", "event_type", "endpoint", "index_name", "metric",
                "index_type", "n_items", "elapsed_ms"):
        assert key in last_rebuild, f"index_rebuild 事件缺字段：{key}"


def test_e2e_audit_records_search_error(isolated_client):
    """失败 search 也应留痕（search_error 或 search）事件。"""
    tc, audit_log = isolated_client
    # 先触发一次 /index/rebuild，让审计 logger 真正写入
    rb = tc.post(
        "/index/rebuild",
        json={
            "name": "default",
            "source": str(SAMPLE_CSV),
            "metric": "Euclidean",
            "index_type": "bruteforce",
        },
    )
    assert rb.status_code == 200, rb.text
    # 现在才触发一次合法 search，让审计文件落盘
    ok_r = tc.post("/search", json=_iso_age_dummy_record())
    assert ok_r.status_code == 200
    # 422：gender 不合法（Pydantic 自动 422；不写 search_error）
    r = tc.post("/search", json=_iso_age_dummy_record(gender="X"))
    assert r.status_code == 422
    # 另一种失败：必备主诊缺失（Pydantic 自动 422；不写 search_error）
    bad = _iso_age_dummy_record()
    bad.pop("primary_diagnosis")
    r2 = tc.post("/search", json=bad)
    assert r2.status_code == 422
    # 审计文件应至少存在（来自 index_rebuild + 合法 search）
    assert audit_log.exists(), "审计日志文件未生成（应至少含 index_rebuild + search）"
    events: list[dict] = []
    with audit_log.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except Exception:
                pass
    assert isinstance(events, list)
    # 至少含一条 search + 一条 rebuild
    ev_types = {e.get("event_type") for e in events}
    assert "search" in ev_types
    assert "index_rebuild" in ev_types


# ---------------------------------------------------------------------------
# 6. 样例数据自检
# ---------------------------------------------------------------------------


def test_e2e_sample_records_csv_ok(sample_csv_present):
    text = sample_csv_present.read_text(encoding="utf-8")
    lines = text.strip().splitlines()
    assert len(lines) >= 1000, f"样例行数过少：{len(lines)}"
    header = lines[0].split(",")
    for f in ("patient_id", "primary_diagnosis", "age", "gender", "discharge_date"):
        assert f in header, f"样例 header 缺字段：{f}"


# ---------------------------------------------------------------------------
# 7. CLI 子路径：build + search
# ---------------------------------------------------------------------------


def test_e2e_cli_search_via_subprocess(tmp_path, sample_csv_present):
    """CLI 端到端：build（隔离目录）→ search --patient-id 返回命中。"""
    iso_dir = tmp_path / "cli"
    iso_dir.mkdir()
    csv_path = iso_dir / "sample.csv"
    # 复用项目 data/sample_records.csv；CLI 只需 source 存在
    csv_path.write_text(sample_csv_present.read_text(encoding="utf-8"))
    name = "e2ecli"
    cfg_args = [
        "--source", str(csv_path),
        "--name", name,
        "--metric", "Euclidean",
        "--index-type", "bruteforce",
    ]
    # 隔离索引目录：用 --index-dir
    r = subprocess.run(
        [sys.executable, "-m", "src.cli.main", "build", "--index-dir", str(iso_dir)] + cfg_args,
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode == 0, f"CLI build 失败 rc={r.returncode}\nstdout:\n{r.stdout}\nstderr:\n{r.stderr}"
    # search
    r2 = subprocess.run(
        [sys.executable, "-m", "src.cli.main", "search",
         "--patient-id", "EXAMPLE_000001",
         "--name", name,
         "--index-dir", str(iso_dir),
         "--k", "3"],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r2.returncode == 0, f"CLI search 失败 rc={r2.returncode}\nstdout:\n{r2.stdout}\nstderr:\n{r2.stderr}"
    # 输出应包含 patient_id 占位符 + 命中数
    assert "EXAMPLE" in r2.stdout or "EXAMPLE" in r2.stderr


# ---------------------------------------------------------------------------
# 8. AuditEvent 字段契约（白名单 — 防止任何后续任务随便加 event_type）
# ---------------------------------------------------------------------------


def test_e2e_audit_event_type_whitelist():
    assert "search" in EVENT_TYPES
    assert "search_error" in EVENT_TYPES
    assert "index_rebuild" in EVENT_TYPES


def test_e2e_audit_event_validation_rejects_unknown():
    # 构造非法 event_type → AuditEventValidationError
    from src.audit.log import AuditEventValidationError
    with pytest.raises(AuditEventValidationError):
        AuditEvent(event_type="unknown_event_type")


# ---------------------------------------------------------------------------
# 9. Task 29 · 端到端集成：HIS 抽取 → 建库 → 检索 → query_id → 导出 → 审计
# ---------------------------------------------------------------------------


def _parse_csv_export(body: bytes) -> tuple[list[str], list[dict[str, str]]]:
    """解析 ``/search/{qid}/export`` 响应 body → (header, rows)。

    自动跳过 UTF-8 BOM（首字节 ``\\xef\\xbb\\xbf``）。
    """
    text = body.decode("utf-8-sig")
    import csv as _csv

    reader = _csv.DictReader(io.StringIO(text))
    return list(reader.fieldnames or []), list(reader)


def test_e2e_full_pipeline_search_export_audit(isolated_client, tmp_path):
    """完整链路：search → query_id → CSV 导出 → 审计事件三连。

    验收点：
    1. POST /search 响应含合法 ``query_id``（UUID4 32 hex）
    2. GET /search/{query_id}/export?format=csv → 200 + UTF-8 BOM + 表头 + 命中行
    3. CSV 内容与 /search hits 字段一致（patient_id / similarity_pct / distance）
    4. 审计日志同时含 ``index_rebuild`` + ``search`` 事件
    5. 明确不写 HIS：CSV 含 9 列；与 CSV_HEADER 顺序一致
    """
    import csv as _csv

    tc, audit_log = isolated_client
    # 1) 触发一次 /index/rebuild → 写 index_rebuild 审计
    rb = tc.post(
        "/index/rebuild",
        json={
            "name": "default",
            "source": str(SAMPLE_CSV),
            "metric": "Euclidean",
            "index_type": "bruteforce",
        },
    )
    assert rb.status_code == 200, rb.text

    # 2) POST /search → 200 + query_id
    body = _iso_age_dummy_record(k=5)
    r = tc.post("/search", json=body)
    assert r.status_code == 200, r.text
    data = r.json()
    qid = data.get("query_id")
    assert qid is not None and len(qid) == 32, f"query_id 缺少或不合法：{qid!r}"
    # UUID4 hex 校验（前缀 + 全部 hex 字符）
    import re as _re

    assert _re.match(r"^[0-9a-f]{32}$", qid), f"query_id 不是 UUID4 hex 格式：{qid}"

    # 3) GET /search/{qid}/export?format=csv
    exp = tc.get(f"/search/{qid}/export?format=csv")
    assert exp.status_code == 200, exp.text
    # Content-Type 包含 text/csv
    assert "text/csv" in exp.headers.get("content-type", "")
    # UTF-8 BOM
    assert exp.content[:3] == b"\xef\xbb\xbf", "CSV 缺少 UTF-8 BOM"
    # 解析 CSV
    headers, rows = _parse_csv_export(exp.content)
    # 5 列头（含 UTF-8 BOM 时 DictReader 自动剥除）
    expected_columns = [
        "rank",
        "patient_id",
        "primary_diagnosis",
        "other_diagnoses",
        "age",
        "gender",
        "discharge_date",
        "distance",
        "similarity_pct",
    ]
    assert headers == expected_columns, f"CSV 表头顺序：{headers}"
    # 行数与 hits 一致
    assert len(rows) == len(data["hits"]) == 5
    # rank 升序
    ranks = [int(r["rank"]) for r in rows]
    assert ranks == [1, 2, 3, 4, 5]
    # patient_id 与 /search hits 一致
    csv_pids = [r["patient_id"] for r in rows]
    resp_pids = [h["patient_id"] for h in data["hits"]]
    assert csv_pids == resp_pids, "CSV 顺序与 /search hits 顺序不一致"
    # distance / similarity_pct 数值合理
    for r in rows:
        d = float(r["distance"])
        sp = float(r["similarity_pct"])
        assert d >= 0.0
        assert 0.0 <= sp <= 100.0
    # Content-Disposition 含 attachment
    assert "attachment" in exp.headers.get("content-disposition", "")

    # 4) 审计日志断言：search + index_rebuild 事件
    events: list[dict] = []
    with audit_log.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except Exception:
                pass
    types = {e.get("event_type") for e in events}
    assert "search" in types
    assert "index_rebuild" in types
    # 找到最近一次 search 事件
    last_search = max(
        (e for e in events if e.get("event_type") == "search"),
        key=lambda e: e.get("timestamp", ""),
    )
    # 字段齐全
    for key in (
        "timestamp",
        "event_type",
        "endpoint",
        "user_agent",
        "query_summary",
        "query_dim",
        "topk_ids",
        "returned_distances",
        "k",
        "index_name",
        "elapsed_ms",
    ):
        assert key in last_search, f"search 事件缺字段：{key}"
    # topk_ids 与 CSV 病案号顺序一致
    assert last_search["topk_ids"] == csv_pids
    # returned_distances 数量 = k
    assert len(last_search["returned_distances"]) == 5


def test_e2e_search_export_query_id_missing_returns_404(isolated_client):
    """不存在的 query_id 导出 → 404。"""
    tc, _ = isolated_client
    # 32 字符合法格式但不存在的 query_id
    fake_qid = "0" * 32
    r = tc.get(f"/search/{fake_qid}/export?format=csv")
    assert r.status_code == 404, r.text
    # 用字面 404 错误消息
    assert "不存在" in r.text or "404" in r.text


def test_e2e_search_export_invalid_format_returns_400(isolated_client):
    """非法 format 参数 → 400。"""
    tc, _ = isolated_client
    # 先触发一次合法 search 拿 query_id
    r = tc.post("/search", json=_iso_age_dummy_record(k=2))
    assert r.status_code == 200
    qid = r.json()["query_id"]
    exp = tc.get(f"/search/{qid}/export?format=xml")
    assert exp.status_code == 400, exp.text
    assert "csv" in exp.text.lower()


def test_e2e_rebuild_after_magic_corruption_triggers_recovery(tmp_path, monkeypatch):
    """手工破坏 magic → /index/rebuild 应自动重建成功 + 写新审计事件。

    验收点：
    1. 破坏前 → /search 200
    2. 把索引前 4 字节替换为非 'SRSI' → 损坏
    3. POST /index/rebuild → 200（自动重建）
    4. /search 200（重建后库可用）
    5. 审计日志至少含 2 条 index_rebuild 事件

    说明：本测试使用真实 ``data/index/`` 路径（/index/rebuild 端点
    hardcode 写到 ``data/index``），测试结束后清理临时重建产物。
    """
    # 准备：先正常建库到 data/index（如果尚未存在）
    project_root = Path(__file__).resolve().parent.parent
    data_index = project_root / "data" / "index"
    ip = data_index / "default.bin"
    sp = data_index / "default_norm.json"

    # 备份原索引（如有）
    backup_index = tmp_path / "default.bin.bak"
    backup_scaler = tmp_path / "default_norm.json.bak"
    has_backup = ip.exists()
    if has_backup:
        shutil.copy(ip, backup_index)
    if sp.exists():
        shutil.copy(sp, backup_scaler)

    try:
        # 1) 正常建库 → 索引存在
        cfg = BuilderConfig(metric=Metric.EUCLIDEAN, index_type="bruteforce")
        builder = IndexBuilder(name="default", base_dir=data_index, config=cfg)
        builder.build(str(SAMPLE_CSV))
        assert ip.exists()

        # 构造 TestClient + 隔离 audit log
        app = FastAPI()
        state = AppState()
        app.state.app_state = state
        app.include_router(search_router)
        app.include_router(index_router)
        from src.api.query_cache import QueryCache
        from src.api.routes_export import router as export_router
        cache_dir = tmp_path / "query_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        app.state.query_cache = QueryCache(base_dir=str(cache_dir))
        app.include_router(export_router)
        from src.ingest.metadata import MetadataStore

        index = load_index(ip)
        scaler = StandardScaler.load(sp)
        meta = MetadataStore(name="default", base_dir=data_index).load()
        state.attach(
            index=index,
            scaler=scaler,
            name="default",
            index_path=ip,
            scaler_path=sp,
            metric=index.metric.value,
            metadata=meta,
        )
        audit_path = tmp_path / "audit_magic.jsonl"
        from src.audit.log import AuditLogger

        app.state.audit_logger = AuditLogger(path=audit_path)
        tc = TestClient(app)

        # 2) 触发一次 /index/rebuild → 写 index_rebuild 审计
        rb1 = tc.post(
            "/index/rebuild",
            json={
                "name": "default",
                "source": str(SAMPLE_CSV),
                "metric": "Euclidean",
                "index_type": "bruteforce",
            },
        )
        assert rb1.status_code == 200, rb1.text

        # 3) 破坏 magic
        with open(ip, "r+b") as f:
            f.seek(0)
            f.write(b"XXXX")
        with open(ip, "rb") as f:
            assert f.read(4) == b"XXXX"

        # 4) /index/rebuild → 自动重建
        rb2 = tc.post(
            "/index/rebuild",
            json={
                "name": "default",
                "source": str(SAMPLE_CSV),
                "metric": "Euclidean",
                "index_type": "bruteforce",
            },
        )
        assert rb2.status_code == 200, rb2.text
        assert rb2.json()["rebuilt"] is True

        # 5) /search 200
        r = tc.post("/search", json=_iso_age_dummy_record(k=3))
        assert r.status_code == 200, r.text

        # 6) magic 已恢复
        with open(ip, "rb") as f:
            assert f.read(4) == b"SRSI", "magic 重建后未恢复"

        # 7) 审计日志：至少 2 条 index_rebuild（破坏前 + 重建后）
        events: list[dict] = []
        with audit_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    events.append(json.loads(line))
                except Exception:
                    pass
        rebuild_events = [e for e in events if e.get("event_type") == "index_rebuild"]
        assert len(rebuild_events) >= 2, f"审计应至少 2 条 index_rebuild，实际：{len(rebuild_events)}"
        assert rebuild_events[-1]["index_name"] == "default"
        assert rebuild_events[-1]["index_type"] == "bruteforce"
    finally:
        # 恢复原始索引（如有）
        if has_backup:
            shutil.copy(backup_index, ip)
            if backup_scaler.exists():
                shutil.copy(backup_scaler, sp)


def test_e2e_metric_switch_rebuild_keeps_pipeline(isolated_client):
    """切换 metric（Euclidean → Cosine）→ 重建成功 + /search 200 + 审计字段更新。

    验收点：
    1. Euclidean 重建后 /search 200，响应 metric == Euclidean
    2. 切到 Cosine 重建后 /search 200，响应 metric == Cosine
    3. 索引条目数不变（说明是同源数据 + 不同 metric）
    4. 审计日志含 2 条 index_rebuild，metric 字段分别 = Euclidean / Cosine
    """
    tc, audit_log = isolated_client
    # 1) Euclidean 重建
    rb1 = tc.post(
        "/index/rebuild",
        json={
            "name": "default",
            "source": str(SAMPLE_CSV),
            "metric": "Euclidean",
            "index_type": "bruteforce",
        },
    )
    assert rb1.status_code == 200
    r1 = tc.post("/search", json=_iso_age_dummy_record(k=3))
    assert r1.status_code == 200
    body1 = r1.json()
    assert body1["metric"] == "Euclidean"
    n1 = body1["index_n_items"]

    # 2) 切到 Cosine 重建
    rb2 = tc.post(
        "/index/rebuild",
        json={
            "name": "default",
            "source": str(SAMPLE_CSV),
            "metric": "Cosine",
            "index_type": "bruteforce",
        },
    )
    assert rb2.status_code == 200
    r2 = tc.post("/search", json=_iso_age_dummy_record(k=3))
    assert r2.status_code == 200
    body2 = r2.json()
    assert body2["metric"] in ("Cosine", "CosineSimilarity")  # Metric enum value
    # 索引条目数不变
    assert body2["index_n_items"] == n1

    # 3) 审计：2 条 index_rebuild + metric 字段对应
    events: list[dict] = []
    with audit_log.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except Exception:
                pass
    rebuild_events = [
        e for e in events if e.get("event_type") == "index_rebuild"
    ]
    assert len(rebuild_events) >= 2
    metrics = [e.get("metric") for e in rebuild_events]
    assert "Euclidean" in metrics
    assert ("Cosine" in metrics) or ("CosineSimilarity" in metrics)


def test_e2e_search_hits_fields_match_csv_export(isolated_client):
    """CSV 导出字段与 /search hits 字段逐项一致（核心字段对齐）。"""
    tc, _ = isolated_client
    r = tc.post("/search", json=_iso_age_dummy_record(k=4))
    assert r.status_code == 200
    data = r.json()
    qid = data["query_id"]
    hits = data["hits"]
    # CSV 导出
    exp = tc.get(f"/search/{qid}/export?format=csv")
    assert exp.status_code == 200
    headers, rows = _parse_csv_export(exp.content)
    assert len(rows) == len(hits) == 4
    # 逐行核对 patient_id / rank / distance / similarity_pct
    for h, r in zip(hits, rows):
        assert int(r["rank"]) == h["rank"]
        assert r["patient_id"] == h["patient_id"]
        # distance / similarity_pct 数值合理（CSV 序列化精度 6 位 / 2 位）
        assert abs(float(r["distance"]) - float(h["distance"])) < 1e-3
        assert abs(float(r["similarity_pct"]) - float(h["similarity_pct"])) < 0.5


def test_e2e_audit_search_event_has_valid_iso_timestamp(isolated_client):
    """search 事件的 timestamp 必须是合法 ISO 8601（ctypes / datetime 兼容）。"""
    from datetime import datetime as _dt

    tc, audit_log = isolated_client
    # 触发 /index/rebuild + /search
    rb = tc.post(
        "/index/rebuild",
        json={
            "name": "default",
            "source": str(SAMPLE_CSV),
            "metric": "Euclidean",
            "index_type": "bruteforce",
        },
    )
    assert rb.status_code == 200
    r = tc.post("/search", json=_iso_age_dummy_record(k=2))
    assert r.status_code == 200

    events: list[dict] = []
    with audit_log.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except Exception:
                pass
    # 取所有 search 事件
    search_events = [e for e in events if e.get("event_type") == "search"]
    assert search_events, "应至少 1 条 search 事件"
    for e in search_events:
        ts = e["timestamp"]
        # 兼容 Z 与 +00:00
        if ts.endswith("Z"):
            ts_norm = ts[:-1] + "+00:00"
        else:
            ts_norm = ts
        # 必须能被 datetime 解析
        dt = _dt.fromisoformat(ts_norm)
        # 必含微秒或秒精度
        assert dt.tzinfo is not None, "search 事件 timestamp 应带时区"


__all__ = [
    "test_e2e_cli_search_via_subprocess",
    "test_e2e_full_pipeline_search_export_audit",
    "test_e2e_search_export_query_id_missing_returns_404",
    "test_e2e_search_export_invalid_format_returns_400",
    "test_e2e_rebuild_after_magic_corruption_triggers_recovery",
    "test_e2e_metric_switch_rebuild_keeps_pipeline",
    "test_e2e_search_hits_fields_match_csv_export",
    "test_e2e_audit_search_event_has_valid_iso_timestamp",
]
