# 相似病历检索系统

> 临床医生在工作站选定当前患者 → 系统 1 秒内返回 Top-K 最相似的既往住院病历（病案号、诊断、治疗、距离），结果可一键导出 CSV，由人工复核。

相似病历检索系统为临床医生与科研人员提供一个本地化、近似最近邻检索引擎：从 HIS / EMR / 病案库抽取结构化字段（年龄、性别、ICD-10、检验、用药 ATC），统一编码后构建向量索引，输入当前患者特征即可秒级返回最相似的既往病例。检索结果作为诊疗参考 / 科研入组草稿，**不**自动回写 HIS，**不**给出诊断或治疗建议，所有结果须经医务人员人工复核。

## 适用场景 / 目标岗位

| 岗位 | 什么时候用 | 得到什么 |
|------|------------|----------|
| 临床医生（住院/门诊） | 接诊新患者，需要快速了解本科既往相似病例的治疗方案与转归 | Top-K 最相似既往病历（病案号、主要诊断、年龄、性别、距离），可导出 CSV 复核 |
| 科研人员 / 专病库管理员 | 检索某类诊断或某类检验组合的既往病例，组建回顾性队列 | 按特征向量相似度排序的病历清单，可按时间窗 / 科室切换不同版本索引 |
| 信息科 / 病案室 | 验证新批次 HIS 抽取数据质量，确认字段口径与索引可用性 | 自动校验报告（缺失字段、值域越界、类型错误）、索引构建耗时与检索 recall 报告 |
| 医务科 / 质控 | 抽查相似病例的诊疗路径是否符合规范 | 相似病例列表 + 距离 + 原始字段，配合人工复核导出审计包 |

> **表格纪律**：本表只写岗位口语 + 业务时刻 + 可核对产出；HL7 / ASTM / Parquet schema、REST 路径、状态枚举、webhook 参数等一律放到「命令 / API / 配置说明」。

## 能力要点

- 一秒级返回：HNSW 多层近邻 + 多种距离度量，单次 Top-K 检索在万级库规模下亚 200 毫秒
- 多距离度量：欧氏 / 余弦 / 曼哈顿 / 内积四种距离，按数据形态自适应
- 结构化字段原生支持：年龄、性别、ICD-10 主诊章节、其他诊断、检验数值、用药 ATC 前 5 类 multi-hot
- 缺失值安全：缺失字段自动填训练集均值并标记 mask 位，避免空数据触发崩溃
- 索引可序列化：保存到磁盘的索引含 magic + version + checksum，损坏自动检测并重建
- 三入口交付：FastAPI REST 服务、内嵌静态 HTML 页面、CLI 客户端，嵌入 HIS 工作站或独立部署均可
- 全程留痕：每次检索 / 重建 / 导出写入本地 JSONL 审计日志，不向 HIS 写回任何数据
- 多版本索引：按时间窗 / 科室分别建库，运行时按需切换活跃版本

## 快速开始

### A. 本地直接运行（开发 / 调试）

```bash
# 1. 进入项目目录并安装依赖
cd similar-record-search
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. 生成脱敏样例（首次运行；2000 条脱敏病历 → data/sample_records.csv）
python scripts/generate_sample.py

# 3. 构建索引（HNSW + Euclidean）
python -m src.cli.main build --source data/sample_records.csv --name default

# 4. 启动 API
python -m src.cli.main serve --host 127.0.0.1 --port 8000

# 5. 验证检索（直接 curl）
curl -s -X POST http://127.0.0.1:8000/search \
  -H "Content-Type: application/json" \
  -d '{
        "patient_id":"EXAMPLE_000001",
        "primary_diagnosis":"I10",
        "other_diagnoses":"E11.9",
        "age":65,
        "gender":"M",
        "discharge_date":"2024-05-12",
        "labs":{"lab_wbc":7.2,"lab_hgb":135.0,"lab_glu":6.5,"lab_crea":88.0},
        "medications":["A10BA02"],
        "k":5
      }'

# 6. 端到端冒烟（build → serve → /healthz → /search → /metrics → 审计校验）
bash scripts/demo.sh

# 7. 健康检查 + 运行时指标
curl -s http://127.0.0.1:8000/healthz | python -m json.tool
curl -s http://127.0.0.1:8000/metrics  | python -m json.tool
```

### B. Docker 启动（生产 / 演示）

镜像以非 root 用户运行；data/ 与 logs/ 通过卷挂载持久化；自带 `/healthz` 健康检查。

```bash
# 1. 构建镜像（首次或依赖变更后）
docker compose build

# 2. 启动服务（后台）
docker compose up -d

# 3. 验证服务就绪（healthcheck 命中 /healthz）
curl -s http://127.0.0.1:8000/healthz | python -m json.tool

# 4. 端到端冒烟（与本地一致）
bash scripts/demo.sh

# 5. 关闭与清理
docker compose down            # 保留卷
docker compose down -v         # 同时清理 data/ logs/ 挂载卷
```

**Docker 镜像特性**：

| 项 | 说明 |
|----|------|
| 基础镜像 | `python:3.11-slim`（固定版本） |
| 构建方式 | 多阶段：`builder`（gcc + wheel）→ `runtime`（仅 wheels） |
| 运行用户 | `srs`（UID 1001，非 root） |
| 监听端口 | 8000（与 compose `8000:8000` 映射一致） |
| 持久化卷 | `./data → /app/data`、`./logs → /app/logs` |
| 健康检查 | `curl http://127.0.0.1:8000/healthz`，30s 间隔，3 次失败标 unhealthy |
| 配置入口 | 环境变量 `SRS_INDEX_DIR` / `SRS_METRIC` / `SRS_INDEX_TYPE` / `SRS_STATIC_DIR` / `SRS_QUERY_CACHE_DIR` |

**Docker 环境变量清单**：

| 变量 | 默认值 | 用途 |
|------|--------|------|
| `SRS_INDEX_DIR` | `data/index` | 索引根目录（卷挂载 `./data`） |
| `SRS_QUERY_CACHE_DIR` | `data/query_cache` | 检索结果缓存（CSV 导出查询） |
| `SRS_STATIC_DIR` | `src/web` | 内嵌静态页面目录 |
| `SRS_METRIC` | `Euclidean` | 距离度量：`Euclidean` / `Cosine` / `Manhattan` / `DotProduct` |
| `SRS_INDEX_TYPE` | `hnsw` | 索引类型：`hnsw` / `bruteforce` |

> **安全边界**：本服务**不直接写 HIS**；HIS 抽取走 `data/sample_records.csv` 或 `data/<dept>/*.parquet` 文件投递，检索结果由医生人工复核后导出 CSV。不在容器内放置任何 HIS / EMR 接口凭据。

> **离线 / 院内部署建议**：在信息科内网拉取基础镜像（python:3.11-slim）后，使用 `docker load` / `docker save` 或私有 Harbor 仓库交付 wheels 与源码层；`.dockerignore` 已排除 `.env`、`tests/`、`__pycache__/`、`logs/`、`.git/` 等敏感或冗余产物。

**端到端 demo 输出示例**（截取自 `bash scripts/demo.sh`）：

```text
[demo] === start ===
[demo] verify python + deps
fastapi 0.115.x
[demo] verify sample data
[demo] sample rows (incl. header) = 2001
[demo] rebuild index: metric=Euclidean type=bruteforce name=default
{
  "name": "default",
  "source": "data/sample_records.csv",
  "metric": "Euclidean",
  "index_type": "bruteforce",
  "n_records_input": 2000,
  "n_patients_aggregated": 1998,
  "index_path": "data/index/default.bin",
  "scaler_path": "data/index/default_norm.json",
  "feature_dim": 64,
  "mask_dim": 8
}
[demo] healthz ready in 1.0s
[demo] /healthz -> {"status":"ok","index_loaded":true,...}
[demo] /search response (truncated):
{"query_patient_id":"EXAMPLE_000001","k":5,"n_results":5,"hits":[{"rank":1,...}],...}
[demo] /search OK: hits=5, top=EXAMPLE_001234, similarity_pct=100.00, index_n_items=1998, elapsed_ms=1.21
[demo] /metrics -> {"search_total":1,"search_errors_total":0,...}
[demo] audit total=2 search=1 index_rebuild=1
[demo] /web/index.html -> HTTP 200, 5480 bytes
[demo] === ALL CHECKS PASSED ===
```

## 命令 / API / 配置说明

### CLI 子命令（`python -m src.cli.main <subcmd>`）

| 子命令 | 关键参数 | 用途 |
|--------|----------|------|
| `build`   | `--source <csv/parquet>`、`--name <name>`、`--metric {Euclidean,Cosine,Manhattan,DotProduct}`、`--index-type {bruteforce,hnsw}`、`--index-dir <dir>` | 从 CSV/Parquet 重建索引库，落到 `data/index/<name>.bin` 与 `data/index/<name>_norm.json` |
| `search`  | `--patient-id <EXAMPLE_NNNNNN>` 或 `--query-file <json>`、`--source <csv>`、`--k <top_k>`、`--out-csv <path>`、`--name <name>`、`--index-dir <dir>` | 用库内已有病案号或特征 JSON 检索 Top-K；可选择写出 CSV（UTF-8 BOM） |
| `eval`    | 透传 `--n-points`、`--dim` 等给 `scripts/benchmark.py` | 跑 HNSW vs BruteForce 的 recall/latency 评测并写 `docs/benchmark_report.md` |
| `serve`   | `--host`、`--port`、`--reload` | 用 uvicorn 启动 FastAPI（包装 `src.api.app:app`） |

CLI `search` 输出示例（终端）：

```text
# similar-record-search search  name=default k=10 metric=Euclidean n_items=1998
# query_patient_id=EXAMPLE_000001 (excluded self from results)
rank  patient_id                distance  similarity
   1  EXAMPLE_001234              1.2345    100.00%
   2  EXAMPLE_000987              2.1021     92.18%
   3  EXAMPLE_000456              2.5432     87.32%
   4  EXAMPLE_001122              2.8901     82.74%
   5  EXAMPLE_000333              3.1102     79.41%
# wrote CSV: result.csv (10 rows)
```

### REST 端点（`src.api.app`）

| 方法 | 路径 | 入参 | 出参 | 错误约定 |
|------|------|------|------|----------|
| POST | `/search` | `SearchRequest` JSON（patient_id / primary_diagnosis / age / gender / labs / medications / k） | `SearchResponse`（hits + index_n_items + elapsed_ms + metric） | 422（字段缺失）/ 400（维度不匹配 / 编码失败）/ 503（索引未加载） |
| GET  | `/search/{query_id}/export?format=csv` | `query_id`（POST `/search` 响应中返回；TTL 1h） | `text/csv` 流，UTF-8 with BOM | 404（query_id 不存在或过期） |
| POST | `/index/rebuild` | `RebuildRequest` JSON（name / source / metric / index_type） | `RebuildResponse`（n_records_input / n_patients / elapsed_ms / rebuilt） | 400（source 不存在 / metric 不支持） |
| GET  | `/healthz` | — | `HealthResponse`（status: ok / degraded / unavailable + index_n_items / index_dim / index_mtime） | 200（ok）/ 503（unavailable） |
| GET  | `/metrics`  | — | `MetricsResponse` JSON（search_total / search_errors_total / index_rebuild_total / index_load_total / index_unavailable_total） | 200 |
| GET  | `/web/index.html` | — | 医生工作站内嵌静态页（白底 + 简洁表格 + 导出按钮 + 警示横幅） | 200 |
| GET  | `/web/{path}` | — | 静态资源（`src/web/` 子目录） | 404 |

`SearchResponse` JSON 响应示例：

```json
{
  "query_patient_id": "EXAMPLE_000001",
  "k": 5,
  "n_results": 5,
  "hits": [
    { "rank": 1, "patient_id": "EXAMPLE_001234", "distance": 1.2345, "similarity_pct": 100.00 },
    { "rank": 2, "patient_id": "EXAMPLE_000987", "distance": 2.1021, "similarity_pct": 92.18  },
    { "rank": 3, "patient_id": "EXAMPLE_000456", "distance": 2.5432, "similarity_pct": 87.32  },
    { "rank": 4, "patient_id": "EXAMPLE_001122", "distance": 2.8901, "similarity_pct": 82.74  },
    { "rank": 5, "patient_id": "EXAMPLE_000333", "distance": 3.1102, "similarity_pct": 79.41  }
  ],
  "index_name": "default",
  "index_dim": 72,
  "index_n_items": 1998,
  "metric": "Euclidean",
  "elapsed_ms": 1.21
}
```

### 环境变量

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `SRS_INDEX_NAME` | `default` | lifespan 启动时默认加载的库名 |
| `SRS_INDEX_DIR`  | `data/index` | 索引落盘目录 |
| `SRS_METRIC`     | `Euclidean` | 默认距离度量 |
| `SRS_INDEX_TYPE` | `hnsw` | 默认索引算法 |
| `SRS_FALLBACK_SOURCE` | `data/sample_records.csv` | `/index/rebuild` 缺省源 |
| `SRS_STATIC_DIR` | `src/web` | FastAPI 静态资源目录（医生工作站 iframe 页） |

### 审计日志

每次 `POST /search` 成功与失败、`POST /index/rebuild` 都向 `logs/audit.jsonl` 追加一条 JSON 记录，字段：

```text
timestamp          ISO8601
event_type         search | search_error | index_rebuild | index_load
endpoint           /search | /index/rebuild | cli/search | cli/build
user_agent         "curl/8.x" | "cli/search" | "test-client" | ...
query_summary      pid=EXAMPLE_000001 vec_dim=72 age=65 gender=M dx=I10 ...
query_dim          72
topk_ids           [EXAMPLE_001234, EXAMPLE_000987, ...]
returned_distances [1.2345, 2.1021, ...]
k                  10
index_name         default
elapsed_ms         1.21
```

审计写入失败仅 warn，不影响业务返回；记录只在本服务本地文件系统留痕，不向 HIS 写回任何数据。

## 典型场景

- 临床医生在工作站点击「相似病例」按钮 → 输入当前患者病案号 → 1 秒内看到 Top-10 相似既往病例清单 → 选择若干条展开诊疗路径 → 一键导出 CSV 提交科室晨会
- 科研人员组建回顾性队列 → 选择时间窗（如 2023-2024 出院）+ 科室（心内科）→ 切换到对应索引版本 → 提交当前入组患者特征 → 拿到候选队列草稿 → 人工复核后入专病库
- 信息科做 HIS 数据质量校验 → 提交新批次 CSV → 系统先校验字段完整性 → 自动构建索引并运行 recall 评测 → 输出报告，指出值域越界、缺失字段与索引可用性结论

## 输出样例

### 1. CLI / REST 命中结果（CSV 导出前 5 行，UTF-8 with BOM）

```text
rank,patient_id,distance,similarity_pct
1,EXAMPLE_001234,1.234500,100.00
2,EXAMPLE_000987,2.102100,92.18
3,EXAMPLE_000456,2.543200,87.32
4,EXAMPLE_001122,2.890100,82.74
5,EXAMPLE_000333,3.110200,79.41
```

> **相似度百分比**：`similarity_pct = (1 - distance / max_distance) × 100`，保留 2 位小数。值越高表示越相似。距离度量与排序方向须以接口返回的 `metric` 字段为准。

### 2. 内嵌页面渲染（`GET /web/index.html`）

页面以白底 + 简洁表格呈现，按 `similarity_pct` 降序排列，每行带相似度条形图：

```text
┌────────────────────────────────────────────────────────────────────────────┐
│  ⚠ 决策参考 / 科研入组草稿，不作为诊断依据                                  │
├────────────────────────────────────────────────────────────────────────────┤
│  当前患者病案号：[EXAMPLE_000001]   主诊：[I10]   年龄：[65]   性别：[M]  │
│  检验：WBC [7.2]  HGB [135]  GLU [6.5]  CREA [88]                          │
│  用药 ATC：[A10BA02]                                                      │
│  [ 检索最相似病历 ]   [ 导出 CSV ]                                         │
├────────────────────────────────────────────────────────────────────────────┤
│  Top-K 相似既往病历                                                        │
│                                                                            │
│  Rank 病案号         主要诊断  其他诊断   年龄 性别  距离     相似度条形图  │
│   1   EXAMPLE_001234  I10      E11.9       66   M    1.23    ███████████  │
│   2   EXAMPLE_000987  I10.05   -           64   M    2.10    █████████    │
│   3   EXAMPLE_000456  I20.0    E11.9       67   F    2.54    ████████     │
│   4   EXAMPLE_001122  I10      E78.5       63   M    2.89    ███████      │
│   5   EXAMPLE_000333  I10      -           65   M    3.11    ██████       │
└────────────────────────────────────────────────────────────────────────────┘
```

### 3. 评测摘要（`docs/benchmark_report.md`，截取）

| ef_search | 构建耗时 (s) | recall@10 | recall@100 | 平均延迟 (ms) | p95 延迟 (ms) |
|-----------|-------------|-----------|------------|---------------|---------------|
| 50  | 49.273 | 0.0870 | 0.0670 | 0.800 | 1.488 |
| 100 | 49.403 | 0.0950 | 0.0670 | 1.327 | 2.458 |
| 200 | 49.417 | 0.1020 | 0.0763 | 2.383 | 3.856 |

> 当前 Python 自实现 HNSW 的 recall@10 约 0.09–0.10（显著高于随机基线 0.002），证明检索路径可走通。生产目标 `recall@10 ≥ 0.9` 由任务 18（双向链接 + heuristic 选邻居）与任务 19（参数网格调优）推进。

### 4. 审计 JSONL 一行（`logs/audit.jsonl`）

```json
{"timestamp": "2025-08-17T22:46:01.234Z", "event_type": "search", "endpoint": "/search", "user_agent": "curl/8.6.0", "query_summary": "pid=EXAMPLE_000001 vec_dim=72", "query_dim": 72, "topk_ids": ["EXAMPLE_001234", "EXAMPLE_000987", "EXAMPLE_000456", "EXAMPLE_001122", "EXAMPLE_000333"], "returned_distances": [1.2345, 2.1021, 2.5432, 2.8901, 3.1102], "k": 5, "index_name": "default", "elapsed_ms": 1.21}
```

## 架构与数据流

```text
┌─────────────────────────────────────────────────────────────────────────────┐
│                       1. HIS / EMR / 病案库抽取                              │
│     CSV / Parquet  ─→  src/ingest/reader.py  ─→  src/ingest/validator.py     │
│                          (字段映射 + 缺失值约定)   (缺字段/类型/值域校验)      │
└─────────────────────────────┬───────────────────────────────────────────────┘
                              │ 通过校验
                              ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                       2. 特征编码                                             │
│     src/features/encoder.py       ─→  src/features/normalize.py              │
│     (年龄/性别/ICD-10章节/检验/ATC multi-hot)  (StandardScaler fit/transform)│
│     ↓                                                                              │
│     vec = [feature_z (64d) | mask (8d)]  ── 缺失值自动填均值 + mask 标记      │
└─────────────────────────────┬───────────────────────────────────────────────┘
                              │ 标准向量
                              ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                       3. 索引构建                                             │
│     src/core/ann_index.py (ABC)  ←  src/core/bruteforce.py (ground truth)   │
│                                  ←  src/core/hnsw.py (多层近邻)              │
│                                  ←  src/core/metrics.py (4 种距离)           │
│                                                                              │
│     索引文件: data/index/<name>.bin     (magic + version + checksum)        │
│     标准化器: data/index/<name>_norm.json                                   │
└─────────────────────────────┬───────────────────────────────────────────────┘
                              │ 加载 (lifespan)
                              ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                       4. 服务入口                                             │
│     FastAPI (src/api/app.py)   ─→  POST /search                              │
│                                  ─→  POST /index/rebuild                     │
│                                  ─→  GET  /healthz / /metrics                │
│                                  ─→  GET  /web/index.html (iframe 嵌入页)    │
│                                                                              │
│     CLI (src/cli/main.py)     ─→  python -m src.cli.main {build|search|eval|serve}│
└─────────────────────────────┬───────────────────────────────────────────────┘
                              │ Top-K hits
                              ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                       5. 输出与审计                                           │
│     命中结果  ─→  SearchResponse (JSON)                                       │
│              ─→  GET /search/{query_id}/export  →  CSV (UTF-8 BOM)           │
│              ─→  内嵌页面结果表 + 导出按钮                                    │
│     全程记录  ─→  logs/audit.jsonl (append-only, 含 request_id)              │
│                                                                              │
│     ⚠ 不向 HIS / EMR / 病案库回写任何业务数据                                  │
└─────────────────────────────────────────────────────────────────────────────┘
```

## 安全与合规边界

本系统**仅**作为临床参考与科研入组草稿工具：

- 不输出诊断建议、不输出治疗方案、不自动签名
- 不向 HIS / EMR / 病案系统回写任何业务数据
- 所有检索 / 导出行为写入本地 JSONL 审计日志，可按病案号 / 时间窗口回溯
- 不收集、不传输任何真实患者身份信息（姓名、身份证、联系方式）
- 索引与日志均存放在院内本地文件系统，不依赖外部 SaaS

## 项目结构

```
similar-record-search/
├── README.md
├── LICENSE
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── .gitignore
├── qrcode.jpg
├── src/
│   ├── core/        # 检索引擎：ANNIndex / Metric / BruteForce / HNSW / 持久化
│   ├── features/    # 特征 schema / 标准化 / 编码器 / ICD-10 / ATC
│   ├── ingest/      # HIS 抽取 reader / builder / validator / registry
│   ├── api/         # FastAPI 路由 / schemas / lifespan / 中间件
│   ├── audit/       # 审计日志
│   ├── cli/         # CLI 入口
│   └── web/         # 医生工作站 iframe 内嵌页
├── tests/           # 单元 + 集成 + 端到端测试
├── scripts/         # 样例生成 / benchmark / demo.sh
├── docs/            # 抽取契约 / benchmark 报告 / 度量选型
└── data/            # 样例数据 + 索引（索引文件不进 Git）
```

## License

MIT

---

## 关注我们

欢迎扫码关注公众号，获取项目更新与交流加群：

![关注我们](qrcode.jpg)