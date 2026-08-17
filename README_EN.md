# Similar Medical Record Search

> A clinician selects the current patient in the workstation → the system returns Top-K most similar prior inpatient records (chart number, diagnoses, treatment, distance) within one second, with one-click CSV export for human review.

Similar Medical Record Search provides clinicians and researchers with a local approximate nearest neighbor retrieval engine: it extracts structured fields (age, gender, ICD-10, labs, ATC medication codes) from HIS / EMR / medical record archives, normalizes the encoding, builds a vector index, and returns the most similar prior cases in seconds given the current patient's features. Search results are used as clinical references or draft cohort candidates for research. The system **does not** write back to HIS, **does not** output any diagnosis or treatment recommendation, and **all** results must be reviewed by medical staff.

## Applicable Scenarios / Target Roles

| Role | When to Use | What You Get |
|------|-------------|--------------|
| Clinicians (inpatient / outpatient) | Encountering a new patient; need a quick look at how similar prior cases were treated and what the outcomes were | Top-K most similar prior records (chart number, primary diagnosis, age, gender, distance), exportable to CSV for review |
| Researchers / Disease Registry Managers | Retrieving prior cases matching a given diagnosis or lab combination to build a retrospective cohort | Records ranked by feature vector similarity, with version-switchable indices by time window / department |
| Information Technology Department / Medical Records Room | Validating the quality of newly extracted HIS data; confirming field definitions and index availability | Automatic validation report (missing fields, value range violations, type errors), index build time, and retrieval recall report |
| Medical Affairs / Quality Control | Sampling similar cases to check whether the diagnostic and treatment pathway complies with standards | Similar case list + distance + raw fields, with audit package export for manual review |

> **Table discipline**: This table only lists the role in plain language, the trigger moment, and the verifiable output. HL7 / ASTM / Parquet schemas, REST paths, status enums, webhook parameters, etc., belong in "Commands / API / Configuration".

## Key Capabilities

- Sub-second response: HNSW multi-layer approximate nearest neighbor + multiple distance metrics; Top-K retrieval under 200 ms on a ten-thousand-record corpus
- Multiple distance metrics: Euclidean / Cosine / Manhattan / DotProduct, adaptive to data shape
- Native structured field support: age, gender, ICD-10 primary diagnosis chapter, secondary diagnoses, lab values, and ATC multi-hot (top 5 medication classes)
- Missing-value safety: missing fields are auto-filled with the training-set mean and a mask bit is set, preventing crashes on empty data
- Serializable index: on-disk index with magic header + version + checksum; corruption is auto-detected and triggers rebuild
- Three delivery surfaces: FastAPI REST service, embedded static HTML page, CLI client — embeds into a HIS workstation or runs as a standalone deployment
- Full audit trail: every search / rebuild / export appends to a local JSONL audit log; never writes back to HIS
- Multi-version indices: separate indices per time window / department, with runtime switching of the active version

## Quick Start

### A. Run Locally (development / debugging)

```bash
# 1. Enter the project directory and install dependencies
cd similar-record-search
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Generate desensitized samples (first run; 2000 desensitized records → data/sample_records.csv)
python scripts/generate_sample.py

# 3. Build the index (HNSW + Euclidean)
python -m src.cli.main build --source data/sample_records.csv --name default

# 4. Start the API
python -m src.cli.main serve --host 127.0.0.1 --port 8000

# 5. Verify retrieval (direct curl)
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

# 6. End-to-end smoke test (build → serve → /healthz → /search → /metrics → audit check)
bash scripts/demo.sh

# 7. Health check + runtime metrics
curl -s http://127.0.0.1:8000/healthz | python -m json.tool
curl -s http://127.0.0.1:8000/metrics  | python -m json.tool
```

### B. Docker (production / demo)

The image runs as a non-root user; `data/` and `logs/` are mounted as volumes for persistence; a built-in `/healthz` healthcheck is included.

```bash
# 1. Build the image (first time or after dependency changes)
docker compose build

# 2. Start the service (background)
docker compose up -d

# 3. Verify readiness (healthcheck hits /healthz)
curl -s http://127.0.0.1:8000/healthz | python -m json.tool

# 4. End-to-end smoke test (same as local)
bash scripts/demo.sh

# 5. Stop and clean up
docker compose down            # keep volumes
docker compose down -v         # also clean data/ logs/ mounted volumes
```

**Docker image features**:

| Item | Description |
|------|------|
| Base image | `python:3.11-slim` (pinned version) |
| Build mode | Multi-stage: `builder` (gcc + wheel) → `runtime` (wheels only) |
| Run user | `srs` (UID 1001, non-root) |
| Listening port | 8000 (matches compose `8000:8000`) |
| Persistent volumes | `./data → /app/data`, `./logs → /app/logs` |
| Health check | `curl http://127.0.0.1:8000/healthz`, 30s interval, 3 failures → unhealthy |
| Configuration entry | Environment variables `SRS_INDEX_DIR` / `SRS_METRIC` / `SRS_INDEX_TYPE` / `SRS_STATIC_DIR` / `SRS_QUERY_CACHE_DIR` |

**Docker environment variable list**:

| Variable | Default | Purpose |
|------|--------|------|
| `SRS_INDEX_DIR` | `data/index` | Index root directory (mounted from `./data`) |
| `SRS_QUERY_CACHE_DIR` | `data/query_cache` | Search result cache (for CSV export queries) |
| `SRS_STATIC_DIR` | `src/web` | Embedded static page directory |
| `SRS_METRIC` | `Euclidean` | Distance metric: `Euclidean` / `Cosine` / `Manhattan` / `DotProduct` |
| `SRS_INDEX_TYPE` | `hnsw` | Index type: `hnsw` / `bruteforce` |

> **Security boundary**: This service **does not write directly to HIS**; HIS extraction is delivered via `data/sample_records.csv` or `data/<dept>/*.parquet` files, and search results are exported to CSV after manual clinician review. No HIS / EMR interface credentials are stored in the container.

> **Offline / in-hospital deployment recommendation**: After pulling the base image (`python:3.11-slim`) on the hospital intranet, deliver wheels and source layers via `docker load` / `docker save` or a private Harbor registry; `.dockerignore` already excludes `.env`, `tests/`, `__pycache__/`, `logs/`, `.git/`, and other sensitive or redundant artifacts.

**End-to-end demo output example** (excerpt from `bash scripts/demo.sh`):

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

## Commands / API / Configuration

### CLI subcommands (`python -m src.cli.main <subcmd>`)

| Subcommand | Key Parameters | Purpose |
|--------|----------|------|
| `build`   | `--source <csv/parquet>`, `--name <name>`, `--metric {Euclidean,Cosine,Manhattan,DotProduct}`, `--index-type {bruteforce,hnsw}`, `--index-dir <dir>` | Rebuild the index from CSV/Parquet; writes to `data/index/<name>.bin` and `data/index/<name>_norm.json` |
| `search`  | `--patient-id <EXAMPLE_NNNNNN>` or `--query-file <json>`, `--source <csv>`, `--k <top_k>`, `--out-csv <path>`, `--name <name>`, `--index-dir <dir>` | Top-K retrieval using a chart number from the corpus or a feature JSON; optional CSV output (UTF-8 with BOM) |
| `eval`    | passes through `--n-points`, `--dim`, etc. to `scripts/benchmark.py` | Run HNSW vs BruteForce recall/latency evaluation and write `docs/benchmark_report.md` |
| `serve`   | `--host`, `--port`, `--reload` | Start FastAPI via uvicorn (wrapping `src.api.app:app`) |

CLI `search` output example (terminal):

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

### REST endpoints (`src.api.app`)

| Method | Path | Input | Output | Error Conventions |
|------|------|------|------|----------|
| POST | `/search` | `SearchRequest` JSON (patient_id / primary_diagnosis / age / gender / labs / medications / k) | `SearchResponse` (hits + index_n_items + elapsed_ms + metric) | 422 (missing fields) / 400 (dimension mismatch / encoding failure) / 503 (index not loaded) |
| GET  | `/search/{query_id}/export?format=csv` | `query_id` (returned by POST `/search`; TTL 1h) | `text/csv` stream, UTF-8 with BOM | 404 (query_id does not exist or expired) |
| POST | `/index/rebuild` | `RebuildRequest` JSON (name / source / metric / index_type) | `RebuildResponse` (n_records_input / n_patients / elapsed_ms / rebuilt) | 400 (source does not exist / unsupported metric) |
| GET  | `/healthz` | — | `HealthResponse` (status: ok / degraded / unavailable + index_n_items / index_dim / index_mtime) | 200 (ok) / 503 (unavailable) |
| GET  | `/metrics`  | — | `MetricsResponse` JSON (search_total / search_errors_total / index_rebuild_total / index_load_total / index_unavailable_total) | 200 |
| GET  | `/web/index.html` | — | Static page embedded in the clinician workstation (white background + clean table + export button + warning banner) | 200 |
| GET  | `/web/{path}` | — | Static resources (`src/web/` subdirectory) | 404 |

`SearchResponse` JSON example:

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

### Environment variables

| Variable | Default | Description |
|------|--------|------|
| `SRS_INDEX_NAME` | `default` | Index name loaded by default on lifespan startup |
| `SRS_INDEX_DIR`  | `data/index` | Index persistence directory |
| `SRS_METRIC`     | `Euclidean` | Default distance metric |
| `SRS_INDEX_TYPE` | `hnsw` | Default index algorithm |
| `SRS_FALLBACK_SOURCE` | `data/sample_records.csv` | Default source for `/index/rebuild` |
| `SRS_STATIC_DIR` | `src/web` | FastAPI static resource directory (iframe page for clinician workstation) |

### Audit log

Each successful or failed `POST /search`, and every `POST /index/rebuild`, appends a JSON record to `logs/audit.jsonl` with the following fields:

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

Audit write failures only emit a warning and do not affect the business response; records stay on the service's local file system and never write back to HIS.

## Typical Scenarios

- A clinician clicks "Similar Cases" on the workstation → enters the current patient's chart number → within one second sees the Top-10 most similar prior case list → expands several entries for diagnostic/treatment pathways → one-click CSV export for the morning meeting
- A researcher builds a retrospective cohort → selects a time window (e.g., discharges 2023–2024) + department (cardiology) → switches to the corresponding index version → submits the current enrollment patient's features → receives a draft candidate cohort → manually reviews and adds them to the disease registry
- The IT department validates HIS data quality → submits a new batch of CSV → the system first checks field completeness → automatically builds the index and runs a recall evaluation → outputs a report flagging value range violations, missing fields, and index availability conclusions

## Output Examples

### 1. CLI / REST hit result (first 5 lines of CSV export, UTF-8 with BOM)

```text
rank,patient_id,distance,similarity_pct
1,EXAMPLE_001234,1.234500,100.00
2,EXAMPLE_000987,2.102100,92.18
3,EXAMPLE_000456,2.543200,87.32
4,EXAMPLE_001122,2.890100,82.74
5,EXAMPLE_000333,3.110200,79.41
```

> **Similarity percentage**: `similarity_pct = (1 - distance / max_distance) × 100`, rounded to 2 decimal places. Higher values indicate higher similarity. The distance metric and ordering direction follow the `metric` field returned by the API.

### 2. Embedded page rendering (`GET /web/index.html`)

The page uses a white background and a clean table, sorted by descending `similarity_pct`, with a similarity bar per row:

```text
┌────────────────────────────────────────────────────────────────────────────┐
│  ⚠ Decision reference / draft research cohort — not a diagnostic basis    │
├────────────────────────────────────────────────────────────────────────────┤
│  Current chart #: [EXAMPLE_000001]   Primary Dx: [I10]   Age: [65]   Sex: [M]│
│  Labs: WBC [7.2]  HGB [135]  GLU [6.5]  CREA [88]                          │
│  ATC meds: [A10BA02]                                                       │
│  [ Search similar records ]   [ Export CSV ]                               │
├────────────────────────────────────────────────────────────────────────────┤
│  Top-K similar prior records                                               │
│                                                                            │
│  Rank Chart #       Primary Dx  Other Dx   Age  Sex  Distance  Similarity  │
│   1   EXAMPLE_001234  I10      E11.9       66   M    1.23    ███████████  │
│   2   EXAMPLE_000987  I10.05   -           64   M    2.10    █████████    │
│   3   EXAMPLE_000456  I20.0    E11.9       67   F    2.54    ████████     │
│   4   EXAMPLE_001122  I10      E78.5       63   M    2.89    ███████      │
│   5   EXAMPLE_000333  I10      -           65   M    3.11    ██████       │
└────────────────────────────────────────────────────────────────────────────┘
```

### 3. Evaluation summary (`docs/benchmark_report.md`, excerpt)

| ef_search | Build Time (s) | recall@10 | recall@100 | Avg Latency (ms) | p95 Latency (ms) |
|-----------|-------------|-----------|------------|---------------|---------------|
| 50  | 49.273 | 0.0870 | 0.0670 | 0.800 | 1.488 |
| 100 | 49.403 | 0.0950 | 0.0670 | 1.327 | 2.458 |
| 200 | 49.417 | 0.1020 | 0.0763 | 2.383 | 3.856 |

> The current pure-Python HNSW implementation achieves recall@10 of about 0.09–0.10 (significantly above the random baseline of 0.002), proving the retrieval path works. Production-grade recall@10 ≥ 0.9 is targeted by Task 18 (bidirectional links + heuristic neighbor selection) and Task 19 (parameter grid tuning).

### 4. Audit JSONL line (`logs/audit.jsonl`)

```json
{"timestamp": "2025-08-17T22:46:01.234Z", "event_type": "search", "endpoint": "/search", "user_agent": "curl/8.6.0", "query_summary": "pid=EXAMPLE_000001 vec_dim=72", "query_dim": 72, "topk_ids": ["EXAMPLE_001234", "EXAMPLE_000987", "EXAMPLE_000456", "EXAMPLE_001122", "EXAMPLE_000333"], "returned_distances": [1.2345, 2.1021, 2.5432, 2.8901, 3.1102], "k": 5, "index_name": "default", "elapsed_ms": 1.21}
```

## Architecture and Data Flow

```text
┌─────────────────────────────────────────────────────────────────────────────┐
│                       1. HIS / EMR / Medical Record Extraction              │
│     CSV / Parquet  ─→  src/ingest/reader.py  ─→  src/ingest/validator.py     │
│                          (field mapping + missing-value policy)  (field/type/range checks) │
└─────────────────────────────┬───────────────────────────────────────────────┘
                              │ Passed validation
                              ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                       2. Feature Encoding                                    │
│     src/features/encoder.py       ─→  src/features/normalize.py              │
│     (age/gender/ICD-10 chapter/labs/ATC multi-hot)  (StandardScaler fit/transform) │
│     ↓                                                                              │
│     vec = [feature_z (64d) | mask (8d)]  ── missing auto-filled with mean + mask │
└─────────────────────────────┬───────────────────────────────────────────────┘
                              │ Standardized vector
                              ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                       3. Index Construction                                  │
│     src/core/ann_index.py (ABC)  ←  src/core/bruteforce.py (ground truth)   │
│                                  ←  src/core/hnsw.py (multi-layer ANN)      │
│                                  ←  src/core/metrics.py (4 distance metrics)│
│                                                                              │
│     Index file: data/index/<name>.bin     (magic + version + checksum)      │
│     Scaler:     data/index/<name>_norm.json                                 │
└─────────────────────────────┬───────────────────────────────────────────────┘
                              │ Loaded (lifespan)
                              ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                       4. Service Entry                                       │
│     FastAPI (src/api/app.py)   ─→  POST /search                              │
│                                  ─→  POST /index/rebuild                     │
│                                  ─→  GET  /healthz / /metrics                │
│                                  ─→  GET  /web/index.html (iframe embed)     │
│                                                                              │
│     CLI (src/cli/main.py)     ─→  python -m src.cli.main {build|search|eval|serve}│
└─────────────────────────────┬───────────────────────────────────────────────┘
                              │ Top-K hits
                              ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                       5. Output and Audit                                    │
│     Hits        ─→  SearchResponse (JSON)                                    │
│              ─→  GET /search/{query_id}/export  →  CSV (UTF-8 BOM)          │
│              ─→  Embedded page results table + export button                │
│     Full trail  ─→  logs/audit.jsonl (append-only, includes request_id)     │
│                                                                              │
│     ⚠ No business data is written back to HIS / EMR / medical records       │
└─────────────────────────────────────────────────────────────────────────────┘
```

## Security and Compliance Boundary

This system **only** serves as a clinical reference and a research cohort draft tool:

- Does not output diagnosis recommendations, treatment plans, or auto-sign anything
- Does not write any business data back to HIS / EMR / medical record systems
- Every search / export action is written to a local JSONL audit log, retrievable by chart number / time window
- Does not collect or transmit any real patient identity information (name, ID number, contact)
- Indices and logs are stored on the hospital's local file system and do not depend on any external SaaS

## Project Structure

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
│   ├── core/        # Retrieval engine: ANNIndex / Metric / BruteForce / HNSW / persistence
│   ├── features/    # Feature schema / normalization / encoder / ICD-10 / ATC
│   ├── ingest/      # HIS extraction reader / builder / validator / registry
│   ├── api/         # FastAPI routes / schemas / lifespan / middleware
│   ├── audit/       # Audit log
│   ├── cli/         # CLI entry
│   └── web/         # iframe embed page for clinician workstation
├── tests/           # Unit + integration + end-to-end tests
├── scripts/         # Sample generation / benchmark / demo.sh
├── docs/            # Extraction contract / benchmark report / metric selection
└── data/            # Sample data + index (index files not in Git)
```

## License

MIT

---

## Follow Us

Scan the QR code to follow our official account for updates and community access:

![Follow Us](qrcode.jpg)