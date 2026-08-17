# HIS / EMR / 病案库 结构化抽取接口契约

> **版本**：v1.0（与项目代码当前实现绑定）
> **范围**：HIS / EMR / 病案库 → 相似病历检索系统 结构化字段交付物
> **目标读者**：信息科对接工程师、HIS 抽取开发、医院数据治理负责人

本契约面向**项目接收端**（`src/ingest/reader.py` + `src/ingest/builder.py`）。HIS 抽取方按本契约输出 **CSV 或 Parquet** 结构化文件，检索服务据此建库与重建索引；**本服务不直接调用 HIS**，也不向 HIS 写回任何字段。

---

## 1. 交付物形态

| 形式 | 文件扩展名 | 主路径 | 备注 |
|------|-----------|--------|------|
| CSV  | `.csv`    | `src/ingest/reader.py:read_csv_records` | UTF-8 编码；推荐 `utf-8-sig`（带 BOM，兼容 Excel 直开） |
| Parquet | `.parquet` / `.pq` | `src/ingest/reader.py:read_parquet_records` | 需服务端安装 `pyarrow` |

文件按 **库名** 落地至：

```
data/index/<NAME>.bin                  ← 索引二进制（magic + version + checksum + pickle）
data/index/<NAME>_norm.json            ← StandardScaler 状态（mean/std/min/max/feature_names）
```

`<NAME>` 默认 `default`（可通过 `SRS_INDEX_NAME` 环境变量覆盖）。

---

## 2. 字段映射表（必填 + 可选）

> 字段名大小写敏感；Python 端按 `record["field_name"]` 直接取值。日期用 `YYYY-MM-DD`，
> 数值字段允许 `float` 或可被 `float()` 解析的字符串。

### 2.1 必填字段（缺失 → `MissingValueError`）

| 字段名 | 类型 | 取值范围 | 含义 | 示例 |
|--------|------|----------|------|------|
| `patient_id` | `str` | 非空；推荐 `EXAMPLE_<NNNNNN>` 占位 | 病案号（主键） | `EXAMPLE_000001` |
| `discharge_date` | `str` | `YYYY-MM-DD` / `YYYY/MM/DD` / `YYYY.MM.DD`；解析失败 → 422 | 出院时间 | `2024-05-12` |
| `primary_diagnosis` | `str` | ICD-10 编码（A00–Z99） | 主要诊断 | `I10` |
| `age` | `int` | 0–120 | 年龄（岁） | `65` |
| `gender` | `str` | `M` / `F`（大小写不敏感） | 性别 | `M` |

### 2.2 诊断与用药字段

| 字段名 | 风格 | 类型 | 取值范围 | 含义 |
|--------|------|------|----------|------|
| `other_diagnoses` | A / B | `str` | `;` / `,` / 空格分隔的多值 ICD-10 | 其他诊断（章节内 OR 合并） |

### 2.3 检验字段

> 风格 A 用 JSON 字符串；风格 B 用扁平列。两种风格**互斥**，由 reader 自动检测。

| 检验项 | 字段名（风格 A） | 字段名（风格 B） | 单位 | 取值范围 | 含义 |
|--------|------------------|------------------|------|----------|------|
| 白细胞 | `labs_json` 内的 `lab_wbc` | `lab_wbc` | `×10⁹/L` | 0.1–100 | 白细胞计数 |
| 血红蛋白 | `labs_json` 内的 `lab_hgb` | `lab_hgb` | `g/L` | 30–250 | 血红蛋白 |
| 血糖 | `labs_json` 内的 `lab_glu` | `lab_glu` | `mmol/L` | 1–40 | 空腹 / 随机血糖 |
| 肌酐 | `labs_json` 内的 `lab_crea` | `lab_crea` | `μmol/L` | 10–1500 | 血肌酐 |
| 血小板 | `labs_json` 内的 `lab_plt` | `lab_plt` | `×10⁹/L` | 5–1500 | 血小板计数 |
| 红细胞 | `labs_json` 内的 `lab_rbc` | `lab_rbc` | `×10¹²/L` | 0.5–10 | 红细胞计数 |
| 淋巴细胞百分比 | `labs_json` 内的 `lab_lymph_pct` | `lab_lymph_pct` | `%` | 0–100 | 淋巴细胞比例 |
| 中性粒细胞百分比 | `labs_json` 内的 `lab_neut_pct` | `lab_neut_pct` | `%` | 0–100 | 中性粒细胞比例 |

### 2.4 用药字段

| 字段名 | 风格 | 类型 | 取值范围 | 含义 |
|--------|------|------|----------|------|
| `medications` 或 `medications_json` | B 用列 / A 用 JSON | B：`;` 分隔 ATC 字符串；A：JSON 数组 | ATC 编码（`A`–`V` 字母 + 2 位数字） | 本次出院用药列表（取前 5 个） |

---

## 3. 序列化风格

reader 自动检测；同一文件**只**能选用一种风格。

### 风格 A —— JSON 字符串风格（推荐用于 EMR 复杂导出）

```csv
patient_id,discharge_date,primary_diagnosis,other_diagnoses,age,gender,labs_json,medications_json
EXAMPLE_000001,2024-05-12,I10,E11.9;J45,65,M,"{""lab_wbc"":7.2,""lab_hgb"":135.0,""lab_glu"":6.5,""lab_crea"":88.0}","[""A10BA02"",""C09AA01""]"
```

识别标志：**存在 `labs_json` 或 `medications_json` 列**。

### 风格 B —— 扁平字段风格（推荐用于 SQL 直出）

```csv
patient_id,discharge_date,primary_diagnosis,other_diagnoses,age,gender,lab_wbc,lab_hgb,lab_glu,lab_crea,lab_plt,lab_rbc,lab_lymph_pct,lab_neut_pct,medications
EXAMPLE_000001,2024-05-12,I10,E11.9;J45,65,M,7.2,135.0,6.5,88.0,210.0,4.6,28.5,62.1,A10BA02;C09AA01
```

识别标志：**存在 `lab_wbc` 等扁平检验列，或 `medications` 扁平用药列**。

### 风格冲突

如果两个风格字段都缺失 → 抛 `FieldMappingError`，**不会**自动探测其它列；
HIS 抽取方需保证二选一。

---

## 4. 缺失值与无效值约定

| 场景 | 处理 |
|------|------|
| 必填字段（patient_id / discharge_date / primary_diagnosis / age / gender）为空字符串 | **拒绝**：抛 `MissingValueError`，包含行号与字段名 |
| 数值字段（age / 任一 lab_*）为空字符串 | **拒绝**（扁平风格）；接受 `NaN`（JSON 风格层）→ 由 encoder 用训练集均值填充 + mask 位 |
| 性别字段不在 `{M, F}` 集合 | **拒绝**（422，Pydantic 自动校验） |
| 出院时间无法解析为日期 | **拒绝**（422，Pydantic 自动校验） |
| `other_diagnoses` / `labs_json` / `medications_json` 为空字符串 | 接受（视为空）：章节全 0；用药列表为空 |
| ICD-10 编码无法识别主诊字母章节 | 视为 0 向量（drop_unknown_icd=True）；不阻断 |
| ATC 编码无法识别一级类目 | 跳过该药（不报错）；入 multi-hot 时跳过 |

> **设计原则**：缺数据 ≠ 不可处理。NULL / 空值**仅在业务主键**（病案号、出院时间、
> 主诊、年龄、性别）上阻断；其余字段允许缺失，由 encoder 用训练集均值填充并打
> mask 位（缺失=1）。

---

## 5. Parquet Schema（参考）

```text
patient_id:           string  (required, non-null)
discharge_date:       string  (YYYY-MM-DD, required, non-null)
primary_diagnosis:    string  (required, non-null)
other_diagnoses:      string  (default "")
age:                  int32   (0..120, required, non-null)
gender:               string  ("M" | "F", required, non-null)
labs_json:            string  (JSON object or NULL; 风格 A)
medications_json:     string  (JSON array or NULL; 风格 A)
---- 或风格 B（互斥）----
lab_wbc:              float32 (NULL allowed)
lab_hgb:              float32 (NULL allowed)
lab_glu:              float32 (NULL allowed)
lab_crea:             float32 (NULL allowed)
lab_plt:              float32 (NULL allowed)
lab_rbc:              float32 (NULL allowed)
lab_lymph_pct:        float32 (NULL allowed)
lab_neut_pct:         float32 (NULL allowed)
medications:          string  ("A10BA02;C09AA01" or NULL)
```

---

## 6. 端到端路径

```
HIS / EMR / 病案库
    │ (按本契约抽 CSV / Parquet)
    ▼
data/sample_records.csv
    │
    ▼
python -m src.cli.main build --source data/sample_records.csv --name default
    │
    ▼
data/index/default.bin        ← ANN 索引（pickle + magic + CRC32）
data/index/default_norm.json  ← StandardScaler 状态
    │
    ▼
uvicorn src.api.app:app       ← REST API（/search /index/rebuild /healthz /metrics）
    │
    ▼
POST /search  body = 当前患者特征 dict
    │
    ▼
SearchResponse { hits: [ {rank, patient_id, distance, similarity_pct}, ... ] }
```

---

## 7. 安全与合规

- 本服务**仅读取** HIS 抽取产物，不调用任何 HIS 写接口（`/search`、
  `/index/rebuild` 等所有路由均不含 `his_insert` / `emr_update` / `patient_write` /
  `order_create` 等写回关键字，由 `tests/test_api.py::test_no_his_write_endpoints`
  静态断言守住）。
- 审计日志只在本服务的 `logs/audit.jsonl` 留痕，不外发。
- 上线时建议把数据落地区（`data/index/`）挂在医院内网加密盘，禁止 NFS / 互联网暴露。

---

## 8. 测试替身与真实接入的边界

| 状态 | 验收手段 | 是否最终对接 |
|------|----------|--------------|
| 单元 / 集成测试 | 用 `data/sample_records.csv`（2000 条脱敏 `EXAMPLE_<NNNNNN>` 样本）端到端 | **否**（测试替身） |
| 联调 / 灰度 | 抽取真实 HIS 输出至 `data/<真实文件名>.csv`，再用 `/index/rebuild` 触发入库 | **是**（正式对接） |
| 生产 | 自动化抽取任务 → 写文件 → 触发 `/index/rebuild`（或外部 cron 调用） | **是**（正式对接） |

**测试替身不宣称为最终 integration surface**——任何对外文档不得出现
"基于测试样本"作为生产承诺的字样。
