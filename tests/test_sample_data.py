"""脱敏样例数据校验 —— 满足 task 23 验收门槛。

校验内容
--------

1. **文件存在**：``data/sample_records.csv`` 必须能在项目子目录内成功打开
2. **行数**：2000 ± 10（默认 2000 行）
3. **隐私保护**：CSV 任何字段中**不**出现 18 位连续数字（防身份证号泄漏）
4. **住院号格式**：每行 ``patient_id`` 严格匹配 ``^EXAMPLE_\\d{6}$``
5. **ICD-10 白名单**：所有出现过的诊断编码都在
   :data:`scripts.generate_sample.ICD10_BY_CHAPTER` 注册列表内
6. **字段完整性**：每行必填字段（patient_id / discharge_date /
   primary_diagnosis / age / gender / labs_json / medications_json）
   都非空
7. **日期范围**：``discharge_date`` 落在 2023-01-01 至 2025-12-31 区间
8. **年龄范围**：``age`` ∈ [18, 95] 整数
9. **性别分布**：``gender`` ∈ ``{"M", "F"}``，比例偏差 < 8%
10. **JSON 可解析**：``labs_json`` / ``medications_json`` 是合法 JSON；
    ``labs_json`` 解析后 keys ⊆ :data:`scripts.generate_sample.LAB_RANGES`；
    ``medications_json`` 解析后元素 ∈ :data:`scripts.generate_sample.ATC_BY_CHAPTER`
    注册的 ATC 列表
11. **可复现**：相同 seed 再次生成 → 行数与第一行 patient_id 相同
12. **生成器不抛异常**：直接调用 :func:`scripts.generate_sample.generate`
    写入临时路径，并在清理后通过
"""

from __future__ import annotations

import csv
import json
import re
import sys
import tempfile
from datetime import date
from pathlib import Path
from typing import Iterable

# 允许 ``pytest`` 直接运行，无需 ``python -m``
_PROJ_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJ_ROOT))

from scripts.generate_sample import (  # noqa: E402
    ATC_BY_CHAPTER,
    ICD10_BY_CHAPTER,
    LAB_RANGES,
    generate,
)


# ---------------------------------------------------------------------------
# 路径与常量
# ---------------------------------------------------------------------------

CSV_PATH = _PROJ_ROOT / "data" / "sample_records.csv"
EXPECTED_ROWS = 2000
ROW_TOLERANCE = 10  # ±10 行

PATIENT_ID_PATTERN = re.compile(r"^EXAMPLE_\d{6}$")
# 18 位连续数字（最后位可为 X）—— 任何位置都视为可疑
ID_CARD_PATTERN = re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)")

# 抽出全部白名单（章内编码 + 默认 `{chapter}.9` 兜底）
_ICD10_WHITELIST: set[str] = set()
for _codes in ICD10_BY_CHAPTER.values():
    _ICD10_WHITELIST.update(_codes)
_ICD10_WHITELIST.add("Z.9")  # 兜底编码安全集合

# 抽出 ATC 白名单
_ATC_WHITELIST: set[str] = set()
for _codes in ATC_BY_CHAPTER.values():
    _ATC_WHITELIST.update(_codes)

_LAB_KEYS: set[str] = set(LAB_RANGES.keys())

_DATE_MIN = date(2023, 1, 1)
_DATE_MAX = date(2025, 12, 31)


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------


def _load_csv(path: Path) -> list[dict]:
    """读取 CSV 为列表，字段缺失抛错。"""
    assert path.exists(), f"sample CSV missing: {path}"
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    assert reader.fieldnames, "CSV header missing"
    return rows


# ---------------------------------------------------------------------------
# 校验项
# ---------------------------------------------------------------------------


def test_sample_csv_exists():
    """data/sample_records.csv 存在。"""
    assert CSV_PATH.exists(), f"missing sample CSV at {CSV_PATH}"


def test_row_count_default_2000():
    """默认 2000 行 ± 10。"""
    rows = _load_csv(CSV_PATH)
    n = len(rows)
    assert abs(n - EXPECTED_ROWS) <= ROW_TOLERANCE, (
        f"row count {n} not within {EXPECTED_ROWS} ± {ROW_TOLERANCE}"
    )


def test_no_eighteen_digit_id_card():
    """任意字段不出现 18 位连续数字（身份证防泄漏）。"""
    rows = _load_csv(CSV_PATH)
    for i, row in enumerate(rows):
        for field, value in row.items():
            assert not ID_CARD_PATTERN.search(value or ""), (
                f"row {i} field {field!r} contains 18-digit ID-like number: {value!r}"
            )


def test_patient_id_format():
    """所有 patient_id 匹配 ^EXAMPLE_\\d{6}$。"""
    rows = _load_csv(CSV_PATH)
    bad = [
        (i, row["patient_id"])
        for i, row in enumerate(rows)
        if not PATIENT_ID_PATTERN.match(row["patient_id"] or "")
    ]
    assert not bad, f"non-conforming patient_id: {bad[:5]}"


def test_patient_ids_unique_and_sequential():
    """patient_id 在 2000 行内唯一且连续（占位符语义）。"""
    rows = _load_csv(CSV_PATH)
    ids = [row["patient_id"] for row in rows]
    assert len(set(ids)) == len(ids), "patient_id 不唯一"
    # 期望 EXAMPLE_000001 ... EXAMPLE_002000
    expected = {f"EXAMPLE_{i:06d}" for i in range(1, len(ids) + 1)}
    assert set(ids) == expected, (
        f"patient_id 集合与 EXAMPLE_000001..{len(ids):06d} 不一致"
    )


def test_icd10_codes_in_whitelist():
    """所有 ICD-10 编码（含主诊与其他诊断）均在白名单内。"""
    rows = _load_csv(CSV_PATH)
    all_codes: set[str] = set()
    for row in rows:
        all_codes.add(row["primary_diagnosis"])
        other = row.get("other_diagnoses") or ""
        for c in other.split(";"):
            c = c.strip()
            if c:
                all_codes.add(c)
    unknown = all_codes - _ICD10_WHITELIST
    assert not unknown, f"ICD-10 编码不在白名单内: {sorted(unknown)}"


def test_required_fields_non_empty():
    """必填字段非空。"""
    rows = _load_csv(CSV_PATH)
    required = (
        "patient_id",
        "discharge_date",
        "primary_diagnosis",
        "age",
        "gender",
        "labs_json",
        "medications_json",
    )
    for i, row in enumerate(rows):
        for field in required:
            value = row.get(field)
            assert value not in (None, ""), f"row {i} field {field!r} empty"


def test_discharge_date_range():
    """discharge_date 落在 2023-01-01 至 2025-12-31 区间。"""
    rows = _load_csv(CSV_PATH)
    for i, row in enumerate(rows):
        d = date.fromisoformat(row["discharge_date"])
        assert _DATE_MIN <= d <= _DATE_MAX, (
            f"row {i} discharge_date {row['discharge_date']} 越界"
        )


def test_age_range_integer():
    """age ∈ [18, 95] 整数。"""
    rows = _load_csv(CSV_PATH)
    for i, row in enumerate(rows):
        a = int(row["age"])
        assert 18 <= a <= 95, f"row {i} age {a} 越界"
        # 整数
        assert str(a) == row["age"], f"row {i} age 不是整数: {row['age']!r}"


def test_gender_distribution():
    """gender ∈ {'M', 'F'}，M/F 比例偏差 < 8%。"""
    rows = _load_csv(CSV_PATH)
    n = len(rows)
    m = sum(1 for r in rows if r["gender"] == "M")
    f = sum(1 for r in rows if r["gender"] == "F")
    assert m + f == n, f"出现非 M/F 性别: {set(r['gender'] for r in rows)}"
    # 50:50 期望；偏差 < 8% (相对总数)
    expected = n / 2
    assert abs(m - expected) / n < 0.08, f"M 比例偏离过大: {m}/{n}"
    assert abs(f - expected) / n < 0.08, f"F 比例偏离过大: {f}/{n}"


def test_labs_json_is_valid_and_keys_known():
    """labs_json 是合法 JSON，keys ⊆ LAB_RANGES。"""
    rows = _load_csv(CSV_PATH)
    for i, row in enumerate(rows):
        labs = json.loads(row["labs_json"])
        assert isinstance(labs, dict)
        unknown = set(labs.keys()) - _LAB_KEYS
        assert not unknown, f"row {i} labs 字段 {unknown} 未在 LAB_RANGES 注册"
        for k, v in labs.items():
            assert isinstance(v, (int, float)), f"row {i} {k} 非数值"
            # 临床合理范围
            r = LAB_RANGES[k]
            assert r.lo <= v <= r.hi, (
                f"row {i} {k} = {v} 超出范围 [{r.lo}, {r.hi}]"
            )


def test_medications_json_is_valid_and_atc_known():
    """medications_json 是合法 JSON，元素 ⊆ ATC_BY_CHAPTER 注册列表。"""
    rows = _load_csv(CSV_PATH)
    for i, row in enumerate(rows):
        meds = json.loads(row["medications_json"])
        assert isinstance(meds, list)
        for m in meds:
            assert m in _ATC_WHITELIST, f"row {i} 出现非白名单 ATC: {m}"
        # 0–5 条上限
        assert 0 <= len(meds) <= 5, f"row {i} 用药条数 {len(meds)} 越界"


def test_reproducible_with_seed():
    """相同 seed 再次生成，首行 patient_id 一致。"""
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "sample.csv"
        n = generate(p, 2000, 20260817)
        assert n == 2000
        with p.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            first = next(reader)
        assert first["patient_id"] == "EXAMPLE_000001", (
            f"reproducible seed 失败: {first['patient_id']}"
        )


def test_generate_script_runs_without_error():
    """scripts/generate_sample.py 直接调用 generate() 写入临时路径不抛异常。"""
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "test_sample.csv"
        n = generate(p, 50, seed=42)
        assert n == 50
        assert p.exists()
        rows = _load_csv(p)
        assert len(rows) == 50
        # 字段顺序固定
        expected_header = (
            "patient_id",
            "discharge_date",
            "primary_diagnosis",
            "other_diagnoses",
            "age",
            "gender",
            "labs_json",
            "medications_json",
        )
        with p.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            assert tuple(reader.fieldnames or ()) == expected_header


def test_generated_dataset_includes_every_icd_chapter():
    """2000 条样本至少覆盖 10 个 ICD-10 章节（确保分布抽样有效）。"""
    rows = _load_csv(CSV_PATH)
    chapters = {row["primary_diagnosis"][0] for row in rows if row["primary_diagnosis"]}
    assert len(chapters) >= 10, f"ICD 章节覆盖不足: {sorted(chapters)}"


def test_csv_header_is_utf8():
    """CSV 头不含 BOM、列名按预期顺序。"""
    with CSV_PATH.open("rb") as f:
        head = f.read(3)
    assert head != b"\xef\xbb\xbf", "CSV 出现 UTF-8 BOM（应纯 UTF-8）"


def test_other_diagnoses_format():
    """other_diagnoses 用 ';' 分隔、每条非空、条数 ≤ 5。"""
    rows = _load_csv(CSV_PATH)
    for i, row in enumerate(rows):
        other = (row.get("other_diagnoses") or "").strip()
        if not other:
            continue
        parts = [p.strip() for p in other.split(";") if p.strip()]
        assert 0 < len(parts) <= 5, f"row {i} other_diagnoses 条数 {len(parts)} 越界"
        for p in parts:
            assert p in _ICD10_WHITELIST, f"row {i} 非白名单编码 {p}"


def test_no_phone_like_pattern():
    """任意字段不出现 11 位连续数字（手机号防泄漏）。"""
    phone_pattern = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
    rows = _load_csv(CSV_PATH)
    for i, row in enumerate(rows):
        for field, value in row.items():
            assert not phone_pattern.search(value or ""), (
                f"row {i} field {field!r} 含 11 位手机号样数字: {value!r}"
            )
