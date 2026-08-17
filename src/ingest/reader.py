"""HIS/EMR/病案库 结构化抽取 reader —— CSV / Parquet → 病历字典列表。

本模块负责把 HIS 抽取产物（CSV / Parquet 文件）反序列化为病历 dict 列表，
供 :class:`src.features.encoder.RecordEncoder` 编码 → ANN 索引构建。

字段映射表
----------

HIS 抽取文件（CSV / Parquet）字段约定见 ``spec.md`` 数据格式与字段要求
及 ``docs/his_extract_contract.md``（task 15 落盘）。本 reader 支持两
种序列化风格：

风格 A —— 宽表（每行一条病历，检验 / 用药字段扁平化）
    - ``patient_id``
    - ``discharge_date``
    - ``primary_diagnosis``
    - ``other_diagnoses``  （可选；``;`` 分隔）
    - ``age``
    - ``gender``
    - ``labs_json``  （JSON 字符串，``{"lab_wbc": 7.2, ...}``）
    - ``medications_json``  （JSON 字符串，``["A10BA02", ...]``）

风格 B —— 宽表 + 检验独立列（部分 HIS 抽取输出每项检验独立列）
    - ``patient_id`` / ``discharge_date`` / ``primary_diagnosis`` /
      ``other_diagnoses`` / ``age`` / ``gender``
    - ``lab_wbc`` / ``lab_hgb`` / ``lab_glu`` / ``lab_crea`` /
      ``lab_plt`` / ``lab_rbc`` / ``lab_lymph_pct`` / ``lab_neut_pct``
    - ``medications``  （``;`` 分隔的 ATC 字符串）

reader 会**自动检测**风格：
- 存在 ``labs_json`` / ``medications_json`` → 风格 A
- 存在 ``lab_wbc`` / ``medications``（扁平字段） → 风格 B
- 都不存在 → 抛 :class:`ReaderError`

缺失值约定
----------
- 数值字段（年龄 / 检验）空字符串 → 抛 :class:`MissingValueError`
- 性别 / 主诊 / 出院时间空字符串 → 抛 :class:`MissingValueError`
- ``other_diagnoses`` / ``labs_json`` / ``medications_json`` 空字符串 → 视为空

本模块对外提供：
- :func:`read_records` —— 自动按扩展名分派 CSV / Parquet
- :func:`read_csv_records` —— 显式 CSV
- :func:`read_parquet_records` —— 显式 Parquet

CSV 实现使用 :mod:`csv` 标准库 + :mod:`pandas`（可选）；Parquet 用
``pyarrow``。
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable


# ---------------------------------------------------------------------------
# 异常
# ---------------------------------------------------------------------------


class ReaderError(Exception):
    """reader 流程的统一异常。"""


class UnsupportedFormatError(ReaderError):
    """文件格式不支持（不是 CSV / Parquet）。"""


class MissingValueError(ReaderError):
    """必填字段缺失或空字符串。"""


class FieldMappingError(ReaderError):
    """风格检测失败或字段映射不合法。"""


# ---------------------------------------------------------------------------
# 风格检测与字段映射
# ---------------------------------------------------------------------------


#: 病历必填字段（reader 强制）
REQUIRED_FIELDS: tuple[str, ...] = (
    "patient_id",
    "discharge_date",
    "primary_diagnosis",
    "age",
    "gender",
)


#: 检验独立列（风格 B）
FLAT_LAB_FIELDS: tuple[str, ...] = (
    "lab_wbc",
    "lab_hgb",
    "lab_glu",
    "lab_crea",
    "lab_plt",
    "lab_rbc",
    "lab_lymph_pct",
    "lab_neut_pct",
)


def _detect_style(fieldnames: Iterable[str]) -> str:
    """根据字段名集合检测风格 ``"json"`` / ``"flat"`` / 抛错。"""
    fns = set(fieldnames)
    if "labs_json" in fns or "medications_json" in fns:
        return "json"
    if any(f in fns for f in FLAT_LAB_FIELDS) or "medications" in fns:
        return "flat"
    raise FieldMappingError(
        "无法识别 HIS 抽取文件风格：缺少 labs_json/medications_json "
        "(风格 A) 或 lab_*/medications (风格 B) 字段。"
    )


def _require_required_fields(record: dict, row_index: int) -> None:
    """校验必填字段非空。"""
    missing: list[str] = []
    for field in REQUIRED_FIELDS:
        if field not in record or record[field] in (None, ""):
            missing.append(field)
    if missing:
        raise MissingValueError(
            f"第 {row_index + 2} 行（含 header）缺少必填字段：{missing}"
        )


# ---------------------------------------------------------------------------
# 风格 A —— JSON 字符串风格
# ---------------------------------------------------------------------------


def _coerce_json_field(raw: Any) -> Any:
    """JSON 字段（``labs_json`` / ``medications_json``）解析。"""
    if raw is None or raw == "":
        return None
    if isinstance(raw, (dict, list)):
        return raw
    if not isinstance(raw, str):
        raise FieldMappingError(f"JSON 字段值类型不支持：{type(raw).__name__}")
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise FieldMappingError(f"JSON 字段解析失败：{exc}") from exc


def _from_json_style_row(row: dict, row_index: int) -> dict:
    """``labs_json`` / ``medications_json`` → dict。"""
    labs = _coerce_json_field(row.get("labs_json"))
    meds = _coerce_json_field(row.get("medications_json"))
    record = {
        "patient_id": row.get("patient_id"),
        "discharge_date": row.get("discharge_date"),
        "primary_diagnosis": row.get("primary_diagnosis"),
        "other_diagnoses": row.get("other_diagnoses") or "",
        "age": row.get("age"),
        "gender": row.get("gender"),
        "labs": labs if isinstance(labs, dict) else {},
        "medications": meds if isinstance(meds, list) else [],
    }
    _require_required_fields(record, row_index)
    return record


# ---------------------------------------------------------------------------
# 风格 B —— 扁平字段风格
# ---------------------------------------------------------------------------


def _from_flat_style_row(row: dict, row_index: int) -> dict:
    """``lab_*`` / ``medications``（``;`` 分隔）→ dict。"""
    labs: dict[str, float] = {}
    for k in FLAT_LAB_FIELDS:
        v = row.get(k)
        if v in (None, ""):
            continue
        try:
            labs[k] = float(v)
        except (TypeError, ValueError) as exc:
            raise FieldMappingError(
                f"第 {row_index + 2} 行 {k!r} 无法转 float：{v!r}（{exc}）"
            ) from exc

    raw_meds = row.get("medications") or ""
    if isinstance(raw_meds, list):
        meds = [str(x).strip() for x in raw_meds if str(x).strip()]
    else:
        meds = [tok.strip() for tok in str(raw_meds).split(";") if tok.strip()]

    record = {
        "patient_id": row.get("patient_id"),
        "discharge_date": row.get("discharge_date"),
        "primary_diagnosis": row.get("primary_diagnosis"),
        "other_diagnoses": row.get("other_diagnoses") or "",
        "age": row.get("age"),
        "gender": row.get("gender"),
        "labs": labs,
        "medications": meds,
    }
    _require_required_fields(record, row_index)
    return record


# ---------------------------------------------------------------------------
# CSV 读取
# ---------------------------------------------------------------------------


def read_csv_records(
    path: str | Path,
    *,
    encoding: str = "utf-8",
) -> list[dict]:
    """读取 CSV → 病历 dict 列表（自动风格检测）。

    Parameters
    ----------
    path
        CSV 路径
    encoding
        文件编码（默认 ``utf-8``；HIS 抽取常用 ``utf-8-sig``）

    Returns
    -------
    list[dict]
        每行一条病历 dict，字段与 :class:`RecordEncoder` 输入对齐

    Raises
    ------
    FileNotFoundError
        路径不存在
    MissingValueError
        必填字段缺失
    FieldMappingError
        风格检测失败或字段映射错误
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"CSV 文件不存在：{p}")
    with p.open("r", encoding=encoding, newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise FieldMappingError(f"CSV 缺少 header 行：{p}")
        style = _detect_style(reader.fieldnames)
        records: list[dict] = []
        for i, row in enumerate(reader):
            if style == "json":
                records.append(_from_json_style_row(row, i))
            else:
                records.append(_from_flat_style_row(row, i))
        return records


# ---------------------------------------------------------------------------
# Parquet 读取
# ---------------------------------------------------------------------------


def read_parquet_records(
    path: str | Path,
    *,
    columns: list[str] | None = None,
) -> list[dict]:
    """读取 Parquet → 病历 dict 列表（自动风格检测）。

    Parameters
    ----------
    path
        Parquet 路径
    columns
        仅读取指定列（None = 全部）

    Returns
    -------
    list[dict]

    Raises
    ------
    FileNotFoundError
        路径不存在
    ReaderError
        缺 pyarrow / 风格检测失败 / 字段映射错误
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Parquet 文件不存在：{p}")
    try:
        import pyarrow.parquet as pq  # type: ignore
    except ImportError as exc:
        raise ReaderError(
            "读取 Parquet 需要 pyarrow 依赖。请 pip install pyarrow。"
        ) from exc

    table = pq.read_table(p, columns=columns)
    fieldnames = list(table.column_names)
    style = _detect_style(fieldnames)
    records: list[dict] = []
    for i in range(table.num_rows):
        row = {col: table.column(col)[i].as_py() for col in fieldnames}
        if style == "json":
            records.append(_from_json_style_row(row, i))
        else:
            records.append(_from_flat_style_row(row, i))
    return records


# ---------------------------------------------------------------------------
# 统一入口
# ---------------------------------------------------------------------------


def read_records(path: str | Path) -> list[dict]:
    """按文件扩展名分派到 CSV / Parquet reader。"""
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == ".csv":
        return read_csv_records(p)
    if suffix in (".parquet", ".pq"):
        return read_parquet_records(p)
    raise UnsupportedFormatError(
        f"不支持的文件格式：{suffix}（支持 .csv / .parquet / .pq）"
    )


__all__ = [
    "ReaderError",
    "UnsupportedFormatError",
    "MissingValueError",
    "FieldMappingError",
    "REQUIRED_FIELDS",
    "FLAT_LAB_FIELDS",
    "read_csv_records",
    "read_parquet_records",
    "read_records",
]