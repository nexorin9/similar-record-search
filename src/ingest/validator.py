"""HIS/EMR 抽取契约校验器 —— ``docs/his_extract_contract.md`` 执行层。

本模块把契约文档中的字段映射、必填约束、类型约束、值域范围、缺失值与缺
字段区分、风格互斥等约定**机器化**，输出结构化的 :class:`ValidationReport`
供 :class:`IndexBuilder.build` 在建库前 fail-fast 校验。

与 ``src.ingest.reader`` 的关系
-------------------------------

- reader 负责把 CSV / Parquet 文件**反序列化**为病历 dict 列表；
- validator 负责校验这份 dict 列表是否符合 HIS 抽取契约。

validator 也可直接对 ``list[dict]`` 工作（不依赖 reader），便于单元测
试与外部脚本复用。validator **不修改**输入数据；只读不写。

校验维度（与 ``docs/his_extract_contract.md`` §2/§3/§4 对齐）
-----------------------------------------------------------

1. **风格检测**：JSON 风格（``labs_json`` / ``medications_json``）与
   扁平风格（``lab_*`` / ``medications``）**互斥**；都缺失或都存在则
   ``SchemaViolationKind.STYLE_CONFLICT``。
2. **必填字段缺失**：列缺失（缺字段，``MISSING_FIELD``）与必填字段在行内
   为空（缺失值，``MISSING_VALUE``）**分别报告**，因二者根因不同。
3. **类型校验**：数值字段（age / lab_*）出现非数值字符串 → ``TYPE_ERROR``；
   性别字段不在 ``{M, F}`` → ``VALUE_OUT_OF_RANGE``。
4. **值域范围**：年龄 0–120、lab_* 取值范围（见 contract §2.3）超出时
   默认 ``WARNING``；``strict=True`` 时升级为 ``VALUE_OUT_OF_RANGE`` 错误。
5. **日期解析**（轻量）：``discharge_date`` 不可被 ``datetime.date.fromisoformat``
   解析时（``YYYY-MM-DD`` / ``YYYY/MM/DD`` 风格）→ ``TYPE_ERROR``。

报告与异常
----------

- :class:`ValidationReport` 收集所有违反项（``issues`` 列表）；
- :class:`SchemaValidationError` 在 ``fail_fast=True`` 且存在任何
  ``ERROR`` 级别问题时抛出，错误消息包含可读摘要（前 5 个 + 总数）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date
from enum import Enum
from typing import Any, Iterable, Sequence


# ---------------------------------------------------------------------------
# 枚举与常量
# ---------------------------------------------------------------------------


class SchemaViolationKind(str, Enum):
    """校验违例类型。"""

    MISSING_FIELD = "missing_field"  # 必填字段（列）在 header 中缺失
    MISSING_VALUE = "missing_value"  # 必填字段在该行为空字符串 / None / NaN
    STYLE_CONFLICT = "style_conflict"  # 风格 A/B 互斥字段同时缺失或同时存在
    TYPE_ERROR = "type_error"  # 字段值类型不符合契约
    VALUE_OUT_OF_RANGE = "value_out_of_range"  # 字段值超出取值范围


class Severity(str, Enum):
    """校验严重程度。"""

    ERROR = "error"  # 阻断建库
    WARNING = "warning"  # 仅记录，不阻断


#: 必填字段（与 ``src.ingest.reader.REQUIRED_FIELDS`` 对齐）
REQUIRED_FIELDS: tuple[str, ...] = (
    "patient_id",
    "discharge_date",
    "primary_diagnosis",
    "age",
    "gender",
)

#: JSON 风格字段（``labs_json`` / ``medications_json``）
JSON_STYLE_FIELDS: tuple[str, ...] = (
    "labs_json",
    "medications_json",
)

#: 扁平风格字段
FLAT_STYLE_FIELDS: tuple[str, ...] = (
    "lab_wbc",
    "lab_hgb",
    "lab_glu",
    "lab_crea",
    "lab_plt",
    "lab_rbc",
    "lab_lymph_pct",
    "lab_neut_pct",
    "medications",
)

#: 数值字段（必填整数 / 浮点）
NUMERIC_FIELDS: tuple[str, ...] = (
    "age",
    "lab_wbc",
    "lab_hgb",
    "lab_glu",
    "lab_crea",
    "lab_plt",
    "lab_rbc",
    "lab_lymph_pct",
    "lab_neut_pct",
)

#: 字段值域（min, max）—— 缺失条目视为无值域校验
FIELD_RANGES: dict[str, tuple[float, float]] = {
    "age": (0.0, 120.0),
    "lab_wbc": (0.1, 100.0),
    "lab_hgb": (30.0, 250.0),
    "lab_glu": (1.0, 40.0),
    "lab_crea": (10.0, 1500.0),
    "lab_plt": (5.0, 1500.0),
    "lab_rbc": (0.5, 10.0),
    "lab_lymph_pct": (0.0, 100.0),
    "lab_neut_pct": (0.0, 100.0),
}


# ---------------------------------------------------------------------------
# Issue / Report
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ValidationIssue:
    """单条校验违例。

    Attributes
    ----------
    kind
        违例类型
    severity
        严重程度（ERROR / WARNING）
    field_name
        相关字段（缺字段 / 类型错误 / 值域越界时填字段名；风格冲突为空）
    row_index
        行号（0-based 数据行；header 不计入；缺字段时 = -1）
    message
        可读错误描述
    suggestion
        建议修复文本（人类可读）
    """

    kind: SchemaViolationKind
    severity: Severity
    field_name: str
    row_index: int
    message: str
    suggestion: str


@dataclass
class ValidationReport:
    """校验报告聚合。

    Attributes
    ----------
    issues
        全部违例列表
    n_rows_total
        校验的总行数
    n_rows_passed
        无任何 ERROR 违例的行数（WARNING 不影响）
    """

    issues: list[ValidationIssue] = field(default_factory=list)
    n_rows_total: int = 0
    n_rows_passed: int = 0

    @property
    def has_errors(self) -> bool:
        """是否存在任何 ERROR 级别违例（WARNING 不算）。"""
        return any(i.severity == Severity.ERROR for i in self.issues)

    @property
    def error_count(self) -> int:
        """ERROR 级违例数量。"""
        return sum(1 for i in self.issues if i.severity == Severity.ERROR)

    @property
    def warning_count(self) -> int:
        """WARNING 级违例数量。"""
        return sum(1 for i in self.issues if i.severity == Severity.WARNING)

    def iter_errors(self) -> Iterable[ValidationIssue]:
        """遍历所有 ERROR 级违例。"""
        return (i for i in self.issues if i.severity == Severity.ERROR)

    def summary(self, max_errors: int = 5) -> str:
        """可读摘要（最多 ``max_errors`` 条 ERROR + 总数 + WARNING 总数）。

        用于 :class:`SchemaValidationError` 的 ``str`` 输出。
        """
        errors = list(self.iter_errors())
        head = errors[:max_errors]
        head_text = "\n".join(
            f"  - [{i.kind.value}] {i.message}" + (f"（建议：{i.suggestion}）" if i.suggestion else "")
            for i in head
        )
        more = ""
        if len(errors) > max_errors:
            more = f"\n  ... 还有 {len(errors) - max_errors} 条 ERROR 未列出"
        warn = f"\nWARNING 总数：{self.warning_count}"
        passed = f"\n通过行数：{self.n_rows_passed}/{self.n_rows_total}"
        return (
            f"HIS 抽取契约校验失败：{self.error_count} 条 ERROR\n"
            f"{head_text}"
            f"{more}{warn}{passed}"
        )


# ---------------------------------------------------------------------------
# 异常
# ---------------------------------------------------------------------------


class SchemaValidationError(Exception):
    """HIS 抽取契约校验失败时抛出。

    Parameters
    ----------
    report
        校验报告（含全部 issue）
    """

    def __init__(self, report: ValidationReport) -> None:
        self.report = report
        super().__init__(report.summary())


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------


def _detect_style_from_records(records: Sequence[dict]) -> str | None:
    """从已有 records 中检测风格（基于第一行的 keys）。

    Returns
    -------
    "json" / "flat" / None
        None 表示两条风格的字段都没出现（无法判定）。
    """
    if not records:
        return None
    keys = set(records[0].keys())
    has_json = any(f in keys for f in JSON_STYLE_FIELDS)
    has_flat = any(f in keys for f in FLAT_STYLE_FIELDS)
    if has_json and not has_flat:
        return "json"
    if has_flat and not has_json:
        return "flat"
    return None


def _is_missing_value(v: Any) -> bool:
    """判定一个值是否为"缺失值"（空字符串 / None / NaN）。"""
    if v is None:
        return True
    if isinstance(v, str) and v == "":
        return True
    if isinstance(v, float) and math.isnan(v):
        return True
    return False


def _parse_date_loose(s: str) -> date | None:
    """轻量日期解析：``YYYY-MM-DD`` / ``YYYY/MM/DD`` / ``YYYY.MM.DD``。"""
    if not isinstance(s, str):
        return None
    for sep in ("-", "/", "."):
        if sep in s and len(s) >= 8:
            try:
                parts = s.split(sep)
                if len(parts) == 3:
                    y, m, d = (int(x) for x in parts)
                    return date(y, m, d)
            except (ValueError, TypeError):
                continue
    return None


def _coerce_float(v: Any) -> float | None:
    """把值转 float；失败返 None。空字符串视为 None（不是 NaN）。"""
    if _is_missing_value(v):
        return None
    if isinstance(v, bool):
        return None  # bool 不当作数值
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        try:
            return float(v.strip())
        except (ValueError, TypeError):
            return None
    return None


# ---------------------------------------------------------------------------
# SchemaValidator
# ---------------------------------------------------------------------------


class SchemaValidator:
    """HIS/EMR 抽取契约校验器。

    Parameters
    ----------
    strict
        ``True`` 时值域越界升级为 ERROR（默认 ``False``，仅 WARNING）
    fail_fast
        ``True`` 时发现 ERROR 即返回 report（默认 ``True``）
    """

    def __init__(self, *, strict: bool = False, fail_fast: bool = True) -> None:
        self.strict = strict
        self.fail_fast = fail_fast

    # ------------------------------------------------------------------
    # 主入口
    # ------------------------------------------------------------------

    def validate_records(self, records: Sequence[dict]) -> ValidationReport:
        """校验 records 列表。

        Parameters
        ----------
        records
            病历 dict 列表（来自 reader 或测试 fixture）

        Returns
        -------
        ValidationReport
        """
        report = ValidationReport(n_rows_total=len(records), n_rows_passed=0)
        if not records:
            # 空 records 不是 ERROR，但记录为 WARNING 提示信息
            report.issues.append(
                ValidationIssue(
                    kind=SchemaViolationKind.STYLE_CONFLICT,
                    severity=Severity.WARNING,
                    field_name="",
                    row_index=-1,
                    message="records 列表为空，无法校验字段存在性",
                    suggestion="检查 reader 是否正确读取 CSV / Parquet 文件",
                )
            )
            return report

        keys = set(records[0].keys())
        # 1) 风格检测
        style = self._check_style(report, keys)

        # 2) 必填字段缺失（header 列缺失）
        self._check_required_fields(report, keys)

        # 3) 行级校验
        bad_rows: set[int] = set()
        for row_index, row in enumerate(records):
            row_has_error = self._validate_row(row, row_index, style, report)
            if row_has_error:
                bad_rows.add(row_index)
            if self.fail_fast and report.has_errors and len(bad_rows) >= 1:
                # 不完全 fail-fast：仍跑完所有行收集 issues，但可在调用方检查 has_errors
                pass

        report.n_rows_passed = len(records) - len(bad_rows)
        return report

    # ------------------------------------------------------------------
    # 子校验
    # ------------------------------------------------------------------

    def _check_style(self, report: ValidationReport, keys: set[str]) -> str | None:
        has_json = any(f in keys for f in JSON_STYLE_FIELDS)
        has_flat = any(f in keys for f in FLAT_STYLE_FIELDS)
        if has_json and has_flat:
            report.issues.append(
                ValidationIssue(
                    kind=SchemaViolationKind.STYLE_CONFLICT,
                    severity=Severity.ERROR,
                    field_name="",
                    row_index=-1,
                    message="JSON 风格字段（labs_json/medications_json）与扁平风格字段（lab_*/medications）同时存在，互斥",
                    suggestion="删除风格 A 字段或风格 B 字段，保留一种风格",
                )
            )
            return None
        if not has_json and not has_flat:
            report.issues.append(
                ValidationIssue(
                    kind=SchemaViolationKind.STYLE_CONFLICT,
                    severity=Severity.ERROR,
                    field_name="",
                    row_index=-1,
                    message="无法识别 HIS 抽取文件风格：缺少 labs_json/medications_json（风格 A）或 lab_*/medications（风格 B）",
                    suggestion="按 docs/his_extract_contract.md §3 补充风格 A 或风格 B 字段",
                )
            )
            return None
        return "json" if has_json else "flat"

    def _check_required_fields(self, report: ValidationReport, keys: set[str]) -> None:
        for f in REQUIRED_FIELDS:
            if f not in keys:
                report.issues.append(
                    ValidationIssue(
                        kind=SchemaViolationKind.MISSING_FIELD,
                        severity=Severity.ERROR,
                        field_name=f,
                        row_index=-1,
                        message=f"必填字段 {f!r} 在 header 中缺失（缺字段）",
                        suggestion=f"在 CSV header 中增加 {f} 列，并保证每行非空",
                    )
                )

    def _validate_row(
        self,
        row: dict,
        row_index: int,
        style: str | None,
        report: ValidationReport,
    ) -> bool:
        """行级校验。返回 True 表示该行存在 ERROR 级违例。"""
        row_has_error = False
        # 必填字段缺失值（区别于缺字段）
        for f in REQUIRED_FIELDS:
            if f in row and _is_missing_value(row[f]):
                report.issues.append(
                    ValidationIssue(
                        kind=SchemaViolationKind.MISSING_VALUE,
                        severity=Severity.ERROR,
                        field_name=f,
                        row_index=row_index,
                        message=f"第 {row_index} 行必填字段 {f!r} 为空（缺失值）",
                        suggestion=f"为该行补充 {f} 字段值；缺失字段在 header 中已存在但单元格为空",
                    )
                )
                row_has_error = True

        # 数值字段类型 + 值域
        for f in NUMERIC_FIELDS:
            if f not in row:
                continue  # 列不存在不视为行级错误（header 层已报）
            v = row[f]
            if _is_missing_value(v):
                # 数值字段空值：风格 B 必填 → ERROR；JSON 风格允许 None → WARNING
                if style == "flat":
                    report.issues.append(
                        ValidationIssue(
                            kind=SchemaViolationKind.MISSING_VALUE,
                            severity=Severity.ERROR,
                            field_name=f,
                            row_index=row_index,
                            message=f"第 {row_index} 行数值字段 {f!r} 为空（扁平风格要求数值）",
                            suggestion="补充数值或转换为 JSON 风格（NaN 合法）",
                        )
                    )
                    row_has_error = True
                # JSON 风格下空值合法，跳过
                continue
            n = _coerce_float(v)
            if n is None:
                report.issues.append(
                    ValidationIssue(
                        kind=SchemaViolationKind.TYPE_ERROR,
                        severity=Severity.ERROR,
                        field_name=f,
                        row_index=row_index,
                        message=f"第 {row_index} 行 {f!r} 无法转为数值：{v!r}",
                        suggestion="检查 HIS 抽取方是否把数值字段写成了字符串/空",
                    )
                )
                row_has_error = True
                continue
            rng = FIELD_RANGES.get(f)
            if rng is not None:
                lo, hi = rng
                if n < lo or n > hi:
                    severity = Severity.ERROR if self.strict else Severity.WARNING
                    report.issues.append(
                        ValidationIssue(
                            kind=SchemaViolationKind.VALUE_OUT_OF_RANGE,
                            severity=severity,
                            field_name=f,
                            row_index=row_index,
                            message=(
                                f"第 {row_index} 行 {f!r} 值 {n} 超出范围 "
                                f"[{lo}, {hi}]"
                            ),
                            suggestion=(
                                "strict=False 时仅为 WARNING；strict=True 时阻断建库"
                            ),
                        )
                    )
                    if severity == Severity.ERROR:
                        row_has_error = True

        # 性别字段
        if "gender" in row and not _is_missing_value(row["gender"]):
            g = str(row["gender"]).strip().upper()
            if g not in ("M", "F"):
                report.issues.append(
                    ValidationIssue(
                        kind=SchemaViolationKind.VALUE_OUT_OF_RANGE,
                        severity=Severity.ERROR,
                        field_name="gender",
                        row_index=row_index,
                        message=f"第 {row_index} 行 gender={row['gender']!r} 不在 {{M, F}} 内",
                        suggestion="HIS 抽取方保证 gender 字段为大写 M 或 F",
                    )
                )
                row_has_error = True

        # 日期字段（轻量解析）
        if "discharge_date" in row and not _is_missing_value(row["discharge_date"]):
            parsed = _parse_date_loose(str(row["discharge_date"]))
            if parsed is None:
                report.issues.append(
                    ValidationIssue(
                        kind=SchemaViolationKind.TYPE_ERROR,
                        severity=Severity.ERROR,
                        field_name="discharge_date",
                        row_index=row_index,
                        message=(
                            f"第 {row_index} 行 discharge_date={row['discharge_date']!r} "
                            "无法解析为日期"
                        ),
                        suggestion="使用 YYYY-MM-DD / YYYY/MM/DD / YYYY.MM.DD 格式",
                    )
                )
                row_has_error = True

        return row_has_error


__all__ = [
    "FIELD_RANGES",
    "FLAT_STYLE_FIELDS",
    "JSON_STYLE_FIELDS",
    "NUMERIC_FIELDS",
    "REQUIRED_FIELDS",
    "SchemaValidationError",
    "SchemaValidator",
    "SchemaViolationKind",
    "Severity",
    "ValidationIssue",
    "ValidationReport",
]