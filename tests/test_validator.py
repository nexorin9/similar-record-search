"""Schema 校验器测试 —— docs/his_extract_contract.md 执行层。

覆盖范围（对应 task 24）

- 缺字段（header 列缺失）→ :class:`SchemaViolationKind.MISSING_FIELD`
- 缺失值（必填列在行内为空）→ :class:`SchemaViolationKind.MISSING_VALUE`
- 类型错误（数值字段出现字符串）→ :class:`SchemaViolationKind.TYPE_ERROR`
- 风格冲突（JSON + 扁平同存 / 同缺）→ :class:`SchemaViolationKind.STYLE_CONFLICT`
- 值域越界 → :class:`SchemaViolationKind.VALUE_OUT_OF_RANGE`（默认 WARNING；
  ``strict=True`` 时升级为 ERROR）
- 性别字段 / 日期解析错误 → 各自 ``TYPE_ERROR`` / ``VALUE_OUT_OF_RANGE``
- :class:`SchemaValidationError` 抛出 + 可读摘要
- :class:`ValidationReport` 统计字段（has_errors / error_count / warning_count /
  n_rows_passed）
- 缺失值与缺字段区分（缺失值在 JSON 风格下合法；缺字段任何风格下非法）
- IndexBuilder.build fail-fast 入口接入（坏数据触发 SchemaValidationError）
"""

from __future__ import annotations

import pytest

from src.ingest.builder import BuilderConfig, IndexBuilder
from src.ingest.validator import (
    FIELD_RANGES,
    FLAT_STYLE_FIELDS,
    JSON_STYLE_FIELDS,
    NUMERIC_FIELDS,
    REQUIRED_FIELDS,
    SchemaValidationError,
    SchemaValidator,
    SchemaViolationKind,
    Severity,
    ValidationIssue,
    ValidationReport,
)


# ---------------------------------------------------------------------------
# Fixtures —— 最小可用病历 dict（风格 B 扁平）
# ---------------------------------------------------------------------------


def _good_row() -> dict:
    """一份完全合规的扁平风格病历。"""
    return {
        "patient_id": "EXAMPLE_000001",
        "discharge_date": "2024-05-12",
        "primary_diagnosis": "I10",
        "other_diagnoses": "E11.9;J45",
        "age": 65,
        "gender": "M",
        "lab_wbc": 7.2,
        "lab_hgb": 135.0,
        "lab_glu": 6.5,
        "lab_crea": 88.0,
        "lab_plt": 210.0,
        "lab_rbc": 4.6,
        "lab_lymph_pct": 28.5,
        "lab_neut_pct": 62.1,
        "medications": "A10BA02;C09AA01",
    }


def _good_row_json_style() -> dict:
    """一份完全合规的 JSON 风格病历（无 lab_* 扁平列）。"""
    return {
        "patient_id": "EXAMPLE_000001",
        "discharge_date": "2024-05-12",
        "primary_diagnosis": "I10",
        "other_diagnoses": "E11.9;J45",
        "age": 65,
        "gender": "M",
        "labs_json": '{"lab_wbc":7.2,"lab_hgb":135.0}',
        "medications_json": '["A10BA02","C09AA01"]',
    }


# ---------------------------------------------------------------------------
# 1. 正常路径：完全合规数据 → 无 ERROR
# ---------------------------------------------------------------------------


def test_good_flat_records_no_errors():
    validator = SchemaValidator()
    records = [_good_row() for _ in range(3)]
    report = validator.validate_records(records)
    assert not report.has_errors
    assert report.error_count == 0
    assert report.n_rows_total == 3
    assert report.n_rows_passed == 3


def test_good_json_style_records_no_errors():
    validator = SchemaValidator()
    records = [_good_row_json_style() for _ in range(2)]
    report = validator.validate_records(records)
    assert not report.has_errors
    assert report.n_rows_passed == 2


# ---------------------------------------------------------------------------
# 2. 缺字段 → MISSING_FIELD（列在 header 中不存在）
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("missing_field", REQUIRED_FIELDS)
def test_missing_field_reported(missing_field: str):
    """任意一个必填字段缺失都会被报告并指出字段名。"""
    row = _good_row()
    del row[missing_field]
    validator = SchemaValidator()
    report = validator.validate_records([row])
    assert report.has_errors
    issues = [i for i in report.issues if i.kind == SchemaViolationKind.MISSING_FIELD]
    assert any(i.field_name == missing_field for i in issues), (
        f"应报告缺字段 {missing_field}，实际 issues: "
        f"{[(i.kind.value, i.field_name) for i in report.issues]}"
    )


def test_missing_field_row_index_is_minus_one():
    """缺字段是 header 层错误，row_index = -1。"""
    row = _good_row()
    del row["patient_id"]
    report = SchemaValidator().validate_records([row])
    miss = [i for i in report.issues if i.kind == SchemaViolationKind.MISSING_FIELD]
    assert miss
    assert all(i.row_index == -1 for i in miss)


# ---------------------------------------------------------------------------
# 3. 缺失值 → MISSING_VALUE（列存在但行为空）
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "field,empty_value",
    [
        ("patient_id", ""),
        ("discharge_date", ""),
        ("primary_diagnosis", ""),
        ("age", ""),
        ("gender", ""),
        ("patient_id", None),
    ],
)
def test_required_field_empty_value_reported(field: str, empty_value):
    """必填列在行内为空 → MISSING_VALUE（与缺字段区分）。"""
    row = _good_row()
    row[field] = empty_value
    report = SchemaValidator().validate_records([row])
    assert report.has_errors
    issues = [
        i
        for i in report.issues
        if i.kind == SchemaViolationKind.MISSING_VALUE and i.field_name == field
    ]
    assert issues, f"应报告缺失值 {field}，实际：{[i.kind for i in report.issues]}"
    # 行号 0
    assert all(i.row_index == 0 for i in issues)


def test_missing_value_vs_missing_field_are_distinct():
    """缺失值（行内空）≠ 缺字段（header 列缺失）—— 二者 kind 不同。"""
    # 缺失值：列在 header 中存在，行为空
    row_empty = _good_row()
    row_empty["patient_id"] = ""
    r1 = SchemaValidator().validate_records([row_empty])
    k1 = {i.kind for i in r1.issues if i.field_name == "patient_id"}
    assert SchemaViolationKind.MISSING_VALUE in k1

    # 缺字段：列在 header 中不存在
    row_missing = _good_row()
    del row_missing["patient_id"]
    r2 = SchemaValidator().validate_records([row_missing])
    k2 = {i.kind for i in r2.issues if i.field_name == "patient_id"}
    assert SchemaViolationKind.MISSING_FIELD in k2
    # 两者不应该混
    assert SchemaViolationKind.MISSING_FIELD not in k1
    assert SchemaViolationKind.MISSING_VALUE not in k2


# ---------------------------------------------------------------------------
# 4. 数值字段类型错误 → TYPE_ERROR
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_field", ["age", "lab_wbc", "lab_hgb"])
def test_numeric_field_string_value_type_error(num_field: str):
    """数值字段出现无法解析的字符串 → TYPE_ERROR。"""
    row = _good_row()
    row[num_field] = "NOT_A_NUMBER"
    report = SchemaValidator().validate_records([row])
    assert report.has_errors
    type_errs = [
        i
        for i in report.issues
        if i.kind == SchemaViolationKind.TYPE_ERROR and i.field_name == num_field
    ]
    assert type_errs, f"应报告类型错误 {num_field}"
    assert all(i.row_index == 0 for i in type_errs)


def test_numeric_field_bool_not_coerced_to_number():
    """bool 不应被强转为数值（True/False 被解析成 1/0 是陷阱）。"""
    row = _good_row()
    row["age"] = True  # bool，validator 不应静默接受
    report = SchemaValidator().validate_records([row])
    # 由于 True/False 在 Python 里是 int 的子类，coerce_float 显式拒绝 bool
    type_errs = [
        i
        for i in report.issues
        if i.kind == SchemaViolationKind.TYPE_ERROR and i.field_name == "age"
    ]
    assert type_errs, "bool 应被识别为非数值"


# ---------------------------------------------------------------------------
# 5. 值域越界：默认 WARNING，strict=True 时 ERROR
# ---------------------------------------------------------------------------


def test_value_out_of_range_default_is_warning():
    """年龄 = 200 → 默认 WARNING，不阻断。"""
    row = _good_row()
    row["age"] = 200  # FIELD_RANGES["age"] = (0, 120)
    report = SchemaValidator().validate_records([row])
    range_issues = [
        i
        for i in report.issues
        if i.kind == SchemaViolationKind.VALUE_OUT_OF_RANGE and i.field_name == "age"
    ]
    assert range_issues
    assert all(i.severity == Severity.WARNING for i in range_issues)
    # 警告不阻断
    assert not report.has_errors


def test_value_out_of_range_strict_mode_is_error():
    """strict=True 时年龄 = 200 → ERROR，阻断建库。"""
    row = _good_row()
    row["age"] = 200
    report = SchemaValidator(strict=True).validate_records([row])
    range_issues = [
        i
        for i in report.issues
        if i.kind == SchemaViolationKind.VALUE_OUT_OF_RANGE and i.field_name == "age"
    ]
    assert range_issues
    assert all(i.severity == Severity.ERROR for i in range_issues)
    assert report.has_errors


def test_value_out_of_range_negative_age():
    row = _good_row()
    row["age"] = -5
    report = SchemaValidator().validate_records([row])
    range_issues = [
        i
        for i in report.issues
        if i.kind == SchemaViolationKind.VALUE_OUT_OF_RANGE and i.field_name == "age"
    ]
    assert range_issues


def test_value_out_of_range_in_range_passes():
    """边界值 [0, 120] 内应通过。"""
    row = _good_row()
    row["age"] = 0
    row2 = _good_row()
    row2["age"] = 120
    for r in (row, row2):
        report = SchemaValidator().validate_records([r])
        age_issues = [
            i
            for i in report.issues
            if i.field_name == "age"
            and i.kind == SchemaViolationKind.VALUE_OUT_OF_RANGE
        ]
        assert not age_issues


# ---------------------------------------------------------------------------
# 6. 性别 / 日期字段校验
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_gender", ["X", "Male", "男", "unknown", ""])
def test_gender_out_of_set_reported(bad_gender: str):
    row = _good_row()
    row["gender"] = bad_gender
    if bad_gender == "":
        # 空值由 MISSING_VALUE 接管
        report = SchemaValidator().validate_records([row])
        assert any(
            i.kind == SchemaViolationKind.MISSING_VALUE and i.field_name == "gender"
            for i in report.issues
        )
    else:
        report = SchemaValidator().validate_records([row])
        assert any(
            i.kind == SchemaViolationKind.VALUE_OUT_OF_RANGE
            and i.field_name == "gender"
            for i in report.issues
        )


def test_gender_case_insensitive_accepted():
    row = _good_row()
    row["gender"] = "m"
    report = SchemaValidator().validate_records([row])
    gender_issues = [
        i
        for i in report.issues
        if i.field_name == "gender"
        and i.kind == SchemaViolationKind.VALUE_OUT_OF_RANGE
    ]
    assert not gender_issues, "小写 m/f 应被接受"


def test_date_unparseable_reported():
    row = _good_row()
    row["discharge_date"] = "not-a-date"
    report = SchemaValidator().validate_records([row])
    assert any(
        i.kind == SchemaViolationKind.TYPE_ERROR and i.field_name == "discharge_date"
        for i in report.issues
    )


@pytest.mark.parametrize(
    "date_str",
    ["2024-05-12", "2024/05/12", "2024.05.12"],
)
def test_date_formats_accepted(date_str: str):
    row = _good_row()
    row["discharge_date"] = date_str
    report = SchemaValidator().validate_records([row])
    type_errs = [
        i
        for i in report.issues
        if i.kind == SchemaViolationKind.TYPE_ERROR and i.field_name == "discharge_date"
    ]
    assert not type_errs


# ---------------------------------------------------------------------------
# 7. 风格冲突检测
# ---------------------------------------------------------------------------


def test_style_conflict_both_present():
    """JSON + 扁平同存 → STYLE_CONFLICT。"""
    row = _good_row()  # 扁平
    row["labs_json"] = '{"lab_wbc":7.2}'  # 又加了 JSON 风格
    report = SchemaValidator().validate_records([row])
    assert any(
        i.kind == SchemaViolationKind.STYLE_CONFLICT for i in report.issues
    )
    assert report.has_errors


def test_style_conflict_both_absent():
    """JSON + 扁平都缺 → STYLE_CONFLICT。"""
    row = {
        "patient_id": "EXAMPLE_000001",
        "discharge_date": "2024-05-12",
        "primary_diagnosis": "I10",
        "age": 65,
        "gender": "M",
        # 既无 labs_json / medications_json，也无 lab_*/medications
    }
    report = SchemaValidator().validate_records([row])
    assert any(
        i.kind == SchemaViolationKind.STYLE_CONFLICT for i in report.issues
    )
    assert report.has_errors


# ---------------------------------------------------------------------------
# 8. JSON 风格允许数值缺失；扁平风格不允许
# ---------------------------------------------------------------------------


def test_json_style_allows_lab_missing():
    """JSON 风格下 lab 字段为空合法（encoder 会填均值 + mask）。"""
    row = _good_row_json_style()
    # 删除 labs_json → 视为全部缺失，但 JSON 风格允许
    del row["labs_json"]
    report = SchemaValidator().validate_records([row])
    # 不应有 MISSING_VALUE 错误
    missing_value_errs = [
        i
        for i in report.issues
        if i.kind == SchemaViolationKind.MISSING_VALUE
    ]
    assert not missing_value_errs


def test_flat_style_requires_numeric_fields_present():
    """扁平风格下空数值字段必须抛错。"""
    row = _good_row()
    row["lab_wbc"] = ""  # 扁平要求数值
    report = SchemaValidator().validate_records([row])
    assert any(
        i.kind == SchemaViolationKind.MISSING_VALUE and i.field_name == "lab_wbc"
        for i in report.issues
    )


# ---------------------------------------------------------------------------
# 9. ValidationReport 聚合字段
# ---------------------------------------------------------------------------


def test_report_n_rows_passed_excludes_error_rows():
    """n_rows_passed 仅统计无任何 ERROR 的行（WARNING 不影响）。"""
    rows = [
        _good_row(),  # ok
        _good_row(),  # ok
        {**_good_row(), "age": "bad"},  # TYPE_ERROR → 行级失败
    ]
    rows[2]["patient_id"] = "EXAMPLE_000003"
    report = SchemaValidator().validate_records(rows)
    assert report.n_rows_total == 3
    assert report.n_rows_passed == 2


def test_report_warning_count_and_error_count():
    row = _good_row()
    row["age"] = 200  # WARNING（默认）
    report = SchemaValidator().validate_records([row])
    assert report.warning_count >= 1
    assert report.error_count == 0


def test_report_summary_contains_head_and_total():
    """summary 输出前 5 条 + 总数。"""
    # 故意构造多条错误
    rows = []
    for i in range(8):
        r = _good_row()
        r["patient_id"] = f"EXAMPLE_{i:06d}"
        r["age"] = "bad"  # TYPE_ERROR × 8
        rows.append(r)
    report = SchemaValidator().validate_records(rows)
    summary = report.summary()
    assert "HIS 抽取契约校验失败" in summary
    assert "8 条 ERROR" in summary
    assert "... 还有 3 条 ERROR 未列出" in summary  # 8 - 5 = 3


# ---------------------------------------------------------------------------
# 10. SchemaValidationError 抛出与可读摘要
# ---------------------------------------------------------------------------


def test_schema_validation_error_raised_with_report():
    row = _good_row()
    del row["patient_id"]
    validator = SchemaValidator()
    report = validator.validate_records([row])
    assert report.has_errors
    with pytest.raises(SchemaValidationError) as exc_info:
        if report.has_errors:
            raise SchemaValidationError(report)
    assert exc_info.value.report is report
    msg = str(exc_info.value)
    assert "patient_id" in msg


def test_schema_validation_error_summary_under_5_lists_all():
    """ERROR 数 ≤ 5 时 summary 不显示"还有 X 条未列出"。"""
    row = _good_row()
    del row["patient_id"]
    del row["discharge_date"]
    del row["primary_diagnosis"]
    report = SchemaValidator().validate_records([row])
    summary = report.summary()
    assert "未列出" not in summary


# ---------------------------------------------------------------------------
# 11. IndexBuilder 接入：fail-fast 触发 SchemaValidationError
# ---------------------------------------------------------------------------


def test_index_builder_fail_fast_on_missing_field():
    """坏数据喂入 IndexBuilder.build → SchemaValidationError（不写坏索引）。"""
    bad = _good_row()
    del bad["patient_id"]
    cfg = BuilderConfig(validate=True, index_type="bruteforce")
    builder = IndexBuilder(name="validator_test", base_dir="data/index", config=cfg)
    with pytest.raises(SchemaValidationError):
        builder.build([bad])


def test_index_builder_can_skip_validation():
    """validate=False 时仅记录 WARNING 但不抛错（已清洗数据跳过校验）。

    用 ``lab_wbc`` 触发 validator 的 WARNING（默认值域 0.1–100）：
    encoder 不对 lab_* 做范围校验，可正常编码；validator 在
    ``strict=False`` 时把 lab_* 越界降级为 WARNING，validate=False
    跳过整个 validator 入口，builder 可顺利落盘。
    """
    row = _good_row()
    row["lab_wbc"] = 200.0  # FIELD_RANGES["lab_wbc"]=(0.1,100)；validator WARNING only
    cfg = BuilderConfig(validate=False, index_type="bruteforce")
    builder = IndexBuilder(name="validator_skip", base_dir="data/index", config=cfg)
    # 不应抛错
    result = builder.build([row])
    assert result.n_patients_aggregated == 1


def test_index_builder_strict_mode_blocks_on_range_violation():
    """strict_validate=True 时年龄越界阻断建库。"""
    row = _good_row()
    row["age"] = 999
    cfg = BuilderConfig(validate=True, strict_validate=True, index_type="bruteforce")
    builder = IndexBuilder(
        name="validator_strict", base_dir="data/index", config=cfg
    )
    with pytest.raises(SchemaValidationError):
        builder.build([row])


# ---------------------------------------------------------------------------
# 12. 边界 / 杂项
# ---------------------------------------------------------------------------


def test_empty_records_returns_warning():
    """records 为空时返回 WARNING（不视为 ERROR）。"""
    report = SchemaValidator().validate_records([])
    assert not report.has_errors
    assert report.warning_count >= 1
    assert report.n_rows_total == 0


def test_valid_required_fields_constant_complete():
    """REQUIRED_FIELDS 与 contract §2.1 对齐。"""
    assert set(REQUIRED_FIELDS) == {
        "patient_id",
        "discharge_date",
        "primary_diagnosis",
        "age",
        "gender",
    }


def test_numeric_fields_constant_covers_lab_keys():
    """NUMERIC_FIELDS 覆盖所有 lab_* + age。"""
    for f in NUMERIC_FIELDS:
        if f == "age":
            continue
        assert f.startswith("lab_"), f"非预期数值字段：{f}"


def test_field_ranges_constant_has_age_bounds():
    """FIELD_RANGES["age"] = (0, 120)。"""
    assert FIELD_RANGES["age"] == (0.0, 120.0)


def test_style_field_constants_mutually_exclusive():
    """JSON 风格与扁平风格的字段集应互斥（reader 约定）。"""
    assert not (set(JSON_STYLE_FIELDS) & set(FLAT_STYLE_FIELDS))


def test_validator_in_builder_uses_configured_strict():
    """IndexBuilder 构造时应把 strict 传给 validator。"""
    cfg = BuilderConfig(strict_validate=True)
    builder = IndexBuilder(name="strict_cfg", config=cfg)
    assert builder.validator.strict is True


def test_issue_message_contains_row_index_and_field_name():
    """单条 issue 的 message 应包含行号 + 字段名（运维定位友好）。"""
    row = _good_row()
    row["age"] = "BAD"
    report = SchemaValidator().validate_records([row])
    type_errs = [
        i
        for i in report.issues
        if i.kind == SchemaViolationKind.TYPE_ERROR and i.field_name == "age"
    ]
    assert type_errs
    msg = type_errs[0].message
    assert "0" in msg  # 行号
    assert "age" in msg  # 字段名


def test_issue_suggestion_field_non_empty():
    """suggestion 字段应填上人类可读的修复建议。"""
    row = _good_row()
    del row["patient_id"]
    report = SchemaValidator().validate_records([row])
    miss = [
        i
        for i in report.issues
        if i.kind == SchemaViolationKind.MISSING_FIELD and i.field_name == "patient_id"
    ]
    assert miss
    assert miss[0].suggestion
    assert "patient_id" in miss[0].suggestion
