"""RecordEncoder 单测。

覆盖范围（对应 task 10）：
- 完整字段编码（vec.shape = 59，feature 段 = 51，mask 段 = 8）
- 缺失值：检验缺失填均值 + mask = 1
- 性别缺失 / 未知 → 性别段全 0
- ICD `;` 多值合并到章节 one-hot
- 同人多住院聚合：取最新出院时间
- 重复 patient_id 在批量中保留顺序
- aggregate_by_patient 边界（空 / 单条 / 解析失败）
- vec_dim / feature_dim / mask_dim 维度契约
"""

from __future__ import annotations

from datetime import date, datetime

import numpy as np
import pytest

from src.features.encoder import (
    DEFAULT_LAB_MEANS,
    DischargeDateParseError,
    EncoderError,
    RecordEncoder,
    _atc_category,
    _coerce_labs,
    _coerce_medications,
    _icd10_chapter,
    _parse_discharge_date,
    _split_icd10_codes,
    encode_record,
)
from src.features.schema import (
    ATC_CATEGORY_FIELDS,
    GENDER_FIELDS,
    ICD10_CHAPTER_FIELDS,
    LAB_FIELDS,
    TOTAL_DIM,
    SchemaFieldError,
)


# ---------------------------------------------------------------------------
# 辅助：构造一条完整病历（供多测试复用）
# ---------------------------------------------------------------------------


def _full_record(**overrides) -> dict:
    """构造一条**完整字段**病历；可通过 ``overrides`` 覆盖任意字段。"""
    base = {
        "patient_id": "EXAMPLE_000001",
        "discharge_date": "2024-03-15",
        "primary_diagnosis": "I10",
        "other_diagnoses": "E11.9;J18.9",
        "age": 65,
        "gender": "M",
        "labs": {
            "lab_wbc": 7.2,
            "lab_hgb": 130.0,
            "lab_glu": 5.8,
            "lab_crea": 80.0,
            "lab_plt": 230.0,
            "lab_rbc": 4.6,
            "lab_lymph_pct": 30.0,
            "lab_neut_pct": 58.0,
        },
        "medications": ["A10BA02", "C09AA02", "J01CA04"],
    }
    base.update(overrides)
    return base


# ---------------------------------------------------------------------------
# 内部工具函数
# ---------------------------------------------------------------------------


class TestIcd10Chapter:
    """``_icd10_chapter`` 提取字母。"""

    def test_letter_extraction(self) -> None:
        assert _icd10_chapter("I10") == "I"
        assert _icd10_chapter("j18.9") == "J"
        assert _icd10_chapter("  Z00.0 ") == "Z"

    def test_unknown_returns_empty(self) -> None:
        assert _icd10_chapter("") == ""
        assert _icd10_chapter(None) == ""
        assert _icd10_chapter("12345") == ""
        assert _icd10_chapter("@invalid") == ""


class TestAtcCategory:
    """``_atc_category`` 提取一级类目。"""

    def test_valid_categories(self) -> None:
        assert _atc_category("A10BA02") == "A"
        assert _atc_category("c09aa02") == "C"
        assert _atc_category("J01CA04") == "J"
        assert _atc_category("R05") == "R"

    def test_invalid_categories_excluded(self) -> None:
        # I / O / W / X / Y 不在 ATC 14 类白名单
        for invalid in ("I", "I10AB", "O05", "W01", "X01", "Y02"):
            assert _atc_category(invalid) == ""

    def test_unknown_returns_empty(self) -> None:
        assert _atc_category("") == ""
        assert _atc_category(None) == ""
        assert _atc_category("@invalid") == ""


class TestParseDischargeDate:
    """``_parse_discharge_date`` 接受多种类型。"""

    def test_str_yyyy_mm_dd(self) -> None:
        assert _parse_discharge_date("2024-03-15") == date(2024, 3, 15)

    def test_str_yyyy_slash(self) -> None:
        assert _parse_discharge_date("2024/03/15") == date(2024, 3, 15)

    def test_date_object(self) -> None:
        assert _parse_discharge_date(date(2024, 3, 15)) == date(2024, 3, 15)

    def test_datetime_object(self) -> None:
        assert _parse_discharge_date(datetime(2024, 3, 15, 10, 30)) == date(2024, 3, 15)

    def test_invalid_string_raises(self) -> None:
        with pytest.raises(DischargeDateParseError):
            _parse_discharge_date("not a date")

    def test_empty_string_raises(self) -> None:
        with pytest.raises(DischargeDateParseError):
            _parse_discharge_date("")

    def test_unsupported_type_raises(self) -> None:
        with pytest.raises(DischargeDateParseError):
            _parse_discharge_date(12345)


class TestSplitIcd10Codes:
    """``_split_icd10_codes`` 多值解析。"""

    def test_none(self) -> None:
        assert _split_icd10_codes(None) == []

    def test_empty_string(self) -> None:
        assert _split_icd10_codes("") == []
        assert _split_icd10_codes("   ") == []

    def test_single_code(self) -> None:
        assert _split_icd10_codes("I10") == ["I10"]

    def test_semicolon_separated(self) -> None:
        assert _split_icd10_codes("I20;J18;E11") == ["I20", "J18", "E11"]

    def test_comma_separated(self) -> None:
        # 逗号也算合法分隔符（与 ICD 工具习惯一致）
        assert _split_icd10_codes("I20,J18,E11") == ["I20", "J18", "E11"]

    def test_mixed_separators(self) -> None:
        assert _split_icd10_codes("I20;J18, E11") == ["I20", "J18", "E11"]

    def test_list_input(self) -> None:
        assert _split_icd10_codes(["I20", "J18", "E11"]) == ["I20", "J18", "E11"]

    def test_invalid_type_raises(self) -> None:
        with pytest.raises(EncoderError):
            _split_icd10_codes(12345)


class TestCoerceLabs:
    """``_coerce_labs`` 检验字段规整。"""

    def test_none(self) -> None:
        assert _coerce_labs(None) == {}

    def test_empty_dict(self) -> None:
        assert _coerce_labs({}) == {}

    def test_valid_dict(self) -> None:
        result = _coerce_labs({"lab_wbc": 7.2, "lab_hgb": "130.0"})
        assert result == {"lab_wbc": 7.2, "lab_hgb": 130.0}

    def test_unknown_field_dropped(self) -> None:
        result = _coerce_labs({"lab_wbc": 7.2, "lab_unknown": 99.0})
        assert result == {"lab_wbc": 7.2}

    def test_none_value_dropped(self) -> None:
        result = _coerce_labs({"lab_wbc": None, "lab_hgb": 130.0})
        assert result == {"lab_hgb": 130.0}

    def test_invalid_type_raises(self) -> None:
        with pytest.raises(EncoderError):
            _coerce_labs("not a dict")

    def test_non_numeric_raises(self) -> None:
        with pytest.raises(EncoderError):
            _coerce_labs({"lab_wbc": "not a number"})


class TestCoerceMedications:
    """``_coerce_medications`` 用药字段规整。"""

    def test_none(self) -> None:
        assert _coerce_medications(None) == []

    def test_single_string(self) -> None:
        assert _coerce_medications("A10BA02") == ["A10BA02"]

    def test_list(self) -> None:
        assert _coerce_medications(["A10BA02", "C09AA02"]) == ["A10BA02", "C09AA02"]

    def test_strips_whitespace(self) -> None:
        assert _coerce_medications(["  A10BA02  ", ""]) == ["A10BA02"]

    def test_truncates_to_5(self) -> None:
        meds = [f"M{i:05d}" for i in range(10)]
        result = _coerce_medications(meds)
        assert len(result) == 5
        assert result == meds[:5]

    def test_invalid_type_raises(self) -> None:
        with pytest.raises(EncoderError):
            _coerce_medications(12345)


# ---------------------------------------------------------------------------
# RecordEncoder 基本
# ---------------------------------------------------------------------------


class TestRecordEncoderBasics:
    """基础维度与字段契约。"""

    def test_vec_dim_is_59(self) -> None:
        """vec 维度 = feature_dim + mask_dim = 51 + 8 = 59。"""
        enc = RecordEncoder()
        assert enc.feature_dim == TOTAL_DIM
        assert enc.mask_dim == len(LAB_FIELDS)
        assert enc.vec_dim == TOTAL_DIM + len(LAB_FIELDS)

    def test_encode_record_returns_str_idx(self) -> None:
        enc = RecordEncoder()
        idx, vec = enc.encode_record(_full_record())
        assert isinstance(idx, str)
        assert idx == "EXAMPLE_000001"

    def test_encode_record_vec_dtype_shape(self) -> None:
        enc = RecordEncoder()
        idx, vec = enc.encode_record(_full_record())
        assert isinstance(vec, np.ndarray)
        assert vec.ndim == 1
        assert vec.shape == (enc.vec_dim,)
        assert vec.dtype == np.float32

    def test_encode_records_batch(self) -> None:
        enc = RecordEncoder()
        records = [
            _full_record(patient_id=f"EXAMPLE_{i:06d}", age=30 + i)
            for i in range(3)
        ]
        idx_list, mat = enc.encode_records(records)
        assert idx_list == ["EXAMPLE_000000", "EXAMPLE_000001", "EXAMPLE_000002"]
        assert mat.shape == (3, enc.vec_dim)
        assert mat.dtype == np.float32

    def test_encode_records_empty(self) -> None:
        enc = RecordEncoder()
        idx_list, mat = enc.encode_records([])
        assert idx_list == []
        assert mat.shape == (0, enc.vec_dim)
        assert mat.dtype == np.float32

    def test_convenience_encode_record(self) -> None:
        """模块级便捷函数与类方法结果一致。"""
        rec = _full_record()
        idx_a, vec_a = encode_record(rec)
        idx_b, vec_b = RecordEncoder().encode_record(rec)
        assert idx_a == idx_b
        np.testing.assert_array_equal(vec_a, vec_b)


# ---------------------------------------------------------------------------
# 完整字段编码正确性
# ---------------------------------------------------------------------------


class TestEncodeCompleteRecord:
    """完整字段 → 各段位置正确。"""

    def test_age_position(self) -> None:
        """age = 65 → feat[0] = 65。"""
        enc = RecordEncoder()
        _, vec = enc.encode_record(_full_record(age=65))
        assert vec[0] == 65.0

    def test_gender_M(self) -> None:
        """M → [1, 0]（gender_M=1, gender_F=0）。"""
        enc = RecordEncoder()
        _, vec = enc.encode_record(_full_record(gender="M"))
        assert vec[1] == 1.0
        assert vec[2] == 0.0

    def test_gender_F(self) -> None:
        """F → [0, 1]。"""
        enc = RecordEncoder()
        _, vec = enc.encode_record(_full_record(gender="F"))
        assert vec[1] == 0.0
        assert vec[2] == 1.0

    def test_icd10_chapter_one_hot(self) -> None:
        """primary I10 + other "E11.9;J18.9" → I/E/J 章节为 1。"""
        enc = RecordEncoder()
        _, vec = enc.encode_record(_full_record(
            primary_diagnosis="I10",
            other_diagnoses="E11.9;J18.9",
        ))
        # ICD-10 段：index 3..28（A-Z）
        icd_slice = vec[3 : 3 + len(ICD10_CHAPTER_FIELDS)]
        # I 章节 = index (73-65)=8，E 章节 = 4，J 章节 = 9
        assert icd_slice[ord("I") - ord("A")] == 1.0
        assert icd_slice[ord("E") - ord("A")] == 1.0
        assert icd_slice[ord("J") - ord("A")] == 1.0
        # 其它章节为 0
        assert icd_slice.sum() == 3.0

    def test_lab_values(self) -> None:
        """labs 字典对应 8 维。"""
        enc = RecordEncoder()
        labs = {
            "lab_wbc": 7.2, "lab_hgb": 130.0, "lab_glu": 5.8, "lab_crea": 80.0,
            "lab_plt": 230.0, "lab_rbc": 4.6, "lab_lymph_pct": 30.0,
            "lab_neut_pct": 58.0,
        }
        _, vec = enc.encode_record(_full_record(labs=labs))
        lab_start = 3 + len(ICD10_CHAPTER_FIELDS)  # 29
        lab_vec = vec[lab_start : lab_start + len(LAB_FIELDS)]
        np.testing.assert_array_equal(
            lab_vec,
            np.array([7.2, 130.0, 5.8, 80.0, 230.0, 4.6, 30.0, 58.0], dtype=np.float32),
        )

    def test_atc_multi_hot(self) -> None:
        """medications A10BA02/C09AA02/J01CA04 → atc_A / atc_C / atc_J = 1。"""
        enc = RecordEncoder()
        _, vec = enc.encode_record(_full_record(
            medications=["A10BA02", "C09AA02", "J01CA04"],
        ))
        atc_start = 3 + len(ICD10_CHAPTER_FIELDS) + len(LAB_FIELDS)  # 37
        for i, name in enumerate(ATC_CATEGORY_FIELDS):
            cat = name.split("_")[1]
            if cat in ("A", "C", "J"):
                assert vec[atc_start + i] == 1.0
            else:
                assert vec[atc_start + i] == 0.0

    def test_mask_all_zero_when_complete(self) -> None:
        """完整检验字段时 mask 段全 0。"""
        enc = RecordEncoder()
        _, vec = enc.encode_record(_full_record())
        mask = vec[enc.feature_dim :]
        np.testing.assert_array_equal(mask, np.zeros(enc.mask_dim, dtype=np.float32))


# ---------------------------------------------------------------------------
# 缺失值与 mask
# ---------------------------------------------------------------------------


class TestMissingValuesAndMask:
    """缺失检验字段 → 填均值 + mask = 1。"""

    def test_all_labs_missing(self) -> None:
        """labs = {} → lab 段全填默认值 + mask 全 1。"""
        enc = RecordEncoder()
        _, vec = enc.encode_record(_full_record(labs={}))
        lab_start = 3 + len(ICD10_CHAPTER_FIELDS)
        for i, name in enumerate(LAB_FIELDS):
            assert vec[lab_start + i] == DEFAULT_LAB_MEANS[name]
        mask = vec[enc.feature_dim :]
        np.testing.assert_array_equal(mask, np.ones(enc.mask_dim, dtype=np.float32))

    def test_some_labs_missing(self) -> None:
        """部分缺失 → 仅对应维度填均值 + mask = 1。"""
        enc = RecordEncoder()
        partial = {"lab_wbc": 8.0, "lab_hgb": 130.0}  # 其它 6 个缺失
        _, vec = enc.encode_record(_full_record(labs=partial))
        lab_start = 3 + len(ICD10_CHAPTER_FIELDS)
        mask = vec[enc.feature_dim :]
        # lab_wbc (index 0) 与 lab_hgb (index 1) 提供 → mask = 0
        assert mask[0] == 0.0
        assert mask[1] == 0.0
        # 其它 6 个缺失 → mask = 1
        for i in range(2, 8):
            assert mask[i] == 1.0
        # 提供值正确
        assert vec[lab_start + 0] == 8.0
        assert vec[lab_start + 1] == 130.0
        # 缺失位置填默认值
        for i in range(2, 8):
            assert vec[lab_start + i] == DEFAULT_LAB_MEANS[LAB_FIELDS[i]]

    def test_missing_labs_uses_custom_means(self) -> None:
        """自定义 lab_means 替换默认值。"""
        custom = dict(DEFAULT_LAB_MEANS)
        custom["lab_wbc"] = 99.0
        enc = RecordEncoder(lab_means=custom)
        _, vec = enc.encode_record(_full_record(labs={}))
        lab_start = 3 + len(ICD10_CHAPTER_FIELDS)
        assert vec[lab_start] == 99.0

    def test_labs_field_value_none_treated_as_missing(self) -> None:
        """``labs[k] = None`` 视为缺失。"""
        enc = RecordEncoder()
        labs = {"lab_wbc": None, "lab_hgb": 130.0}
        _, vec = enc.encode_record(_full_record(labs=labs))
        mask = vec[enc.feature_dim :]
        assert mask[0] == 1.0
        assert mask[1] == 0.0

    def test_no_labs_field_treated_as_all_missing(self) -> None:
        """``labs`` 字段缺失 → 等同 {} → 全部按 mask=1。"""
        rec = _full_record()
        del rec["labs"]
        enc = RecordEncoder()
        _, vec = enc.encode_record(rec)
        mask = vec[enc.feature_dim :]
        np.testing.assert_array_equal(mask, np.ones(enc.mask_dim, dtype=np.float32))

    def test_gender_missing_keeps_zeros(self) -> None:
        """gender = '' 视为缺失 → 性别段全 0。"""
        enc = RecordEncoder()
        _, vec = enc.encode_record(_full_record(gender=""))
        assert vec[1] == 0.0
        assert vec[2] == 0.0

    def test_gender_invalid_raises(self) -> None:
        """gender 既不是 M 也不是 F → 抛 EncoderError。"""
        enc = RecordEncoder()
        with pytest.raises(EncoderError):
            enc.encode_record(_full_record(gender="X"))

    def test_unknown_icd_kept_silently(self) -> None:
        """未知 ICD 章节默认不抛错（drop_unknown_icd=True）。"""
        enc = RecordEncoder()
        # 清空 other_diagnoses 避免 _full_record 默认值污染
        _, vec = enc.encode_record(_full_record(
            primary_diagnosis="@bad",
            other_diagnoses="",
        ))
        # ICD-10 段全 0
        icd_slice = vec[3 : 3 + len(ICD10_CHAPTER_FIELDS)]
        assert icd_slice.sum() == 0.0

    def test_unknown_atc_dropped(self) -> None:
        """未知 ATC 类目不写入 multi-hot。"""
        enc = RecordEncoder()
        _, vec = enc.encode_record(_full_record(medications=["W99"]))
        atc_start = 3 + len(ICD10_CHAPTER_FIELDS) + len(LAB_FIELDS)
        atc_slice = vec[atc_start : atc_start + len(ATC_CATEGORY_FIELDS)]
        assert atc_slice.sum() == 0.0


# ---------------------------------------------------------------------------
# 必填字段缺失
# ---------------------------------------------------------------------------


class TestRequiredFields:
    """关键字段缺失抛错。"""

    def test_missing_patient_id_raises(self) -> None:
        rec = _full_record()
        del rec["patient_id"]
        with pytest.raises(SchemaFieldError):
            RecordEncoder().encode_record(rec)

    def test_empty_patient_id_raises(self) -> None:
        with pytest.raises(EncoderError):
            RecordEncoder().encode_record(_full_record(patient_id=""))

    def test_non_str_patient_id_raises(self) -> None:
        with pytest.raises(EncoderError):
            RecordEncoder().encode_record(_full_record(patient_id=12345))

    def test_missing_age_raises(self) -> None:
        rec = _full_record()
        del rec["age"]
        with pytest.raises(SchemaFieldError):
            RecordEncoder().encode_record(rec)

    def test_age_out_of_range_raises(self) -> None:
        enc = RecordEncoder()
        with pytest.raises(EncoderError):
            enc.encode_record(_full_record(age=-1))
        with pytest.raises(EncoderError):
            enc.encode_record(_full_record(age=121))

    def test_age_non_numeric_raises(self) -> None:
        enc = RecordEncoder()
        with pytest.raises(EncoderError):
            enc.encode_record(_full_record(age="not a number"))


# ---------------------------------------------------------------------------
# ICD `;` 多值解析
# ---------------------------------------------------------------------------


class TestIcdMultiValue:
    """其他诊断多值解析。"""

    def test_single_other_diagnosis(self) -> None:
        enc = RecordEncoder()
        _, vec = enc.encode_record(_full_record(
            primary_diagnosis="I10",
            other_diagnoses="J18",
        ))
        icd_slice = vec[3 : 3 + len(ICD10_CHAPTER_FIELDS)]
        assert icd_slice[ord("I") - ord("A")] == 1.0
        assert icd_slice[ord("J") - ord("A")] == 1.0

    def test_multiple_other_diagnoses(self) -> None:
        enc = RecordEncoder()
        _, vec = enc.encode_record(_full_record(
            primary_diagnosis="I10",
            other_diagnoses="I20;J18;E11;Z00",
        ))
        icd_slice = vec[3 : 3 + len(ICD10_CHAPTER_FIELDS)]
        # I/E/J/Z 章节 = 1
        for ch in ("I", "E", "J", "Z"):
            assert icd_slice[ord(ch) - ord("A")] == 1.0
        # 总计 4 个（其它为 0）
        assert icd_slice.sum() == 4.0

    def test_other_diagnoses_with_spaces(self) -> None:
        """带空格的 ``;`` 分隔仍能解析。"""
        enc = RecordEncoder()
        _, vec = enc.encode_record(_full_record(
            primary_diagnosis="I10",
            other_diagnoses="  I20 ; J18 ;  E11 ",
        ))
        icd_slice = vec[3 : 3 + len(ICD10_CHAPTER_FIELDS)]
        assert icd_slice[ord("I") - ord("A")] == 1.0
        assert icd_slice[ord("J") - ord("A")] == 1.0
        assert icd_slice[ord("E") - ord("A")] == 1.0

    def test_other_diagnoses_comma_separator(self) -> None:
        enc = RecordEncoder()
        _, vec = enc.encode_record(_full_record(
            primary_diagnosis="I10",
            other_diagnoses="J18,E11",
        ))
        icd_slice = vec[3 : 3 + len(ICD10_CHAPTER_FIELDS)]
        assert icd_slice[ord("J") - ord("A")] == 1.0
        assert icd_slice[ord("E") - ord("A")] == 1.0

    def test_other_diagnoses_list(self) -> None:
        enc = RecordEncoder()
        _, vec = enc.encode_record(_full_record(
            primary_diagnosis="I10",
            other_diagnoses=["J18", "E11"],
        ))
        icd_slice = vec[3 : 3 + len(ICD10_CHAPTER_FIELDS)]
        assert icd_slice[ord("J") - ord("A")] == 1.0
        assert icd_slice[ord("E") - ord("A")] == 1.0

    def test_same_chapter_idempotent(self) -> None:
        """主诊与其它诊断同章节 → one-hot 不重复累加（仍为 1）。"""
        enc = RecordEncoder()
        _, vec = enc.encode_record(_full_record(
            primary_diagnosis="I10",
            other_diagnoses="I20;I25",
        ))
        icd_slice = vec[3 : 3 + len(ICD10_CHAPTER_FIELDS)]
        assert icd_slice[ord("I") - ord("A")] == 1.0

    def test_primary_only(self) -> None:
        """只有主诊 → 其它诊断空 → 仅 1 个章节为 1。"""
        enc = RecordEncoder()
        _, vec = enc.encode_record(_full_record(
            primary_diagnosis="I10",
            other_diagnoses="",
        ))
        icd_slice = vec[3 : 3 + len(ICD10_CHAPTER_FIELDS)]
        assert icd_slice.sum() == 1.0


# ---------------------------------------------------------------------------
# aggregate_by_patient
# ---------------------------------------------------------------------------


class TestAggregateByPatient:
    """同人多住院聚合：取最新出院时间。"""

    def test_empty_list(self) -> None:
        assert RecordEncoder.aggregate_by_patient([]) == []

    def test_single_record(self) -> None:
        rec = _full_record(patient_id="P1")
        result = RecordEncoder.aggregate_by_patient([rec])
        assert len(result) == 1
        assert result[0]["patient_id"] == "P1"

    def test_pick_latest_discharge(self) -> None:
        """3 次住院：取最晚出院时间那条。"""
        records = [
            _full_record(patient_id="P1", discharge_date="2023-01-01", age=60),
            _full_record(patient_id="P1", discharge_date="2024-06-15", age=61),
            _full_record(patient_id="P1", discharge_date="2023-12-01", age=60),
        ]
        result = RecordEncoder.aggregate_by_patient(records)
        assert len(result) == 1
        assert result[0]["discharge_date"] == "2024-06-15"
        assert result[0]["age"] == 61

    def test_multiple_patients(self) -> None:
        """2 个不同患者 → 各 1 条。"""
        records = [
            _full_record(patient_id="P1", discharge_date="2024-01-01"),
            _full_record(patient_id="P2", discharge_date="2024-02-01"),
            _full_record(patient_id="P1", discharge_date="2024-03-01"),
        ]
        result = RecordEncoder.aggregate_by_patient(records)
        assert len(result) == 2
        ids = {r["patient_id"] for r in result}
        assert ids == {"P1", "P2"}
        # P1 取最新 2024-03-01
        p1 = next(r for r in result if r["patient_id"] == "P1")
        assert p1["discharge_date"] == "2024-03-01"

    def test_date_object_input(self) -> None:
        records = [
            _full_record(patient_id="P1", discharge_date=date(2023, 1, 1)),
            _full_record(patient_id="P1", discharge_date=date(2024, 6, 15)),
        ]
        result = RecordEncoder.aggregate_by_patient(records)
        assert len(result) == 1
        assert result[0]["discharge_date"] == date(2024, 6, 15)

    def test_datetime_input(self) -> None:
        records = [
            _full_record(patient_id="P1", discharge_date=datetime(2023, 1, 1, 10, 0)),
            _full_record(patient_id="P1", discharge_date=datetime(2024, 6, 15, 14, 30)),
        ]
        result = RecordEncoder.aggregate_by_patient(records)
        assert len(result) == 1
        assert result[0]["discharge_date"] == datetime(2024, 6, 15, 14, 30)

    def test_invalid_date_skipped(self) -> None:
        """出院时间解析失败的记录被忽略。"""
        records = [
            _full_record(patient_id="P1", discharge_date="not a date"),
            _full_record(patient_id="P1", discharge_date="2024-06-15"),
        ]
        result = RecordEncoder.aggregate_by_patient(records)
        assert len(result) == 1
        assert result[0]["discharge_date"] == "2024-06-15"

    def test_missing_discharge_date_skipped(self) -> None:
        rec1 = _full_record(patient_id="P1", discharge_date="2024-06-15")
        rec2 = _full_record(patient_id="P1")  # 默认有 discharge_date
        rec2_no_date = _full_record(patient_id="P1")
        del rec2_no_date["discharge_date"]
        result = RecordEncoder.aggregate_by_patient([rec1, rec2_no_date])
        assert len(result) == 1
        assert result[0]["discharge_date"] == "2024-06-15"

    def test_missing_patient_id_skipped(self) -> None:
        """缺失 patient_id 的记录被忽略，只保留完整记录。"""
        rec1 = _full_record(patient_id="P1", discharge_date="2024-06-15")
        rec2 = _full_record(patient_id="P1", discharge_date="2024-07-15")
        del rec2["patient_id"]  # rec2 被跳过
        result = RecordEncoder.aggregate_by_patient([rec1, rec2])
        assert len(result) == 1
        assert result[0]["discharge_date"] == "2024-06-15"  # rec1 是唯一有效记录

    def test_preserves_full_record(self) -> None:
        """聚合保留**完整原始字段**（不只是 patient_id + discharge_date）。"""
        rec = _full_record(
            patient_id="P1",
            discharge_date="2024-06-15",
            age=70,
            primary_diagnosis="I50",
            labs={"lab_wbc": 9.0},
            medications=["C01AA05"],
        )
        result = RecordEncoder.aggregate_by_patient([rec])
        assert len(result) == 1
        assert result[0]["age"] == 70
        assert result[0]["primary_diagnosis"] == "I50"
        assert result[0]["labs"] == {"lab_wbc": 9.0}
        assert result[0]["medications"] == ["C01AA05"]


# ---------------------------------------------------------------------------
# split_feature_mask / recombine 工具
# ---------------------------------------------------------------------------


class TestSplitAndRecombine:
    """特征 / mask 拆分与重组。"""

    def test_split_basic(self) -> None:
        enc = RecordEncoder()
        _, vec = enc.encode_record(_full_record())
        feat, mask = enc.split_feature_mask(vec)
        assert feat.shape == (enc.feature_dim,)
        assert mask.shape == (enc.mask_dim,)
        assert np.all((mask == 0.0) | (mask == 1.0))

    def test_split_with_labs_missing(self) -> None:
        enc = RecordEncoder()
        _, vec = enc.encode_record(_full_record(labs={"lab_wbc": 8.0}))
        feat, mask = enc.split_feature_mask(vec)
        assert mask[0] == 0.0
        assert mask[1] == 1.0  # 缺失 → 1

    def test_split_wrong_dim_raises(self) -> None:
        enc = RecordEncoder()
        bad = np.zeros(10, dtype=np.float32)
        with pytest.raises(EncoderError):
            enc.split_feature_mask(bad)

    def test_recombine_round_trip(self) -> None:
        enc = RecordEncoder()
        _, vec = enc.encode_record(_full_record())
        feat, mask = enc.split_feature_mask(vec)
        recombined = enc.recombine(feat, mask)
        np.testing.assert_array_equal(recombined, vec)

    def test_recombine_no_mask_uses_zeros(self) -> None:
        enc = RecordEncoder()
        feat = np.ones(enc.feature_dim, dtype=np.float32)
        recombined = enc.recombine(feat)
        assert recombined.shape == (enc.vec_dim,)
        np.testing.assert_array_equal(
            recombined[enc.feature_dim :],
            np.zeros(enc.mask_dim, dtype=np.float32),
        )

    def test_recombine_wrong_dim_raises(self) -> None:
        enc = RecordEncoder()
        with pytest.raises(EncoderError):
            enc.recombine(np.zeros(10, dtype=np.float32))


# ---------------------------------------------------------------------------
# 端到端：encoder + 索引构建 + 检索
# ---------------------------------------------------------------------------


class TestEndToEndEncoding:
    """encoder 输出的 vec 能直接喂入 BruteForceIndex（不走 scaler）。"""

    def test_bruteforce_search_after_encode(self) -> None:
        from src.core.bruteforce import BruteForceIndex
        from src.core.metrics import Metric

        enc = RecordEncoder()
        # 构造 5 条病历：第 1 条是 query 的相似版
        records = [
            _full_record(patient_id=f"EXAMPLE_{i:06d}", age=60 + i,
                         primary_diagnosis="I10",
                         labs={"lab_wbc": 6.0 + 0.1 * i, "lab_hgb": 130.0,
                               "lab_glu": 5.5, "lab_crea": 75.0,
                               "lab_plt": 220.0, "lab_rbc": 4.5,
                               "lab_lymph_pct": 28.0, "lab_neut_pct": 60.0},
                         medications=["A10BA02"])
            for i in range(5)
        ]
        # 1 条查询病历（与 EXAMPLE_000002 最相似：年龄接近 + 诊断相同）
        query_rec = _full_record(
            patient_id="QUERY_001",
            age=62, primary_diagnosis="I10",
            labs={"lab_wbc": 6.2, "lab_hgb": 131.0, "lab_glu": 5.6,
                  "lab_crea": 76.0, "lab_plt": 221.0, "lab_rbc": 4.55,
                  "lab_lymph_pct": 29.0, "lab_neut_pct": 59.0},
            medications=["A10BA02"],
        )

        # 编码
        idx_list, mat = enc.encode_records(records)
        _, query_vec = enc.encode_record(query_rec)

        # 建索引
        index = BruteForceIndex(dim=enc.vec_dim, metric=Metric.EUCLIDEAN)
        index.madd(mat, idx_list)
        index.build()

        # 检索
        results = index.search(query_vec, k=3)
        assert len(results) == 3
        # 第一个返回的是病案号（str）+ 距离
        for pid, dist in results:
            assert isinstance(pid, str)
            assert isinstance(dist, float)
            assert dist >= 0


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
