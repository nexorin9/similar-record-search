"""ICD10Codebook / ATCCodebook 单测（task 22）。

覆盖范围
--------

- ``chapter_index``：合法编码 → 0..25；未知编码（None / 空 / 非字母 / 非 A-Z）→ ``None``
- ``encode_one``：单编码 → dim 维 one-hot；未知 → 全 0
- ``encode_many``：多值按位 OR（取并集）；重复章节不累加
- ``dim``：**不随输入数据变化**（固定 26 / 14）
- 自定义 ``letters`` / ``categories`` 参数生效
- 构造期校验：letters / categories 非法字符 → 抛错
- ``ATCCodebook`` 的 ``max_meds`` 截取前 N 个
- ``ATCCodebook`` 拒绝 I/O/W/X/Y 等 ATC 标准外的字母
- encoder 集成：``RecordEncoder`` 默认实例指向 ``DEFAULT_*_CODEBOOK``
- codebook → encoder 端到端：未知编码不抛错，维度稳定
"""

from __future__ import annotations

import numpy as np
import pytest

from src.features.codebook import (
    ATCCodebook,
    DEFAULT_ATC_CATEGORIES,
    DEFAULT_ATC_CODEBOOK,
    DEFAULT_ATC_MAX_MEDS,
    DEFAULT_ICD10_CHAPTER_LETTERS,
    DEFAULT_ICD10_CODEBOOK,
    ICD10Codebook,
)
from src.features.encoder import RecordEncoder
from src.features.schema import (
    ATC_CATEGORY_FIELDS,
    ICD10_CHAPTER_FIELDS,
)


# ---------------------------------------------------------------------------
# ICD10Codebook
# ---------------------------------------------------------------------------


class TestICD10ChapterIndex:
    """``chapter_index`` 提取 ICD-10 章节字母索引。"""

    def test_letter_extraction(self) -> None:
        cb = ICD10Codebook()
        assert cb.chapter_index("I10") == 8           # I → ord('I') - ord('A') = 8
        assert cb.chapter_index("Z99.0") == 25        # Z → 25
        assert cb.chapter_index("A00") == 0           # A → 0
        assert cb.chapter_index("U07.1") == 20        # U 章节保留为应急码

    def test_case_insensitive(self) -> None:
        cb = ICD10Codebook()
        assert cb.chapter_index("i10") == 8
        assert cb.chapter_index("j18.9") == 9
        assert cb.chapter_index("  z00.0 ") == 25

    def test_known_subtype_codes(self) -> None:
        """常见 ICD-10 编码 → 章节。"""
        cb = ICD10Codebook()
        # 高血压 I10 → 循环系统 I
        assert cb.chapter_index("I10") == 8
        # 糖尿病 E11.9 → 内分泌 E
        assert cb.chapter_index("E11.9") == 4
        # 肺炎 J18.9 → 呼吸系统 J
        assert cb.chapter_index("J18.9") == 9
        # 肿瘤 C50 → 肿瘤 C
        assert cb.chapter_index("C50.901") == 2

    def test_invalid_inputs_return_none(self) -> None:
        cb = ICD10Codebook()
        assert cb.chapter_index(None) is None
        assert cb.chapter_index("") is None
        assert cb.chapter_index("   ") is None
        assert cb.chapter_index(12345) is None
        assert cb.chapter_index([]) is None
        assert cb.chapter_index("@invalid") is None
        assert cb.chapter_index("12345") is None

    def test_custom_letters_subset(self) -> None:
        """自定义 letters 缩短时，dim 同步缩小。"""
        cb = ICD10Codebook(letters="ABCDE")
        assert cb.dim == 5
        assert cb.chapter_index("A00") == 0
        assert cb.chapter_index("E00") == 4
        # F 不在自定义 letters → None
        assert cb.chapter_index("F00") is None

    def test_lowercase_letters_rejected(self) -> None:
        """letters 必须是大写字母。"""
        with pytest.raises(ValueError):
            ICD10Codebook(letters="abc")
        with pytest.raises(ValueError):
            ICD10Codebook(letters="A,B")

    def test_empty_letters_rejected(self) -> None:
        with pytest.raises(ValueError):
            ICD10Codebook(letters="")

    def test_duplicate_letters_rejected(self) -> None:
        with pytest.raises(ValueError):
            ICD10Codebook(letters="AABC")


class TestICD10EncodeOne:
    """``encode_one`` 单编码 → one-hot。"""

    def test_valid_code(self) -> None:
        cb = ICD10Codebook()
        vec = cb.encode_one("I10")
        assert vec == [0] * 8 + [1] + [0] * 17
        assert sum(vec) == 1

    def test_unknown_code_zero_vector(self) -> None:
        """未知编码 → 全 0（**不抛错**）。"""
        cb = ICD10Codebook()
        assert cb.encode_one("@bad") == [0] * 26
        assert cb.encode_one("") == [0] * 26
        assert cb.encode_one(None) == [0] * 26
        assert cb.encode_one(12345) == [0] * 26

    def test_one_hot_dim_stable(self) -> None:
        """``len(one-hot) == dim``，与输入数据无关。"""
        cb = ICD10Codebook()
        assert len(cb.encode_one("I10")) == 26
        assert len(cb.encode_one("Z99")) == 26
        assert len(cb.encode_one("")) == 26
        assert len(cb.encode_one("XYZ")) == 26


class TestICD10EncodeMany:
    """``encode_many`` 多编码 → 按位 OR（取并集）。"""

    def test_single_code(self) -> None:
        cb = ICD10Codebook()
        assert cb.encode_many(["I10"]) == cb.encode_one("I10")

    def test_multi_value_union(self) -> None:
        """多个不同章节 → 各自位置为 1。"""
        cb = ICD10Codebook()
        vec = cb.encode_many(["I10", "E11", "J18"])
        assert vec[cb.chapter_index("I10")] == 1
        assert vec[cb.chapter_index("E11")] == 1
        assert vec[cb.chapter_index("J18")] == 1
        assert sum(vec) == 3

    def test_same_chapter_idempotent(self) -> None:
        """重复章节 → 仍为 1（不累加）。"""
        cb = ICD10Codebook()
        vec = cb.encode_many(["I10", "I20", "I25"])
        assert vec[cb.chapter_index("I10")] == 1
        assert sum(vec) == 1

    def test_unknown_codes_skipped(self) -> None:
        """未知编码静默跳过，不影响其他编码。"""
        cb = ICD10Codebook()
        vec = cb.encode_many(["I10", "@bad", "E11", ""])
        assert vec[cb.chapter_index("I10")] == 1
        assert vec[cb.chapter_index("E11")] == 1
        assert sum(vec) == 2

    def test_all_unknown_zero_vector(self) -> None:
        """所有编码都未知 → 全 0。"""
        cb = ICD10Codebook()
        vec = cb.encode_many(["", "  ", "@bad", "12345"])
        assert vec == [0] * 26

    def test_empty_iterable(self) -> None:
        cb = ICD10Codebook()
        assert cb.encode_many([]) == [0] * 26

    def test_dimension_stability(self) -> None:
        """多值合并后维度仍 == ``dim``（不随数据变化）。"""
        cb = ICD10Codebook()
        vec_a = cb.encode_many(["A00"])
        vec_b = cb.encode_many(["I10", "E11", "Z99", "J18", "C50"])
        vec_c = cb.encode_many([])
        assert len(vec_a) == cb.dim == 26
        assert len(vec_b) == cb.dim == 26
        assert len(vec_c) == cb.dim == 26


class TestICD10Integration:
    """``ICD10Codebook`` 与 :class:`FeatureSchema` 维度对齐。"""

    def test_default_dim_matches_schema(self) -> None:
        """默认 ICD10Codebook.dim == 26 = ``len(ICD10_CHAPTER_FIELDS)``。"""
        assert DEFAULT_ICD10_CODEBOOK.dim == 26
        assert DEFAULT_ICD10_CODEBOOK.dim == len(ICD10_CHAPTER_FIELDS)

    def test_default_letters(self) -> None:
        assert DEFAULT_ICD10_CODEBOOK.letters == DEFAULT_ICD10_CHAPTER_LETTERS
        assert DEFAULT_ICD10_CODEBOOK.letters == "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


# ---------------------------------------------------------------------------
# ATCCodebook
# ---------------------------------------------------------------------------


class TestATCCategoryIndex:
    """``category_index`` 提取 ATC 一级类目字母索引。"""

    def test_valid_categories(self) -> None:
        cb = ATCCodebook()
        assert cb.category_index("A10BA02") == 0   # A 消化道
        assert cb.category_index("C09AA02") == 2   # C 心血管
        assert cb.category_index("J01CA04") == 7   # J 抗感染
        assert cb.category_index("R05") == 12      # R 呼吸
        assert cb.category_index("V03AB") == 13    # V 其他

    def test_case_insensitive(self) -> None:
        cb = ATCCodebook()
        assert cb.category_index("a10ba02") == 0
        assert cb.category_index("c09aa02") == 2

    def test_invalid_letters_excluded(self) -> None:
        """I / O / W / X / Y 不在 ATC 14 类白名单 → None。"""
        cb = ATCCodebook()
        for invalid in ("I", "I10AB", "O05", "W01", "X01", "Y02"):
            assert cb.category_index(invalid) is None

    def test_unknown_inputs_return_none(self) -> None:
        cb = ATCCodebook()
        assert cb.category_index(None) is None
        assert cb.category_index("") is None
        assert cb.category_index("   ") is None
        assert cb.category_index(12345) is None
        assert cb.category_index("@bad") is None

    def test_custom_categories(self) -> None:
        """自定义 categories（子集）后，dim 同步缩小。"""
        cb = ATCCodebook(categories=("A", "B", "C"))
        assert cb.dim == 3
        assert cb.category_index("A01") == 0
        assert cb.category_index("B02") == 1
        assert cb.category_index("D03") is None  # D 不在自定义子集

    def test_invalid_categories_rejected(self) -> None:
        """categories 必须是大写单字母。"""
        with pytest.raises(ValueError):
            ATCCodebook(categories=("A", "b", "C"))
        with pytest.raises(ValueError):
            ATCCodebook(categories=("AB", "CD"))
        with pytest.raises(ValueError):
            ATCCodebook(categories=("A", "A", "B"))  # 重复

    def test_non_tuple_categories_rejected(self) -> None:
        """categories 必须是 tuple（保持 frozen 不变性）。"""
        with pytest.raises(TypeError):
            ATCCodebook(categories=["A", "B", "C"])

    def test_invalid_max_meds_rejected(self) -> None:
        with pytest.raises(ValueError):
            ATCCodebook(max_meds=0)
        with pytest.raises(ValueError):
            ATCCodebook(max_meds=-1)


class TestATCEncodeMany:
    """``encode_many`` 多用药 → multi-hot（前 max_meds 个）。"""

    def test_single_med(self) -> None:
        cb = ATCCodebook()
        vec = cb.encode_many(["A10BA02"])
        assert vec[0] == 1
        assert sum(vec) == 1

    def test_multi_med_different_categories(self) -> None:
        """多个不同类目 → 各自位置为 1。"""
        cb = ATCCodebook()
        vec = cb.encode_many(["A10BA02", "C09AA02", "J01CA04"])
        # A=0, C=2, J=7
        assert vec[0] == 1
        assert vec[2] == 1
        assert vec[7] == 1
        assert sum(vec) == 3

    def test_same_category_idempotent(self) -> None:
        """同一类目多次出现 → 仍为 1（不累加）。"""
        cb = ATCCodebook()
        vec = cb.encode_many(["A10BA02", "A02BC01", "A11CC01"])
        assert vec[0] == 1
        assert sum(vec) == 1

    def test_max_meds_truncation(self) -> None:
        """超过 max_meds 的用药被截断。"""
        cb = ATCCodebook(max_meds=3)
        # 5 个不同类目：只取前 3 个
        vec = cb.encode_many(["A01", "B02", "C03", "D04", "E05"])
        # A=0, B=1, C=2, D=3, E=4
        assert vec[0] == 1
        assert vec[1] == 1
        assert vec[2] == 1
        assert vec[3] == 0  # 被截断
        assert vec[4] == 0  # 被截断
        assert sum(vec) == 3

    def test_unknown_codes_skipped(self) -> None:
        """未知类目静默跳过，不耗 max_meds 配额。"""
        cb = ATCCodebook()
        vec = cb.encode_many(["A01", "W99", "I10", "C03"])
        # I/O/W/X/Y 全部视为未知 → 跳过
        assert vec[0] == 1  # A
        assert vec[2] == 1  # C
        assert sum(vec) == 2

    def test_all_unknown_zero_vector(self) -> None:
        cb = ATCCodebook()
        vec = cb.encode_many(["", "W99", "I10", "O05"])
        assert vec == [0] * 14

    def test_empty_iterable(self) -> None:
        cb = ATCCodebook()
        assert cb.encode_many([]) == [0] * 14

    def test_default_max_meds_is_5(self) -> None:
        """默认 max_meds == 5（与 spec.md 用药字段对齐）。"""
        assert DEFAULT_ATC_CODEBOOK.max_meds == DEFAULT_ATC_MAX_MEDS == 5
        # 编码 10 个不同类目：实际 multi-hot 只有前 5 个
        vec = DEFAULT_ATC_CODEBOOK.encode_many(
            ["A01", "B02", "C03", "D04", "E05", "G06", "H07", "J08", "L09", "M10"]
        )
        # 14 维中前 5 个字母（A/B/C/D/E → 索引 0..4）置 1
        for i in range(5):
            assert vec[i] == 1
        for i in range(5, 14):
            assert vec[i] == 0
        assert sum(vec) == 5


class TestATCIntegration:
    """``ATCCodebook`` 与 :class:`FeatureSchema` 维度对齐。"""

    def test_default_dim_matches_schema(self) -> None:
        """默认 ATCCodebook.dim == 14 = ``len(ATC_CATEGORY_FIELDS)``。"""
        assert DEFAULT_ATC_CODEBOOK.dim == 14
        assert DEFAULT_ATC_CODEBOOK.dim == len(ATC_CATEGORY_FIELDS)

    def test_default_categories(self) -> None:
        assert DEFAULT_ATC_CODEBOOK.categories == DEFAULT_ATC_CATEGORIES


# ---------------------------------------------------------------------------
# RecordEncoder 集成（task 22 的侧效：encoder 接入 codebook）
# ---------------------------------------------------------------------------


def _full_record(**overrides) -> dict:
    """构造测试用完整病历；可通过 ``overrides`` 覆盖。"""
    base = {
        "patient_id": "EXAMPLE_000001",
        "discharge_date": "2024-03-15",
        "primary_diagnosis": "I10",
        "other_diagnoses": "E11.9;J18.9",
        "age": 65,
        "gender": "M",
        "labs": {
            "lab_wbc": 7.2, "lab_hgb": 130.0, "lab_glu": 5.8, "lab_crea": 80.0,
            "lab_plt": 230.0, "lab_rbc": 4.6, "lab_lymph_pct": 30.0,
            "lab_neut_pct": 58.0,
        },
        "medications": ["A10BA02", "C09AA02", "J01CA04"],
    }
    base.update(overrides)
    return base


class TestEncoderWiringCodebook:
    """验证 :class:`RecordEncoder` 接入 codebook 后行为正确。"""

    def test_default_uses_global_codebook(self) -> None:
        """默认 encoder 的 codebook 字段指向全局默认实例。"""
        enc = RecordEncoder()
        assert enc.icd10_codebook is DEFAULT_ICD10_CODEBOOK
        assert enc.atc_codebook is DEFAULT_ATC_CODEBOOK

    def test_custom_codebook(self) -> None:
        """自定义 codebook 替换默认。"""
        custom_icd = ICD10Codebook(letters="ABCDE")
        custom_atc = ATCCodebook(categories=("A", "B", "C"), max_meds=2)
        enc = RecordEncoder(icd10_codebook=custom_icd, atc_codebook=custom_atc)
        assert enc.icd10_codebook is custom_icd
        assert enc.atc_codebook is custom_atc

    def test_icd_one_hot_via_codebook(self) -> None:
        """主诊 + 其他诊断 → codebook 章节 OR 结果与原行为一致。"""
        enc = RecordEncoder()
        _, vec = enc.encode_record(_full_record(
            primary_diagnosis="I10",
            other_diagnoses="E11.9;J18.9",
        ))
        # 26 维 ICD-10 段：I/E/J 三个章节为 1
        icd_slice = vec[3 : 3 + len(ICD10_CHAPTER_FIELDS)]
        assert icd_slice[ord("I") - ord("A")] == 1.0
        assert icd_slice[ord("E") - ord("A")] == 1.0
        assert icd_slice[ord("J") - ord("A")] == 1.0
        assert icd_slice.sum() == 3.0

    def test_atc_multi_hot_via_codebook(self) -> None:
        """用药 → codebook multi-hot 结果与原行为一致。"""
        enc = RecordEncoder()
        _, vec = enc.encode_record(_full_record(
            medications=["A10BA02", "C09AA02", "J01CA04"],
        ))
        atc_start = 3 + len(ICD10_CHAPTER_FIELDS) + 8  # 37
        for i, name in enumerate(ATC_CATEGORY_FIELDS):
            cat = name.split("_")[1]
            if cat in ("A", "C", "J"):
                assert vec[atc_start + i] == 1.0
            else:
                assert vec[atc_start + i] == 0.0

    def test_unknown_icd_via_codebook_does_not_raise(self) -> None:
        """通过 codebook 走「未知编码」路径 → 不抛错，one-hot 全 0。"""
        enc = RecordEncoder()
        _, vec = enc.encode_record(_full_record(
            primary_diagnosis="@bad",
            other_diagnoses="",
        ))
        icd_slice = vec[3 : 3 + len(ICD10_CHAPTER_FIELDS)]
        assert icd_slice.sum() == 0.0

    def test_unknown_atc_via_codebook_does_not_raise(self) -> None:
        """通过 codebook 走「未知类目」路径 → 不抛错。"""
        enc = RecordEncoder()
        _, vec = enc.encode_record(_full_record(medications=["W99", "I10"]))
        atc_start = 3 + len(ICD10_CHAPTER_FIELDS) + 8
        atc_slice = vec[atc_start : atc_start + 14]
        assert atc_slice.sum() == 0.0

    def test_drop_unknown_false_raises(self) -> None:
        """``drop_unknown_icd=False`` 时未知编码抛 EncoderError。"""
        enc = RecordEncoder(drop_unknown_icd=False)
        with pytest.raises(Exception):  # EncoderError
            enc.encode_record(_full_record(
                primary_diagnosis="@bad",
                other_diagnoses="",
            ))

    def test_dimension_stable_across_inputs(self) -> None:
        """多变体输入 → 输出维度恒为 ``vec_dim``（含 mask）。"""
        enc = RecordEncoder()
        records = [
            _full_record(primary_diagnosis="I10"),
            _full_record(primary_diagnosis="Z99"),
            _full_record(primary_diagnosis=""),
            _full_record(primary_diagnosis="@bad", other_diagnoses=""),
            _full_record(medications=list("ABCDEFGHIJKLMNOP")),  # 16 个
            _full_record(medications=[]),
            _full_record(medications=["W99", "X01"]),  # 全部未知
        ]
        for rec in records:
            _, vec = enc.encode_record(rec)
            assert vec.shape == (enc.vec_dim,), (
                f"vec_dim 漂移：{vec.shape} vs {enc.vec_dim}"
            )
            assert vec.dtype == np.float32


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
