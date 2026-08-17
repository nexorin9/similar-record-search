"""FeatureSchema 与 StandardScaler 单测。

覆盖范围（对应 task 9）：
- FeatureSchema 总维度区间校验（50–80）
- 字段顺序固定（``ALL_FIELDS``）
- 缺失字段抛 :class:`SchemaFieldError`
- 维度不一致抛 :class:`DimensionRangeError`
- StandardScaler fit / transform / 持久化 round-trip
- MinMaxScaler transform 数值正确性
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.features.normalize import (
    MinMaxScaler,
    ScalerStateError,
    StandardScaler,
)
from src.features.schema import (
    AGE_DIM,
    ALL_FIELDS,
    ATC_DIM,
    DEFAULT_SCHEMA,
    DIM_MAX,
    DIM_MIN,
    GENDER_DIM,
    ICD10_DIM,
    LAB_DIM,
    TOTAL_DIM,
    DimensionRangeError,
    FeatureSchema,
    SchemaFieldError,
    validate_field_dict,
)


# ---------------------------------------------------------------------------
# 模块常量校验（顺序与维度）
# ---------------------------------------------------------------------------


def test_module_dim_constants_are_consistent() -> None:
    """各段维度相加等于总维度。"""
    assert AGE_DIM + GENDER_DIM + ICD10_DIM + LAB_DIM + ATC_DIM == TOTAL_DIM


def test_module_total_dim_in_valid_range() -> None:
    """默认总维度落在 ``[DIM_MIN, DIM_MAX]`` 区间。"""
    assert DIM_MIN <= TOTAL_DIM <= DIM_MAX


def test_module_all_fields_order_is_stable() -> None:
    """``ALL_FIELDS`` 顺序固定；前 1 项是 age，前 3 项含 gender。"""
    assert ALL_FIELDS[0] == "age"
    assert ALL_FIELDS[1:3] == ("gender_M", "gender_F")
    # ICD-10 26 维从 A 到 Z
    assert ALL_FIELDS[3:3 + 26] == tuple(f"icd10_{ch}" for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    # ATC multi-hot 14 维
    assert all(name.startswith("atc_") for name in ALL_FIELDS[3 + 26 + 8:])


def test_default_schema_matches_module_constants() -> None:
    """默认 schema 实例维度与模块常量一致。"""
    assert DEFAULT_SCHEMA.total_dim == TOTAL_DIM
    assert DEFAULT_SCHEMA.age_dim == AGE_DIM
    assert DEFAULT_SCHEMA.gender_dim == GENDER_DIM
    assert DEFAULT_SCHEMA.icd10_dim == ICD10_DIM
    assert DEFAULT_SCHEMA.lab_dim == LAB_DIM
    assert DEFAULT_SCHEMA.atc_dim == ATC_DIM


# ---------------------------------------------------------------------------
# FeatureSchema 实例
# ---------------------------------------------------------------------------


def test_feature_schema_field_names_returns_all_fields() -> None:
    """``field_names`` 与 ``ALL_FIELDS`` 一致。"""
    assert DEFAULT_SCHEMA.field_names == ALL_FIELDS


def test_feature_schema_slices_partition_total_dim() -> None:
    """``slices`` 把总向量切成 5 段且连续无重叠。"""
    slices = DEFAULT_SCHEMA.slices
    assert set(slices.keys()) == {"age", "gender", "icd10", "lab", "atc"}

    starts = [sl.start for sl in slices.values()]
    ends = [sl.stop for sl in slices.values()]
    # 段连续：end_i == start_{i+1}
    for prev_end, next_start in zip(ends[:-1], starts[1:]):
        assert prev_end == next_start, f"段不连续：{prev_end} != {next_start}"
    assert starts[0] == 0
    assert ends[-1] == DEFAULT_SCHEMA.total_dim


def test_feature_schema_assert_field_order_ok() -> None:
    """维度一致的向量断言通过。"""
    vec = np.zeros(DEFAULT_SCHEMA.total_dim, dtype=np.float32)
    DEFAULT_SCHEMA.assert_field_order(vec)


def test_feature_schema_assert_field_order_dim_mismatch() -> None:
    """维度不一致的向量断言抛 :class:`DimensionRangeError`。"""
    vec = np.zeros(DEFAULT_SCHEMA.total_dim + 1, dtype=np.float32)
    with pytest.raises(DimensionRangeError):
        DEFAULT_SCHEMA.assert_field_order(vec)


# ---------------------------------------------------------------------------
# 总维度区间校验
# ---------------------------------------------------------------------------


def test_schema_rejects_total_dim_below_min() -> None:
    """总维度 < DIM_MIN 抛 :class:`DimensionRangeError`。"""
    # 把所有段维度设为 0 → 总维度 0，远低于 DIM_MIN
    with pytest.raises(DimensionRangeError) as ei:
        FeatureSchema(age_dim=0, gender_dim=0, icd10_dim=0, lab_dim=0, atc_dim=0)
    assert ei.value.actual == 0


def test_schema_rejects_total_dim_above_max() -> None:
    """总维度 > DIM_MAX 抛 :class:`DimensionRangeError`。"""
    # 把 icd10 维度拉到远超上限
    with pytest.raises(DimensionRangeError):
        FeatureSchema(age_dim=1, gender_dim=2, icd10_dim=DIM_MAX, lab_dim=8, atc_dim=14)


def test_schema_accepts_dim_at_boundaries() -> None:
    """总维度恰好等于边界值合法。"""
    # 下界：总维度 = DIM_MIN = 50 → atc_dim = 50 - 1 - 2 - 26 - 8 = 13
    s_min = FeatureSchema(age_dim=1, gender_dim=2, icd10_dim=26, lab_dim=8, atc_dim=DIM_MIN - 37)
    assert s_min.total_dim == DIM_MIN

    # 上界：总维度 = DIM_MAX = 80 → icd10_dim = 80 - 1 - 2 - 8 - 14 = 55
    s_max = FeatureSchema(age_dim=1, gender_dim=2, icd10_dim=DIM_MAX - 25, lab_dim=8, atc_dim=14)
    assert s_max.total_dim == DIM_MAX


def test_schema_rejects_negative_segment_dim() -> None:
    """任一段维度为负抛 :class:`ValueError`。"""
    with pytest.raises(ValueError):
        FeatureSchema(age_dim=-1, gender_dim=2, icd10_dim=26, lab_dim=8, atc_dim=14)


# ---------------------------------------------------------------------------
# validate_field_dict
# ---------------------------------------------------------------------------


def test_validate_field_dict_all_present() -> None:
    """完整字段不抛错。"""
    record = {f: 0.0 for f in ALL_FIELDS}
    validate_field_dict(record)  # 不抛


def test_validate_field_dict_missing_fields() -> None:
    """缺失字段抛 :class:`SchemaFieldError` 并附带 ``missing`` 列表。"""
    record = {f: 0.0 for f in ALL_FIELDS}
    del record["age"]
    del record["lab_wbc"]
    with pytest.raises(SchemaFieldError) as ei:
        validate_field_dict(record)
    assert "age" in ei.value.missing
    assert "lab_wbc" in ei.value.missing


def test_validate_field_dict_missing_all() -> None:
    """完全空 dict 时所有字段都进入 ``missing``。"""
    with pytest.raises(SchemaFieldError) as ei:
        validate_field_dict({})
    assert sorted(ei.value.missing) == sorted(ALL_FIELDS)


def test_schema_field_error_inherits_keyerror() -> None:
    """:class:`SchemaFieldError` 继承 :class:`KeyError`（缺失字段语义）。"""
    err = SchemaFieldError("test", missing=["age"])
    assert isinstance(err, KeyError)
    assert err.field is None
    assert err.missing == ["age"]


# ---------------------------------------------------------------------------
# StandardScaler
# ---------------------------------------------------------------------------


def test_standard_scaler_unfitted_transform_raises() -> None:
    """未 fit 时 transform 抛 :class:`ScalerStateError`。"""
    scaler = StandardScaler()
    with pytest.raises(ScalerStateError):
        scaler.transform(np.zeros(TOTAL_DIM, dtype=np.float32))


def test_standard_scaler_fit_zero_mean_unit_std() -> None:
    """已知均值与标准差的数据 fit 后 transform 应得到 z-score。"""
    # 第 0 维：均值 10，方差 4（std=2）；第 1 维：均值 0，方差 1
    X = np.array(
        [[8.0, -2.0], [10.0, -1.0], [12.0, 0.0], [10.0, 1.0], [10.0, 2.0]],
        dtype=np.float32,
    )
    scaler = StandardScaler().fit(X)
    assert scaler.fitted is True
    assert scaler.mean_.shape == (2,)
    assert scaler.std_.shape == (2,)

    out = scaler.transform(X)
    assert out.shape == X.shape
    # 列均值 ≈ 0，列标准差 ≈ 1
    np.testing.assert_allclose(out.mean(axis=0), [0.0, 0.0], atol=1e-5)
    np.testing.assert_allclose(out.std(axis=0), [1.0, 1.0], atol=1e-5)


def test_standard_scaler_zero_std_protected() -> None:
    """零方差维度（常数列）不再除零。"""
    X = np.array(
        [[1.0, 5.0], [1.0, 5.0], [1.0, 5.0]],
        dtype=np.float32,
    )
    scaler = StandardScaler().fit(X)
    # 第 1 维是常数列，std 应被替换为 1.0
    assert scaler.std_[1] == 1.0
    out = scaler.transform(X)
    # 常数列 transform 后应等于 0（x-mean）
    np.testing.assert_allclose(out[:, 1], [0.0, 0.0, 0.0], atol=1e-5)


def test_standard_scaler_transform_1d() -> None:
    """1D 输入 transform 后形状保留。"""
    X = np.array([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]], dtype=np.float32)
    scaler = StandardScaler().fit(X)
    single = np.array([2.0, 3.0], dtype=np.float32)
    out = scaler.transform(single)
    assert out.ndim == 1
    assert out.shape == (2,)


def test_standard_scaler_dimension_mismatch_raises() -> None:
    """transform 维度不匹配抛 :class:`DimensionRangeError`。"""
    X = np.zeros((10, TOTAL_DIM), dtype=np.float32)
    scaler = StandardScaler().fit(X)
    with pytest.raises(DimensionRangeError):
        scaler.transform(np.zeros(TOTAL_DIM + 1, dtype=np.float32))


def test_standard_scaler_empty_matrix_fit_raises() -> None:
    """空矩阵 fit 抛 :class:`ScalerStateError`。"""
    scaler = StandardScaler()
    with pytest.raises(ScalerStateError):
        scaler.fit(np.zeros((0, TOTAL_DIM), dtype=np.float32))


def test_standard_scaler_inverse_transform_round_trip() -> None:
    """inverse_transform 与 transform 互为反函数。"""
    X = np.random.RandomState(42).randn(50, TOTAL_DIM).astype(np.float32) * 5 + 3
    scaler = StandardScaler().fit(X)
    out = scaler.transform(X)
    recovered = scaler.inverse_transform(out)
    np.testing.assert_allclose(recovered, X, atol=1e-4)


def test_standard_scaler_persistence_round_trip(tmp_path: Path) -> None:
    """save → load 状态一致；reload 后 transform 数值一致。"""
    X = np.random.RandomState(0).randn(20, TOTAL_DIM).astype(np.float32) * 4 + 1
    scaler = StandardScaler().fit(X)

    out_path = tmp_path / "test_norm.json"
    scaler.save(out_path)
    assert out_path.exists()

    # 文件内容合法 JSON
    data = json.loads(out_path.read_text(encoding="utf-8"))
    assert data["version"] == 1
    assert data["dim"] == TOTAL_DIM
    assert len(data["mean"]) == TOTAL_DIM

    loaded = StandardScaler.load(out_path)
    assert loaded.fitted is True
    np.testing.assert_allclose(loaded.mean_, scaler.mean_, atol=1e-6)
    np.testing.assert_allclose(loaded.std_, scaler.std_, atol=1e-6)

    # 重新 transform 同输入结果一致
    out_orig = scaler.transform(X)
    out_loaded = loaded.transform(X)
    np.testing.assert_allclose(out_orig, out_loaded, atol=1e-5)


def test_standard_scaler_load_missing_file_raises(tmp_path: Path) -> None:
    """load 不存在的文件抛 :class:`ScalerStateError`。"""
    with pytest.raises(ScalerStateError):
        StandardScaler.load(tmp_path / "nope.json")


def test_standard_scaler_load_corrupted_json_raises(tmp_path: Path) -> None:
    """load 损坏的 JSON 抛 :class:`ScalerStateError`。"""
    p = tmp_path / "bad.json"
    p.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ScalerStateError):
        StandardScaler.load(p)


def test_standard_scaler_load_version_mismatch_raises(tmp_path: Path) -> None:
    """load 不兼容版本抛 :class:`ScalerStateError`。"""
    p = tmp_path / "v99.json"
    p.write_text(
        json.dumps({"version": 99, "dim": TOTAL_DIM, "mean": [0] * TOTAL_DIM,
                    "std": [1] * TOTAL_DIM, "min": [0] * TOTAL_DIM, "max": [1] * TOTAL_DIM}),
        encoding="utf-8",
    )
    with pytest.raises(ScalerStateError):
        StandardScaler.load(p)


def test_standard_scaler_load_dim_mismatch_raises(tmp_path: Path) -> None:
    """load 维度与 schema 不一致抛 :class:`DimensionRangeError`。"""
    p = tmp_path / "wrong_dim.json"
    p.write_text(
        json.dumps({"version": 1, "dim": TOTAL_DIM + 1, "mean": [0] * (TOTAL_DIM + 1),
                    "std": [1] * (TOTAL_DIM + 1), "min": [0] * (TOTAL_DIM + 1),
                    "max": [1] * (TOTAL_DIM + 1)}),
        encoding="utf-8",
    )
    with pytest.raises(DimensionRangeError):
        StandardScaler.load(p)


def test_standard_scaler_unfitted_save_raises(tmp_path: Path) -> None:
    """未 fit 的 scaler save 抛 :class:`ScalerStateError`。"""
    with pytest.raises(ScalerStateError):
        StandardScaler().save(tmp_path / "unfitted.json")


# ---------------------------------------------------------------------------
# MinMaxScaler
# ---------------------------------------------------------------------------


def test_minmax_scaler_basic() -> None:
    """min-max 把数据缩放到 [0, 1]。"""
    X = np.array([[0.0, 10.0], [5.0, 20.0], [10.0, 30.0]], dtype=np.float32)
    scaler = MinMaxScaler().fit(X)
    out = scaler.transform(X)
    np.testing.assert_allclose(out.min(axis=0), [0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(out.max(axis=0), [1.0, 1.0], atol=1e-6)


def test_minmax_scaler_unfitted_transform_raises() -> None:
    """未 fit 的 MinMaxScaler transform 抛错。"""
    with pytest.raises(ScalerStateError):
        MinMaxScaler().transform(np.zeros(TOTAL_DIM, dtype=np.float32))


# ---------------------------------------------------------------------------
# Schema × Scaler 联调（端到端烟测）
# ---------------------------------------------------------------------------


def test_schema_and_scaler_end_to_end() -> None:
    """验证 schema 的总维度与 scaler 的输入维度契约一致。"""
    # 构造一个 shape = (n, TOTAL_DIM) 的随机矩阵
    rng = np.random.RandomState(7)
    X = rng.randn(30, TOTAL_DIM).astype(np.float32)
    scaler = StandardScaler().fit(X)
    out = scaler.transform(X)
    assert out.shape == (30, TOTAL_DIM)
    # 用 schema 校验输出维度
    DEFAULT_SCHEMA.assert_field_order(out)


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))