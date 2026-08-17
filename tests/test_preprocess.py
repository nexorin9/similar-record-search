"""Task 21 · preprocess_query 单测。

覆盖：

- **缺失值填充正确**：
  - 缺失字段抛 :class:`DimensionMismatchError` 携带 missing_fields 列表
  - labs 部分缺失 → mask 对应位 = 1，其余 = 0
  - labs 全缺失 → mask 全 1
  - labs 全存在 → mask 全 0

- **维度不一致抛错**：
  - 输入 dict 不是 dict 类型 → DimensionMismatchError
  - 编码后 vec 维度与期望不一致 → DimensionMismatchError
    （通过 mock encoder 制造）

- **mask 位维度贡献可单独计算**：
  - preprocess_query_return_split 返回 ``(feature_z, mask)``
  - 合并回原 vec 与 preprocess_query 输出字节级一致
  - mask 单独计算 ``feature_z * mask`` 距离贡献，可解释

- **mask 构造工具**：
  - build_mask_from_features 与 encode_record mask 字节级一致
"""

from __future__ import annotations

import numpy as np
import pytest

from src.core.ann_index import DimensionMismatchError
from src.features.encoder import (
    REQUIRED_RAW_FIELDS,
    EncoderError,
    RecordEncoder,
    SchemaFieldError,
)
from src.features.normalize import StandardScaler
from src.features.preprocess import (
    build_mask_from_features,
    preprocess_query,
    preprocess_query_return_split,
    validate_required_fields,
)
from src.features.schema import (
    ALL_FIELDS,
    DEFAULT_SCHEMA,
    LAB_FIELDS,
    TOTAL_DIM,
)


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------


def _complete_record(patient_id: str = "EXAMPLE_000001") -> dict:
    """完整字段病历（lab 全存在）。"""
    return {
        "patient_id": patient_id,
        "discharge_date": "2024-03-15",
        "primary_diagnosis": "I10",
        "other_diagnoses": "I20;J18",
        "age": 65,
        "gender": "M",
        "labs": {
            "lab_wbc": 7.5,
            "lab_hgb": 130.0,
            "lab_glu": 5.5,
            "lab_crea": 80.0,
            "lab_plt": 220.0,
            "lab_rbc": 4.5,
            "lab_lymph_pct": 28.0,
            "lab_neut_pct": 60.0,
        },
        "medications": ["A02BC02", "C09AA02"],
    }


def _fitted_scaler() -> StandardScaler:
    """fit 一个 dummy scaler（51 维，默认 schema）。"""
    rng = np.random.default_rng(42)
    X = rng.standard_normal((50, TOTAL_DIM)).astype(np.float32)
    return StandardScaler().fit(X)


# ---------------------------------------------------------------------------
# 测试：缺失值填充正确
# ---------------------------------------------------------------------------


def test_validate_required_fields_returns_empty_for_complete_record():
    raw = _complete_record()
    missing = validate_required_fields(raw, schema=DEFAULT_SCHEMA)
    assert missing == []


def test_validate_required_fields_lists_missing_fields_in_schema_order():
    raw = _complete_record()
    del raw["age"]
    del raw["primary_diagnosis"]
    missing = validate_required_fields(raw, schema=DEFAULT_SCHEMA)
    # 缺失字段按 REQUIRED_RAW_FIELDS 顺序返回（patient_id / discharge_date /
    # primary_diagnosis / age / gender）
    assert "age" in missing
    assert "primary_diagnosis" in missing
    # 仍存在的字段
    assert "patient_id" not in missing
    assert "gender" not in missing


def test_validate_required_fields_treats_none_as_missing():
    raw = _complete_record()
    raw["age"] = None
    missing = validate_required_fields(raw, schema=DEFAULT_SCHEMA)
    assert "age" in missing


def test_validate_required_fields_treats_empty_string_as_missing():
    raw = _complete_record()
    raw["gender"] = ""
    missing = validate_required_fields(raw, schema=DEFAULT_SCHEMA)
    # gender = "" 被判缺失
    assert "gender" in missing


def test_validate_required_fields_handles_non_dict_input():
    missing = validate_required_fields("not a dict", schema=DEFAULT_SCHEMA)
    # 非 dict 输入视为全字段缺失（=REQUIRED_RAW_FIELDS 数量）
    assert len(missing) == len(REQUIRED_RAW_FIELDS)
    assert missing == list(REQUIRED_RAW_FIELDS)


def test_preprocess_query_raises_dimension_mismatch_on_missing_age():
    raw = _complete_record()
    del raw["age"]
    scaler = _fitted_scaler()
    with pytest.raises(DimensionMismatchError) as exc_info:
        preprocess_query(raw, scaler)
    exc = exc_info.value
    assert exc.expected == TOTAL_DIM
    assert "age" in exc.missing_fields


def test_preprocess_query_raises_dimension_mismatch_on_multiple_missing_fields():
    raw = _complete_record()
    del raw["age"]
    del raw["gender"]  # 同时缺 gender
    scaler = _fitted_scaler()
    with pytest.raises(DimensionMismatchError) as exc_info:
        preprocess_query(raw, scaler)
    exc = exc_info.value
    # missing_fields 应至少包含 age / gender
    for f in ("age", "gender"):
        assert f in exc.missing_fields, f"expected {f} in missing, got {exc.missing_fields}"


def test_preprocess_query_raises_dimension_mismatch_on_non_dict_input():
    scaler = _fitted_scaler()
    with pytest.raises(DimensionMismatchError) as exc_info:
        preprocess_query("not a dict", scaler)
    exc = exc_info.value
    assert exc.expected == TOTAL_DIM
    assert len(exc.missing_fields) == len(REQUIRED_RAW_FIELDS)


def test_preprocess_query_success_returns_correct_shape_and_dtype():
    raw = _complete_record()
    scaler = _fitted_scaler()
    vec = preprocess_query(raw, scaler)
    assert vec.shape == (TOTAL_DIM + 8,)  # 59
    assert vec.dtype == np.float32


def test_preprocess_query_partial_missing_labs_mask():
    raw = _complete_record()
    # 删 3 个 lab 字段
    del raw["labs"]["lab_wbc"]
    del raw["labs"]["lab_glu"]
    del raw["labs"]["lab_crea"]
    scaler = _fitted_scaler()
    vec = preprocess_query(raw, scaler)
    feat_z, mask = preprocess_query_return_split(raw, scaler)
    assert feat_z.shape == (TOTAL_DIM,)
    assert mask.shape == (8,)
    assert mask.dtype == np.float32
    # 缺失的 3 个 lab 对应 mask 位 = 1
    expected_missing = {"lab_wbc", "lab_glu", "lab_crea"}
    for i, name in enumerate(LAB_FIELDS):
        if name in expected_missing:
            assert mask[i] == 1.0, f"{name} 应缺失但 mask={mask[i]}"
        else:
            assert mask[i] == 0.0, f"{name} 应存在但 mask={mask[i]}"
    # 重新拼接后与 vec 字节级一致
    recombined = np.concatenate([feat_z, mask])
    np.testing.assert_array_equal(recombined, vec)


def test_preprocess_query_all_missing_labs_mask_is_all_ones():
    raw = _complete_record()
    raw["labs"] = {}  # 全缺失
    scaler = _fitted_scaler()
    vec = preprocess_query(raw, scaler)
    _, mask = preprocess_query_return_split(raw, scaler)
    assert np.all(mask == 1.0), f"全缺失应 mask 全 1，实际 {mask}"
    assert vec.shape == (TOTAL_DIM + 8,)


def test_preprocess_query_no_missing_labs_mask_is_all_zeros():
    raw = _complete_record()
    raw["labs"] = {k: 1.0 for k in LAB_FIELDS}
    scaler = _fitted_scaler()
    _, mask = preprocess_query_return_split(raw, scaler)
    assert np.all(mask == 0.0), f"全存在应 mask 全 0，实际 {mask}"


def test_preprocess_query_missing_labs_default_to_train_mean():
    """当 lab 全部缺失时，使用 encoder 的 lab_means 填充。

    关键点：preprocess_query 用 ``encoder.lab_means`` 填充缺失值（不是
    scaler.mean_）；scaler 只负责 z-score 标准化。本测试验证：

    1. encoder.lab_means = 训练集 lab 段均值
    2. fit scaler 时其它字段全填 0（lab 段实际值等于 lab_means）
    3. preprocess_query 后，缺失的 lab 段 z-score 结果 ≈ 0
    """
    raw = _complete_record()
    raw["labs"] = {}  # 全部缺失 → 用 encoder.lab_means 填充

    # 训练数据：所有患者都用同一组 lab 值（与 encoder.lab_means 一致）
    X_lab = np.array(
        [
            [7.5, 130.0, 5.5, 80.0, 220.0, 4.5, 28.0, 60.0],
            [6.0, 120.0, 5.0, 90.0, 200.0, 4.0, 30.0, 55.0],
            [8.0, 140.0, 6.0, 70.0, 240.0, 5.0, 26.0, 65.0],
        ],
        dtype=np.float64,
    )
    full_X = np.zeros((3, TOTAL_DIM), dtype=np.float64)
    # lab 段起始索引 = 3 + 26 = 29
    full_X[:, 29:37] = X_lab

    # 让 encoder 的 lab_means = 训练集 lab 段均值
    lab_means = {k: float(X_lab[:, i].mean()) for i, k in enumerate(LAB_FIELDS)}
    encoder = RecordEncoder(lab_means=lab_means)

    scaler = StandardScaler(feature_names=tuple(ALL_FIELDS))
    scaler.fit(full_X.astype(np.float32))

    vec = preprocess_query(raw, scaler, encoder=encoder)
    feat_z = vec[:TOTAL_DIM]
    # lab 段 z-score 后应 ≈ 0（用训练集均值填充缺失值）
    lab_seg = feat_z[29:37]
    np.testing.assert_allclose(lab_seg, np.zeros(8), atol=1e-5)


# ---------------------------------------------------------------------------
# 测试：维度不一致抛错
# ---------------------------------------------------------------------------


def test_preprocess_query_dimension_mismatch_via_bogus_encoder():
    """通过构造一个产出 vec_dim=42 的 encoder，强制触发维度不匹配。"""

    class _BogusEncoder(RecordEncoder):
        @property
        def vec_dim(self) -> int:
            return 42  # 不与 schema total_dim + mask_dim 对齐

        def encode_record(self, record):  # type: ignore[override]
            idx = "EXAMPLE_BOGUS"
            vec = np.zeros(self.vec_dim, dtype=np.float32)
            return idx, vec

        def split_feature_mask(self, vec):  # type: ignore[override]
            # 拆成 (34, 8)，总 42
            return vec[:34], vec[34:]

    raw = _complete_record()
    scaler = _fitted_scaler()
    bogus = _BogusEncoder()
    with pytest.raises(DimensionMismatchError) as exc_info:
        preprocess_query(raw, scaler, encoder=bogus)
    exc = exc_info.value
    # 期望 vec_dim = schema.total_dim + mask_dim = 51 + 8 = 59；实际 = 42
    assert exc.expected == 59
    assert exc.actual == 42


def test_preprocess_query_encoder_type_error_propagates():
    """gender 不是 M/F 时 encode_record 抛 EncoderError，preprocess_query 直接透传。"""
    raw = _complete_record()
    raw["gender"] = "X"  # 非法性别
    scaler = _fitted_scaler()
    with pytest.raises(EncoderError):
        preprocess_query(raw, scaler)


def test_preprocess_query_age_out_of_range_propagates_encoder_error():
    raw = _complete_record()
    raw["age"] = 200  # 越界
    scaler = _fitted_scaler()
    with pytest.raises(EncoderError):
        preprocess_query(raw, scaler)


def test_preprocess_query_unfitted_scaler_raises_scaler_state_error():
    raw = _complete_record()
    scaler = StandardScaler()  # 未 fit
    with pytest.raises(Exception) as exc_info:  # ScalerStateError 或 ValueError
        preprocess_query(raw, scaler)
    # 不强求异常类，但 message 应提及 scaler / fit
    msg = str(exc_info.value).lower()
    assert "fit" in msg or "scaler" in msg


# ---------------------------------------------------------------------------
# 测试：mask 位维度贡献可单独计算
# ---------------------------------------------------------------------------


def test_preprocess_query_return_split_round_trip_equals_full_vec():
    raw = _complete_record()
    del raw["labs"]["lab_wbc"]
    scaler = _fitted_scaler()
    vec_full = preprocess_query(raw, scaler)
    feat_z, mask = preprocess_query_return_split(raw, scaler)
    np.testing.assert_array_equal(np.concatenate([feat_z, mask]), vec_full)


def test_mask_contribution_to_distance_is_separable():
    """对两条 query 分别计算 mask 维度的距离贡献，断言可以独立解释。"""
    raw_a = _complete_record(patient_id="EXAMPLE_A")
    raw_a["labs"] = {}  # 全缺失 → mask 全 1
    raw_b = _complete_record(patient_id="EXAMPLE_B")
    raw_b["labs"] = {k: 5.0 for k in LAB_FIELDS}  # 全存在 → mask 全 0
    scaler = _fitted_scaler()
    vec_a = preprocess_query(raw_a, scaler)
    vec_b = preprocess_query(raw_b, scaler)
    feat_a, mask_a = preprocess_query_return_split(raw_a, scaler)
    feat_b, mask_b = preprocess_query_return_split(raw_b, scaler)
    # Euclidean 距离可分解为 feature 距离 + mask 距离（独立维度）
    full_d = float(np.linalg.norm(vec_a - vec_b))
    feat_d = float(np.linalg.norm(feat_a - feat_b))
    mask_d = float(np.linalg.norm(mask_a - mask_b))
    # 两个维度的平方和开方 == 完整距离（因为 feature 与 mask 段是正交分解）
    recombined = float(np.sqrt(feat_d ** 2 + mask_d ** 2))
    np.testing.assert_allclose(recombined, full_d, rtol=1e-5)
    # mask 维度差异应 ≈ sqrt(8)（mask_a 全 1, mask_b 全 0）
    np.testing.assert_allclose(mask_d, float(np.sqrt(8.0)), rtol=1e-5)


def test_build_mask_from_features_matches_encode_record_mask():
    raw = _complete_record()
    del raw["labs"]["lab_wbc"]
    del raw["labs"]["lab_glu"]
    encoder = RecordEncoder()
    _, vec = encoder.encode_record(raw)
    _, encoder_mask = encoder.split_feature_mask(vec)
    manual_mask = build_mask_from_features(raw, encoder=encoder)
    np.testing.assert_array_equal(manual_mask, encoder_mask)


def test_build_mask_from_features_full_missing():
    raw = _complete_record()
    raw["labs"] = None
    manual_mask = build_mask_from_features(raw)
    assert np.all(manual_mask == 1.0)


def test_build_mask_from_features_no_labs_key():
    raw = _complete_record()
    del raw["labs"]
    manual_mask = build_mask_from_features(raw)
    assert np.all(manual_mask == 1.0)


def test_build_mask_from_features_none_value_treated_as_missing():
    raw = {"labs": {"lab_wbc": None, "lab_hgb": 100.0, "lab_glu": None}}
    mask = build_mask_from_features(raw)
    # 顺序：wbc(1) / hgb(0) / glu(1) / crea(1) / plt(1) / rbc(1) / lymph(1) / neut(1)
    expected = np.array([1, 0, 1, 1, 1, 1, 1, 1], dtype=np.float32)
    np.testing.assert_array_equal(mask, expected)


def test_build_mask_from_features_nan_treated_as_missing():
    raw = {"labs": {"lab_wbc": float("nan"), "lab_hgb": 100.0}}
    mask = build_mask_from_features(raw)
    assert mask[0] == 1.0  # NaN → 缺失
    assert mask[1] == 0.0


# ---------------------------------------------------------------------------
# 测试：DimensionMismatchError 扩展字段（missing_fields）
# ---------------------------------------------------------------------------


def test_dimension_mismatch_error_carries_missing_fields():
    err = DimensionMismatchError(
        expected=51, actual=48, missing_fields=["age", "gender_M", "gender_F"]
    )
    assert err.expected == 51
    assert err.actual == 48
    assert err.missing_fields == ["age", "gender_M", "gender_F"]
    msg = str(err)
    assert "51" in msg
    assert "48" in msg
    assert "age" in msg


def test_dimension_mismatch_error_missing_fields_truncated_in_message():
    """missing_fields > 5 时 message 里只显示前 5 个 + 省略号。"""
    err = DimensionMismatchError(
        expected=51,
        actual=43,
        missing_fields=["f1", "f2", "f3", "f4", "f5", "f6", "f7"],
    )
    msg = str(err)
    assert "..." in msg  # 省略号


def test_dimension_mismatch_error_missing_fields_defaults_to_empty():
    err = DimensionMismatchError(expected=51, actual=42)
    assert err.missing_fields == []


def test_dimension_mismatch_error_backward_compatible_no_missing_fields():
    """旧用法 (expected, actual[, message]) 仍兼容。"""
    err = DimensionMismatchError(expected=51, actual=42, message="legacy msg")
    assert err.expected == 51
    assert err.actual == 42
    assert err.missing_fields == []
    assert "legacy msg" in str(err)


# ---------------------------------------------------------------------------
# 测试：默认值与契约
# ---------------------------------------------------------------------------


def test_preprocess_query_uses_default_schema_when_omitted():
    raw = _complete_record()
    scaler = _fitted_scaler()
    vec = preprocess_query(raw, scaler)  # 不传 schema
    assert vec.shape == (TOTAL_DIM + 8,)


def test_preprocess_query_custom_schema_total_dim_within_range():
    """自定义 schema 总维度必须在 [DIM_MIN, DIM_MAX] 区间内；本测试验证契约生效。"""
    from src.features.schema import FeatureSchema

    # 总维度 30 < DIM_MIN (50) → 抛 DimensionRangeError
    with pytest.raises(Exception) as exc_info:
        FeatureSchema(age_dim=1, gender_dim=2, icd10_dim=13, lab_dim=8, atc_dim=6)
    assert "维度" in str(exc_info.value) or "DimensionRange" in type(exc_info.value).__name__

    # 总维度 60 (合法) → 不抛错
    ok_schema = FeatureSchema(age_dim=1, gender_dim=2, icd10_dim=35, lab_dim=8, atc_dim=14)
    assert ok_schema.total_dim == 60


def test_preprocess_query_dtype_is_contiguous_float32():
    raw = _complete_record()
    scaler = _fitted_scaler()
    vec = preprocess_query(raw, scaler)
    assert vec.dtype == np.float32
    assert vec.flags["C_CONTIGUOUS"]


# ---------------------------------------------------------------------------
# 测试：end-to-end 端到端烟测
# ---------------------------------------------------------------------------


def test_end_to_end_with_real_scaler_fit_on_synthetic_records():
    """100 条合成病历 → fit scaler → preprocess_query 5 条 query → 全部成功。"""
    rng = np.random.default_rng(7)
    enc = RecordEncoder()
    records = []
    for i in range(100):
        rec = {
            "patient_id": f"EXAMPLE_{i:06d}",
            "discharge_date": "2024-01-01",
            "primary_diagnosis": "I10",
            "other_diagnoses": "",
            "age": int(rng.integers(20, 90)),
            "gender": "M" if rng.random() < 0.5 else "F",
            "labs": {k: float(rng.standard_normal() * 5 + 50) for k in LAB_FIELDS},
            "medications": ["A02BC02"],
        }
        records.append(rec)
    idx_list, mat = enc.encode_records(records)
    assert mat.shape == (100, TOTAL_DIM + 8)
    scaler = StandardScaler(feature_names=tuple(ALL_FIELDS)).fit(mat[:, :TOTAL_DIM])

    # 5 条 query：包含完整 + 部分缺失 lab
    for qid in range(5):
        q = dict(records[qid])
        if qid % 2 == 1:
            # 删除 3 个 lab
            for k in ["lab_wbc", "lab_glu", "lab_crea"]:
                del q["labs"][k]
        vec = preprocess_query(q, scaler)
        assert vec.shape == (TOTAL_DIM + 8,)
        assert vec.dtype == np.float32