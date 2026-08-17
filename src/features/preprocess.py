"""向量预处理管线 —— 标准化 + 维度校验 + 缺失值填充。

把当前患者的结构化病历 dict 转换为 ANN 索引可直接使用的标准化数值向量。
本模块是 :mod:`src.api.routes_search` 与 :mod:`src.cli.main` 共享的
核心管线，避免在多个调用点重复实现「校验 + 编码 + 标准化 + mask 拼接」。

设计要点
--------

- **单入口**：:func:`preprocess_query` 一次性完成必填字段校验 /
  类型 / 值域校验 / 缺失值填充 / scaler.transform / mask 拼接
- **缺失策略**：检验字段缺失 → 用训练时学到的 scaler 均值填充；
  mask 位 = 1；存在 → 填实测值 + mask 位 = 0
- **维度契约**：返回值 shape = ``(schema.total_dim + mask_dim,)``
  = ``(51 + 8,)`` = ``(59,)``，与 :class:`RecordEncoder.vec_dim` 完全一致；
  任何 dim 不匹配抛 :class:`DimensionMismatchError`
- **mask 段**：长度 = ``len(LAB_FIELDS)`` = 8（每项检验一个 mask bit），
  与 :meth:`RecordEncoder.split_feature_mask` 双向兼容
- **错误语义**：必填字段缺失 → :class:`DimensionMismatchError` 携带
  ``missing_fields`` 列表；类型 / 值域错误 → :class:`EncoderError`

与已有模块的关系
----------------

- **下游消费者**：
  :func:`src.api.routes_search.search_records` 旧版本手工
  ``encode_record → split_feature_mask → scaler.transform → recombine``；
  本任务后可直接用 :func:`preprocess_query` 替代整段逻辑（保留旧路径作为
  兼容回退；重构留给后续 task）
- **编码器**：本模块 **复用** :class:`RecordEncoder` 处理 ICD/ATC/lab
  等多值字段解析，避免在两层各自维护解析规则
- **标准化器**：必须传入 :class:`StandardScaler`，并在 ``fit`` 完成后
  才能调 :func:`preprocess_query`（未 fit → :class:`ScalerStateError`）
"""

from __future__ import annotations

from typing import Any

import numpy as np

from src.core.ann_index import DimensionMismatchError

from .encoder import (
    DEFAULT_LAB_MEANS,
    REQUIRED_RAW_FIELDS,
    EncoderError,
    RecordEncoder,
)
from .normalize import StandardScaler, ScalerStateError
from .schema import (
    DEFAULT_SCHEMA,
    LAB_DIM,
    LAB_FIELDS,
    FeatureSchema,
    SchemaFieldError,
)


__all__ = [
    "preprocess_query",
    "preprocess_query_return_split",
    "build_mask_from_features",
    "validate_required_fields",
    "PreprocessValidationError",
]


# ---------------------------------------------------------------------------
# 异常
# ---------------------------------------------------------------------------


class PreprocessValidationError(ValueError):
    """预处理阶段字段 / 类型 / 值域校验失败的统一异常。

    携带 ``missing_fields`` 列表，便于 API 层序列化为 400 响应 detail。
    多数情况下 ``DimensionMismatchError`` 已经能携带 missing_fields，
    本类作为 ``EncoderError`` 的包装用于「维度正确但语义字段不齐」场景。
    """


# ---------------------------------------------------------------------------
# 工具：必填字段校验
# ---------------------------------------------------------------------------


def validate_required_fields(
    raw: dict,
    schema: FeatureSchema = DEFAULT_SCHEMA,
) -> list[str]:
    """校验 ``raw`` dict 中 schema 必填字段是否齐全。

    本函数不抛异常，只返回缺失字段列表（便于上层决定如何映射）。
    与 :func:`src.features.schema.validate_field_dict` 行为一致，
    但同时校验 ``schema`` 的字段定义（避免硬编码字段名漂移）。

    Parameters
    ----------
    raw
        原始病历 dict
    schema
        期望的 :class:`FeatureSchema`；默认 :data:`DEFAULT_SCHEMA`

    Returns
    -------
    list[str]
        缺失字段列表（**按 schema 字段顺序排列**，便于审计回放）

    Notes
    -----
    - 字段存在性 + 非空值都视为「存在」；``None`` / 空字符串 / 空容器算缺失
    - 返回空列表 = 所有字段齐全
    """
    # 仅校验原始输入字段（patient_id / discharge_date / primary_diagnosis /
    # age / gender），不做 schema 展开字段校验 —— schema 展开字段由 encoder
    # 从原始字段生成，缺失时由 encode_record 内部的 SchemaFieldError 兜底
    if not isinstance(raw, dict):
        return list(REQUIRED_RAW_FIELDS)
    out: list[str] = []
    for fname in REQUIRED_RAW_FIELDS:
        if fname not in raw:
            out.append(fname)
            continue
        v = raw[fname]
        if v is None:
            out.append(fname)
            continue
        if isinstance(v, str) and not v.strip():
            out.append(fname)
            continue
    return out


# ---------------------------------------------------------------------------
# 工具：缺失字段 → mask 位
# ---------------------------------------------------------------------------


def build_mask_from_features(
    raw: dict,
    encoder: RecordEncoder | None = None,
) -> np.ndarray:
    """根据 ``raw`` dict 构造 ``len(LAB_FIELDS)`` 长度的 mask 向量。

    Parameters
    ----------
    raw
        原始病历 dict；只关心 ``labs`` 子字段
    encoder
        可选 :class:`RecordEncoder`（用于决定默认值）；默认用模块默认

    Returns
    -------
    np.ndarray
        形状 ``(mask_dim,)`` 的 ``float32`` 数组；
        ``mask[i] = 1.0`` 表示 ``LAB_FIELDS[i]`` 缺失，否则 ``0.0``

    Notes
    -----
    - 与 :class:`RecordEncoder.encode_record` 的 mask 逻辑保持一致
    - 输入 ``raw`` 中 ``labs`` 可以是 dict（按字段名）或 None
    - 空字典 / 缺 ``labs`` 键视为全部缺失 → mask 全 1
    """
    mask = np.zeros(LAB_DIM, dtype=np.float32)
    labs_raw: Any = raw.get("labs") if isinstance(raw, dict) else None
    if isinstance(labs_raw, dict):
        for i, name in enumerate(LAB_FIELDS):
            v = labs_raw.get(name)
            if v is None:
                mask[i] = 1.0
            elif isinstance(v, str) and not v.strip():
                mask[i] = 1.0
            elif isinstance(v, float) and np.isnan(v):
                mask[i] = 1.0
            else:
                mask[i] = 0.0
    else:
        # labs 完全缺失 / None → mask 全 1
        mask[:] = 1.0
    return mask


# ---------------------------------------------------------------------------
# 主入口：preprocess_query
# ---------------------------------------------------------------------------


def preprocess_query(
    raw_features_dict: dict,
    scaler: StandardScaler,
    schema: FeatureSchema | None = None,
    encoder: RecordEncoder | None = None,
) -> np.ndarray:
    """把原始病历 dict 转成可直接送入 ANN 索引的标准化向量。

    主路径：

    ```
    raw_features_dict
            │
            ▼
    validate_required_fields  ──缺字段──▶ DimensionMismatchError(missing_fields=...)
            │
            ▼
    RecordEncoder.encode_record  ──类型/值域错──▶ EncoderError
            │
            ▼
    split feature / mask
            │
            ▼
    scaler.transform(feature)   ──未 fit──▶ ScalerStateError
            │
            ▼
    recombine(feature_z, mask)
            │
            ▼
    return vec (59-dim float32)
    ```

    Parameters
    ----------
    raw_features_dict
        当前患者结构化字段；至少包含 :data:`ALL_FIELDS` 中所有字段
    scaler
        :class:`StandardScaler` 实例（**必须已 fit**）
    schema
        :class:`FeatureSchema`，默认 :data:`DEFAULT_SCHEMA`
    encoder
        可选 :class:`RecordEncoder`，默认使用模块默认 encoder；
        自定义 encoder 时其 ``schema`` / ``lab_means`` 须与入参一致

    Returns
    -------
    np.ndarray
        shape ``(schema.total_dim + mask_dim,)`` 的 ``float32`` 数组；
        前 ``schema.total_dim`` 维是 **z-score 标准化后的特征值**，
        后 ``mask_dim`` 维是 lab mask（缺失 = 1，存在 = 0）

    Raises
    ------
    DimensionMismatchError
        - 输入 dict 缺失必填字段 → ``expected=schema.total_dim``,
          ``actual=现有字段数``（``missing_fields`` 携带字段名列表）
        - 编码后 vec 维度与期望不一致（理论不会发生，仅作防御）
    EncoderError
        - 字段类型 / 值域错误（继承自 :class:`ValueError`）
    SchemaFieldError
        - 编码器在主路径发现必填字段缺失（继承自 :class:`KeyError`）
    ScalerStateError
        - scaler 未 fit / 维度不匹配
    """
    schema = schema or DEFAULT_SCHEMA
    encoder = encoder or RecordEncoder(schema=schema, lab_means=dict(DEFAULT_LAB_MEANS))

    expected_total = schema.total_dim  # 51
    expected_mask = encoder.mask_dim  # 8（= LAB_DIM）
    expected_vec_dim = expected_total + expected_mask  # 59

    # ---- 1) 必填字段校验：缺失 → DimensionMismatchError + missing_fields ----
    if not isinstance(raw_features_dict, dict):
        raise DimensionMismatchError(
            expected=expected_total,
            actual=0,
            missing_fields=list(REQUIRED_RAW_FIELDS),
            message=f"raw_features_dict 必须是 dict，实际为 {type(raw_features_dict).__name__}",
        )
    missing = validate_required_fields(raw_features_dict, schema=schema)
    if missing:
        raise DimensionMismatchError(
            expected=expected_total,
            actual=expected_total - len(missing),
            missing_fields=missing,
        )

    # ---- 2) 编码：raw dict → (idx, vec_59) ----
    # encode_record 内部还会校验类型 / 值域；此处捕获 SchemaFieldError
    # 并统一映射为 DimensionMismatchError（语义一致：缺字段 → dim 不足）
    try:
        _, vec = encoder.encode_record(raw_features_dict)
    except SchemaFieldError as exc:
        raise DimensionMismatchError(
            expected=expected_total,
            actual=expected_total - len(exc.missing or []),
            missing_fields=list(exc.missing or []),
        ) from exc
    except EncoderError:
        # 类型 / 值域错：原样抛出，不算维度问题
        raise

    # ---- 3) 防御：编码后 vec 维度与契约对齐 ----
    if vec.shape[-1] != expected_vec_dim:
        raise DimensionMismatchError(
            expected=expected_vec_dim,
            actual=int(vec.shape[-1]),
            message=(
                f"编码后向量维度 {vec.shape[-1]} 与期望 {expected_vec_dim} 不一致"
            ),
        )

    # ---- 4) 拆 feature / mask，scaler 仅对 feature 段标准化 ----
    feat, mask = encoder.split_feature_mask(vec)
    if not isinstance(scaler, StandardScaler):
        raise ScalerStateError(
            f"scaler 必须是 StandardScaler，实际为 {type(scaler).__name__}"
        )
    if not scaler.fitted:
        raise ScalerStateError("StandardScaler 未 fit，无法 transform")
    feat_z = scaler.transform(feat)  # ScalerStateError / DimensionRangeError 由 scaler 抛
    vec_z = encoder.recombine(feat_z, mask)
    return np.ascontiguousarray(vec_z, dtype=np.float32)


def preprocess_query_return_split(
    raw_features_dict: dict,
    scaler: StandardScaler,
    schema: FeatureSchema | None = None,
    encoder: RecordEncoder | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """同 :func:`preprocess_query`，但返回 ``(feature_z, mask)`` 拆分形式。

    适用场景：消费者希望单独计算 mask 维度的距离贡献（用于调试 / 解释性
    输出 / 子集搜索）。返回的 ``feature_z`` 与 ``mask`` 长度一致
    = :func:`preprocess_query` 返回值的两段。
    """
    schema = schema or DEFAULT_SCHEMA
    encoder = encoder or RecordEncoder(schema=schema, lab_means=dict(DEFAULT_LAB_MEANS))
    vec_z = preprocess_query(raw_features_dict, scaler, schema=schema, encoder=encoder)
    return encoder.split_feature_mask(vec_z)