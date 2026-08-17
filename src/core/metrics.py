"""距离度量（Metric）模块 —— 产品主路径核心组件。

本模块对照上游参考仓库 ``github_ref/hora/src/core/metrics.rs`` 的 ``Metric``
枚举（25–103 行主路径），把以下语义翻译为 Python：

- ``Metric`` 枚举 —— ``Euclidean / Manhattan / DotProduct / CosineSimilarity``
  四种距离度量（``Angular`` 与 ``Unknown`` 不纳入本项目业务面）
- ``pairwise(a, b)`` —— 单对向量距离
- ``distance_matrix(X, q)`` —— 批量矩阵距离，便于后续 BruteForce / HNSW
  内核统一调用

距离语义
---------
上游 ``hora`` 把 ``dot_product`` / ``cosine_similarity`` 都取负号后输出
（``-dot`` / ``-dot/||a||·||b||``），以保证「值越小越近」。本模块严格沿用
这一约定；返回值越小，代表两条病历在特征空间中越相似。

数值稳定性保护
--------------
- **Cosine 零向量保护**：分母为 0 时返回 ``1.0``（即完全不相似），
  避免 NaN 蔓延到 Top-K 排序
- **Euclidean 不溢出**：用 ``||a-b||²`` 不开方做粗排，开方仅在最终
  返回时执行，与上游 ``T::euclidean_distance`` 走 FloatElement 实现的
  思路一致
- **Manhattan ``int64`` 溢出保护**：累加器显式提升为 ``float64``，
  与 Python ``abs(int64)`` 累加在病历量级（数千维）下保持精度
- 全部以 ``float32`` numpy 数组为输入 / 输出（与 ``ann_index.py``
  的 ``_as_float32_vec`` 一致），计算过程使用 ``float64`` 累加器
  避免大向量求和丢精度，最终再 ``astype(float32)`` 输出
"""

from __future__ import annotations

from enum import Enum
from typing import Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Metric 枚举（与 hora metrics.rs::Metric 对齐）
# ---------------------------------------------------------------------------


class Metric(str, Enum):
    """距离度量枚举（对外使用字符串名，便于 JSON 序列化）。

    对照上游 ``Metric { Unknown, Manhattan, DotProduct, Euclidean,
    CosineSimilarity, Angular }``，本项目只保留 4 种最常用于病历相似度
    计算的度量（``Angular`` 与 ``Unknown`` 不纳入）。``str`` 父类让
    ``Metric("Euclidean")`` 既可通过名字解析，又可直接与 JSON 兼容。
    """

    EUCLIDEAN = "Euclidean"
    COSINE = "CosineSimilarity"
    MANHATTAN = "Manhattan"
    DOT_PRODUCT = "DotProduct"

    @classmethod
    def coerce(cls, value: "Metric | str") -> "Metric":
        """允许传入枚举实例或字符串名（大小写不敏感）。"""
        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            try:
                # 尝试按字符串名解析（含完整 / 短名两种）
                return cls(value)
            except ValueError:
                # 大小写不敏感重试
                upper = value.upper()
                for member in cls:
                    if member.value.upper() == upper or member.name == upper:
                        return member
        raise ValueError(f"未知 Metric：{value!r}（可选 {list(cls.__members__)}）")


# 上游 ``Metric::default() = Unknown``；本项目要求显式选择 metric，
# 因此 default 改为 ``EUCLIDEAN`` —— 病历数值特征（年龄 / 检验）通常
# 处于同一量纲，欧氏距离是稳健默认。
_DEFAULT_METRIC = Metric.EUCLIDEAN


# ---------------------------------------------------------------------------
# 单对距离（pairwise）
# ---------------------------------------------------------------------------


def _to_float32(a: Sequence[float] | np.ndarray, name: str = "vec") -> np.ndarray:
    """把输入规整为 ``float32`` 1D 数组。空数组抛 :class:`ValueError`。

    与 ``ann_index._as_float32_vec`` 语义一致，但本模块允许 ``int`` 输入
    （病历字段如年龄、ICD 计数）。
    """
    arr = np.asarray(a)
    if arr.ndim != 1:
        raise ValueError(f"{name} 必须是 1 维数组，实际为 {arr.ndim} 维")
    if arr.size == 0:
        raise ValueError(f"{name} 长度不能为 0")
    if arr.dtype == np.float64:
        arr = arr.astype(np.float32, copy=False)
    elif arr.dtype != np.float32:
        arr = arr.astype(np.float32, copy=False)
    return np.ascontiguousarray(arr)


def _euclidean(a: np.ndarray, b: np.ndarray) -> np.float32:
    """欧氏距离 ``||a - b||``。

    实现技巧：先算 ``||a-b||²``（用 ``float64`` 累加避免大向量丢精度），
    再开方。上游 ``T::euclidean_distance`` 内部走 FloatElement trait；
    Python 端用 numpy 替代 SIMD 加速。
    """
    diff = (a.astype(np.float64) - b.astype(np.float64))
    sq = float(np.dot(diff, diff))
    if sq < 0.0:  # 浮点误差保护
        sq = 0.0
    return np.float32(np.sqrt(sq))


def _manhattan(a: np.ndarray, b: np.ndarray) -> np.float32:
    """曼哈顿距离 ``Σ|a_i - b_i|``。

    累加器显式提升为 ``float64`` —— 即使 ``a``、``b`` 为 ``float32``，
    上千维向量逐项求和在小数部分会累积误差；``float64`` 累加保证
    ``±1e-5`` 量级的稳定。
    """
    diff = np.abs(a.astype(np.float64) - b.astype(np.float64))
    return np.float32(float(np.sum(diff)))


def _dot_product(a: np.ndarray, b: np.ndarray) -> np.float32:
    """负点积 ``-a·b``（上游 ``dot_product`` 取负以保证「越小越近」）。

    累加器用 ``float64``；最终 ``astype(float32)`` 输出。
    """
    val = float(np.dot(a.astype(np.float64), b.astype(np.float64)))
    return np.float32(-val)


def _cosine(a: np.ndarray, b: np.ndarray) -> np.float32:
    """负余弦相似度 ``-cos(a, b)``（上游 ``cosine_similarity``）。

    零向量保护：分母 ``||a||·||b|| == 0`` 时直接返回 ``1.0``（完全不相似），
    避免 NaN 蔓延到 Top-K 排序。
    """
    af = a.astype(np.float64)
    bf = b.astype(np.float64)
    na = float(np.dot(af, af))
    nb = float(np.dot(bf, bf))
    denom_sq = na * nb
    if denom_sq <= 0.0:
        # 至少一边为零向量 → 完全不相似（取最大距离 1.0）
        return np.float32(1.0)
    sim = float(np.dot(af, bf)) / np.sqrt(denom_sq)
    # 数值夹紧：cos ∈ [-1, 1]；浮点误差可能导致 |cos| > 1
    if sim > 1.0:
        sim = 1.0
    elif sim < -1.0:
        sim = -1.0
    return np.float32(-sim)


_PAIRWISE_DISPATCH = {
    Metric.EUCLIDEAN: _euclidean,
    Metric.MANHATTAN: _manhattan,
    Metric.DOT_PRODUCT: _dot_product,
    Metric.COSINE: _cosine,
}


def pairwise(
    a: Sequence[float] | np.ndarray,
    b: Sequence[float] | np.ndarray,
    metric: "Metric | str" = _DEFAULT_METRIC,
) -> np.float32:
    """计算单对向量距离（**值越小越近**）。

    Parameters
    ----------
    a, b
        等长 1D 数值序列 / numpy 数组；内部统一为 ``float32``
    metric
        :class:`Metric` 枚举或字符串名（``Euclidean`` / ``CosineSimilarity``
        / ``Manhattan`` / ``DotProduct``）

    Returns
    -------
    np.float32
        距离值（``Cosine`` / ``DotProduct`` 取负号后输出）

    Raises
    ------
    ValueError
        维度不一致 / 空向量 / 未知 metric
    """
    mt = Metric.coerce(metric)
    if mt not in _PAIRWISE_DISPATCH:
        raise ValueError(f"不支持的 Metric：{mt}")
    a_arr = _to_float32(a, name="a")
    b_arr = _to_float32(b, name="b")
    if a_arr.shape[0] != b_arr.shape[0]:
        raise ValueError(
            f"维度不一致：a={a_arr.shape[0]}，b={b_arr.shape[0]}"
        )
    return _PAIRWISE_DISPATCH[mt](a_arr, b_arr)


# ---------------------------------------------------------------------------
# 批量距离矩阵（distance_matrix）
# ---------------------------------------------------------------------------


def _euclidean_matrix(X: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """``(X - Q)²`` 展开 + 行范数技巧。

    ``||x - q||² = ||x||² + ||q||² - 2 x·q``

    输出形状 ``(n_X, n_Q)``，dtype ``float32``。
    """
    Xf = X.astype(np.float64)
    Qf = Q.astype(np.float64)
    x_sq = (Xf * Xf).sum(axis=1, keepdims=True)  # (n_X, 1)
    q_sq = (Qf * Qf).sum(axis=1, keepdims=True).T  # (1, n_Q)
    cross = Xf @ Qf.T  # (n_X, n_Q)
    sq = x_sq + q_sq - 2.0 * cross
    np.maximum(sq, 0.0, out=sq)  # 浮点误差保护
    return np.sqrt(sq).astype(np.float32)


def _manhattan_matrix(X: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """``Σ|x_i - q_i|`` 广播实现。"""
    # broadcasting: (n_X, 1, d) - (1, n_Q, d) → (n_X, n_Q, d)
    diff = np.abs(X.astype(np.float64)[:, None, :] - Q.astype(np.float64)[None, :, :])
    return diff.sum(axis=-1).astype(np.float32)


def _dot_product_matrix(X: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """``-X · Q.T``（点积取负以满足「越小越近」）。"""
    cross = X.astype(np.float64) @ Q.astype(np.float64).T
    return (-cross).astype(np.float32)


def _cosine_matrix(X: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """``-cos(X, Q)`` 矩阵版；零向量所在行 / 列保护为 ``1.0``。

    当 ``denom == 0``（至少一边为零向量）时，距离值与
    :func:`_cosine` 一致取 ``1.0``（sim = -1，distance = 1）。
    """
    Xf = X.astype(np.float64)
    Qf = Q.astype(np.float64)
    x_norm = np.sqrt((Xf * Xf).sum(axis=1, keepdims=True))  # (n_X, 1)
    q_norm = np.sqrt((Qf * Qf).sum(axis=1, keepdims=True)).T  # (1, n_Q)
    denom = x_norm @ q_norm  # (n_X, n_Q)
    cross = Xf @ Qf.T
    safe_denom = np.where(denom > 0.0, denom, 1.0)
    sim = cross / safe_denom
    np.clip(sim, -1.0, 1.0, out=sim)
    # 零向量所在 (i, j)：denom = 0 → sim = -1 → distance = 1
    sim = np.where(denom > 0.0, sim, -1.0)
    return (-sim).astype(np.float32)


_MATRIX_DISPATCH = {
    Metric.EUCLIDEAN: _euclidean_matrix,
    Metric.MANHATTAN: _manhattan_matrix,
    Metric.DOT_PRODUCT: _dot_product_matrix,
    Metric.COSINE: _cosine_matrix,
}


def distance_matrix(
    X: np.ndarray,
    Q: np.ndarray,
    metric: "Metric | str" = _DEFAULT_METRIC,
) -> np.ndarray:
    """批量距离矩阵。

    Parameters
    ----------
    X
        库向量矩阵，形状 ``(n, d)``
    Q
        查询向量矩阵，形状 ``(m, d)``
    metric
        :class:`Metric` 枚举或字符串名

    Returns
    -------
    np.ndarray
        形状 ``(n, m)`` 的距离矩阵，dtype ``float32``；值越小越近
    """
    mt = Metric.coerce(metric)
    X_arr = np.asarray(X)
    Q_arr = np.asarray(Q)
    if X_arr.ndim != 2 or Q_arr.ndim != 2:
        raise ValueError(
            f"distance_matrix 要求 2D 输入：X.ndim={X_arr.ndim}，Q.ndim={Q_arr.ndim}"
        )
    if X_arr.shape[1] != Q_arr.shape[1]:
        raise ValueError(
            f"维度不一致：X.d={X_arr.shape[1]}，Q.d={Q_arr.shape[1]}"
        )
    if X_arr.shape[1] == 0:
        raise ValueError("维度不能为 0")
    if mt not in _MATRIX_DISPATCH:
        raise ValueError(f"不支持的 Metric：{mt}")
    return _MATRIX_DISPATCH[mt](X_arr, Q_arr)


# ---------------------------------------------------------------------------
# 一些便利工具（不暴露到 __all__）
# ---------------------------------------------------------------------------


def normalize_l2(vec: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """L2 单位化（用于 cosine 检索前的预处理）。零向量返回原向量。"""
    arr = vec.astype(np.float64)
    norm = float(np.sqrt(np.dot(arr, arr)))
    if norm < eps:
        return vec
    return (arr / norm).astype(np.float32)


__all__ = [
    "Metric",
    "pairwise",
    "distance_matrix",
    "normalize_l2",
]