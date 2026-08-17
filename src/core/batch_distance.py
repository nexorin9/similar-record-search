"""批量距离矩阵（SIMD 风格向量化）。

本模块对照上游 ``github_ref/hora/src/core/simd_metrics.rs`` 的
``SIMDOptmized`` trait —— 该 trait 为单对向量定义 ``dot_product`` /
``manhattan_distance`` / ``euclidean_distance``，并以 ``packed_simd``
SIMD intrinsics（``f32x16`` / ``f64x8``）+ 余项标量实现向量加速。

Python 端无法直接调用 SIMD 指令，但 ``numpy`` 的 broadcasting + ``einsum``
提供了同语义的向量化（底层走 BLAS ``gemm`` / SIMD 优化）。
本模块把所有按行逐对距离的 Python 循环替换为：

- **Euclidean**  用 ``||x - q||² = ||x||² + ||q||² - 2 x·q`` 平方展开；
  对照 ``simd_metrics.rs euclidean_distance`` ``(a - b).powi(2).sum()``
- **Manhattan**  ``np.abs(X[:, None, :] - Q[None, :, :]).sum(-1)`` 三维广播；
  对照 ``simd_metrics.rs manhattan_distance`` ``(a - b).abs().sum()``
- **DotProduct**  ``np.einsum("ik,jk->ij", X, Q)`` 后取负号；
  对照 ``simd_metrics.rs dot_product`` ``-(a * b).sum()``
- **Cosine**  ``cross / (||X|| * ||Q||)`` 后钳到 ``[-1, 1]`` 再取负；
  零向量所在行列保护为 ``1.0``（sim = -1）

数值稳定性与 ``src/core/metrics.py::pairwise`` 完全对齐 —— 同一组输入
（``X`` 单行 + ``Q`` 单行）下返回值与 pairwise 在 ``±1e-5`` 内一致。
累加器走 ``float64``，最终 ``astype(float32)`` 输出，与既有
``ann_index._as_float32_vec`` 接口规整。
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .metrics import Metric


# ---------------------------------------------------------------------------
# 矩阵批量距离（按 metric 分发）
# ---------------------------------------------------------------------------


def _euclidean_batch(X: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """``||X - Q||² = ||X||² + ||Q||² - 2 X·Q.T`` 平方展开。

    对照 ``simd_metrics.rs euclidean_distance`` ``(a - b).powi(2).sum()``；
    利用 ``einsum`` 显式表达 ``||X||²``，避免 ``(X ** 2).sum()`` 中
    ``X ** 2`` 的临时数组（``einsum`` 直接走 BLAS 内积）。

    输出形状 ``(n_X, n_Q)``，dtype ``float32``。
    """
    Xf = X.astype(np.float64, copy=False)
    Qf = Q.astype(np.float64, copy=False)
    # 行范数平方：np.einsum("ij,ij->i", X, X) ≡ (X * X).sum(axis=1)
    x_sq = np.einsum("ij,ij->i", Xf, Xf)  # (n_X,)
    q_sq = np.einsum("ij,ij->i", Qf, Qf)  # (n_Q,)
    # 交叉项：np.einsum("ik,jk->ij", X, Q) ≡ X @ Q.T
    cross = np.einsum("ik,jk->ij", Xf, Qf)  # (n_X, n_Q)
    # 广播 + 钳零（避免极小负数污染 sqrt）
    sq = x_sq[:, None] + q_sq[None, :] - 2.0 * cross
    np.maximum(sq, 0.0, out=sq)
    return np.sqrt(sq).astype(np.float32)


def _manhattan_batch(X: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """``Σ|X_ik - Q_jk|`` 三维广播。

    对照 ``simd_metrics.rs manhattan_distance`` ``(a - b).abs().sum()``。
    中间形状 ``(n_X, n_Q, d)`` 在 ``n_X / n_Q / d`` 都较大时占内存
    ~ ``n_X * n_Q * d * 8`` 字节（float64）；病历典型量级
    （``n_X`` ≤ 50000, ``n_Q`` ≤ 100, ``d`` ≤ 80）下 << 100MB，
    性能与 ``abs`` 标量逐对循环相比有数个数量级提升。
    """
    Xf = X.astype(np.float64, copy=False)
    Qf = Q.astype(np.float64, copy=False)
    diff = np.abs(Xf[:, None, :] - Qf[None, :, :])  # (n_X, n_Q, d)
    return diff.sum(axis=-1).astype(np.float32)


def _dot_product_batch(X: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """``-X · Q.T``（点积取负以保证「越小越近」）。

    对照 ``simd_metrics.rs dot_product`` ``-(a * b).sum()``。
    """
    Xf = X.astype(np.float64, copy=False)
    Qf = Q.astype(np.float64, copy=False)
    # np.einsum 比 X @ Q.T 更显式，且允许 BLAS gemm 自动分块
    cross = np.einsum("ik,jk->ij", Xf, Qf)
    return (-cross).astype(np.float32)


def _cosine_batch(X: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """``-cos(X, Q)`` 矩阵版；零向量保护为 ``1.0``（sim = -1, distance = 1）。

    对照 ``metrics._cosine`` 单条公式 + 矩阵广播；
    零向量保护策略与 ``metrics._cosine_matrix`` 完全一致。
    """
    Xf = X.astype(np.float64, copy=False)
    Qf = Q.astype(np.float64, copy=False)
    # 行范数：np.sqrt(np.einsum("ij,ij->i", X, X))
    x_norm = np.sqrt(np.einsum("ij,ij->i", Xf, Xf))  # (n_X,)
    q_norm = np.sqrt(np.einsum("ij,ij->i", Qf, Qf))  # (n_Q,)
    # 外积：x_norm[i] * q_norm[j] 构成 (n_X, n_Q) 分母矩阵
    denom = np.einsum("i,j->ij", x_norm, q_norm)
    cross = np.einsum("ik,jk->ij", Xf, Qf)  # (n_X, n_Q)
    safe_denom = np.where(denom > 0.0, denom, 1.0)
    sim = cross / safe_denom
    np.clip(sim, -1.0, 1.0, out=sim)
    # denom == 0 的位置：sim = -1 → distance = 1（与 metrics._cosine_matrix 一致）
    sim = np.where(denom > 0.0, sim, -1.0)
    return (-sim).astype(np.float32)


_DISPATCH = {
    Metric.EUCLIDEAN: _euclidean_batch,
    Metric.MANHATTAN: _manhattan_batch,
    Metric.DOT_PRODUCT: _dot_product_batch,
    Metric.COSINE: _cosine_batch,
}


# ---------------------------------------------------------------------------
# 公共入口
# ---------------------------------------------------------------------------


def batch_distance_matrix(
    X: Sequence[Sequence[float]] | np.ndarray,
    Q: Sequence[Sequence[float]] | np.ndarray,
    metric: "Metric | str" = Metric.EUCLIDEAN,
) -> np.ndarray:
    """批量距离矩阵（SIMD 风格向量化）。

    对照上游 ``github_ref/hora/src/core/simd_metrics.rs::SIMDOptmized``
    单对 SIMD trait；本模块用 ``numpy`` 的 broadcasting + ``einsum``
    等价语义实现「一次性算全部距离」，避免 Python 层 for 循环。

    Parameters
    ----------
    X
        库向量矩阵，形状 ``(n, d)``
    Q
        查询向量矩阵，形状 ``(m, d)``
    metric
        :class:`Metric` 枚举或字符串名（``Euclidean`` / ``CosineSimilarity``
        / ``Manhattan`` / ``DotProduct``）

    Returns
    -------
    np.ndarray
        形状 ``(n, m)`` 的距离矩阵，dtype ``float32``；值越小越近

    Raises
    ------
    ValueError
        输入不是 2D / 维度不一致 / 维度为 0 / 未知 metric

    Examples
    --------
    >>> X = np.random.randn(1000, 32).astype(np.float32)
    >>> Q = np.random.randn(5, 32).astype(np.float32)
    >>> D = batch_distance_matrix(X, Q, metric=Metric.EUCLIDEAN)
    >>> D.shape
    (1000, 5)
    >>> D.dtype
    dtype('float32')
    """
    mt = Metric.coerce(metric)
    X_arr = np.asarray(X)
    Q_arr = np.asarray(Q)
    if X_arr.ndim != 2 or Q_arr.ndim != 2:
        raise ValueError(
            f"batch_distance_matrix 要求 2D 输入：X.ndim={X_arr.ndim}，"
            f"Q.ndim={Q_arr.ndim}"
        )
    if X_arr.shape[1] != Q_arr.shape[1]:
        raise ValueError(
            f"维度不一致：X.d={X_arr.shape[1]}，Q.d={Q_arr.shape[1]}"
        )
    if X_arr.shape[1] == 0:
        raise ValueError("维度不能为 0")
    if X_arr.shape[0] == 0 or Q_arr.shape[0] == 0:
        # 空矩阵：返回形状正确的零矩阵（与 metrics.distance_matrix 行为一致）
        return np.zeros(
            (X_arr.shape[0], Q_arr.shape[0]), dtype=np.float32
        )
    if mt not in _DISPATCH:
        raise ValueError(f"不支持的 Metric：{mt}")
    return _DISPATCH[mt](X_arr, Q_arr)


# ---------------------------------------------------------------------------
# 单条 SIMD 风格函数（与 simd_metrics.rs::SIMDOptmized 对照）
# ---------------------------------------------------------------------------
# 上游 ``SIMDOptmized`` trait 为单对向量提供 SIMD 距离；
# 本节为「单对 SIMD 风格」函数提供 numpy 等价实现，便于上层
# 在「按条 SIMD」与「批量 einsum」之间选择。

def dot_product_simd(a: np.ndarray, b: np.ndarray) -> np.float32:
    """``-a·b``（SIMD 风格单对；对照 ``simd_metrics.rs dot_product``）。"""
    af = a.astype(np.float64, copy=False)
    bf = b.astype(np.float64, copy=False)
    val = float(np.dot(af, bf))
    return np.float32(-val)


def manhattan_distance_simd(a: np.ndarray, b: np.ndarray) -> np.float32:
    """``Σ|a_i - b_i|``（SIMD 风格单对）。"""
    af = a.astype(np.float64, copy=False)
    bf = b.astype(np.float64, copy=False)
    return np.float32(float(np.sum(np.abs(af - bf))))


def euclidean_distance_simd(a: np.ndarray, b: np.ndarray) -> np.float32:
    """``||a - b||``（SIMD 风格单对；与 metrics._euclidean 数值一致）。"""
    af = a.astype(np.float64, copy=False)
    bf = b.astype(np.float64, copy=False)
    diff = af - bf
    sq = float(np.dot(diff, diff))
    if sq < 0.0:
        sq = 0.0
    return np.float32(np.sqrt(sq))


__all__ = [
    "batch_distance_matrix",
    "dot_product_simd",
    "manhattan_distance_simd",
    "euclidean_distance_simd",
]