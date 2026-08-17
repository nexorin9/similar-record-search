"""特征标准化器 —— z-score / min-max + JSON 持久化。

本模块实现与上游参考仓库 ``hora`` 不直接耦合的纯 Python 标准化层。
设计目标：

- **fit / transform 分离**：build 阶段调 ``fit`` 一次性学习均值与方差；
  query 阶段只调 ``transform``，不接触 fit 数据
- **状态可序列化**：``save`` / ``load`` 用 JSON 写 ``data/index/<库名>_norm.json``，
  启动时反序列化恢复均值 / 方差 / 最小 / 最大值，便于审计与回放
- **数值稳定**：方差 ``< eps`` 时不再除零；保留 ``feature_names`` 顺序
  便于 debug 与回溯

数值约定
---------
- 全部以 ``numpy.float32`` numpy 数组为输入 / 输出
- 训练态 ``fit`` 时输入 ``(n, d)`` 矩阵，每一维独立学习均值与方差
- 推理态 ``transform`` 时输入 ``(m, d)`` 矩阵或 1D 向量；输出 dtype
  ``float32``，与 ANNIndex 接口兼容
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from .schema import ALL_FIELDS, TOTAL_DIM, DimensionRangeError


# ---------------------------------------------------------------------------
# 异常
# ---------------------------------------------------------------------------


class ScalerStateError(ValueError):
    """StandardScaler 状态异常（未 fit / 维度不匹配 / 持久化文件损坏）。"""


# ---------------------------------------------------------------------------
# StandardScaler
# ---------------------------------------------------------------------------


@dataclass
class StandardScaler:
    """z-score 标准化器（``x' = (x - mean) / std``）。

    Attributes
    ----------
    eps
        防止除零的最小方差下限（默认 ``1e-8``）；小于该值时
        把 std 替换为 1.0（该维退化为不做缩放）
    feature_names
        字段名（顺序与 ``ALL_FIELDS`` 对齐；用于 ``save`` / ``load``
        阶段的人读校验）。若为 ``None`` 则使用模块默认 ``ALL_FIELDS``。
    mean_
        每维均值（``fit`` 后填充）
    std_
        每维标准差（``fit`` 后填充；零方差替换为 1.0）
    min_
        每维最小值（``fit`` 后填充，便于审计）
    max_
        每维最大值（``fit`` 后填充，便于审计）
    fitted
        是否已完成 fit（默认 ``False``）

    Notes
    -----
    - ``fit`` / ``transform`` 对 1D 与 2D 输入都支持；2D 时按列统计
    - ``partial_fit`` 保留扩展位（与 task 21 增量学习预留接口一致）
    """

    eps: float = 1e-8
    feature_names: tuple[str, ...] | None = None
    mean_: np.ndarray | None = None
    std_: np.ndarray | None = None
    min_: np.ndarray | None = None
    max_: np.ndarray | None = None
    fitted: bool = False

    # ------------------------------------------------------------------
    # fit / transform
    # ------------------------------------------------------------------

    def fit(self, X: np.ndarray) -> "StandardScaler":
        """从 ``(n, d)`` 矩阵学习每维均值与标准差。

        Parameters
        ----------
        X
            形状 ``(n, d)`` 的训练矩阵，dtype 任意（内部转 ``float32``）

        Returns
        -------
        StandardScaler
            self（便于链式调用）
        """
        arr = np.asarray(X)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1) if arr.size > 0 else arr.reshape(0, 0)
        if arr.ndim != 2:
            raise ValueError(f"StandardScaler.fit 要求 2D 输入：ndim={arr.ndim}")
        if arr.shape[0] == 0:
            raise ScalerStateError("空矩阵无法 fit StandardScaler")
        if arr.shape[1] == 0:
            raise ScalerStateError("维度为 0 的矩阵无法 fit StandardScaler")

        arr_f = arr.astype(np.float64, copy=False)
        self.mean_ = arr_f.mean(axis=0).astype(np.float32)
        self.std_ = arr_f.std(axis=0).astype(np.float32)
        # 防除零保护：std < eps → 用 1.0 替代，避免 transform 时出现 NaN
        safe_std = np.where(self.std_ < self.eps, 1.0, self.std_).astype(np.float32)
        self.std_ = safe_std
        self.min_ = arr_f.min(axis=0).astype(np.float32)
        self.max_ = arr_f.max(axis=0).astype(np.float32)
        self.fitted = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """对输入做 z-score 标准化。

        Parameters
        ----------
        X
            1D ``(d,)`` 或 2D ``(m, d)`` 数组

        Returns
        -------
        np.ndarray
            与输入形状相同的 ``float32`` 数组
        """
        if not self.fitted:
            raise ScalerStateError("StandardScaler 未 fit，无法 transform")
        arr = np.asarray(X)
        original_ndim = arr.ndim
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2:
            raise ValueError(f"StandardScaler.transform 要求 1D 或 2D 输入：ndim={original_ndim}")

        expected_d = int(self.mean_.shape[0])  # type: ignore[union-attr]
        if arr.shape[1] != expected_d:
            raise DimensionRangeError(arr.shape[1])

        arr_f = arr.astype(np.float64, copy=False)
        out = (arr_f - self.mean_.astype(np.float64)) / self.std_.astype(np.float64)  # type: ignore[union-attr]
        result = out.astype(np.float32)
        if original_ndim == 1:
            result = result.reshape(-1)
        return result

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """先 fit 再 transform 的便捷包装。"""
        return self.fit(X).transform(X)

    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        """反向变换（``x = x' * std + mean``），用于回放与解释。"""
        if not self.fitted:
            raise ScalerStateError("StandardScaler 未 fit，无法 inverse_transform")
        arr = np.asarray(X)
        original_ndim = arr.ndim
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        expected_d = int(self.mean_.shape[0])  # type: ignore[union-attr]
        if arr.shape[1] != expected_d:
            raise DimensionRangeError(arr.shape[1])
        arr_f = arr.astype(np.float64, copy=False)
        out = arr_f * self.std_.astype(np.float64) + self.mean_.astype(np.float64)  # type: ignore[union-attr]
        result = out.astype(np.float32)
        if original_ndim == 1:
            result = result.reshape(-1)
        return result

    # ------------------------------------------------------------------
    # 持久化（与 task 7 persistence 风格一致：JSON 头 + 主数据）
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        """导出为可 JSON 序列化的字典。"""
        if not self.fitted:
            raise ScalerStateError("StandardScaler 未 fit，无法序列化")
        names = self.feature_names if self.feature_names is not None else ALL_FIELDS
        return {
            "version": 1,
            "eps": float(self.eps),
            "feature_names": list(names),
            "dim": int(self.mean_.shape[0]),  # type: ignore[union-attr]
            "mean": self.mean_.tolist(),  # type: ignore[union-attr]
            "std": self.std_.tolist(),  # type: ignore[union-attr]
            "min": self.min_.tolist(),  # type: ignore[union-attr]
            "max": self.max_.tolist(),  # type: ignore[union-attr]
        }

    def save(self, path: str | Path) -> None:
        """把 scaler 状态写到 ``path``（JSON）。"""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> "StandardScaler":
        """从 JSON 文件恢复 scaler。"""
        p = Path(path)
        if not p.exists():
            raise ScalerStateError(f"scaler 文件不存在：{p}")
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            raise ScalerStateError(f"scaler 文件 JSON 解析失败：{e}") from e

        if not isinstance(data, dict):
            raise ScalerStateError("scaler 文件根节点不是 dict")
        if data.get("version") != 1:
            raise ScalerStateError(f"scaler 版本不兼容：{data.get('version')!r}")

        dim = int(data.get("dim", 0))
        if dim != TOTAL_DIM:
            raise DimensionRangeError(dim)

        names = tuple(data.get("feature_names", ()))
        scaler = cls(eps=float(data.get("eps", 1e-8)), feature_names=names)
        scaler.mean_ = np.asarray(data["mean"], dtype=np.float32)
        scaler.std_ = np.asarray(data["std"], dtype=np.float32)
        scaler.min_ = np.asarray(data["min"], dtype=np.float32)
        scaler.max_ = np.asarray(data["max"], dtype=np.float32)
        scaler.fitted = True
        return scaler


# ---------------------------------------------------------------------------
# MinMaxScaler（可选扩展；task 21 持久化可复用同一 JSON 框架）
# ---------------------------------------------------------------------------


@dataclass
class MinMaxScaler:
    """min-max 缩放器（``x' = (x - min) / (max - min)``）。

    与 :class:`StandardScaler` 共享持久化框架（``version = 1`` JSON），
    通过 ``method`` 字段区分。提供与 z-score 并行的另一种标准化路径，
    用于 cosine 检索前的 [0, 1] 归一化场景。
    """

    eps: float = 1e-8
    feature_names: tuple[str, ...] | None = None
    min_: np.ndarray | None = None
    max_: np.ndarray | None = None
    fitted: bool = False

    def fit(self, X: np.ndarray) -> "MinMaxScaler":
        arr = np.asarray(X)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2 or arr.shape[0] == 0:
            raise ScalerStateError("MinMaxScaler.fit 需要非空 2D 矩阵")
        arr_f = arr.astype(np.float64, copy=False)
        self.min_ = arr_f.min(axis=0).astype(np.float32)
        self.max_ = arr_f.max(axis=0).astype(np.float32)
        self.fitted = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if not self.fitted:
            raise ScalerStateError("MinMaxScaler 未 fit")
        arr = np.asarray(X)
        original_ndim = arr.ndim
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        rng = (self.max_ - self.min_).astype(np.float64)  # type: ignore[union-attr]
        safe_rng = np.where(rng < self.eps, 1.0, rng)
        out = (arr.astype(np.float64) - self.min_.astype(np.float64)) / safe_rng  # type: ignore[union-attr]
        result = out.astype(np.float32)
        if original_ndim == 1:
            result = result.reshape(-1)
        return result

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


__all__ = [
    "StandardScaler",
    "MinMaxScaler",
    "ScalerStateError",
]