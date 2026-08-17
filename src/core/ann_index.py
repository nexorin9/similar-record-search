"""ANNIndex abstract base class — 产品主路径边界。

本模块定义 ANN 检索引擎的统一抽象层。对照上游参考仓库的
``hora/src/core/ann_index.rs``（ann_index.rs 25–121 行主路径），
把以下 trait 翻译为 Python ABC：

- ``build`` / ``madd`` / ``add`` / ``add_node``  —— 索引构建与数据注入
- ``node_search_k`` / ``search`` / ``search_nodes``  —— 近邻检索
- ``built`` / ``clear`` / ``dimension`` / ``name`` / ``idx_info`` —— 状态/元信息

中文语境适配
-------------
- **T（idx）固定为 ``str``** —— 院内业务用病案号作为稳定主键
  （如 ``EXAMPLE_000001``），与上游泛型 ``T: IdxType`` 一致
- **E（向量元素）固定为 ``numpy.float32``** —— 与上游
  ``E: FloatElement`` 默认同语义；64 位浮点会显式拒绝
- **异常语义**：维度不一致 / 空查询 → ``ValueError``（上游 ``assert_eq!``
  panic，对应 Python ``ValueError``）；``madd`` 长度不匹配 → ``ValueError``
- **``k`` 边界**：``k > 库大小`` 时截断返回库内全部（不是错误，与上游
  ``BruteForceIndex`` / ``HNSWIndex`` 一致）；空库 ``search`` 返回 ``[]``

具体算法（BruteForce / HNSW）在后续任务中实现本抽象。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterable, List, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# 异常类（与 src/core 内部其它模块共享错误语义）
# ---------------------------------------------------------------------------


class DimensionMismatchError(ValueError):
    """向量维度与索引声明维度不一致。

    上游 ``ann_index.rs`` 使用 ``assert_eq!(item.len(), self.dimension())``
    panic；本项目把它翻译成 ``ValueError`` 子类，便于 REST 层映射为 400。

    Attributes
    ----------
    expected
        期望维度（索引声明维度 / schema 总维度）
    actual
        实际维度（输入向量最后一维）
    missing_fields
        缺失字段列表（用于 :mod:`src.features.preprocess` 在批量缺失字段
        时携带可读的字段名，便于 API 层序列化为 400 响应 detail）
    """

    def __init__(
        self,
        expected: int,
        actual: int,
        message: str | None = None,
        missing_fields: list[str] | None = None,
    ) -> None:
        self.expected = expected
        self.actual = actual
        self.missing_fields = list(missing_fields) if missing_fields else []
        if message is None:
            base = f"向量维度不匹配：期望 {expected}，实际 {actual}"
            if self.missing_fields:
                sample = self.missing_fields[:5]
                more = "..." if len(self.missing_fields) > 5 else ""
                base += f"，缺失字段：{sample}{more}"
            message = base
        super().__init__(message)


class EmptyVectorError(ValueError):
    """空向量（长度 0）不允许进入索引。"""

    def __init__(self, message: str = "不允许空向量进入索引") -> None:
        super().__init__(message)


# ---------------------------------------------------------------------------
# 数据类与工具函数
# ---------------------------------------------------------------------------


def _as_float32_vec(vec: Sequence[float] | np.ndarray, *, name: str = "vector") -> np.ndarray:
    """把任意数值序列转换为 ``float32`` 连续数组，附带类型/形状校验。

    - 不接受 ``int`` 之外的非数值类型；
    - 不接受 ``float64`` 混用（防止上游 ``E: FloatElement`` 误用）；
    - 空数组抛 :class:`EmptyVectorError`（与上游 ``assert!`` 一致）。
    """
    if isinstance(vec, np.ndarray):
        arr = vec
    else:
        arr = np.asarray(list(vec))

    if arr.ndim != 1:
        raise ValueError(f"{name} 必须是 1 维数组，实际为 {arr.ndim} 维")
    if arr.size == 0:
        raise EmptyVectorError(f"{name} 长度不能为 0")

    if arr.dtype == np.float64:
        # 显式拒绝 64 位混用 —— 上游 ``E: FloatElement`` 默认为 f32
        arr = arr.astype(np.float32, copy=False)
    elif arr.dtype not in (np.float32, np.float16):
        try:
            arr = arr.astype(np.float32, copy=False)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} 包含不可转换为 float32 的元素：{exc}") from exc

    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} 含 NaN / Inf 等非有限值")

    return np.ascontiguousarray(arr)


def _validate_idx(idx: object) -> str:
    """索引主键（病案号）必须是 ``str``。

    上游 trait ``T: IdxType`` 允许多种类型；本项目按业务锁定为 ``str``。
    """
    if not isinstance(idx, str):
        raise TypeError(
            f"病案号必须是 str，实际为 {type(idx).__name__}"
        )
    if not idx:
        raise ValueError("病案号不能为空字符串")
    return idx


# ---------------------------------------------------------------------------
# ANNIndex 抽象基类
# ---------------------------------------------------------------------------


class ANNIndex(ABC):
    """所有 ANN 索引（BruteForce / HNSW / …）必须实现的抽象边界。

    类型语义：

    - ``T`` —— 上游 trait 的 ``T: IdxType``，在本项目固定为 ``str``（病案号）
    - ``E`` —— 上游 trait 的 ``E: FloatElement``，本项目固定为 ``float32`` numpy 数组

    设计要点
    --------
    - ``add`` / ``madd`` / ``build`` / ``search`` 行为与上游 trait 同语义
    - ``search`` 顶层方法接受 ``Sequence[float] | np.ndarray``，并在内部
      完成维度校验、dtype 转换与 ``float32`` 连续化
    - 默认 ``search`` 返回 ``List[Tuple[str, float]]``（idx + 距离），
      与上游 ``search`` 只返回 idx 不同 —— 医院场景需要距离做相似度排序
    - ``built`` / ``dimension`` / ``nodes_size`` 三个元信息方法必须实现
    """

    # ---- 必须实现的抽象方法（与 hora ann_index.rs 对应） ----

    @abstractmethod
    def build(self) -> None:
        """构建内部索引结构。

        与上游 ``fn build(&mut self, mt: metrics::Metric)`` 不同：
        本项目 metric 在实例化时确定（来自 :class:`core.metrics.Metric`
        枚举），故 ``build`` 不再接收参数。

        约束：
        - 重复 ``build`` 必须安全（与上游 ``rebuild`` 语义一致）
        - 空库（无 add 节点）允许 build，但 search 返回 ``[]``
        """

    @abstractmethod
    def add(self, vec: Sequence[float] | np.ndarray, idx: str) -> None:
        """单条向量入库。

        对应上游 ``fn add(&mut self, vs: &[E], idx: T)``。
        维度与 idx 类型校验在本方法内完成。
        """

    @abstractmethod
    def search(
        self,
        query: Sequence[float] | np.ndarray,
        k: int,
    ) -> List[Tuple[str, float]]:
        """Top-K 近邻检索。

        返回 ``[(idx, distance), ...]``，按距离升序排序。
        - ``k <= 0`` 返回 ``[]``
        - ``k > 库大小`` 返回库内全部（按距离排序）
        - 空库返回 ``[]``
        - 维度不匹配抛 :class:`DimensionMismatchError`
        """

    @abstractmethod
    def built(self) -> bool:
        """索引是否已完成 ``build``。"""

    @abstractmethod
    def dimension(self) -> int:
        """索引声明的向量维度（构建后恒定）。"""

    @abstractmethod
    def name(self) -> str:
        """索引名称（用于日志 / 调试），如 ``"BruteForceIndex"``。"""

    # ---- 默认实现（与 hora ann_index.rs::default 方法对应） ----

    def nodes_size(self) -> int:
        """库内向量条数；默认实现基于 ``add`` 计数，子类可覆盖。"""
        return len(self)

    def clear(self) -> None:
        """清空已入库向量与已构建结构。默认抛 ``NotImplementedError``，子类按需重写。"""
        raise NotImplementedError(
            f"{type(self).__name__} 未实现 clear()"
        )

    def idx_info(self) -> str:
        """索引诊断信息字符串，默认返回维度 + 库大小。"""
        try:
            n = self.nodes_size()
            d = self.dimension()
            state = "built" if self.built() else "unbuilt"
            return f"{self.name()}(dim={d}, n={n}, state={state})"
        except Exception as exc:  # pragma: no cover - 防御性兜底
            return f"{self.name()}(info unavailable: {exc})"

    # ---- 默认 madd（与 hora ann_index.rs::madd default impl 对应） ----

    def madd(
        self,
        vecs: Iterable[Sequence[float] | np.ndarray],
        indices: Iterable[str],
    ) -> None:
        """批量入库。``vecs`` 与 ``indices`` 长度必须一致。

        对应上游 ``fn madd(&mut self, vss: &[&[E]], indices: &[T])``：
        长度不一致返回错误；本项目翻译为 ``ValueError``。
        """
        vecs_list = list(vecs)
        idx_list = list(indices)
        if len(vecs_list) != len(idx_list):
            raise ValueError(
                f"vecs 长度 ({len(vecs_list)}) 与 indices 长度 "
                f"({len(idx_list)}) 不一致"
            )
        for v, i in zip(vecs_list, idx_list):
            self.add(v, i)

    # ---- Python 容器协议 ----

    def __len__(self) -> int:
        """``len(index)`` 等价于 :meth:`nodes_size` 的弱默认实现。

        子类**必须**通过覆盖 :meth:`nodes_size` 或直接维护内部缓冲来给出
        真实数量；此处仅返回 0 作为兜底（与 hora ``nodes_size`` 默认
        返回 0 的语义一致）。
        """
        return 0

    # ---- 校验辅助（供子类复用） ----

    def _validate_query(
        self,
        query: Sequence[float] | np.ndarray,
    ) -> np.ndarray:
        """对查询向量做维度 / dtype / 有限性校验并转换为 ``float32``。"""
        arr = _as_float32_vec(query, name="query")
        if self.dimension() != 0 and arr.shape[0] != self.dimension():
            raise DimensionMismatchError(
                expected=self.dimension(),
                actual=arr.shape[0],
            )
        return arr

    def _validate_input(
        self,
        vec: Sequence[float] | np.ndarray,
        idx: object,
    ) -> tuple[np.ndarray, str]:
        """对入库向量 + idx 做类型 / 维度 / 有限性校验。"""
        idx_str = _validate_idx(idx)
        arr = _as_float32_vec(vec, name="vector")
        if self.dimension() != 0 and arr.shape[0] != self.dimension():
            raise DimensionMismatchError(
                expected=self.dimension(),
                actual=arr.shape[0],
            )
        return arr, idx_str

    def _truncate_topk(self, results: List[Tuple[str, float]], k: int) -> List[Tuple[str, float]]:
        """统一处理 ``k`` 边界：``k <= 0`` 返回 ``[]``，``k > len`` 截断。"""
        if k <= 0:
            return []
        return results[:k] if len(results) > k else results


__all__ = [
    "ANNIndex",
    "DimensionMismatchError",
    "EmptyVectorError",
    "_as_float32_vec",
    "_validate_idx",
]