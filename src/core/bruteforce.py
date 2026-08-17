"""BruteForce 索引 —— 精确最近邻 ground truth。

本模块对照上游参考仓库 ``github_ref/hora/src/index/bruteforce_idx.rs``（25–82 行
主路径），把以下语义翻译为 Python：

- 全量向量存储（``nodes: Vec<Box<Node>>``）
- ``add`` 累积 + ``build`` 仅做 metric 校验（上游不需要特殊构建步骤）
- ``search`` 用最大堆（``BinaryHeap``）维护 Top-K 邻居（hora 用
  ``BinaryHeap::with_capacity(k+1)`` 满则 pop 最大）
- 索引持久化用 ``serde``（BinCode）；本项目翻译为 ``pickle + magic + checksum``
  （见后续 ``persistence.py`` 任务）

实现策略
---------
- 上游 hora 中 ``Heap`` 维护 Top-K 通过 push + 满则 pop；本项目使用
  ``heapq.nsmallest`` 函数式语义直接选出 K 个最小距离（与 ``heapq.nlargest``
  配负号等价；nsmallest 在 ``K << N`` 时更直观）
- ``distance_matrix`` 用 numpy 向量化一次算出所有距离，避免 Python
  ``for`` 循环
- 距离相等时按 ``idx`` 升序稳定排序（医院场景：病案号是稳定主键）
"""

from __future__ import annotations

import heapq
from typing import List, Sequence, Tuple

import numpy as np

from src.core.ann_index import ANNIndex
from src.core.metrics import Metric, distance_matrix


class BruteForceIndex(ANNIndex):
    """BruteForce ANN 索引 —— 精确最近邻检索。

    设计要点：

    - **数据存储**：所有向量在 ``add`` 时累积到内存 numpy 矩阵 ``(n, d)``；
      与 hora ``BruteForceIndex::nodes: Vec<Box<Node>>`` 一一对应
    - **build**：仅校验 metric 已设置，不做特殊图构建（BruteForce 不需要）
    - **search**：先 ``distance_matrix`` 计算 ``(n,)`` 距离向量，再用
      ``heapq.nsmallest`` 选出 K 个最近（与 hora ``BinaryHeap`` 维护 K 大
      邻居堆时 ``push + pop`` 同一复杂度 ``O(N log K)``）
    - **稳定排序**：距离相同时按 ``idx`` 升序（医院病案号天然字符串升序）
    - **id 重复处理**：保留先入库的版本，新 add 相同 ``idx`` 时静默忽略
      （与 hora ``add_node`` push Box 行为有差异 —— hora 不去重，本项目
      按业务语义去重以避免检索结果二义性）

    Examples
    --------
    >>> bf = BruteForceIndex(dim=4, metric=Metric.EUCLIDEAN)
    >>> bf.add([0.0, 0.0, 0.0, 0.0], "EXAMPLE_000001")
    >>> bf.add([1.0, 0.0, 0.0, 0.0], "EXAMPLE_000002")
    >>> bf.build()
    >>> bf.search([0.1, 0.0, 0.0, 0.0], k=1)
    [('EXAMPLE_000001', 0.1...)]
    """

    def __init__(self, dim: int, metric: "Metric | str" = Metric.EUCLIDEAN) -> None:
        """
        Parameters
        ----------
        dim
            向量维度；构造后 ``add`` 写入的所有向量必须满足此维度
        metric
            距离度量，可选 ``Euclidean / CosineSimilarity / Manhattan /
            DotProduct``；大小写不敏感
        """
        if dim <= 0:
            raise ValueError(f"dim 必须 > 0，实际为 {dim}")
        self._dim = int(dim)
        self._metric = Metric.coerce(metric)
        # 累积的（idx, vec）记录
        self._idx: List[str] = []
        self._vecs: List[np.ndarray] = []
        # build 之后才会构建的 numpy 矩阵，build 前为 None
        self._matrix: np.ndarray | None = None
        # 状态：是否已 build
        self._built = False

    # ------------------------------------------------------------------ #
    # 核心 ANNIndex 接口
    # ------------------------------------------------------------------ #

    def build(self) -> None:
        """构建内部矩阵（一次性把所有累积向量打包成 ``(n, d)`` float32）。

        - 重复 ``build`` 安全（重新打包）
        - ``add`` 后已构建矩阵可能失效，自动标记未构建
        """
        if self._idx:
            mat = np.stack(self._vecs, axis=0).astype(np.float32, copy=False)
            self._matrix = np.ascontiguousarray(mat)
        else:
            self._matrix = np.zeros((0, self._dim), dtype=np.float32)
        self._built = True

    def add(self, vec: Sequence[float] | np.ndarray, idx: str) -> None:
        """单条向量入库。

        - 维度校验通过基类 ``_validate_input``
        - 病案号 ``idx`` 已存在 → 静默忽略（保留首条入库版本）
        - 入库后清除 ``_built`` 标记，下次 ``build`` 重新打包矩阵
        """
        arr, idx_str = self._validate_input(vec, idx)
        if idx_str in self._idx:
            # 业务语义：病案号是稳定主键，重复则忽略新向量
            return
        self._vecs.append(arr)
        self._idx.append(idx_str)
        # 增量入库破坏已构建结构
        self._built = False
        self._matrix = None

    def search(
        self,
        query: Sequence[float] | np.ndarray,
        k: int,
    ) -> List[Tuple[str, float]]:
        """Top-K 近邻检索。

        Parameters
        ----------
        query
            查询向量，必须与 ``dim`` 等长
        k
            Top-K 参数；``k <= 0`` → ``[]``；``k > n`` 返回全部

        Returns
        -------
        ``[(idx, distance), ...]``，**距离升序**排序。
        距离相同时按 ``idx`` 升序稳定排序。
        """
        # 边界 1：k 非法
        if k <= 0:
            return []
        # 边界 2：未 build 或空库
        if not self._built or self._matrix is None or self._matrix.shape[0] == 0:
            if not self._idx:
                return []
            # 未 build 但有数据 → 自动 build（不严格模式），保证可用性
            self.build()
        assert self._matrix is not None
        n = self._matrix.shape[0]
        if n == 0:
            return []

        # 校验 + dtype 转换
        q = self._validate_query(query)

        # 向量化计算所有距离（n 个距离值）
        distances = distance_matrix(self._matrix, q[None, :], metric=self._metric).reshape(-1)

        # k > n 时返回全部；否则用 heapq.nsmallest 取 Top-K
        eff_k = min(k, n)
        # heapq.nsmallest 在 K << N 时复杂度 O(N log K)
        # key=lambda i: (distances[i], idx[i]) 保持稳定排序
        top_idx = heapq.nsmallest(
            eff_k,
            range(n),
            key=lambda i: (float(distances[i]), self._idx[i]),
        )
        return [(self._idx[i], float(distances[i])) for i in top_idx]

    def built(self) -> bool:
        return self._built

    def dimension(self) -> int:
        return self._dim

    def name(self) -> str:
        return "BruteForceIndex"

    # ------------------------------------------------------------------ #
    # 容器协议
    # ------------------------------------------------------------------ #

    def __len__(self) -> int:
        return len(self._idx)

    def nodes_size(self) -> int:
        return len(self._idx)

    # ------------------------------------------------------------------ #
    # 额外方法（与上游 BruteForceIndex 公开行为对齐）
    # ------------------------------------------------------------------ #

    @property
    def metric(self) -> Metric:
        """返回当前 metric 枚举（与 hora ``metrics::Metric`` 字段对应）。"""
        return self._metric

    def clear(self) -> None:
        """清空已入库向量 + 构建矩阵。"""
        self._vecs.clear()
        self._idx.clear()
        self._matrix = None
        self._built = False

    def list_indices(self) -> List[str]:
        """返回当前所有病案号（深拷贝）。"""
        return list(self._idx)


__all__ = ["BruteForceIndex"]
