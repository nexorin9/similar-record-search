"""KNN 图（k-NN graph skeleton）。

本模块对照上游参考仓库 ``github_ref/hora/src/core/knn.rs::naive_build_knn_graph``
的主路径，把以下语义翻译为 Python：

- 给定 N×d 库矩阵 + 业务 idx 列表（病案号 str） + metric + k
- 对每个节点 i 计算 Top-K 近邻（含 ``(idx, distance)``）
- 默认排除自身（每行 idx 不重复包含自身），与 hora ``if i == n { return; }``
  行为一致
- 距离升序 + 距离相等按病案号升序，与 hora BinaryHeap 行为一致

hora 用 ``BinaryHeap``（最大堆）维护 k 容量；本项目用 ``topk_closest``
（``heapq.nsmallest`` O(N log K)）等价实现。

KNN 图是 HNSW 构建块的初始邻居候选（hora NN-Descent 与 HNSW 都以 KNN 图
作为基础），本任务独立可验收，作为 HNSW 的对照基线。

业务语义（医院侧）
------------------
- **idx 固定 str**：病案号是稳定主键
- **稳定排序**：距离相同时按病案号升序，重复构建 KNN 图结果字节级一致
- **不写 HIS**：本模块仅做只读矩阵计算，不涉及任何外部系统对接
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np

from src.core.batch_distance import batch_distance_matrix
from src.core.metrics import Metric
from src.core.neighbor import Neighbor
from src.core.topk import topk_closest


# ---------------------------------------------------------------------------
# 数据类
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class KNNGraph:
    """k-近邻图结果。

    Attributes
    ----------
    indices
        形状 ``(N, k)`` 的 int64 numpy 数组 —— 每行是该节点的邻居在
        库矩阵中的位置索引。注意：位置索引 ≠ 业务 idx；通过 ``idxs``
        数组可还原为业务 idx（病案号 str）。
    distances
        形状 ``(N, k)`` 的 float32 numpy 数组 —— 每行是该节点到对应
        邻居的距离。距离升序，距离相等按 idx 升序（与 Neighbor 比较
        规则一致）。
    idxs
        形状 ``(N,)`` 的 str 列表 —— 节点的业务 idx（病案号）。
        提供 ``idx_at(i, j)`` 与 ``idxs_array`` 便利方法。
    metric
        构建时使用的距离度量
    k
        邻居数；有效邻居不足的行用空值填充（默认 0 行 + 0 距离）
    """

    indices: np.ndarray  # (N, k) int64
    distances: np.ndarray  # (N, k) float32
    idxs: List[str]  # (N,)
    metric: Metric
    k: int

    @property
    def n_nodes(self) -> int:
        """节点数 N。"""
        return len(self.idxs)

    @property
    def shape(self) -> Tuple[int, int]:
        """返回 ``(N, k)`` 形状。"""
        return self.indices.shape

    def idxs_array(self) -> np.ndarray:
        """返回 ``(N, k)`` 的 object 数组，每行是邻居的业务 idx（病案号 str）。

        用于快速拿到邻居对应的病案号（无需每次查 idxs 列表）。
        """
        out = np.empty(self.shape, dtype=object)
        for i in range(self.n_nodes):
            for j in range(self.k):
                neighbor_pos = int(self.indices[i, j])
                out[i, j] = self.idxs[neighbor_pos]
        return out

    def idx_at(self, i: int, j: int) -> str:
        """返回节点 ``i`` 的第 ``j`` 个邻居的业务 idx（病案号）。"""
        if not (0 <= i < self.n_nodes):
            raise IndexError(f"节点 i={i} 越界（n_nodes={self.n_nodes}）")
        if not (0 <= j < self.k):
            raise IndexError(f"邻居 j={j} 越界（k={self.k}）")
        neighbor_pos = int(self.indices[i, j])
        return self.idxs[neighbor_pos]

    def neighbor(self, i: int, j: int) -> Neighbor:
        """返回节点 ``i`` 的第 ``j`` 个邻居为 :class:`Neighbor` 对象。"""
        return Neighbor(self.idx_at(i, j), float(self.distances[i, j]))


# ---------------------------------------------------------------------------
# 构建 KNN 图
# ---------------------------------------------------------------------------


def build_knn_graph(
    X: Sequence[Sequence[float]] | np.ndarray,
    idxs: Sequence[str],
    metric: "Metric | str" = Metric.EUCLIDEAN,
    k: int = 10,
    include_self: bool = False,
) -> KNNGraph:
    """构建 k-近邻图。

    对照上游 ``github_ref/hora/src/core/knn.rs::naive_build_knn_graph``：

    - 遍历 ``0..N``；每个节点 i 跑 Top-K（excluding self 默认）
    - 上游用 BinaryHeap(k+1) 满则 pop 最大；本项目用 ``topk_closest``
      （``heapq.nsmallest``）等价实现

    Parameters
    ----------
    X
        库向量矩阵，形状 ``(N, d)``
    idxs
        业务 idx（病案号 str）列表，长度必须等于 N
    metric
        距离度量，可选 ``Euclidean / CosineSimilarity / Manhattan / DotProduct``
    k
        每行邻居数（不含自身）；``k >= 1``
    include_self
        是否把自身纳入邻居候选。默认 ``False``（排除自身，符合 hora
        ``if i == n { return; }`` 行为）。设为 ``True`` 时每行邻居中
        第一个就是自身（distance = 0）。

    Returns
    -------
    :class:`KNNGraph`
        ``N×k`` 邻居索引 + 距离

    Raises
    ------
    ValueError
        - ``X`` 不是 2D
        - ``len(idxs) != N``
        - ``dim == 0``
        - ``k < 1``
        - ``idxs`` 含空串 / 非 str
        - ``metric`` 未知
    """
    mt = Metric.coerce(metric)
    X_arr = np.asarray(X)
    if X_arr.ndim != 2:
        raise ValueError(f"X 必须是 2D 矩阵，实际为 {X_arr.ndim} 维")
    if X_arr.shape[1] == 0:
        raise ValueError("维度不能为 0")
    n = X_arr.shape[0]
    if len(idxs) != n:
        raise ValueError(f"len(idxs)={len(idxs)} 与 N={n} 不一致")
    if k < 1:
        raise ValueError(f"k 必须 >= 1，实际为 {k}")

    # idxs 校验：str + 非空
    idxs_list: List[str] = []
    for i, x in enumerate(idxs):
        if not isinstance(x, str):
            raise ValueError(f"idxs[{i}] 不是 str：{type(x).__name__}")
        if not x:
            raise ValueError(f"idxs[{i}] 是空字符串")
        idxs_list.append(x)

    # N == 0 → 返回空图（边界情形）
    if n == 0:
        return KNNGraph(
            indices=np.zeros((0, k), dtype=np.int64),
            distances=np.zeros((0, k), dtype=np.float32),
            idxs=[],
            metric=mt,
            k=k,
        )

    # N == 1 → 唯一一个节点的邻居只有自身；如果 include_self=False 则无可用邻居
    if n == 1:
        if include_self:
            return KNNGraph(
                indices=np.zeros((1, 1), dtype=np.int64),
                distances=np.zeros((1, 1), dtype=np.float32),
                idxs=idxs_list,
                metric=mt,
                k=1,
            )
        # 仅 1 个节点 + 排除自身 → 用 0 填充（不是错误，便于上层做 KNN 图迭代时容错）
        return KNNGraph(
            indices=np.zeros((1, k), dtype=np.int64),
            distances=np.zeros((1, k), dtype=np.float32),
            idxs=idxs_list,
            metric=mt,
            k=k,
        )

    # 计算 N×N 距离矩阵（一次矩阵运算，避免 N 次 pairwise 循环）
    # X_arr 是 float32 输入；batch_distance_matrix 内部走 float64 累加
    # 然后输出 float32；这里再 astype 一遍确保 contiguous 以便后续按行取邻居
    Xf = np.ascontiguousarray(X_arr.astype(np.float32, copy=False))
    D_full = batch_distance_matrix(Xf, Xf, metric=mt)  # (N, N) float32

    # k 自适应：include_self=False 时排除自身 → 实际候选 = N-1
    # 如果 N-1 < k → 邻居不够（用 0 填充；距离列填 0 / idx 列填 0）
    eff_k = min(k, n - 1) if not include_self else min(k, n)

    out_indices = np.zeros((n, k), dtype=np.int64)
    out_distances = np.zeros((n, k), dtype=np.float32)

    # 按行构建候选
    for i in range(n):
        row = D_full[i]  # (N,) 该节点到所有节点的距离
        # 构建候选列表（Neighbor）
        candidates: List[Neighbor] = []
        for j in range(n):
            if not include_self and j == i:
                continue
            candidates.append(Neighbor(idxs_list[j], float(row[j])))
        # Top-K 选择（按距离升序 + 距离相等按 idx 升序，与 Neighbor.__lt__ 一致）
        top = topk_closest(candidates, k=eff_k)
        for j, nb in enumerate(top):
            # 把 Neighbor 转换回 idx 在 idxs_list 中的位置
            # （idxs_list 中 idx 是唯一的，但用 idx 反查位置）
            neighbor_idx_str = nb.idx()
            # 在 idxs_list 中查找位置：linear scan，N 通常较小
            pos = idxs_list.index(neighbor_idx_str)
            out_indices[i, j] = pos
            out_distances[i, j] = nb.distance()

    return KNNGraph(
        indices=out_indices,
        distances=out_distances,
        idxs=idxs_list,
        metric=mt,
        k=k,
    )


__all__ = ["KNNGraph", "build_knn_graph"]
