"""KNN 图（k-NN graph skeleton）测试。

覆盖范围（按 task #34 描述）：
- N=500 d=32 k=10 完整构建
- 形状契约：``indices/distances`` 形状 ``(N, k)``，dtype 正确
- 距离升序 + 距离相等按 idx 升序稳定排序
- 每行 idx 不重复包含自身（exclude_self 默认）
- 与 BruteForce 单条 search 结果一致
- 4 metric 行为差异（Euclidean / Cosine / Manhattan / DotProduct）
- 边界：N=0 / N=1 / k > N / 维度不一致 / 空 idx / 非 str idx
- include_self=True 时第 0 个邻居是自身

源码对照：``github_ref/hora/src/core/knn.rs::naive_build_knn_graph``
"""

from __future__ import annotations

import numpy as np
import pytest

from src.core.bruteforce import BruteForceIndex
from src.core.knn_graph import KNNGraph, build_knn_graph
from src.core.metrics import Metric


# ---------------------------------------------------------------------------
# 基础形状契约
# ---------------------------------------------------------------------------


def test_build_basic_shape():
    """N=10 d=4 k=3 基础构建：形状、dtype、metric 字段正确。"""
    rng = np.random.default_rng(seed=20260817)
    X = rng.standard_normal((10, 4)).astype(np.float32)
    idxs = [f"EXAMPLE_{i:06d}" for i in range(10)]
    g = build_knn_graph(X, idxs, metric=Metric.EUCLIDEAN, k=3)

    assert isinstance(g, KNNGraph)
    assert g.shape == (10, 3)
    assert g.n_nodes == 10
    assert g.k == 3
    assert g.metric == Metric.EUCLIDEAN
    assert g.idxs == idxs
    assert g.indices.dtype == np.int64
    assert g.distances.dtype == np.float32


def test_build_500x32_k10():
    """N=500 d=32 k=10 完整构建（核心量级）。"""
    rng = np.random.default_rng(seed=20260818)
    X = rng.standard_normal((500, 32)).astype(np.float32)
    idxs = [f"PAT_{i:06d}" for i in range(500)]
    g = build_knn_graph(X, idxs, metric=Metric.EUCLIDEAN, k=10)

    assert g.shape == (500, 10)
    assert g.n_nodes == 500
    # 距离应非负（欧氏距离）
    assert (g.distances >= 0).all()
    # 每行距离严格升序
    for i in range(500):
        row = g.distances[i]
        for j in range(9):
            assert row[j] <= row[j + 1] + 1e-5, (
                f"节点 {i} 距离非升序：{row[j]} > {row[j+1]}"
            )


# ---------------------------------------------------------------------------
# 自身排除（exclude_self）
# ---------------------------------------------------------------------------


def test_excludes_self_by_default():
    """默认 include_self=False：每行的邻居列表中不应包含自身。"""
    rng = np.random.default_rng(seed=20260819)
    X = rng.standard_normal((100, 8)).astype(np.float32)
    idxs = [f"IDX_{i:04d}" for i in range(100)]
    g = build_knn_graph(X, idxs, metric=Metric.EUCLIDEAN, k=5)

    for i in range(100):
        for j in range(g.k):
            neighbor_idx = int(g.indices[i, j])
            # 邻居位置 ≠ 自身位置
            assert neighbor_idx != i, (
                f"节点 {i} 的第 {j} 个邻居是其自身（位置索引 {neighbor_idx}）"
            )


def test_includes_self_when_requested():
    """include_self=True：每行第 0 个邻居就是自身（distance = 0）。"""
    rng = np.random.default_rng(seed=20260820)
    X = rng.standard_normal((20, 8)).astype(np.float32)
    idxs = [f"IDX_{i:04d}" for i in range(20)]
    g = build_knn_graph(
        X, idxs, metric=Metric.EUCLIDEAN, k=5, include_self=True
    )

    for i in range(20):
        # 自身在第 0 位（距离最小 = 0）
        assert int(g.indices[i, 0]) == i
        assert g.distances[i, 0] == pytest.approx(0.0, abs=1e-5)


def test_exclude_self_no_self_in_idxs_array():
    """idxs_array() 中不应出现自身的病案号（exclude_self=True 时除外）。"""
    rng = np.random.default_rng(seed=20260821)
    X = rng.standard_normal((50, 4)).astype(np.float32)
    idxs = [f"PAT_{i:04d}" for i in range(50)]
    g = build_knn_graph(X, idxs, metric=Metric.EUCLIDEAN, k=4)

    id_arr = g.idxs_array()
    assert id_arr.shape == (50, 4)
    for i in range(50):
        for j in range(g.k):
            assert id_arr[i, j] != idxs[i], (
                f"idxs_array 中节点 {i} 第 {j} 个邻居是其自身：{id_arr[i,j]}"
            )


# ---------------------------------------------------------------------------
# 邻居去重 + 距离稳定性
# ---------------------------------------------------------------------------


def test_neighbors_unique_per_row():
    """每行邻居位置索引不重复（同一个邻居不会被选两次）。"""
    rng = np.random.default_rng(seed=20260822)
    X = rng.standard_normal((100, 16)).astype(np.float32)
    idxs = [f"PAT_{i:04d}" for i in range(100)]
    g = build_knn_graph(X, idxs, metric=Metric.EUCLIDEAN, k=10)

    for i in range(100):
        row = g.indices[i]
        # 转 set 看是否有重复
        assert len(set(int(x) for x in row)) == len(row), (
            f"节点 {i} 邻居位置有重复：{list(row)}"
        )


def test_distances_match_full_matrix():
    """distances[i, j] == D_full[i, indices[i, j]]（与全量距离矩阵自洽）。"""
    rng = np.random.default_rng(seed=20260823)
    X = rng.standard_normal((100, 8)).astype(np.float32)
    idxs = [f"PAT_{i:04d}" for i in range(100)]
    g = build_knn_graph(X, idxs, metric=Metric.EUCLIDEAN, k=5)

    # 手动计算全量距离矩阵
    from src.core.batch_distance import batch_distance_matrix
    D_full = batch_distance_matrix(X, X, metric=Metric.EUCLIDEAN)

    for i in range(100):
        for j in range(g.k):
            expected = float(D_full[i, int(g.indices[i, j])])
            actual = float(g.distances[i, j])
            assert actual == pytest.approx(expected, abs=1e-4), (
                f"节点 {i} 第 {j} 个邻居距离不自洽："
                f"graph={actual} vs full_matrix={expected}"
            )


# ---------------------------------------------------------------------------
# 与 BruteForce search 对照（核心验收）
# ---------------------------------------------------------------------------


def _bruteforce_neighbors_excluding_self(
    X: np.ndarray, idxs: list, i: int, k: int, metric
) -> list:
    """BruteForce 检索节点 i 的 k 个近邻（排除自身）。

    BruteForce.search 会把自身（distance=0）作为最近的命中返回；
    这里剔除自身再返回，与 KNN 图（默认 exclude_self）行为对齐。
    """
    bf = BruteForceIndex(dim=X.shape[1], metric=metric)
    for j in range(X.shape[0]):
        bf.add(X[j], idxs[j])
    bf.build()
    hits = bf.search(X[i], k=k + 1)
    return [pid for pid, _ in hits if pid != idxs[i]][:k]


def test_matches_bruteforce_search_euclidean():
    """KNN 图每行 Top-K 与 BruteForceIndex.search（排除自身后）结果一致。"""
    rng = np.random.default_rng(seed=20260824)
    n, d, k = 500, 32, 10
    X = rng.standard_normal((n, d)).astype(np.float32)
    idxs = [f"EXAMPLE_{i:06d}" for i in range(n)]

    g = build_knn_graph(X, idxs, metric=Metric.EUCLIDEAN, k=k)

    # 抽样 20 个节点比对
    sample_idx = rng.choice(n, size=20, replace=False)
    for i in sample_idx:
        bf_ids = _bruteforce_neighbors_excluding_self(
            X, idxs, int(i), k, Metric.EUCLIDEAN
        )
        graph_ids = [g.idx_at(int(i), j) for j in range(k)]
        assert set(bf_ids) == set(graph_ids), (
            f"节点 {i}: BruteForce {bf_ids} vs KNNGraph {graph_ids}"
        )


def test_matches_bruteforce_search_cosine():
    """KNN 图与 BruteForce search 在 Cosine 距离下结果一致（排除自身）。"""
    rng = np.random.default_rng(seed=20260825)
    n, d, k = 200, 16, 5
    X = rng.standard_normal((n, d)).astype(np.float32)
    idxs = [f"P_{i:04d}" for i in range(n)]

    g = build_knn_graph(X, idxs, metric=Metric.COSINE, k=k)

    sample_idx = rng.choice(n, size=15, replace=False)
    for i in sample_idx:
        bf_ids = _bruteforce_neighbors_excluding_self(
            X, idxs, int(i), k, Metric.COSINE
        )
        graph_ids = [g.idx_at(int(i), j) for j in range(k)]
        assert set(bf_ids) == set(graph_ids), (
            f"Cosine 节点 {i}: BruteForce {bf_ids} vs KNNGraph {graph_ids}"
        )


def test_matches_bruteforce_search_manhattan():
    """KNN 图与 BruteForce search 在 Manhattan 距离下结果一致（排除自身）。"""
    rng = np.random.default_rng(seed=20260826)
    n, d, k = 200, 16, 5
    X = rng.standard_normal((n, d)).astype(np.float32)
    idxs = [f"P_{i:04d}" for i in range(n)]

    g = build_knn_graph(X, idxs, metric=Metric.MANHATTAN, k=k)

    sample_idx = rng.choice(n, size=15, replace=False)
    for i in sample_idx:
        bf_ids = _bruteforce_neighbors_excluding_self(
            X, idxs, int(i), k, Metric.MANHATTAN
        )
        graph_ids = [g.idx_at(int(i), j) for j in range(k)]
        assert set(bf_ids) == set(graph_ids), (
            f"Manhattan 节点 {i}: BruteForce {bf_ids} vs KNNGraph {graph_ids}"
        )


# ---------------------------------------------------------------------------
# 不同 metric 行为差异
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "metric_name",
    ["Euclidean", "CosineSimilarity", "Manhattan", "DotProduct"],
)
def test_build_with_all_metrics(metric_name):
    """4 种 metric 都能完成构建，形状 + 距离有效。"""
    rng = np.random.default_rng(seed=20260827)
    X = rng.standard_normal((100, 8)).astype(np.float32)
    idxs = [f"P_{i:04d}" for i in range(100)]
    g = build_knn_graph(X, idxs, metric=metric_name, k=5)

    assert g.shape == (100, 5)
    assert g.metric.value == Metric.coerce(metric_name).value
    # 距离必须是有限数值
    assert np.isfinite(g.distances).all()


def test_metric_behavior_differs_on_synthetic():
    """不同 metric 在稀疏 vs 稠密数据下 Top-K 重合率差异。

    构造：
    - 一组「方向相同但幅值不同」的向量（Cosine 应该把它们聚到一起，
      Euclidean 会按幅值排序差异）
    - 一组「原点对称」的向量（Cosine 完全一致，Euclidean 距离不同）
    """
    rng = np.random.default_rng(seed=20260828)
    # base 向量 + 多个缩放版本
    base = rng.standard_normal(8).astype(np.float32)
    X = np.stack(
        [base * scale for scale in [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]]
        + [rng.standard_normal(8).astype(np.float32) for _ in range(20)],
        axis=0,
    )
    n = X.shape[0]
    idxs = [f"P_{i:04d}" for i in range(n)]

    g_cos = build_knn_graph(X, idxs, metric=Metric.COSINE, k=5)
    g_euc = build_knn_graph(X, idxs, metric=Metric.EUCLIDEAN, k=5)

    # 第 0 个向量 = base * 0.1（最小幅值）
    # 在 Cosine 下，base*0.1 / base*0.5 / base*1.0 / base*2.0 / base*5.0 / base*10.0
    # 都完全共线，cos 距离 = 0 → 这 6 个互为最近邻
    cos_neighbors_idx0 = {int(g_cos.indices[0, j]) for j in range(5)}
    # 至少应该有 4 个是 1..5 这几个共线点（除了自身 0 以外）
    assert len(cos_neighbors_idx0 & {1, 2, 3, 4, 5}) >= 4, (
        f"Cosine 应当把 6 个共线向量聚到一起，实际邻居：{cos_neighbors_idx0}"
    )

    # Euclidean 下，base*0.1 应该最近接的是 base*0.5（而不是 base*10.0）
    euc_neighbors_idx0 = {int(g_euc.indices[0, j]) for j in range(5)}
    assert 1 in euc_neighbors_idx0, (
        f"Euclidean 下 base*0.1 最近邻应该是 base*0.5（位置 1），"
        f"实际邻居：{euc_neighbors_idx0}"
    )


# ---------------------------------------------------------------------------
# 边界条件
# ---------------------------------------------------------------------------


def test_n_zero_returns_empty():
    """N=0 时返回空 KNNGraph（不抛异常）。"""
    X = np.zeros((0, 4), dtype=np.float32)
    idxs: list[str] = []
    g = build_knn_graph(X, idxs, metric=Metric.EUCLIDEAN, k=3)

    assert g.shape == (0, 3)
    assert g.n_nodes == 0
    assert g.idxs == []


def test_n_one_excludes_self_returns_zero_padding():
    """N=1 + 排除自身：唯一邻居位置用 0 填充（不是错误）。"""
    X = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)
    idxs = ["PAT_000001"]
    g = build_knn_graph(X, idxs, metric=Metric.EUCLIDEAN, k=3)

    assert g.shape == (1, 3)
    # 全部填 0（这是 empty graph 的约定）
    assert (g.indices == 0).all()
    assert (g.distances == 0.0).all()


def test_n_one_includes_self_returns_self():
    """N=1 + include_self=True：唯一邻居就是自身。"""
    X = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)
    idxs = ["PAT_000001"]
    g = build_knn_graph(
        X, idxs, metric=Metric.EUCLIDEAN, k=1, include_self=True
    )

    assert g.shape == (1, 1)
    assert int(g.indices[0, 0]) == 0
    assert g.distances[0, 0] == pytest.approx(0.0, abs=1e-5)


def test_k_too_large_truncates_to_n_minus_1():
    """k >= N 时（exclude_self）实际邻居数被截断到 N-1。"""
    rng = np.random.default_rng(seed=20260829)
    X = rng.standard_normal((5, 4)).astype(np.float32)
    idxs = [f"P_{i:04d}" for i in range(5)]
    # k=100 时只能返回 N-1=4 个有效邻居；剩余位填 0
    g = build_knn_graph(X, idxs, metric=Metric.EUCLIDEAN, k=100)

    assert g.shape == (5, 100)
    # 每行的有效邻居数 = N-1=4
    # 通过 idx_at 验证前 4 个邻居都是有效的（idx 不重复）
    for i in range(5):
        seen = set()
        for j in range(4):
            nb_idx = int(g.indices[i, j])
            nb_pid = g.idx_at(i, j)
            assert nb_idx != i, f"自身出现在邻居列表：i={i}, j={j}"
            assert nb_pid not in seen, f"邻居重复：{nb_pid}"
            seen.add(nb_pid)


def test_k_too_large_with_include_self_truncates_to_n():
    """k >= N 时（include_self）实际邻居数被截断到 N。"""
    rng = np.random.default_rng(seed=20260830)
    X = rng.standard_normal((5, 4)).astype(np.float32)
    idxs = [f"P_{i:04d}" for i in range(5)]
    g = build_knn_graph(
        X, idxs, metric=Metric.EUCLIDEAN, k=100, include_self=True
    )

    assert g.shape == (5, 100)
    for i in range(5):
        # 第 0 个邻居必是自身
        assert int(g.indices[i, 0]) == i
        # 前 5 个位置各有不同邻居（包括自身）
        seen = set()
        for j in range(5):
            nb_idx = int(g.indices[i, j])
            seen.add(nb_idx)
        assert len(seen) == 5, f"前 5 个邻居应该有 5 个不同位置，实际 {seen}"


def test_k_must_be_positive():
    """k=0 时抛 ValueError。"""
    X = np.zeros((5, 3), dtype=np.float32)
    idxs = [f"P_{i:04d}" for i in range(5)]
    with pytest.raises(ValueError, match="k 必须 >= 1"):
        build_knn_graph(X, idxs, metric=Metric.EUCLIDEAN, k=0)


def test_k_negative_rejected():
    """k<0 时抛 ValueError。"""
    X = np.zeros((5, 3), dtype=np.float32)
    idxs = [f"P_{i:04d}" for i in range(5)]
    with pytest.raises(ValueError, match="k 必须 >= 1"):
        build_knn_graph(X, idxs, metric=Metric.EUCLIDEAN, k=-1)


def test_len_mismatch_raises():
    """len(idxs) != N 时抛 ValueError。"""
    X = np.zeros((5, 3), dtype=np.float32)
    idxs = [f"P_{i:04d}" for i in range(3)]  # 只有 3 个
    with pytest.raises(ValueError, match="len"):
        build_knn_graph(X, idxs, metric=Metric.EUCLIDEAN, k=3)


def test_empty_idx_string_rejected():
    """idxs 含空字符串时抛 ValueError。"""
    X = np.zeros((3, 2), dtype=np.float32)
    idxs = ["A", "", "C"]
    with pytest.raises(ValueError, match="空字符串"):
        build_knn_graph(X, idxs, metric=Metric.EUCLIDEAN, k=2)


def test_non_str_idx_rejected():
    """idxs 含非 str 时抛 ValueError。"""
    X = np.zeros((3, 2), dtype=np.float32)
    idxs = ["A", 123, "C"]
    with pytest.raises(ValueError, match="不是 str"):
        build_knn_graph(X, idxs, metric=Metric.EUCLIDEAN, k=2)


def test_unknown_metric_rejected():
    """未知 metric 时 Metric.coerce 抛 ValueError。"""
    X = np.zeros((3, 2), dtype=np.float32)
    idxs = ["A", "B", "C"]
    with pytest.raises(ValueError, match="未知 Metric"):
        build_knn_graph(X, idxs, metric="BogusMetric", k=2)


def test_X_not_2d_rejected():
    """X 不是 2D 时抛 ValueError。"""
    X = np.zeros(5, dtype=np.float32)
    idxs = [f"P_{i:04d}" for i in range(5)]
    with pytest.raises(ValueError, match="2D"):
        build_knn_graph(X, idxs, metric=Metric.EUCLIDEAN, k=2)


def test_X_dim_zero_rejected():
    """X.shape[1] == 0 时抛 ValueError。"""
    X = np.zeros((3, 0), dtype=np.float32)
    idxs = [f"P_{i:04d}" for i in range(3)]
    with pytest.raises(ValueError, match="维度"):
        build_knn_graph(X, idxs, metric=Metric.EUCLIDEAN, k=2)


# ---------------------------------------------------------------------------
# 稳定排序 + 确定性
# ---------------------------------------------------------------------------


def test_stable_sort_same_distance_by_idx():
    """手工构造：节点 0 与 1/2/3 等距 → 邻居按 idx 升序稳定排序。"""
    # 节点 0 = (0, 0)
    # 节点 1 = (1, 0)   距 0 = 1
    # 节点 2 = (0, 1)   距 0 = 1
    # 节点 3 = (-1, 0)  距 0 = 1
    # 节点 4 = (0, -1)  距 0 = 1
    X = np.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [-1.0, 0.0],
            [0.0, -1.0],
        ],
        dtype=np.float32,
    )
    idxs = ["PAT_000003", "PAT_000001", "PAT_000002", "PAT_000005", "PAT_000004"]
    g = build_knn_graph(X, idxs, metric=Metric.EUCLIDEAN, k=4)

    # 节点 0 (PAT_000003) 的邻居：1, 2, 5, 4 → idx 升序 = 1, 2, 4, 5
    # 对应病案号：PAT_000001, PAT_000002, PAT_000004, PAT_000005
    expected_neighbors = ["PAT_000001", "PAT_000002", "PAT_000004", "PAT_000005"]
    actual_neighbors = [g.idx_at(0, j) for j in range(4)]
    assert actual_neighbors == expected_neighbors, (
        f"距离相等时邻居应按 idx 升序：实际 {actual_neighbors}，"
        f"期望 {expected_neighbors}"
    )


def test_repeated_build_is_deterministic():
    """同样输入重复构建 KNN 图结果完全一致。"""
    rng = np.random.default_rng(seed=20260831)
    X = rng.standard_normal((50, 8)).astype(np.float32)
    idxs = [f"P_{i:04d}" for i in range(50)]

    g1 = build_knn_graph(X, idxs, metric=Metric.EUCLIDEAN, k=5)
    g2 = build_knn_graph(X, idxs, metric=Metric.EUCLIDEAN, k=5)

    np.testing.assert_array_equal(g1.indices, g2.indices)
    np.testing.assert_array_equal(g1.distances, g2.distances)


def test_neighbor_helper_method():
    """neighbor(i, j) 返回的 Neighbor 对象 idx + distance 与图一致。"""
    rng = np.random.default_rng(seed=20260901)
    X = rng.standard_normal((20, 4)).astype(np.float32)
    idxs = [f"P_{i:04d}" for i in range(20)]
    g = build_knn_graph(X, idxs, metric=Metric.EUCLIDEAN, k=3)

    for i in range(20):
        for j in range(3):
            nb = g.neighbor(i, j)
            assert nb.idx() == g.idx_at(i, j)
            assert nb.distance() == pytest.approx(float(g.distances[i, j]))


def test_idx_at_out_of_bounds_raises():
    """idx_at(i, j) 越界时抛 IndexError。"""
    X = np.zeros((5, 2), dtype=np.float32)
    idxs = [f"P_{i:04d}" for i in range(5)]
    g = build_knn_graph(X, idxs, metric=Metric.EUCLIDEAN, k=3)

    with pytest.raises(IndexError):
        g.idx_at(10, 0)  # i 越界
    with pytest.raises(IndexError):
        g.idx_at(0, 10)  # j 越界


# ---------------------------------------------------------------------------
# 性能冒烟（不是硬验收，软警告）
# ---------------------------------------------------------------------------


def test_performance_smoke_500x32_k10():
    """500×32 k=10 构建时间 < 5s（软性能目标，便于回归时发现严重退化）。"""
    import time
    rng = np.random.default_rng(seed=20260902)
    X = rng.standard_normal((500, 32)).astype(np.float32)
    idxs = [f"P_{i:06d}" for i in range(500)]

    start = time.perf_counter()
    g = build_knn_graph(X, idxs, metric=Metric.EUCLIDEAN, k=10)
    elapsed = time.perf_counter() - start
    assert g.shape == (500, 10)
    # 软性能断言（500×32×500 = 800 万次距离计算）
    assert elapsed < 5.0, f"500×32 k=10 构建耗时 {elapsed:.2f}s 超过 5s 阈值"
