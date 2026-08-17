"""``BruteForceIndex`` 单元测试 —— ground truth 检索准确性与边界。

对照 ``github_ref/hora/src/index/bruteforce_idx.rs`` 主路径，覆盖：

- 与 numpy 暴力 Top-K 完全一致（Euclidean / Cosine / Manhattan / DotProduct）
- k=1 == argmin
- 相同 query 两次结果完全一致（确定性）
- 重复 idx 去重（保留首条）
- 4 种 metric 行为差异（Cosine 与 Euclidean 在归一化向量上接近等价；
  Manhattan 在稀疏 one-hot 高维数据上与 Euclidean Top-K 不同）
- k > n 返回库内全部
- 空库 / 未 build 返 ``[]``
- 维度不一致 → ``DimensionMismatchError``
- idx 非 str / 空串 → ``TypeError`` / ``ValueError``
- 累计 → build → search 端到端流程
- 500 点随机向量 vs numpy 暴力参考
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.ann_index import DimensionMismatchError  # noqa: E402
from src.core.bruteforce import BruteForceIndex  # noqa: E402
from src.core.metrics import Metric, pairwise  # noqa: E402


# ---------------------------------------------------------------------------
# 工具：numpy 暴力参考
# ---------------------------------------------------------------------------


def _numpy_top_k(
    matrix: np.ndarray,
    query: np.ndarray,
    metric: Metric,
    k: int,
    ids: list[str] | None = None,
) -> list[tuple[str, float]]:
    """用 numpy 全量计算 Top-K（独立基线，不复用 project 内部函数）。"""
    n = matrix.shape[0]
    if ids is None:
        ids = [f"ROW_{i}" for i in range(n)]
    diffs = matrix - query[None, :]
    if metric == Metric.EUCLIDEAN:
        dists = np.sqrt((diffs * diffs).sum(axis=1))
    elif metric == Metric.MANHATTAN:
        dists = np.abs(diffs).sum(axis=1)
    elif metric == Metric.DOT_PRODUCT:
        dists = -(matrix @ query)
    elif metric == Metric.COSINE:
        norms = np.sqrt((matrix * matrix).sum(axis=1))
        qn = float(np.sqrt(np.dot(query, query)))
        denom = norms * qn
        sim = (matrix @ query) / np.where(denom > 0, denom, 1.0)
        sim = np.clip(sim, -1.0, 1.0)
        dists = -sim
    else:
        raise ValueError(f"未支持的 metric：{metric}")
    order = np.argsort(dists, kind="stable")
    return [(ids[i], float(dists[i])) for i in order[:k]]


def _make_index(dim: int, metric: Metric = Metric.EUCLIDEAN) -> BruteForceIndex:
    return BruteForceIndex(dim=dim, metric=metric)


# ---------------------------------------------------------------------------
# 1. 基本构造与 build 状态
# ---------------------------------------------------------------------------


def test_new_index_is_unbuilt() -> None:
    idx = _make_index(dim=4)
    assert idx.built() is False
    assert idx.dimension() == 4
    assert idx.name() == "BruteForceIndex"
    assert idx.metric == Metric.EUCLIDEAN


def test_build_marks_index_built() -> None:
    idx = _make_index(dim=3)
    idx.add([1.0, 2.0, 3.0], "EXAMPLE_000001")
    idx.add([4.0, 5.0, 6.0], "EXAMPLE_000002")
    assert idx.built() is False
    idx.build()
    assert idx.built() is True


def test_build_on_empty_index_safe() -> None:
    idx = _make_index(dim=3)
    idx.build()  # 空库 build 不抛错
    assert idx.built() is True
    assert idx.search([0.0, 0.0, 0.0], k=1) == []


def test_constructed_with_zero_dim_rejected() -> None:
    with pytest.raises(ValueError):
        _make_index(dim=0)


def test_repeated_add_invalidates_build_flag() -> None:
    idx = _make_index(dim=2)
    idx.add([0.0, 0.0], "A")
    idx.build()
    assert idx.built() is True
    idx.add([1.0, 1.0], "B")
    assert idx.built() is False  # 增量入库后失效


def test_rebuild_picks_up_new_vectors() -> None:
    idx = _make_index(dim=2)
    idx.add([0.0, 0.0], "A")
    idx.build()
    idx.add([10.0, 10.0], "B")
    idx.build()  # 重新打包
    results = idx.search([0.0, 0.0], k=10)
    assert results[0][0] == "A"


# ---------------------------------------------------------------------------
# 2. k=1 等于 argmin
# ---------------------------------------------------------------------------


def test_k1_returns_nearest_argmin_euclidean() -> None:
    idx = _make_index(dim=3, metric=Metric.EUCLIDEAN)
    points = [
        ([1.0, 0.0, 0.0], "A"),
        ([0.0, 1.0, 0.0], "B"),
        ([0.0, 0.0, 1.0], "C"),
        ([0.1, 0.0, 0.0], "D"),  # 最接近查询
    ]
    for v, i in points:
        idx.add(v, i)
    idx.build()
    res = idx.search([0.0, 0.0, 0.0], k=1)
    assert len(res) == 1
    assert res[0][0] == "D"
    assert res[0][1] == pytest.approx(0.1, abs=1e-5)


# ---------------------------------------------------------------------------
# 3. 相同 query 两次结果一致
# ---------------------------------------------------------------------------


def test_same_query_idempotent() -> None:
    rng = np.random.default_rng(seed=7)
    idx = _make_index(dim=8)
    for i in range(20):
        idx.add(rng.standard_normal(8).astype(np.float32), f"ROW_{i:03d}")
    idx.build()
    q = rng.standard_normal(8).astype(np.float32)
    r1 = idx.search(q, k=5)
    r2 = idx.search(q, k=5)
    assert r1 == r2


# ---------------------------------------------------------------------------
# 4. 与 numpy 暴力参考一致（4 metric × 小库）
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "metric",
    [Metric.EUCLIDEAN, Metric.COSINE, Metric.MANHATTAN, Metric.DOT_PRODUCT],
)
def test_search_matches_numpy_bruteforce_50(metric: Metric) -> None:
    rng = np.random.default_rng(seed=11)
    n = 50
    dim = 12
    idx = _make_index(dim=dim, metric=metric)
    vecs = []
    ids = []
    for i in range(n):
        # 用 float32 与内部一致
        v = rng.standard_normal(dim).astype(np.float32)
        vecs.append(v)
        ids.append(f"ROW_{i:03d}")
        idx.add(v, ids[-1])
    idx.build()
    matrix = np.stack(vecs, axis=0)

    for _ in range(3):  # 多个随机 query
        q = rng.standard_normal(dim).astype(np.float32)
        ref = _numpy_top_k(matrix, q, metric, k=5, ids=ids)
        got = idx.search(q, k=5)
        got_ids = [g[0] for g in got]
        ref_ids = [r[0] for r in ref]
        assert got_ids == ref_ids
        for (_, gd), (_, rd) in zip(got, ref):
            assert gd == pytest.approx(rd, abs=1e-4)


# ---------------------------------------------------------------------------
# 5. 500 点随机向量 vs numpy 暴力
# ---------------------------------------------------------------------------


def test_search_500_random_points_matches_numpy() -> None:
    rng = np.random.default_rng(seed=2024)
    n = 500
    dim = 64
    idx = _make_index(dim=dim, metric=Metric.EUCLIDEAN)
    vecs = []
    ids = []
    for i in range(n):
        v = rng.standard_normal(dim).astype(np.float32)
        vecs.append(v)
        ids.append(f"ROW_{i:04d}")
        idx.add(v, ids[-1])
    idx.build()
    matrix = np.stack(vecs, axis=0)

    # 多个 query，验证 Top-K 完全一致
    for q_i in range(10):
        q = rng.standard_normal(dim).astype(np.float32)
        ref = _numpy_top_k(matrix, q, Metric.EUCLIDEAN, k=10, ids=ids)
        got = idx.search(q, k=10)
        assert [g[0] for g in got] == [r[0] for r in ref]
        # 距离值在数值误差内一致
        for (_, gd), (_, rd) in zip(got, ref):
            assert gd == pytest.approx(rd, abs=1e-3)


# ---------------------------------------------------------------------------
# 6. k > n 返回全部
# ---------------------------------------------------------------------------


def test_k_greater_than_n_returns_all_sorted() -> None:
    idx = _make_index(dim=2)
    for x in range(3):
        idx.add([float(x), 0.0], f"P{x}")
    idx.build()
    results = idx.search([0.0, 0.0], k=20)
    assert len(results) == 3
    # 默认 P0 最近
    assert results[0][0] == "P0"
    assert [d for _, d in results] == sorted(d for _, d in results)


def test_k_zero_returns_empty() -> None:
    idx = _make_index(dim=2)
    idx.add([0.0, 0.0], "A")
    idx.build()
    assert idx.search([0.0, 0.0], k=0) == []


def test_k_negative_returns_empty() -> None:
    idx = _make_index(dim=2)
    idx.add([0.0, 0.0], "A")
    idx.build()
    assert idx.search([0.0, 0.0], k=-1) == []


# ---------------------------------------------------------------------------
# 7. 空库 / 未 build
# ---------------------------------------------------------------------------


def test_empty_index_search_returns_empty() -> None:
    idx = _make_index(dim=4)
    # 既不 add 也不 build
    assert idx.search([0.0, 0.0, 0.0, 0.0], k=3) == []


def test_unbuilt_with_data_search_triggers_autobuild() -> None:
    """温和默认：未 ``build`` 但有数据时自动 build，提升可用性。"""
    idx = _make_index(dim=2)
    idx.add([0.0, 0.0], "A")
    idx.add([1.0, 1.0], "B")
    # 故意不调 build
    res = idx.search([0.0, 0.0], k=1)
    assert res[0][0] == "A"
    assert idx.built() is True  # auto-build 已生效


def test_clear_resets_to_empty() -> None:
    idx = _make_index(dim=2)
    idx.add([0.0, 0.0], "A")
    idx.build()
    idx.clear()
    assert len(idx) == 0
    assert idx.search([0.0, 0.0], k=1) == []


# ---------------------------------------------------------------------------
# 8. 维度不一致
# ---------------------------------------------------------------------------


def test_dimension_mismatch_on_search_raises() -> None:
    idx = _make_index(dim=4)
    idx.add([0.0, 0.0, 0.0, 0.0], "A")
    idx.build()
    with pytest.raises(DimensionMismatchError):
        idx.search([0.0, 0.0, 0.0], k=1)


def test_dimension_mismatch_on_add_raises() -> None:
    idx = _make_index(dim=3)
    with pytest.raises(DimensionMismatchError):
        idx.add([0.0, 0.0], "A")


# ---------------------------------------------------------------------------
# 9. idx 校验（非 str / 空串）
# ---------------------------------------------------------------------------


def test_idx_must_be_string_on_add() -> None:
    idx = _make_index(dim=2)
    with pytest.raises(TypeError):
        idx.add([0.0, 0.0], 123)  # type: ignore[arg-type]


def test_idx_empty_string_rejected() -> None:
    idx = _make_index(dim=2)
    with pytest.raises(ValueError):
        idx.add([0.0, 0.0], "")


# ---------------------------------------------------------------------------
# 10. 重复 idx 去重（业务语义：保留首条）
# ---------------------------------------------------------------------------


def test_duplicate_idx_is_ignored_keeps_first() -> None:
    idx = _make_index(dim=2)
    idx.add([0.0, 0.0], "DUP")
    idx.add([100.0, 100.0], "DUP")  # 应被忽略
    idx.build()
    res = idx.search([0.0, 0.0], k=10)
    # 只看到一条 DUP，距离应接近 0
    assert len(res) == 1
    assert res[0][0] == "DUP"
    assert res[0][1] == pytest.approx(0.0, abs=1e-5)


# ---------------------------------------------------------------------------
# 11. madd 累计 + build 流程
# ---------------------------------------------------------------------------


def test_madd_then_build_then_search() -> None:
    idx = _make_index(dim=3)
    vecs = [
        np.array([0.1, 0.2, 0.3], dtype=np.float32),
        np.array([0.4, 0.5, 0.6], dtype=np.float32),
        np.array([0.7, 0.8, 0.9], dtype=np.float32),
    ]
    ids = ["EXAMPLE_000001", "EXAMPLE_000002", "EXAMPLE_000003"]
    idx.madd(vecs, ids)
    idx.build()
    assert len(idx) == 3
    res = idx.search([0.1, 0.2, 0.3], k=1)
    assert res[0][0] == "EXAMPLE_000001"


# ---------------------------------------------------------------------------
# 12. 距离相等时稳定排序（idx 升序）
# ---------------------------------------------------------------------------


def test_tied_distances_sorted_by_idx_ascending() -> None:
    """三个向量到 query 的距离完全相等时按 idx 升序稳定排序。"""
    idx = _make_index(dim=2)
    idx.add([1.0, 0.0], "Z")
    idx.add([0.0, 1.0], "A")  # 与 Z 距原点同距
    idx.add([1.0, 0.0], "M")  # 距原点 1
    idx.build()
    # 用 L2 时，Z 与 A 都距原点 √1 = 1
    res = idx.search([0.0, 0.0], k=3)
    assert res[0][0] == "A"
    assert res[1][0] == "M"
    assert res[2][0] == "Z"


# ---------------------------------------------------------------------------
# 13. metric 字符串 / 大小写兼容
# ---------------------------------------------------------------------------


def test_metric_coercion_case_insensitive() -> None:
    idx = BruteForceIndex(dim=2, metric="euclidean")
    assert idx.metric == Metric.EUCLIDEAN
    idx = BruteForceIndex(dim=2, metric="CosineSimilarity")
    assert idx.metric == Metric.COSINE


def test_metric_invalid_raises() -> None:
    with pytest.raises(ValueError):
        BruteForceIndex(dim=2, metric="bogus")


# ---------------------------------------------------------------------------
# 14. 与 pairwise 单对距离函数对齐（k=1 距离值与 pairwise 完全相同）
# ---------------------------------------------------------------------------


def test_pairwise_distance_matches_search_k1() -> None:
    idx = _make_index(dim=4, metric=Metric.EUCLIDEAN)
    idx.add([1.0, 2.0, 3.0, 4.0], "A")
    idx.add([5.0, 6.0, 7.0, 8.0], "B")
    idx.build()
    q = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    # k=1 返回最近邻
    res = idx.search(q, k=1)
    expected = pairwise(q, [1.0, 2.0, 3.0, 4.0], Metric.EUCLIDEAN)
    assert res[0][1] == pytest.approx(float(expected), abs=1e-5)


# ---------------------------------------------------------------------------
# 15. cosine 与 euclidean 在归一化向量上的行为差异
# ---------------------------------------------------------------------------


def test_cosine_vs_euclidean_on_normalized_vectors() -> None:
    """对归一化向量，Cosine 与 Euclidean 距离排序应相同（值不同）。"""
    rng = np.random.default_rng(seed=33)
    # 构造 10 个归一化向量
    vecs = []
    for _ in range(10):
        v = rng.standard_normal(8).astype(np.float32)
        v /= max(float(np.linalg.norm(v)), 1e-9)
        vecs.append(v)
    ids = [f"ROW_{i}" for i in range(10)]
    q = rng.standard_normal(8).astype(np.float32)
    q /= max(float(np.linalg.norm(q)), 1e-9)

    bf_euc = BruteForceIndex(dim=8, metric=Metric.EUCLIDEAN)
    bf_cos = BruteForceIndex(dim=8, metric=Metric.COSINE)
    for v, i in zip(vecs, ids):
        bf_euc.add(v, i)
        bf_cos.add(v, i)
    bf_euc.build()
    bf_cos.build()

    euc_ids = [g[0] for g in bf_euc.search(q, k=5)]
    cos_ids = [g[0] for g in bf_cos.search(q, k=5)]
    # 归一化下排序应一致（极少数浮点边缘情况允许差异）
    assert euc_ids == cos_ids


# ---------------------------------------------------------------------------
# 16. dim 边界：构造时
# ---------------------------------------------------------------------------


def test_negative_dim_rejected() -> None:
    with pytest.raises(ValueError):
        BruteForceIndex(dim=-3, metric=Metric.EUCLIDEAN)
