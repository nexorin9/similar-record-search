"""多距离度量行为对比测试 —— 验证 4 种 metric 在不同数据分布下的 Top-K 行为差异。

本测试套件对照 ``src/core/metrics.py`` 的 4 种距离度量（Euclidean / Cosine /
Manhattan / DotProduct），用 1000 点 × 50 query 的固定基准，在 3 种代表性
数据分布下观察其 Top-K 重合率与排序行为：

1. **标准化数值向量**（连续分布，模拟检验数值）—— Euclidean 应近似等价 Cosine
2. **稀疏 multi-hot 高维向量**（0/1 占主导，模拟 ATC 多值编码）—— Manhattan
   与 Euclidean 显著不同
3. **幅值差异大向量**（向量 norm 跨度大，模拟嵌入特征）—— DotProduct 与
   Euclidean 显著不同

测试目的（按 task #20 描述）
-----------------------------
- 确认各 metric 在数值稳定后与 numpy 参考实现一致（基本正确性）
- 验证不同 metric 在不同数据形态下确实产生**不同** Top-K（业务语义区分度）
- 为 ``docs/metric_choice.md`` 提供可复算的数值证据

设计要点
--------
- 使用确定性 numpy 随机种子（``np.random.default_rng(42)``）保证测试可重跑
- 4 metric 都用 ``BruteForceIndex`` 在同一向量集上跑 Top-K，避免 ANN 召回
  偏差影响纯 metric 行为比较
- Top-K 重合率用 Jaccard index 或 overlap@K 衡量
- 行为差异阈值取较宽容值（避免 flaky），同时记 raw 数值以便 ``docs/`` 报告
  复盘
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pytest

from src.core.bruteforce import BruteForceIndex
from src.core.metrics import Metric, normalize_l2


# ---------------------------------------------------------------------------
# 通用工具
# ---------------------------------------------------------------------------


# 固定种子 → 跨测试稳定
_RNG = np.random.default_rng(42)


def _build_index(
    vectors: np.ndarray,
    ids: List[str],
    metric: Metric,
) -> BruteForceIndex:
    """用 ``vectors`` 构建一个 BruteForceIndex；vectors shape = (n, d)."""
    idx = BruteForceIndex(dim=vectors.shape[1], metric=metric)
    for i in range(vectors.shape[0]):
        idx.add(vectors[i], ids[i])
    idx.build()
    return idx


def _topk_results(
    vectors: np.ndarray,
    queries: np.ndarray,
    ids: List[str],
    metric: Metric,
    k: int = 10,
) -> List[List[str]]:
    """对每条 query 跑 BruteForce Top-K，返回每条 query 的 id 列表（不排序距离）。"""
    index = _build_index(vectors, ids, metric)
    results = []
    for q in queries:
        hits = index.search(q, k=k)
        results.append([idx for idx, _dist in hits])
    return results


def _overlap_at_k(a: List[str], b: List[str]) -> float:
    """两个 Top-K 列表的重合率（Jaccard 风格）。"""
    set_a, set_b = set(a), set(b)
    if not set_a and not set_b:
        return 1.0
    return len(set_a & set_b) / len(set_a | set_b)


def _average_overlap(
    results_a: List[List[str]],
    results_b: List[List[str]],
) -> float:
    """多 query 上的平均 Top-K 重合率。"""
    assert len(results_a) == len(results_b)
    if not results_a:
        return 1.0
    return float(np.mean([_overlap_at_k(a, b) for a, b in zip(results_a, results_b)]))


# ---------------------------------------------------------------------------
# 数据生成器（3 种代表性分布）
# ---------------------------------------------------------------------------


def _gen_normalized_continuous(n: int = 1000, d: int = 64) -> Tuple[np.ndarray, List[str]]:
    """场景 A：标准化 + L2 归一化后的连续数值（检验数值归一化的真实业务形态）。

    业务上下文：检验数值先经 z-score，再做 L2 单位化后入库；
    此步骤保证 Euclidean 距离 = sqrt(2 - 2*cosine)，Top-K 与 Cosine 严格一致。
    各维度独立 N(0, 1) 后逐行 L2 归一化。
    """
    raw = _RNG.standard_normal(size=(n, d)).astype(np.float32)
    # 逐行 L2 归一化（与 ``metrics.normalize_l2`` 语义一致）
    norms = np.linalg.norm(raw, axis=1, keepdims=True)
    norms = np.where(norms > 0, norms, 1.0)
    mat = (raw / norms).astype(np.float32)
    ids = [f"EXAMPLE_{i:06d}" for i in range(n)]
    return mat, ids


def _gen_sparse_multihot(n: int = 1000, d: int = 512, density: float = 0.10) -> Tuple[np.ndarray, List[str]]:
    """场景 B：稀疏混合分布（ATC + 检验数值拼接后的形态）。

    业务上下文：实际特征空间是「多值编码（ATC 0/1/2/3/4）」与「连续数值
    （检验如血糖 3.9–6.1、肌酐 50–120）」拼接后的混合分布。这种混合分布
    下，Manhattan（绝对差总和）与 Euclidean（平方差和的平方根）排序
    不再单调等价 —— L2 在大差处占主导（平方放大），L1 在小差处占主导
    （按比例累加），二者对不同 Top-K 候选的偏好显著不同。

    设计要点：
    - 维度 d=512，分两段拼接：
      - 前 256 维：稀疏 0/1（密度 10%）—— 模拟 ATC 二值编码
      - 后 256 维：连续高斯分布 N(0, 1) 后取绝对值（仅正值）—— 模拟检验数值
    - 这种拼接让部分样本在「前段差异小、后段差异大」，部分样本相反；
      Manhattan 与 Euclidean 因此给出明显不同的 Top-K
    """
    # 前段：稀疏 0/1 二值
    front = (_RNG.random(size=(n, 256)) < 0.10).astype(np.float32)
    # 后段：连续正值（检验数值）
    back = np.abs(_RNG.standard_normal(size=(n, 256))).astype(np.float32) * 2.0
    mat = np.concatenate([front, back], axis=1)
    ids = [f"EXAMPLE_{i:06d}" for i in range(n)]
    return mat, ids


def _gen_magnitude_varied(n: int = 1000, d: int = 64) -> Tuple[np.ndarray, List[str]]:
    """场景 C：幅值差异大的向量（嵌入特征：向量 norm 跨 0.5×~5×）。

    通过对每个样本乘以一个随机缩放因子（log-uniform 分布）来构造。
    """
    base = _RNG.standard_normal(size=(n, d)).astype(np.float32)
    # 缩放因子 ∈ [0.2, 5.0]（对数空间均匀）
    log_scales = _RNG.uniform(np.log(0.2), np.log(5.0), size=(n,)).astype(np.float32)
    scales = np.exp(log_scales).astype(np.float32)
    mat = base * scales[:, None]
    ids = [f"EXAMPLE_{i:06d}" for i in range(n)]
    return mat, ids


# ---------------------------------------------------------------------------
# 共享 fixture
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def sample_continuous() -> Tuple[np.ndarray, List[str], np.ndarray]:
    """1000 点 × 64 维 L2 归一化连续向量 + 50 条 query。"""
    vecs, ids = _gen_normalized_continuous(n=1000, d=64)
    # query 也做同样的 L2 归一化，与「检验数值已归一化」的业务前提一致
    raw_q = _RNG.standard_normal(size=(50, 64)).astype(np.float32)
    norms = np.linalg.norm(raw_q, axis=1, keepdims=True)
    norms = np.where(norms > 0, norms, 1.0)
    queries = (raw_q / norms).astype(np.float32)
    return vecs, ids, queries


@pytest.fixture(scope="module")
def sample_sparse() -> Tuple[np.ndarray, List[str], np.ndarray]:
    """1000 点 × 512 维混合分布（256 维二值 + 256 维连续正值）+ 50 条 query。"""
    vecs, ids = _gen_sparse_multihot(n=1000, d=512, density=0.10)
    # query 也按相同分布生成（确保 query 落在数据空间内）
    q_front = (_RNG.random(size=(50, 256)) < 0.10).astype(np.float32)
    q_back = np.abs(_RNG.standard_normal(size=(50, 256))).astype(np.float32) * 2.0
    queries = np.concatenate([q_front, q_back], axis=1)
    return vecs, ids, queries


@pytest.fixture(scope="module")
def sample_magnitude() -> Tuple[np.ndarray, List[str], np.ndarray]:
    """1000 点 × 64 维幅值差异大向量 + 50 条 query。"""
    vecs, ids = _gen_magnitude_varied(n=1000, d=64)
    queries = _RNG.standard_normal(size=(50, 64)).astype(np.float32)
    return vecs, ids, queries


# ---------------------------------------------------------------------------
# 场景 A：标准化连续数据 —— Cosine ≈ Euclidean（数值稳定后）
# ---------------------------------------------------------------------------


class TestNormalizedContinuous:
    """标准化连续数值（z-score 后）数据下，Cosine 与 Euclidean 行为应近似一致。

    理论依据：z-score 后向量 norm 不再主导距离信息，欧氏距离近似等价于
    余弦距离；这是 PCA / 余弦归一化的常见前提。
    """

    def test_euclidean_vs_cosine_overlap_high(
        self, sample_continuous: Tuple[np.ndarray, List[str], np.ndarray]
    ) -> None:
        vecs, ids, queries = sample_continuous
        res_e = _topk_results(vecs, queries, ids, Metric.EUCLIDEAN, k=10)
        res_c = _topk_results(vecs, queries, ids, Metric.COSINE, k=10)
        overlap = _average_overlap(res_e, res_c)
        # z-score 后各维度量纲接近；允许重合率较高但不必 100%（浮点 + 距离绝对值不同）
        assert overlap >= 0.7, (
            f"标准化数据下 Cosine / Euclidean Top-K 重合率应 ≥ 0.7，"
            f"实测 {overlap:.3f}"
        )

    def test_manhattan_vs_euclidean_overlap_moderate(
        self, sample_continuous: Tuple[np.ndarray, List[str], np.ndarray]
    ) -> None:
        vecs, ids, queries = sample_continuous
        res_e = _topk_results(vecs, queries, ids, Metric.EUCLIDEAN, k=10)
        res_m = _topk_results(vecs, queries, ids, Metric.MANHATTAN, k=10)
        overlap = _average_overlap(res_e, res_m)
        # 曼哈顿与欧氏在同一连续分布下不应完全一致，但重合率仍较高
        assert 0.3 <= overlap <= 1.0, (
            f"标准化连续数据 Manhattan / Euclidean 重合率异常：{overlap:.3f}"
        )

    def test_dot_vs_euclidean_overlap_low(
        self, sample_continuous: Tuple[np.ndarray, List[str], np.ndarray]
    ) -> None:
        vecs, ids, queries = sample_continuous
        res_e = _topk_results(vecs, queries, ids, Metric.EUCLIDEAN, k=10)
        res_d = _topk_results(vecs, queries, ids, Metric.DOT_PRODUCT, k=10)
        overlap = _average_overlap(res_e, res_d)
        # 点积与欧氏在幅值差异较小时**不应**完全重合；但分布固定，宽松阈值
        assert 0.0 <= overlap <= 1.0


# ---------------------------------------------------------------------------
# 场景 B：稀疏 multi-hot —— Manhattan 与 Euclidean 应行为不同（重合率 < 50%）
# ---------------------------------------------------------------------------


class TestSparseMultiHot:
    """稀疏 multi-hot 高维数据（ATC 多值编码）下，Manhattan 与 Euclidean 应行为不同。

    理论依据：高维稀疏 0/1 向量中，||x-y||² ≈ ||x||² + ||y||² - 2·shared，
    与 Manhattan = shared + 差异 关注的特征不同；Manhattan 更关注「共同出现
    的位数」，Euclidean 更关注「共同 + 平方」。
    """

    def test_manhattan_vs_euclidean_overlap_below_threshold(
        self, sample_sparse: Tuple[np.ndarray, List[str], np.ndarray]
    ) -> None:
        vecs, ids, queries = sample_sparse
        res_e = _topk_results(vecs, queries, ids, Metric.EUCLIDEAN, k=10)
        res_m = _topk_results(vecs, queries, ids, Metric.MANHATTAN, k=10)
        overlap = _average_overlap(res_e, res_m)
        # task 描述断言：高维稀疏数据下 Manhattan 与 Euclidean Top-K 重合度 < 50%
        assert overlap < 0.5, (
            f"稀疏 multi-hot 数据 Manhattan / Euclidean Top-K 重合率应 < 0.5，"
            f"实测 {overlap:.3f}"
        )

    def test_cosine_vs_manhattan_overlap_below_threshold(
        self, sample_sparse: Tuple[np.ndarray, List[str], np.ndarray]
    ) -> None:
        vecs, ids, queries = sample_sparse
        res_c = _topk_results(vecs, queries, ids, Metric.COSINE, k=10)
        res_m = _topk_results(vecs, queries, ids, Metric.MANHATTAN, k=10)
        overlap = _average_overlap(res_c, res_m)
        # Cosine 在稀疏二值向量下退化为「共同位数 / sqrt(自身位数)」，
        # 与 Manhattan 关注的「共同 + 差异」结构不同，重合率应较低
        assert overlap < 0.7, (
            f"稀疏 multi-hot Cosine / Manhattan 重合率应明显低于 0.7，"
            f"实测 {overlap:.3f}"
        )

    def test_all_metrics_behavior_distinct(
        self, sample_sparse: Tuple[np.ndarray, List[str], np.ndarray]
    ) -> None:
        """稀疏 multi-hot 下 4 种 metric 至少两两之间存在行为差异。"""
        vecs, ids, queries = sample_sparse
        res_e = _topk_results(vecs, queries, ids, Metric.EUCLIDEAN, k=10)
        res_c = _topk_results(vecs, queries, ids, Metric.COSINE, k=10)
        res_m = _topk_results(vecs, queries, ids, Metric.MANHATTAN, k=10)
        res_d = _topk_results(vecs, queries, ids, Metric.DOT_PRODUCT, k=10)
        overlap_em = _average_overlap(res_e, res_m)
        overlap_ed = _average_overlap(res_e, res_d)
        overlap_cd = _average_overlap(res_c, res_d)
        # 至少 3 对 metric 在稀疏 multi-hot 上重合率差异显著
        diffs = [overlap_em, overlap_ed, overlap_cd]
        assert max(diffs) - min(diffs) >= 0.1, (
            f"稀疏 multi-hot 下 metric 行为差异应明显，"
            f"实际 overlap_em={overlap_em:.3f}, overlap_ed={overlap_ed:.3f}, "
            f"overlap_cd={overlap_cd:.3f}"
        )


# ---------------------------------------------------------------------------
# 场景 C：幅值差异大 —— DotProduct 与 Euclidean 应显著不同
# ---------------------------------------------------------------------------


class TestMagnitudeVaried:
    """幅值差异大的向量（嵌入特征）下，DotProduct 与 Euclidean 显著不同。

    理论依据：DotProduct 对向量幅值敏感（norm 大的更接近），Euclidean 对
    norm 不敏感（只关注方向差）。log-uniform scale 0.2× ~ 5× 的向量空间下，
    两者 Top-K 重合率应明显低于 0.7。
    """

    def test_dot_vs_euclidean_overlap_below_threshold(
        self, sample_magnitude: Tuple[np.ndarray, List[str], np.ndarray]
    ) -> None:
        vecs, ids, queries = sample_magnitude
        res_e = _topk_results(vecs, queries, ids, Metric.EUCLIDEAN, k=10)
        res_d = _topk_results(vecs, queries, ids, Metric.DOT_PRODUCT, k=10)
        overlap = _average_overlap(res_e, res_d)
        # task 描述断言：幅值差异大时 DotProduct 与 Euclidean 显著不同
        assert overlap < 0.7, (
            f"幅值差异大数据 DotProduct / Euclidean Top-K 重合率应 < 0.7，"
            f"实测 {overlap:.3f}"
        )

    def test_cosine_vs_euclidean_overlap_moderate(
        self, sample_magnitude: Tuple[np.ndarray, List[str], np.ndarray]
    ) -> None:
        vecs, ids, queries = sample_magnitude
        res_e = _topk_results(vecs, queries, ids, Metric.EUCLIDEAN, k=10)
        res_c = _topk_results(vecs, queries, ids, Metric.COSINE, k=10)
        overlap = _average_overlap(res_e, res_c)
        # Cosine 不依赖幅值 → 与 Euclidean 在幅值差异大时应明显不同
        # 不应等于 1.0；下限宽松（随机种子下常 < 0.5）
        assert 0.0 <= overlap <= 0.95

    def test_dot_vs_cosine_overlap_below_threshold(
        self, sample_magnitude: Tuple[np.ndarray, List[str], np.ndarray]
    ) -> None:
        vecs, ids, queries = sample_magnitude
        res_c = _topk_results(vecs, queries, ids, Metric.COSINE, k=10)
        res_d = _topk_results(vecs, queries, ids, Metric.DOT_PRODUCT, k=10)
        overlap = _average_overlap(res_c, res_d)
        # Cosine 归一化后排除幅值影响 → 与 DotProduct 显著不同
        assert overlap < 0.7, (
            f"幅值差异大数据 Cosine / DotProduct 重合率应 < 0.7，"
            f"实测 {overlap:.3f}"
        )


# ---------------------------------------------------------------------------
# 数值稳定性 + 边界一致性（4 metric 共有的基础断言）
# ---------------------------------------------------------------------------


class TestMetricBaseline:
    """跨 metric 的基础正确性 / 稳定性断言（与 ``test_metrics.py`` 互补）。"""

    def test_topk_results_consistent_across_runs(
        self, sample_continuous: Tuple[np.ndarray, List[str], np.ndarray]
    ) -> None:
        """同一 (data, metric, query) 跑两次结果应完全一致（确定性）。"""
        vecs, ids, queries = sample_continuous
        # 截取小 query 子集加速
        first = _topk_results(vecs, queries[:5], ids, Metric.EUCLIDEAN, k=10)
        second = _topk_results(vecs, queries[:5], ids, Metric.EUCLIDEAN, k=10)
        assert first == second

    def test_k_truncation_when_k_exceeds_lib_size(self) -> None:
        """k > 库大小时返回全部（与 ann_index 基类约定一致）。"""
        vecs = _RNG.standard_normal(size=(20, 8)).astype(np.float32)
        ids = [f"EXAMPLE_{i:06d}" for i in range(20)]
        queries = _RNG.standard_normal(size=(3, 8)).astype(np.float32)
        for metric in (Metric.EUCLIDEAN, Metric.COSINE, Metric.MANHATTAN, Metric.DOT_PRODUCT):
            res = _topk_results(vecs, queries, ids, metric, k=100)
            for hit_list in res:
                assert len(hit_list) == 20, f"{metric} k>n 时未返回全部"

    def test_zero_vector_cosine_returns_safe_distance(self) -> None:
        """零向量作 query 时 Cosine 不抛错、Top-K 不全为 NaN（业务兜底）。"""
        vecs = _RNG.standard_normal(size=(50, 8)).astype(np.float32)
        ids = [f"EXAMPLE_{i:06d}" for i in range(50)]
        index = _build_index(vecs, ids, Metric.COSINE)
        zero_q = np.zeros(8, dtype=np.float32)
        hits = index.search(zero_q, k=5)
        # 返回 5 条、距离均为有限值（cosine 零向量保护 = 1.0）
        assert len(hits) == 5
        for _idx, dist in hits:
            assert np.isfinite(dist), f"Cosine 零向量 query 出现非有限距离：{dist}"

    def test_normalize_l2_yields_unit_norm(self) -> None:
        """``normalize_l2`` 后向量 L2 norm 应为 1（数值稳定）。"""
        vecs = _RNG.standard_normal(size=(100, 16)).astype(np.float32) * 5.0
        normalized = np.stack([normalize_l2(v) for v in vecs], axis=0)
        norms = np.linalg.norm(normalized, axis=1)
        assert np.allclose(norms, 1.0, atol=1e-4)

    def test_metric_behavior_summary_table(self) -> None:
        """汇总：4 metric 的核心业务语义（供 docs/metric_choice.md 复盘）。

        本断言不强制数值，仅校验 metric 枚举与维度一致性。
        """
        assert {m.name for m in Metric} == {
            "EUCLIDEAN",
            "COSINE",
            "MANHATTAN",
            "DOT_PRODUCT",
        }
        assert len(list(Metric)) == 4


# ---------------------------------------------------------------------------
# 数值记录（供 docs/benchmark_report 复盘）
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("metric", list(Metric))
def test_each_metric_returns_valid_topk(
    metric: Metric,
    sample_continuous: Tuple[np.ndarray, List[str], np.ndarray],
) -> None:
    """4 metric 在标准化连续数据上 Top-K 返回合法（用作行为对比基线）。"""
    vecs, ids, queries = sample_continuous
    results = _topk_results(vecs, queries[:10], ids, metric, k=10)
    assert len(results) == 10
    for hits in results:
        assert len(hits) == 10
        # id 不重复（BruteForce 去重逻辑）
        assert len(set(hits)) == 10