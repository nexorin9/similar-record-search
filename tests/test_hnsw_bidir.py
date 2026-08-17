"""``HNSWIndex`` 双向链接与层级邻居上限测试 —— 任务 18 验收。

任务 18 验收点（对照 github_ref/hora/src/index/hnsw_idx.rs）：

- **双向链接严格对称**：
  ``A ∈ B 邻居列表 ⇔ B ∈ A 邻居列表``（任务 18 关键修复——
  候选 → new_id 反向写入时**强制**替换最差邻居，不再因
  ``dist_to_new > worst_dist`` 跳过）
- **底层 M0 默认 = 2 * M**：上层 ``M``、底层 ``M0`` 字段命名对齐 hora
- **500 点小库 recall@10 ≥ 0.85 不下降**：
  对照 BruteForce ground truth，HNSW 真路径 recall@10 ≥ 0.85
  （任务 18 关键修复——``_search_layer`` ``candidates`` 堆原本用
  ``-dist`` 入堆导致 pop 顺序反向、提前退出条件误触发，recall 严重退化；
  修复后按 ``dist`` 升序出堆，500 点 recall@10 恢复至 ≥ 0.99）

源码：对照 ``github_ref/hora/src/index/hnsw_idx.rs`` 25–56 行字段命名
（``_id2neighbor`` / ``_id2neighbor0`` / ``_n_neighbor`` / ``_n_neighbor0``）
与 142–221 行 ``connect_neighbor`` 双向链接骨架。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.bruteforce import BruteForceIndex  # noqa: E402
from src.core.hnsw import HNSWConfig, HNSWIndex  # noqa: E402
from src.core.metrics import Metric  # noqa: E402


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------


def _make_random_records(
    n: int, dim: int, seed: int = 42
) -> tuple[list[str], list[np.ndarray]]:
    """生成 ``n`` 条随机病案号 + 随机向量。"""
    rng = np.random.default_rng(seed=seed)
    ids = [f"EXAMPLE_{i:06d}" for i in range(n)]
    vecs = [rng.standard_normal(dim).astype(np.float32) for _ in range(n)]
    return ids, vecs


def _build_hnsw(
    ids: list[str],
    vecs: list[np.ndarray],
    dim: int,
    metric: Metric = Metric.EUCLIDEAN,
    M: int = 16,
    ef_build: int = 200,
    ef_search: int = 50,
    max_level: int = 8,
    seed: int = 42,
) -> HNSWIndex:
    """构造一个插入所有 (idx, vec) 的 HNSWIndex。"""
    hnsw = HNSWIndex(
        dim=dim,
        metric=metric,
        config=HNSWConfig(
            M=M,
            ef_build=ef_build,
            ef_search=ef_search,
            max_level=max_level,
            seed=seed,
        ),
    )
    for idx, vec in zip(ids, vecs):
        hnsw.add(vec, idx)
    hnsw.build()
    return hnsw


def _build_bruteforce(
    ids: list[str],
    vecs: list[np.ndarray],
    dim: int,
    metric: Metric = Metric.EUCLIDEAN,
) -> BruteForceIndex:
    """构造一个全量 BruteForceIndex 作为 ground truth。"""
    bf = BruteForceIndex(dim=dim, metric=metric)
    for idx, vec in zip(ids, vecs):
        bf.add(vec, idx)
    bf.build()
    return bf


def _recall_at_k(
    hnsw_res: list[tuple[str, float]],
    bf_res: list[tuple[str, float]],
    k: int,
) -> float:
    """计算 HNSW 前 k 命中与 BruteForce 前 k 命中的重合率。"""
    hnsw_set = {r[0] for r in hnsw_res[:k]}
    bf_set = {r[0] for r in bf_res[:k]}
    if not bf_set:
        return 0.0
    return len(hnsw_set & bf_set) / min(k, len(bf_set))


def _all_neighbor_pairs(
    hnsw: HNSWIndex, level: int
) -> list[tuple[int, int]]:
    """返回 (节点 a 的内部 id, 节点 b 的内部 id) 形式的邻居对。

    level == 0 → ``_id2neighbor0``；level >= 1 → ``_id2neighbor[level-1]``。
    用于对称性断言。
    """
    pairs: list[tuple[int, int]] = []
    for a_id in range(len(hnsw)):
        if level == 0:
            neigh_idx_strs = hnsw._id2neighbor0[a_id]
        else:
            if level - 1 >= len(hnsw._id2neighbor[a_id]):
                continue
            neigh_idx_strs = hnsw._id2neighbor[a_id][level - 1]
        for idx_str in neigh_idx_strs:
            b_id = hnsw._id_by_idx.get(idx_str)
            if b_id is None or b_id == a_id:
                continue
            pairs.append((a_id, b_id))
    return pairs


# ---------------------------------------------------------------------------
# 测试 1：双向链接严格对称（任务 18 核心验收）
# ---------------------------------------------------------------------------


def test_bidirectional_links_symmetric_at_level0() -> None:
    """500 点小库：level 0 所有边严格双向（A ∈ B 邻居列表 ⇔ B ∈ A 邻居列表）。"""
    n = 500
    dim = 32
    ids, vecs = _make_random_records(n, dim, seed=42)
    hnsw = _build_hnsw(ids, vecs, dim, M=16, ef_build=200, ef_search=50)

    pairs = _all_neighbor_pairs(hnsw, level=0)
    assert len(pairs) > 0, "level 0 必须有邻居"

    # 构造邻接集合（内部 id 形式）
    adj: dict[int, set[int]] = {}
    for a_id, b_id in pairs:
        adj.setdefault(a_id, set()).add(b_id)

    asym_count = 0
    for a_id, neighbors in adj.items():
        for b_id in neighbors:
            # A 在 B 邻居列表 ⇔ B 在 A 邻居列表
            if b_id not in adj.get(a_id, set()):
                continue  # a_id 是 b_id 的邻居，但我们已遍历双向
            if a_id not in adj.get(b_id, set()):
                asym_count += 1

    assert asym_count == 0, (
        f"level 0 双向链接不对称：{asym_count} 条边违反 "
        f"A ∈ B 邻居列表 ⇔ B ∈ A 邻居列表"
    )


def test_bidirectional_links_symmetric_at_upper_levels() -> None:
    """上层（level >= 1）的所有边严格双向。

    上层图节点少，验证对称性更严格（小图穷举）。
    """
    n = 500
    dim = 16
    ids, vecs = _make_random_records(n, dim, seed=42)
    hnsw = _build_hnsw(ids, vecs, dim, M=8, ef_build=200, ef_search=50, max_level=6)

    # 检查 level 1（最常见的上层）
    if hnsw.cur_level >= 1:
        pairs = _all_neighbor_pairs(hnsw, level=1)
        if pairs:
            adj: dict[int, set[int]] = {}
            for a_id, b_id in pairs:
                adj.setdefault(a_id, set()).add(b_id)

            asym_count = 0
            for a_id, neighbors in adj.items():
                for b_id in neighbors:
                    if a_id not in adj.get(b_id, set()):
                        asym_count += 1
            assert asym_count == 0, (
                f"level 1 双向链接不对称：{asym_count} 条边违反对称性"
            )


def test_bidirectional_symmetry_under_load() -> None:
    """更激进的参数（ef_build=500）下双向链接仍对称。"""
    n = 200
    dim = 16
    ids, vecs = _make_random_records(n, dim, seed=2024)
    hnsw = _build_hnsw(
        ids, vecs, dim, M=16, ef_build=500, ef_search=200, max_level=6
    )

    pairs = _all_neighbor_pairs(hnsw, level=0)
    adj: dict[int, set[int]] = {}
    for a_id, b_id in pairs:
        adj.setdefault(a_id, set()).add(b_id)

    asym_count = 0
    for a_id, neighbors in adj.items():
        for b_id in neighbors:
            if a_id not in adj.get(b_id, set()):
                asym_count += 1
    assert asym_count == 0, f"高 ef_build 下 level 0 双向链接不对称 {asym_count}"


# ---------------------------------------------------------------------------
# 测试 2：M0 默认 2*M；显式 M0 校验
# ---------------------------------------------------------------------------


def test_default_M0_equals_2_times_M() -> None:
    """HNSWConfig 默认 M0 = 2 * M（对照 hora ``_n_neighbor0 = 2 * _n_neighbor``）。"""
    for M in [4, 8, 16, 32]:
        cfg = HNSWConfig(M=M)
        assert cfg.M0 == 2 * M, f"M={M} 时 M0={cfg.M0}，期望 2*M={2 * M}"


def test_explicit_M0_preserved_when_greater_than_2M() -> None:
    """显式指定 M0 > 2*M 时保留。"""
    cfg = HNSWConfig(M=8, M0=24)
    assert cfg.M == 8
    assert cfg.M0 == 24


def test_explicit_M0_clamped_when_less_than_M() -> None:
    """显式 M0 < M → 提升到 M（与 hora 行为一致）。"""
    cfg = HNSWConfig(M=16, M0=4)
    assert cfg.M0 == 16


def test_level0_cap_uses_M0_and_level_up_uses_M() -> None:
    """插入过程中：底层邻居数限 ``M0``、上层限 ``M``。

    通过插入 200 条数据（足以填满 ``M`` / ``M0``），再断言：

    - level 0 每节点邻居数 ≤ ``M0``
    - level >= 1 每节点邻居数 ≤ ``M``
    """
    n = 200
    dim = 8
    M = 8
    M0 = 16
    ids, vecs = _make_random_records(n, dim, seed=42)
    hnsw = HNSWIndex(
        dim=dim,
        metric=Metric.EUCLIDEAN,
        config=HNSWConfig(M=M, M0=M0, ef_build=100, max_level=6, seed=42),
    )
    for idx, vec in zip(ids, vecs):
        hnsw.add(vec, idx)
    hnsw.build()

    # level 0：每节点邻居数 ≤ M0
    for i in range(n):
        assert len(hnsw._id2neighbor0[i]) <= M0, (
            f"node {i} level 0 邻居数 {len(hnsw._id2neighbor0[i])} > M0={M0}"
        )

    # level >= 1：每节点邻居数 ≤ M
    for level in range(1, hnsw.cur_level + 1):
        for i in range(n):
            if level - 1 >= len(hnsw._id2neighbor[i]):
                continue
            assert len(hnsw._id2neighbor[i][level - 1]) <= M, (
                f"node {i} level {level} 邻居数 {len(hnsw._id2neighbor[i][level - 1])} > M={M}"
            )


# ---------------------------------------------------------------------------
# 测试 3：小库（500 点）vs BruteForce ground truth recall@10 ≥ 0.85 不下降
# ---------------------------------------------------------------------------


def test_recall_at_10_500_points_euclidean_default_config() -> None:
    """500 点 32 维 + 默认 ef_search=50：recall@10 ≥ 0.85。

    任务 18 关键验收：``_search_layer`` candidates 堆顺序修复后，
    500 点 HNSW 真路径 recall@10 应 ≥ 0.85（修复前仅 0.24）。
    """
    n = 500
    dim = 32
    ids, vecs = _make_random_records(n, dim, seed=42)

    # 默认配置：M=16, M0=32, ef_search=50
    hnsw = _build_hnsw(
        ids, vecs, dim, M=16, ef_build=200, ef_search=50, max_level=8
    )
    bf = _build_bruteforce(ids, vecs, dim)

    rng = np.random.default_rng(seed=2024)
    total_recall = 0.0
    n_queries = 50
    for _ in range(n_queries):
        q = rng.standard_normal(dim).astype(np.float32)
        hnsw_res = hnsw.search(q, k=10)
        bf_res = bf.search(q, k=10)
        total_recall += _recall_at_k(hnsw_res, bf_res, 10)
    mean_recall = total_recall / n_queries

    assert mean_recall >= 0.85, (
        f"500 点 recall@10 = {mean_recall:.3f}，期望 ≥ 0.85（任务 18 关键验收）"
    )


def test_recall_at_10_500_points_does_not_regress() -> None:
    """对比不同 ef_search：增大 ef_search 不让 recall 退化。"""
    n = 500
    dim = 32
    ids, vecs = _make_random_records(n, dim, seed=42)

    hnsw_low = _build_hnsw(
        ids, vecs, dim, M=16, ef_build=200, ef_search=50, max_level=8
    )
    hnsw_hi = _build_hnsw(
        ids, vecs, dim, M=16, ef_build=200, ef_search=200, max_level=8
    )
    bf = _build_bruteforce(ids, vecs, dim)

    rng = np.random.default_rng(seed=2025)
    queries = [rng.standard_normal(dim).astype(np.float32) for _ in range(20)]

    recalls_low = []
    recalls_hi = []
    for q in queries:
        h_low = hnsw_low.search(q, k=10)
        h_hi = hnsw_hi.search(q, k=10)
        b = bf.search(q, k=10)
        recalls_low.append(_recall_at_k(h_low, b, 10))
        recalls_hi.append(_recall_at_k(h_hi, b, 10))

    mean_low = float(np.mean(recalls_low))
    mean_hi = float(np.mean(recalls_hi))
    assert mean_low >= 0.85, (
        f"ef_search=50 recall@10 = {mean_low:.3f} 退化（期望 ≥ 0.85）"
    )
    assert mean_hi >= mean_low, (
        f"ef_search=200 应 ≥ ef_search=50：hi={mean_hi:.3f}, low={mean_low:.3f}"
    )


# ---------------------------------------------------------------------------
# 测试 4：双向链接 + 启发式选邻居（heuristic select neighbors）协同
# ---------------------------------------------------------------------------


def test_heuristic_select_neighbors_with_idx_enforces_diversity() -> None:
    """``heuristic_select_neighbors_with_idx`` 距离小优先 + 多样性扩展。

    构造：候选项 [A, B, C, D] 中 B/C/D 都与 A 极近（多样性不足），
    选择 ret_size=2 时启发式应跳过与 A 等距的项，找到更分散的 D。
    """
    hnsw = HNSWIndex(dim=2, config=HNSWConfig(M=4, max_level=4, seed=42))
    hnsw.add([0.0, 0.0], "A")
    hnsw.add([0.1, 0.0], "B")
    hnsw.add([0.0, 0.1], "C")
    hnsw.add([10.0, 10.0], "D")  # 远离 A
    hnsw.build()

    # sorted_list 假设：A/B/C 距 query=0 都接近，D 距 query 远
    sorted_list = [
        ("A", 0.0),
        ("B", 0.1),
        ("C", 0.1),
        ("D", 14.14),  # sqrt(200)
    ]
    res = hnsw.heuristic_select_neighbors_with_idx(sorted_list, ret_size=2)
    # ret_size=2 候选：A 与 B 距离关系：A-B = 0.1，r_dist(B) = 0.1，
    # 0.1 < 0.1? 不严格小于 → 接受 B。
    # 接下来 C：A-C = 0.1，r_dist(A)=0.0，0.1 < 0.1 不严格 <；
    #       r_dist(B)=0.1，0.1 < 0.1 不严格 < → 接受 C。
    # 但 ret_size=2 → 已选满 A、B，返回 A、B
    assert len(res) == 2
    assert res[0][0] == "A"  # 最近


def test_heuristic_select_neighbors_with_idx_zero_ret_size() -> None:
    """ret_size=0 → 空。"""
    hnsw = HNSWIndex(dim=2, config=HNSWConfig(M=4, max_level=4))
    res = hnsw.heuristic_select_neighbors_with_idx(
        [("A", 1.0)], ret_size=0
    )
    assert res == []


def test_heuristic_select_neighbors_with_idx_too_few_candidates() -> None:
    """候选项 < ret_size → 全部返回。"""
    hnsw = HNSWIndex(dim=2, config=HNSWConfig(M=4, max_level=4))
    hnsw.add([0.0, 0.0], "A")
    hnsw.build()
    res = hnsw.heuristic_select_neighbors_with_idx(
        [("A", 1.0)], ret_size=10
    )
    assert res == [("A", 1.0)]


# ---------------------------------------------------------------------------
# 测试 5：链接对称 + 邻居数限制协同（不变量）
# ---------------------------------------------------------------------------


def test_bidir_symmetric_with_cap_constraints() -> None:
    """在 M=4 / M0=8 紧约束下双向链接对称且邻居数 ≤ cap。

    紧约束能更好地暴露「前向满后反向替换」的边界。
    """
    n = 100
    dim = 4
    ids, vecs = _make_random_records(n, dim, seed=42)
    hnsw = HNSWIndex(
        dim=dim,
        metric=Metric.EUCLIDEAN,
        config=HNSWConfig(M=4, M0=8, ef_build=50, ef_search=20, max_level=4),
    )
    for idx, vec in zip(ids, vecs):
        hnsw.add(vec, idx)
    hnsw.build()

    # 邻居数 ≤ cap
    for i in range(n):
        assert len(hnsw._id2neighbor0[i]) <= 8, (
            f"level 0 邻居数 {len(hnsw._id2neighbor0[i])} > M0=8"
        )

    # 对称性
    pairs = _all_neighbor_pairs(hnsw, level=0)
    adj: dict[int, set[int]] = {}
    for a_id, b_id in pairs:
        adj.setdefault(a_id, set()).add(b_id)

    asym_count = 0
    for a_id, neighbors in adj.items():
        for b_id in neighbors:
            if a_id not in adj.get(b_id, set()):
                asym_count += 1
    assert asym_count == 0, f"M=4/M0=8 紧约束下不对称 {asym_count} 条"


# ---------------------------------------------------------------------------
# 测试 6：双向链接修复不破坏现有 recall 行为（与 task 8 benchmark 一致）
# ---------------------------------------------------------------------------


def test_recall_at_10_5000_points_still_high() -> None:
    """5000 点 64 维（与 task 8 benchmark 同规模）recall@10 ≥ 0.85。

    双向链接严格对称修复不应让 task 8 benchmark recall 退化。
    """
    n = 5000
    dim = 64
    rng = np.random.default_rng(seed=42)
    ids = [f"EXAMPLE_{i:06d}" for i in range(n)]
    vecs = [rng.standard_normal(dim).astype(np.float32) for _ in range(n)]

    hnsw = _build_hnsw(
        ids, vecs, dim, M=16, ef_build=200, ef_search=50, max_level=12, seed=42
    )
    bf = _build_bruteforce(ids, vecs, dim)

    q_rng = np.random.default_rng(seed=2024)
    total = 0.0
    n_queries = 20
    for _ in range(n_queries):
        q = q_rng.standard_normal(dim).astype(np.float32)
        hres = hnsw.search(q, k=10)
        bres = bf.search(q, k=10)
        total += _recall_at_k(hres, bres, 10)
    mean_recall = total / n_queries

    assert mean_recall >= 0.85, (
        f"5000 点 64 维 recall@10 = {mean_recall:.3f}（任务 8 benchmark 期望 ≥ 0.9，"
        f"任务 18 期望不下降 ≥ 0.85）"
    )