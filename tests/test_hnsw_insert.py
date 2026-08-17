"""``HNSWIndex`` 插入与层级生成测试 —— 对照 ``hora/src/index/hnsw_idx.rs``。

任务 5 验收点：

- 1000 点插入不抛异常
- 层级分布与理论 1/ln(M) 偏差 < 30%
- idx 保持 ``str``（病案号）
- 空库 / 未 build 行为
- 维度不一致 → ``DimensionMismatchError``
- 重复 idx 静默忽略（业务语义）
- 配置参数校验（M / ef_build / ef_search / max_level）
- 节点元信息（``level_of`` / ``cur_level`` / ``root_id`` / ``M`` / ``M0``）
- 第一个节点作为根（与 hora ``init_item`` 一致）
- ``HNSWConfig`` 字段默认值
- ``level_distribution`` 输出稳定
- ``add`` + ``build`` 幂等
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.ann_index import DimensionMismatchError  # noqa: E402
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


# ---------------------------------------------------------------------------
# 测试 1：1000 点插入不抛异常
# ---------------------------------------------------------------------------


def test_insert_1000_points_does_not_raise() -> None:
    """1000 点随机 16 维向量插入应全部成功。"""
    dim = 16
    hnsw = HNSWIndex(
        dim=dim,
        metric=Metric.EUCLIDEAN,
        config=HNSWConfig(M=8, ef_build=50, max_level=8, seed=42),
    )
    ids, vecs = _make_random_records(1000, dim, seed=42)
    for idx, vec in zip(ids, vecs):
        hnsw.add(vec, idx)
    hnsw.build()
    assert len(hnsw) == 1000


# ---------------------------------------------------------------------------
# 测试 2：层级分布与理论 1/ln(M) 偏差 < 30%
# ---------------------------------------------------------------------------


def test_level_distribution_matches_theoretical_lnM() -> None:
    """层级分布应大致符合 ``P(level >= l) ≈ 1/M^l``（论文 1/ln(M) 公式）。

    验证：``count(level >= l) / count(level >= l-1)`` 平均 ≈ ``1/M``，
    偏差 < 30%。

    说明：使用 M=8 便于产生多层级；5000 个样本确保有足够的高层级节点。
    """
    dim = 8
    M = 8
    hnsw = HNSWIndex(
        dim=dim,
        metric=Metric.EUCLIDEAN,
        config=HNSWConfig(M=M, ef_build=50, max_level=8, seed=123),
    )
    # 5000 点确保每个层级有足够样本
    ids, vecs = _make_random_records(5000, dim, seed=123)
    for idx, vec in zip(ids, vecs):
        hnsw.add(vec, idx)

    # 计算每个层级的"≥ l" 节点累计
    dist = hnsw.level_distribution()
    # dist = {level: count} —— level 越高节点越少
    sorted_levels = sorted(dist.keys(), reverse=True)
    cum = {}
    running = 0
    for lv in sorted_levels:
        running += dist[lv]
        cum[lv] = running

    # ratio[cum[l]] / cum[l-1] 应近似 1/M
    # 只看 level >= 1 的层级（level 0 是所有节点）
    ratios = []
    sorted_levels_asc = sorted(dist.keys())
    for i in range(1, len(sorted_levels_asc)):
        lv = sorted_levels_asc[i]
        lv_prev = sorted_levels_asc[i - 1]
        if cum.get(lv_prev, 0) == 0:
            continue
        # cum[lv] = count(level >= lv) 包含 lv 层与更高层之和
        # 这里我们看相邻两层的节点数比
        ratio = dist[lv] / max(1, dist[lv_prev])
        ratios.append(ratio)

    if ratios:
        mean_ratio = float(np.mean(ratios))
        # 理论比 = 1/M
        expected = 1.0 / M
        # 偏差 < 30%（绝对值）
        assert abs(mean_ratio - expected) / expected < 0.30, (
            f"层级分布偏差过大：mean_ratio={mean_ratio:.3f}，"
            f"理论={expected:.3f}，M={M}"
        )


# ---------------------------------------------------------------------------
# 测试 3：idx 保持 str
# ---------------------------------------------------------------------------


def test_idx_preserved_as_str() -> None:
    hnsw = HNSWIndex(
        dim=4,
        metric=Metric.EUCLIDEAN,
        config=HNSWConfig(M=4, max_level=4, seed=7),
    )
    hnsw.add([0.0, 0.0, 0.0, 0.0], "EXAMPLE_000001")
    hnsw.add([1.0, 1.0, 1.0, 1.0], "EXAMPLE_000002")
    hnsw.build()

    res = hnsw.search([0.0, 0.0, 0.0, 0.0], k=2)
    assert len(res) == 2
    assert all(isinstance(r[0], str) for r in res)
    # idx 应该是当初 add 时的病案号
    assert {r[0] for r in res} == {"EXAMPLE_000001", "EXAMPLE_000002"}


def test_non_string_idx_rejected() -> None:
    hnsw = HNSWIndex(dim=2, config=HNSWConfig(M=4, max_level=4))
    with pytest.raises(TypeError):
        hnsw.add([0.0, 0.0], 123)  # type: ignore[arg-type]


def test_empty_idx_rejected() -> None:
    hnsw = HNSWIndex(dim=2, config=HNSWConfig(M=4, max_level=4))
    with pytest.raises(ValueError):
        hnsw.add([0.0, 0.0], "")


# ---------------------------------------------------------------------------
# 测试 4：空库 / 未 build 行为
# ---------------------------------------------------------------------------


def test_empty_hnsw_search_returns_empty() -> None:
    hnsw = HNSWIndex(dim=4, config=HNSWConfig(M=4, max_level=4))
    hnsw.build()
    assert hnsw.search([0.0, 0.0, 0.0, 0.0], k=3) == []


def test_empty_hnsw_search_unbuilt_returns_empty() -> None:
    hnsw = HNSWIndex(dim=4, config=HNSWConfig(M=4, max_level=4))
    assert hnsw.search([0.0, 0.0, 0.0, 0.0], k=3) == []


def test_k_zero_returns_empty() -> None:
    hnsw = HNSWIndex(dim=4, config=HNSWConfig(M=4, max_level=4))
    hnsw.add([0.0, 0.0, 0.0, 0.0], "P0")
    hnsw.build()
    assert hnsw.search([0.0, 0.0, 0.0, 0.0], k=0) == []


# ---------------------------------------------------------------------------
# 测试 5：维度不一致
# ---------------------------------------------------------------------------


def test_dimension_mismatch_on_add_raises() -> None:
    hnsw = HNSWIndex(dim=4, config=HNSWConfig(M=4, max_level=4))
    hnsw.add([0.0, 0.0, 0.0, 0.0], "P0")
    hnsw.build()
    with pytest.raises(DimensionMismatchError) as exc_info:
        hnsw.add([0.0, 0.0], "P1")  # dim=2 != 4
    assert exc_info.value.expected == 4
    assert exc_info.value.actual == 2


def test_dimension_mismatch_on_search_raises() -> None:
    hnsw = HNSWIndex(dim=8, config=HNSWConfig(M=4, max_level=4))
    hnsw.add(np.zeros(8, dtype=np.float32), "P0")
    hnsw.build()
    with pytest.raises(DimensionMismatchError):
        hnsw.search(np.zeros(5, dtype=np.float32), k=1)


# ---------------------------------------------------------------------------
# 测试 6：重复 idx 静默忽略
# ---------------------------------------------------------------------------


def test_duplicate_idx_silently_ignored() -> None:
    hnsw = HNSWIndex(dim=4, config=HNSWConfig(M=4, max_level=4))
    hnsw.add([0.0, 0.0, 0.0, 0.0], "EXAMPLE_000001")
    hnsw.add([1.0, 1.0, 1.0, 1.0], "EXAMPLE_000001")  # 重复
    hnsw.build()
    assert len(hnsw) == 1
    # 保留首条版本
    res = hnsw.search([0.0, 0.0, 0.0, 0.0], k=1)
    assert res[0][0] == "EXAMPLE_000001"
    assert res[0][1] == 0.0  # 距首条向量


# ---------------------------------------------------------------------------
# 测试 7：配置参数校验
# ---------------------------------------------------------------------------


def test_default_config() -> None:
    cfg = HNSWConfig()
    assert cfg.M == 16
    assert cfg.M0 == 32  # 默认 2 * M
    assert cfg.ef_build == 200
    assert cfg.ef_search == 50
    assert cfg.max_level == 16
    assert cfg.seed is None


def test_explicit_M0() -> None:
    cfg = HNSWConfig(M=8, M0=24)
    assert cfg.M == 8
    assert cfg.M0 == 24


def test_M0_clamps_to_M() -> None:
    """M0 < M 应被提升到 M（与 hora 行为一致）。"""
    cfg = HNSWConfig(M=16, M0=4)
    assert cfg.M0 == 16


def test_invalid_M_rejected() -> None:
    with pytest.raises(ValueError, match="M"):
        HNSWConfig(M=0)


def test_invalid_ef_build_rejected() -> None:
    with pytest.raises(ValueError, match="ef_build"):
        HNSWConfig(M=8, ef_build=0)


def test_invalid_ef_search_rejected() -> None:
    with pytest.raises(ValueError, match="ef_search"):
        HNSWConfig(M=8, ef_search=-1)


def test_invalid_max_level_rejected() -> None:
    with pytest.raises(ValueError, match="max_level"):
        HNSWConfig(M=8, max_level=-1)


# ---------------------------------------------------------------------------
# 测试 8：节点元信息
# ---------------------------------------------------------------------------


def test_first_node_is_root() -> None:
    hnsw = HNSWIndex(dim=4, config=HNSWConfig(M=8, max_level=4, seed=42))
    hnsw.add([0.0, 0.0, 0.0, 0.0], "FIRST")
    hnsw.build()
    # 第一个节点是根
    assert hnsw.root_id == 0
    # 首节点层级被提升到 max_level（与 hora init_item 一致）
    assert hnsw.level_of(0) == 4
    assert hnsw.cur_level == 4


def test_node_metadata_after_inserts() -> None:
    hnsw = HNSWIndex(
        dim=4,
        config=HNSWConfig(M=8, max_level=6, seed=42),
    )
    ids, vecs = _make_random_records(100, 4, seed=42)
    for idx, vec in zip(ids, vecs):
        hnsw.add(vec, idx)
    hnsw.build()

    # 所有节点都应有非负层级
    assert all(hnsw.level_of(i) >= 0 for i in range(100))
    # 根应是某个节点的 idx
    root_pos = hnsw.root_id
    assert 0 <= root_pos < 100
    root_idx = hnsw._nodes[root_pos][0]  # noqa: SLF001
    assert root_idx in ids


def test_M_M0_exposed() -> None:
    hnsw = HNSWIndex(dim=2, config=HNSWConfig(M=8))
    assert hnsw.M == 8
    assert hnsw.M0 == 16


# ---------------------------------------------------------------------------
# 测试 9：level_distribution 稳定
# ---------------------------------------------------------------------------


def test_level_distribution_sums_to_n() -> None:
    hnsw = HNSWIndex(dim=4, config=HNSWConfig(M=8, max_level=8, seed=99))
    ids, vecs = _make_random_records(500, 4, seed=99)
    for idx, vec in zip(ids, vecs):
        hnsw.add(vec, idx)
    hnsw.build()

    dist = hnsw.level_distribution()
    assert sum(dist.values()) == 500
    # 所有层级都 >= 0
    assert all(lv >= 0 for lv in dist.keys())


# ---------------------------------------------------------------------------
# 测试 10：add + build 幂等
# ---------------------------------------------------------------------------


def test_build_idempotent() -> None:
    hnsw = HNSWIndex(dim=4, config=HNSWConfig(M=4, max_level=4))
    hnsw.add([0.0, 0.0, 0.0, 0.0], "P0")
    hnsw.add([1.0, 1.0, 1.0, 1.0], "P1")
    hnsw.build()
    hnsw.build()  # 重复 build 不应抛错
    hnsw.build()
    assert hnsw.built() is True
    assert len(hnsw) == 2


# ---------------------------------------------------------------------------
# 测试 11：search 行为（任务 5 阶段：BruteForce ground truth 回退）
# ---------------------------------------------------------------------------


def test_search_returns_topk_sorted_by_distance() -> None:
    """任务 5 阶段 search 仍返回 ground truth 距离（task 6 改为真正 HNSW 路径）。"""
    hnsw = HNSWIndex(dim=3, config=HNSWConfig(M=4, max_level=4, seed=1))
    pts = [
        ([0.0, 0.0, 0.0], "P0"),
        ([1.0, 0.0, 0.0], "P1"),
        ([0.0, 1.0, 0.0], "P2"),
        ([0.0, 0.0, 1.0], "P3"),
    ]
    for vec, idx in pts:
        hnsw.add(vec, idx)
    hnsw.build()

    # 查询 [0, 0, 0] → P0 最近
    res = hnsw.search([0.0, 0.0, 0.0], k=2)
    assert res[0][0] == "P0"
    assert res[0][1] == 0.0
    # 距离升序
    assert res[0][1] <= res[1][1]


def test_search_k_greater_than_n_returns_all() -> None:
    hnsw = HNSWIndex(dim=2, config=HNSWConfig(M=4, max_level=4))
    for i in range(3):
        hnsw.add([float(i), 0.0], f"P{i}")
    hnsw.build()
    res = hnsw.search([0.0, 0.0], k=10)
    assert len(res) == 3


# ---------------------------------------------------------------------------
# 测试 12：clear 重置
# ---------------------------------------------------------------------------


def test_clear_resets_state() -> None:
    hnsw = HNSWIndex(dim=4, config=HNSWConfig(M=4, max_level=4))
    for i in range(5):
        hnsw.add([float(i)] * 4, f"P{i}")
    hnsw.build()
    assert len(hnsw) == 5

    hnsw.clear()
    assert len(hnsw) == 0
    assert hnsw.built() is False
    assert hnsw.root_id == -1
    assert hnsw.cur_level == 0
    assert hnsw.search([0.0, 0.0, 0.0, 0.0], k=2) == []


# ---------------------------------------------------------------------------
# 测试 13：idx_info 包含维度与状态
# ---------------------------------------------------------------------------


def test_idx_info_contains_name_dim_state() -> None:
    hnsw = HNSWIndex(dim=8, config=HNSWConfig(M=4, max_level=4))
    for i in range(3):
        hnsw.add(np.zeros(8, dtype=np.float32), f"P{i}")
    hnsw.build()
    info = hnsw.idx_info()
    assert "HNSWIndex" in info
    assert "dim=8" in info
    assert "n=3" in info
