"""``ANNIndex`` 抽象基类边界测试。

对照 ``hora/src/core/ann_index.rs`` 主路径，覆盖以下契约：

- 维度不一致 → :class:`DimensionMismatchError`（上游 ``assert_eq!`` panic）
- ``k > 库大小`` → 返回库内全部（不报错）
- 空库 ``search`` → ``[]``
- ``madd`` 长度不匹配 → ``ValueError`
- ``madd`` 与 ``add`` 单条结果一致
- ``idx`` 必须为非空 ``str``
- 空向量 → :class:`EmptyVectorError`
- ``dtype=float64`` 入参会被规整为 ``float32``（保持语义对齐上游泛型 ``E``）

本测试文件用 ``_DummyIndex``（最小实现 ANNIndex 的测试替身）覆盖所有边界；
不引入具体算法实现（BruteForce / HNSW 后续任务单独验证）。
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

# 让 ``import src.core.ann_index`` 在不安装包的情况下也能解析
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.ann_index import (  # noqa: E402
    ANNIndex,
    DimensionMismatchError,
    EmptyVectorError,
)


# ---------------------------------------------------------------------------
# 测试替身：最简 ANNIndex 实现
# ---------------------------------------------------------------------------


class _DummyIndex(ANNIndex):
    """``add`` 用 list 累积；``search`` 全量比较返回 Top-K。

    不实现 HNSW 也不实现真正距离 —— 只用来验证抽象边界语义。
    """

    def __init__(self, dim: int) -> None:
        self._dim = dim
        self._vecs: list[np.ndarray] = []
        self._idx: list[str] = []
        self._built = False

    # ---- ANNIndex 抽象方法 ----

    def build(self) -> None:
        self._built = True

    def add(self, vec, idx: str) -> None:
        arr, idx_str = self._validate_input(vec, idx)
        self._vecs.append(arr)
        self._idx.append(idx_str)
        # 增量入库后已构建结构可能失效；保守标记未构建
        self._built = False

    def search(self, query, k: int):
        q = self._validate_query(query)
        if not self._vecs or k <= 0:
            return []
        # L2 距离作为对照基准
        distances = [float(np.linalg.norm(v - q)) for v in self._vecs]
        order = sorted(range(len(distances)), key=lambda i: (distances[i], self._idx[i]))
        ranked = [(self._idx[i], distances[i]) for i in order]
        return self._truncate_topk(ranked, k)

    def built(self) -> bool:
        return self._built

    def dimension(self) -> int:
        return self._dim

    def name(self) -> str:
        return "DummyIndex"

    # ---- 容器协议 ----

    def __len__(self) -> int:
        return len(self._idx)


# ---------------------------------------------------------------------------
# 边界 1：维度校验
# ---------------------------------------------------------------------------


def test_dimension_mismatch_on_search_raises() -> None:
    idx = _DummyIndex(dim=8)
    for i in range(3):
        idx.add(np.zeros(8, dtype=np.float32), f"P{i:03d}")
    idx.build()

    with pytest.raises(DimensionMismatchError) as exc_info:
        idx.search(np.zeros(5, dtype=np.float32), k=2)
    assert exc_info.value.expected == 8
    assert exc_info.value.actual == 5


def test_dimension_mismatch_on_add_raises() -> None:
    idx = _DummyIndex(dim=4)
    idx.add(np.zeros(4, dtype=np.float32), "P001")
    idx.build()

    with pytest.raises(DimensionMismatchError) as exc_info:
        idx.add(np.zeros(6, dtype=np.float32), "P002")
    assert exc_info.value.expected == 4
    assert exc_info.value.actual == 6


# ---------------------------------------------------------------------------
# 边界 2：k > 库大小 → 返回库内全部
# ---------------------------------------------------------------------------


def test_k_greater_than_n_returns_all() -> None:
    idx = _DummyIndex(dim=3)
    for i in range(3):
        idx.add(np.array([i, i, i], dtype=np.float32), f"P{i}")
    idx.build()

    results = idx.search(np.array([0.0, 0.0, 0.0], dtype=np.float32), k=10)
    assert len(results) == 3
    # 距离最近的是 P000
    assert results[0][0] == "P0"
    # 距离按升序
    assert [d for _, d in results] == sorted(d for _, d in results)


def test_k_equals_n_returns_all_sorted() -> None:
    idx = _DummyIndex(dim=2)
    pts = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)]
    for i, (a, b) in enumerate(pts):
        idx.add(np.array([a, b], dtype=np.float32), f"P{i}")
    idx.build()

    results = idx.search(np.array([0.0, 0.0], dtype=np.float32), k=3)
    assert [r[0] for r in results] == ["P0", "P1", "P2"]


# ---------------------------------------------------------------------------
# 边界 3：空库 search → []
# ---------------------------------------------------------------------------


def test_empty_index_search_returns_empty_list() -> None:
    idx = _DummyIndex(dim=4)
    idx.build()
    assert idx.search(np.zeros(4, dtype=np.float32), k=5) == []


def test_unbuilt_index_search_returns_empty_list() -> None:
    """空库 + 未 build 时仍返回 ``[]``，不抛错。"""
    idx = _DummyIndex(dim=4)
    assert idx.search(np.zeros(4, dtype=np.float32), k=5) == []


# ---------------------------------------------------------------------------
# 边界 4：k <= 0 → []
# ---------------------------------------------------------------------------


def test_k_zero_returns_empty() -> None:
    idx = _DummyIndex(dim=2)
    idx.add(np.array([0.0, 0.0], dtype=np.float32), "P0")
    idx.build()
    assert idx.search(np.array([0.0, 0.0], dtype=np.float32), k=0) == []


def test_k_negative_returns_empty() -> None:
    idx = _DummyIndex(dim=2)
    idx.add(np.array([0.0, 0.0], dtype=np.float32), "P0")
    idx.build()
    assert idx.search(np.array([0.0, 0.0], dtype=np.float32), k=-3) == []


# ---------------------------------------------------------------------------
# 边界 5：idx 类型校验
# ---------------------------------------------------------------------------


def test_idx_must_be_string() -> None:
    idx = _DummyIndex(dim=2)
    with pytest.raises(TypeError):
        idx.add(np.array([0.0, 0.0], dtype=np.float32), 123)  # type: ignore[arg-type]


def test_idx_empty_string_rejected() -> None:
    idx = _DummyIndex(dim=2)
    with pytest.raises(ValueError):
        idx.add(np.array([0.0, 0.0], dtype=np.float32), "")


# ---------------------------------------------------------------------------
# 边界 6：空向量入库 → EmptyVectorError
# ---------------------------------------------------------------------------


def test_empty_vector_on_add_rejected() -> None:
    idx = _DummyIndex(dim=4)
    with pytest.raises(EmptyVectorError):
        idx.add(np.zeros(0, dtype=np.float32), "P000")


def test_empty_vector_on_search_rejected() -> None:
    idx = _DummyIndex(dim=4)
    idx.build()
    with pytest.raises(EmptyVectorError):
        idx.search(np.zeros(0, dtype=np.float32), k=1)


# ---------------------------------------------------------------------------
# 边界 7：madd 长度不一致
# ---------------------------------------------------------------------------


def test_madd_length_mismatch_raises() -> None:
    idx = _DummyIndex(dim=2)
    vecs = [np.array([0.0, 0.0], dtype=np.float32)] * 3
    indices = ["P0", "P1"]  # 长度不一致
    with pytest.raises(ValueError, match="不一致"):
        idx.madd(vecs, indices)


def test_madd_consistent_length_succeeds() -> None:
    idx = _DummyIndex(dim=2)
    vecs = [
        np.array([0.0, 0.0], dtype=np.float32),
        np.array([1.0, 1.0], dtype=np.float32),
        np.array([2.0, 2.0], dtype=np.float32),
    ]
    indices = ["P0", "P1", "P2"]
    idx.madd(vecs, indices)
    assert len(idx) == 3


# ---------------------------------------------------------------------------
# 边界 8：madd 与逐条 add 结果一致
# ---------------------------------------------------------------------------


def test_madd_matches_individual_add() -> None:
    rng = np.random.default_rng(seed=42)
    vecs = [rng.standard_normal(5).astype(np.float32) for _ in range(7)]
    indices = [f"PAT_{i:04d}" for i in range(7)]

    idx_bulk = _DummyIndex(dim=5)
    idx_bulk.madd(vecs, indices)
    idx_bulk.build()

    idx_single = _DummyIndex(dim=5)
    for v, i in zip(vecs, indices):
        idx_single.add(v, i)
    idx_single.build()

    q = rng.standard_normal(5).astype(np.float32)
    r_bulk = idx_bulk.search(q, k=5)
    r_single = idx_single.search(q, k=5)
    assert r_bulk == r_single


# ---------------------------------------------------------------------------
# 边界 9：dtype 规整
# ---------------------------------------------------------------------------


def test_float64_input_normalized_to_float32() -> None:
    idx = _DummyIndex(dim=3)
    idx.add(np.array([0.1, 0.2, 0.3], dtype=np.float64), "P0")
    assert len(idx) == 1
    q = np.array([0.1, 0.2, 0.3], dtype=np.float64)
    res = idx.search(q, k=1)
    assert res[0][0] == "P0"
    # 规整后距离应极小
    assert math.isclose(res[0][1], 0.0, abs_tol=1e-5)


def test_non_finite_values_rejected() -> None:
    idx = _DummyIndex(dim=2)
    with pytest.raises(ValueError, match="NaN"):
        idx.add(np.array([0.0, np.nan], dtype=np.float32), "P0")


# ---------------------------------------------------------------------------
# 元信息 / built 状态机
# ---------------------------------------------------------------------------


def test_built_false_until_build_called() -> None:
    idx = _DummyIndex(dim=2)
    assert idx.built() is False
    idx.add(np.array([0.0, 0.0], dtype=np.float32), "P0")
    assert idx.built() is False  # add 后未 build
    idx.build()
    assert idx.built() is True


def test_add_resets_built_flag() -> None:
    idx = _DummyIndex(dim=2)
    idx.add(np.array([0.0, 0.0], dtype=np.float32), "P0")
    idx.build()
    assert idx.built() is True
    idx.add(np.array([1.0, 1.0], dtype=np.float32), "P1")
    # 增量入库后内部结构可能失效，标记未构建
    assert idx.built() is False


def test_idx_info_contains_dimension_and_name() -> None:
    idx = _DummyIndex(dim=7)
    for i in range(4):
        idx.add(np.zeros(7, dtype=np.float32), f"P{i}")
    idx.build()
    info = idx.idx_info()
    assert "DummyIndex" in info
    assert "dim=7" in info
    assert "n=4" in info
    assert "built" in info


# ---------------------------------------------------------------------------
# 抽象类不可直接实例化
# ---------------------------------------------------------------------------


def test_ann_index_cannot_be_instantiated_directly() -> None:
    with pytest.raises(TypeError):
        ANNIndex()  # type: ignore[abstract]