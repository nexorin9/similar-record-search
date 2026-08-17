"""有界 Top-K 选择器测试。"""

from __future__ import annotations

import heapq
import random

from src.core.neighbor import Neighbor
from src.core.topk import topk_closest


def test_k_larger_than_input_returns_every_item_sorted() -> None:
    items = [
        Neighbor("EXAMPLE_000003", 0.3),
        Neighbor("EXAMPLE_000001", 0.1),
        Neighbor("EXAMPLE_000002", 0.2),
    ]

    assert topk_closest(items, 10) == [
        Neighbor("EXAMPLE_000001", 0.1),
        Neighbor("EXAMPLE_000002", 0.2),
        Neighbor("EXAMPLE_000003", 0.3),
    ]


def test_equal_distances_sort_by_idx() -> None:
    items = [
        Neighbor("EXAMPLE_000003", 0.2),
        Neighbor("EXAMPLE_000001", 0.2),
        Neighbor("EXAMPLE_000002", 0.2),
    ]

    assert [item.idx() for item in topk_closest(items, 2)] == [
        "EXAMPLE_000001",
        "EXAMPLE_000002",
    ]


def test_matches_heapq_reference_exactly() -> None:
    rng = random.Random(20260817)
    items = [
        Neighbor(f"EXAMPLE_{i:06d}", round(rng.random(), 3))
        for i in range(500)
    ]
    expected = heapq.nsmallest(
        25,
        items,
        key=lambda item: (item.distance(), item.idx()),
    )

    assert topk_closest(iter(items), 25) == expected
    assert [(item.idx(), item.distance()) for item in topk_closest(items, 25)] == [
        (item.idx(), item.distance())
        for item in expected
    ]


def test_non_positive_k_returns_empty() -> None:
    items = [Neighbor("EXAMPLE_000001", 0.1)]
    assert topk_closest(items, 0) == []
    assert topk_closest(items, -1) == []
