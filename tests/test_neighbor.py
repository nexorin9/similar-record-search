"""Neighbor 值对象测试。"""

from __future__ import annotations

import pytest

from src.core.neighbor import Neighbor


def test_accessors_and_distance_ordering() -> None:
    near = Neighbor(idx="EXAMPLE_000002", distance=0.1)
    far = Neighbor(idx="EXAMPLE_000001", distance=0.8)

    assert near.idx() == "EXAMPLE_000002"
    assert near.distance() == pytest.approx(0.1)
    assert near < far


def test_equal_distance_uses_idx_for_deterministic_order() -> None:
    neighbors = [
        Neighbor("EXAMPLE_000003", 0.5),
        Neighbor("EXAMPLE_000001", 0.5),
        Neighbor("EXAMPLE_000002", 0.5),
    ]

    assert [item.idx() for item in sorted(neighbors)] == [
        "EXAMPLE_000001",
        "EXAMPLE_000002",
        "EXAMPLE_000003",
    ]


def test_rejects_invalid_business_identifier_and_distance() -> None:
    with pytest.raises(TypeError, match="str"):
        Neighbor(123, 0.1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="不能为空"):
        Neighbor("", 0.1)
    with pytest.raises(ValueError, match="有限"):
        Neighbor("EXAMPLE_000001", float("nan"))
