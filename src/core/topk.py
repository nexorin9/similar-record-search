"""有界 Top-K 近邻选择。

源实现用最大堆遍历候选，堆超过 K 时弹出最远项；Python 的
``heapq.nsmallest`` 提供等价的 ``O(n log k)`` 行为。结果始终按距离升序，
相同距离按病案号升序，便于审计与回归测试。
"""

from __future__ import annotations

import heapq
from collections.abc import Iterable

from src.core.neighbor import Neighbor


def topk_closest(items: Iterable[Neighbor], k: int) -> list[Neighbor]:
    """返回距离最小的前 ``k`` 个候选。

    ``k <= 0`` 返回空列表；``k`` 大于候选数时返回全部。输入可为一次性
    迭代器，函数不会修改候选对象或调用方容器。
    """

    if k <= 0:
        return []
    return heapq.nsmallest(k, items, key=lambda item: (item.distance(), item.idx()))


__all__ = ["topk_closest"]
