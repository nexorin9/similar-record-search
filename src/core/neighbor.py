"""近邻候选值对象。

参考 ``github_ref/hora/src/core/neighbor.rs`` 的 ``Neighbor``：候选由业务索引
和距离组成，并按距离比较。医院侧索引固定为病案号字符串；相同距离时再按病案号
排序，确保重复查询得到稳定结果。
"""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True, slots=True, init=False)
class Neighbor:
    """一个近邻候选。

    ``distance`` 越小表示越接近。排序键中的 ``idx`` 只用于距离相同时提供
    确定性顺序，不改变距离优先语义。访问器沿用参考实现的 ``idx()`` 与
    ``distance()`` 方法。
    """

    _idx: str
    _distance: float

    def __init__(self, idx: str, distance: float) -> None:
        if not isinstance(idx, str):
            raise TypeError(f"病案号必须是 str，实际为 {type(idx).__name__}")
        if not idx:
            raise ValueError("病案号不能为空字符串")
        if not math.isfinite(distance):
            raise ValueError("distance 必须是有限数值")
        object.__setattr__(self, "_idx", idx)
        object.__setattr__(self, "_distance", float(distance))

    def idx(self) -> str:
        """返回候选病案号。"""

        return self._idx

    def distance(self) -> float:
        """返回候选距离。"""

        return self._distance

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, Neighbor):
            return NotImplemented
        return (self._distance, self._idx) < (other._distance, other._idx)


__all__ = ["Neighbor"]
