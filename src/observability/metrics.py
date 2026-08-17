"""运行时指标 —— 轻量内存版 Prometheus 文本格式输出。

设计目标
--------

- **零外部依赖**：不引入 ``prometheus_client`` / ``opentelemetry``；
  本模块用纯 Python + ``threading.Lock`` 实现 Counter / Histogram / Gauge，
  满足医院侧单机部署 / 离线环境运行约束。
- **可解析**：输出符合 Prometheus 文本格式规范，Prometheus server /
  Grafana Agent 可直接抓取（每行 ``metric{labels} value``）。
- **可测试**：所有功能均提供直接 Python API + 单元测试覆盖，不绑定 FastAPI。

指标语义
--------

- **Counter**：单调递增计数器（``search_total`` / ``search_errors_total`` /
  ``index_rebuild_total`` 等）
- **Histogram**：分布直方图（``search_latency_seconds`` /
  ``index_rebuild_latency_seconds`` 等），含桶 + sum + count
- **Gauge**：可上下调整的瞬时值（``index_n_items`` / ``index_size_bytes`` /
  ``active_version`` 等）

线程安全
--------

所有 ``inc_*`` / ``observe_*`` / ``set_*`` / ``render`` 都在 ``self._lock`` 内
完成；并发读 / 写安全。

输出格式（Prometheus 文本）
---------------------------

::

    # HELP search_total Total number of search requests
    # TYPE search_total counter
    search_total 42
    # HELP search_latency_seconds Search request latency distribution
    # TYPE search_latency_seconds histogram
    search_latency_seconds_bucket{le="0.001"} 0
    search_latency_seconds_bucket{le="0.005"} 1
    search_latency_seconds_bucket{le="0.01"} 5
    search_latency_seconds_bucket{le="+Inf"} 6
    search_latency_seconds_sum 0.0123
    search_latency_seconds_count 6
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence


# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------


# Prometheus 默认桶：覆盖 1ms → 10s 区间（参考 prometheus_client.defaults.DEFAULT_BUCKETS
# 但起点更细，便于 ANN 检索 < 200ms 场景）
DEFAULT_LATENCY_BUCKETS: tuple[float, ...] = (
    0.001,
    0.005,
    0.01,
    0.05,
    0.1,
    0.5,
    1.0,
)


CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"


# ---------------------------------------------------------------------------
# 内部数据结构
# ---------------------------------------------------------------------------


@dataclass
class _Counter:
    """Counter：单调递增。"""

    name: str
    help: str
    value: float = 0.0


@dataclass
class _Gauge:
    """Gauge：可上下调整。"""

    name: str
    help: str
    value: float = 0.0


@dataclass
class _Histogram:
    """Histogram：桶分布 + sum + count。

    桶按 ``buckets`` 升序排列；最后一个桶 ``+Inf`` 由 ``render`` 自动追加。
    """

    name: str
    help: str
    buckets: List[float]
    counts: List[int] = field(default_factory=list)
    sum: float = 0.0
    count: int = 0

    def __post_init__(self) -> None:
        if not self.counts:
            self.counts = [0] * len(self.buckets)


# ---------------------------------------------------------------------------
# InMemoryMetrics
# ---------------------------------------------------------------------------


class InMemoryMetrics:
    """轻量内存指标收集器，输出 Prometheus 文本格式。

    Attributes
    ----------
    counters
        计数器名 → :class:`_Counter`
    histograms
        直方图名 → :class:`_Histogram`
    gauges
        瞬时值名 → :class:`_Gauge`
    """

    def __init__(self) -> None:
        self._counters: Dict[str, _Counter] = {}
        self._histograms: Dict[str, _Histogram] = {}
        self._gauges: Dict[str, _Gauge] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # Counter
    # ------------------------------------------------------------------

    def register_counter(self, name: str, help: str) -> None:
        """注册一个 Counter（已存在则忽略）。"""
        with self._lock:
            if name not in self._counters:
                self._counters[name] = _Counter(name=name, help=help)

    def inc_counter(self, name: str, value: float = 1.0) -> None:
        """Counter 自增；首次调用若未注册则惰性注册（help=""）。"""
        if value < 0:
            raise ValueError(f"Counter 必须单调递增，value={value} < 0")
        with self._lock:
            if name not in self._counters:
                self._counters[name] = _Counter(name=name, help="")
            self._counters[name].value += value

    def counter_value(self, name: str) -> float:
        """读取 Counter 当前值；未注册 → 0。"""
        with self._lock:
            c = self._counters.get(name)
            return c.value if c else 0.0

    # ------------------------------------------------------------------
    # Gauge
    # ------------------------------------------------------------------

    def register_gauge(self, name: str, help: str) -> None:
        """注册一个 Gauge（已存在则忽略）。"""
        with self._lock:
            if name not in self._gauges:
                self._gauges[name] = _Gauge(name=name, help=help)

    def set_gauge(self, name: str, value: float) -> None:
        """设置 Gauge 值；首次调用若未注册则惰性注册。"""
        with self._lock:
            if name not in self._gauges:
                self._gauges[name] = _Gauge(name=name, help="")
            self._gauges[name].value = value

    def gauge_value(self, name: str) -> float:
        """读取 Gauge 当前值；未注册 → 0。"""
        with self._lock:
            g = self._gauges.get(name)
            return g.value if g else 0.0

    # ------------------------------------------------------------------
    # Histogram
    # ------------------------------------------------------------------

    def register_histogram(
        self,
        name: str,
        help: str,
        buckets: Sequence[float] = DEFAULT_LATENCY_BUCKETS,
    ) -> None:
        """注册一个 Histogram（已存在则忽略）。"""
        buckets_sorted = sorted(set(float(b) for b in buckets))
        with self._lock:
            if name not in self._histograms:
                self._histograms[name] = _Histogram(
                    name=name,
                    help=help,
                    buckets=buckets_sorted,
                )

    def observe_histogram(self, name: str, value: float) -> None:
        """记录一个样本到 Histogram 桶 + 更新 sum + count。

        桶语义：value 落入**最小** ``le`` 桶（``le`` >= value）；若 value 超过
        所有显式桶上界，则进入 ``+Inf`` 桶（不增加任何 le 桶计数）。
        """
        with self._lock:
            hist = self._histograms.get(name)
            if hist is None:
                # 首次 observe → 自动注册（用默认桶）
                hist = _Histogram(
                    name=name,
                    help="",
                    buckets=list(DEFAULT_LATENCY_BUCKETS),
                )
                self._histograms[name] = hist
            # 桶计数：value 落入最小 le 桶（le >= value）
            placed = False
            for i, le in enumerate(hist.buckets):
                if value <= le:
                    hist.counts[i] += 1
                    placed = True
                    break
            # value 超过所有 le 桶 → 进入 +Inf（count 自增但 counts 不变）
            hist.sum += value
            hist.count += 1
            _ = placed  # 仅为可读性占位

    def histogram_snapshot(self, name: str) -> Optional[dict]:
        """读取 Histogram 快照；未注册 → None。"""
        with self._lock:
            hist = self._histograms.get(name)
            if hist is None:
                return None
            return {
                "buckets": list(zip(hist.buckets, hist.counts)),
                "sum": hist.sum,
                "count": hist.count,
            }

    # ------------------------------------------------------------------
    # 输出（Prometheus 文本格式）
    # ------------------------------------------------------------------

    def render(self) -> str:
        """渲染为 Prometheus 文本格式。"""
        with self._lock:
            lines: List[str] = []

            # ---- Counter ----
            for c in self._counters.values():
                lines.append(f"# HELP {c.name} {c.help}")
                lines.append(f"# TYPE {c.name} counter")
                lines.append(f"{c.name} {_format_value(c.value)}")

            # ---- Gauge ----
            for g in self._gauges.values():
                lines.append(f"# HELP {g.name} {g.help}")
                lines.append(f"# TYPE {g.name} gauge")
                lines.append(f"{g.name} {_format_value(g.value)}")

            # ---- Histogram ----
            for h in self._histograms.values():
                lines.append(f"# HELP {h.name} {h.help}")
                lines.append(f"# TYPE {h.name} histogram")
                # 桶计数（累积）
                cum = 0
                for le, cnt in zip(h.buckets, h.counts):
                    cum += cnt
                    lines.append(f'{h.name}_bucket{{le="{_format_le(le)}"}} {cum}')
                # +Inf 桶（累积全部）
                lines.append(f'{h.name}_bucket{{le="+Inf"}} {h.count}')
                # sum / count
                lines.append(f"{h.name}_sum {_format_value(h.sum)}")
                lines.append(f"{h.name}_count {h.count}")

            # 末尾换行符（Prometheus 标准要求 LF 结尾）
            return "\n".join(lines) + "\n"

    def parse_counter(self, text: str, name: str) -> Optional[float]:
        """辅助：解析 Prometheus 文本中的 Counter 值。"""
        return _parse_metric(text, name)

    def parse_gauge(self, text: str, name: str) -> Optional[float]:
        """辅助：解析 Prometheus 文本中的 Gauge 值。"""
        return _parse_metric(text, name)

    def parse_histogram_count(self, text: str, name: str) -> Optional[int]:
        """辅助：解析 Prometheus 文本中的 Histogram _count 值。"""
        return _parse_histogram_count(text, name)


# ---------------------------------------------------------------------------
# 模块级工具
# ---------------------------------------------------------------------------


def _format_value(v: float) -> str:
    """数值格式化为 Prometheus 文本格式。"""
    # int 直出；float 用 repr 保留精度（避免 `0.1 + 0.2` 显示成 `0.30000000000000004` 失控）
    if isinstance(v, bool):
        return "1" if v else "0"
    if v != v:  # NaN
        return "NaN"
    if v == float("inf"):
        return "+Inf"
    if v == float("-inf"):
        return "-Inf"
    if float(v).is_integer():
        return str(int(v))
    return repr(float(v))


def _format_le(le: float) -> str:
    """桶上界格式化（与 Prometheus 一致：0.001 而非 0.0010001）。"""
    if le == float("inf"):
        return "+Inf"
    return repr(float(le))


def _parse_metric(text: str, name: str) -> Optional[float]:
    """从 Prometheus 文本格式中提取名为 ``name`` 的 Counter / Gauge 值。

    跳过 ``# HELP`` / ``# TYPE`` 与 ``_bucket`` / ``_sum`` / ``_count`` 行。
    """
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        # 过滤 histogram 衍生行
        if name + "_bucket" in line:
            continue
        if name + "_sum" in line:
            continue
        if name + "_count" in line:
            continue
        # 匹配 ``name <value>``（不允许 name 后有 `{` 标签 —— 当前 metrics 无标签）
        if line.startswith(name + " ") or line.startswith(name + "\t"):
            try:
                return float(line.split(None, 1)[1].strip())
            except (IndexError, ValueError):
                return None
    return None


def _parse_histogram_count(text: str, name: str) -> Optional[int]:
    """从 Prometheus 文本格式中提取 Histogram ``_count`` 行。"""
    target = name + "_count"
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith(target + " ") or line.startswith(target + "\t"):
            try:
                return int(float(line.split(None, 1)[1].strip()))
            except (IndexError, ValueError):
                return None
    return None


# ---------------------------------------------------------------------------
# 预注册常用指标
# ---------------------------------------------------------------------------


def default_metrics() -> InMemoryMetrics:
    """创建一个预注册常用 Counter / Histogram / Gauge 的实例。

    Counter
        - ``search_total``
        - ``search_errors_total``
        - ``index_rebuild_total``
        - ``index_load_total``
        - ``index_unavailable_total``

    Histogram
        - ``search_latency_seconds``
        - ``index_rebuild_latency_seconds``

    Gauge
        - ``index_n_items``
        - ``index_size_bytes``
        - ``active_version``
    """
    m = InMemoryMetrics()
    m.register_counter("search_total", "Total successful search requests")
    m.register_counter(
        "search_errors_total", "Total failed search requests (any error type)"
    )
    m.register_counter("index_rebuild_total", "Total index rebuild operations")
    m.register_counter("index_load_total", "Total index load operations")
    m.register_counter(
        "index_unavailable_total", "Total times /search returned 503 (index not loaded)"
    )
    m.register_histogram(
        "search_latency_seconds",
        "Search request latency in seconds (POST /search)",
    )
    m.register_histogram(
        "index_rebuild_latency_seconds",
        "Index rebuild latency in seconds (POST /index/rebuild)",
    )
    m.register_gauge("index_n_items", "Number of items in the currently active index")
    m.register_gauge(
        "index_size_bytes", "Total bytes used by the active index files on disk"
    )
    m.register_gauge(
        "active_version",
        "Active index version label (1.0 if a version is loaded, else 0.0)",
    )
    return m


__all__ = [
    "InMemoryMetrics",
    "DEFAULT_LATENCY_BUCKETS",
    "CONTENT_TYPE",
    "default_metrics",
]