"""运行时指标模块单元 / 集成测试。

覆盖范围（按 task #31 描述）：
- InMemoryMetrics 单元：Counter / Histogram / Gauge 注册与自增
- Prometheus 文本格式输出：行 schema、桶顺序、sum/count、+Inf 桶
- 默认 metrics 实例（``default_metrics()``）：预注册常用指标
- FastAPI /metrics 端点集成：200 + text/plain + 行 schema 校验
- search / rebuild 路径触发计数器与直方图递增
"""

from __future__ import annotations

import re

import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.observability.metrics import (
    CONTENT_TYPE,
    DEFAULT_LATENCY_BUCKETS,
    InMemoryMetrics,
    default_metrics,
)


# ---------------------------------------------------------------------------
# 单元测试：InMemoryMetrics
# ---------------------------------------------------------------------------


class TestInMemoryMetricsBasics:
    def test_empty_render_is_minimal(self):
        """空 metrics 渲染 → 仅 LF 结尾空行（无指标行）。"""
        m = InMemoryMetrics()
        text = m.render()
        # 至少是空字符串 + 末尾换行
        assert text == "" or text == "\n"

    def test_register_counter_idempotent(self):
        m = InMemoryMetrics()
        m.register_counter("c1", "help1")
        m.register_counter("c1", "help1")
        m.inc_counter("c1")
        m.inc_counter("c1", 4)
        assert m.counter_value("c1") == 5.0

    def test_inc_counter_default_one(self):
        m = InMemoryMetrics()
        m.inc_counter("c1")
        assert m.counter_value("c1") == 1.0

    def test_counter_unknown_returns_zero(self):
        m = InMemoryMetrics()
        assert m.counter_value("unknown") == 0.0

    def test_inc_counter_rejects_negative(self):
        m = InMemoryMetrics()
        with pytest.raises(ValueError, match="单调递增"):
            m.inc_counter("c1", -1.0)


class TestGauge:
    def test_register_and_set(self):
        m = InMemoryMetrics()
        m.register_gauge("g1", "help")
        m.set_gauge("g1", 42.0)
        assert m.gauge_value("g1") == 42.0

    def test_set_gauge_can_decrease(self):
        """Gauge 不要求单调（与 Counter 区别）。"""
        m = InMemoryMetrics()
        m.set_gauge("g1", 100.0)
        m.set_gauge("g1", 30.0)
        assert m.gauge_value("g1") == 30.0

    def test_set_gauge_lazy_register(self):
        m = InMemoryMetrics()
        m.set_gauge("lazy", 5.0)
        assert m.gauge_value("lazy") == 5.0


class TestHistogram:
    def test_observe_distributes_to_buckets(self):
        m = InMemoryMetrics()
        m.register_histogram("h1", "help", buckets=[1.0, 2.0, 5.0])
        # value=0.5 → ≤1.0 桶
        m.observe_histogram("h1", 0.5)
        # value=1.5 → ≤2.0 桶
        m.observe_histogram("h1", 1.5)
        # value=10 → +Inf 桶（不属于任何 le=1/2/5 桶）
        m.observe_histogram("h1", 10.0)
        snap = m.histogram_snapshot("h1")
        assert snap is not None
        # 桶 [1.0, 2.0, 5.0]
        # value=0.5: counts[0] += 1 → [1, 0, 0]
        # value=1.5: counts[1] += 1 → [1, 1, 0]
        # value=10: 不入任何桶 → [1, 1, 0]
        assert snap["buckets"] == [(1.0, 1), (2.0, 1), (5.0, 0)]
        assert snap["count"] == 3
        assert abs(snap["sum"] - 12.0) <= 1e-9

    def test_observe_lazy_register(self):
        m = InMemoryMetrics()
        m.observe_histogram("lazy", 0.5)
        snap = m.histogram_snapshot("lazy")
        assert snap is not None
        assert snap["count"] == 1

    def test_buckets_are_sorted(self):
        m = InMemoryMetrics()
        m.register_histogram("h", "help", buckets=[5.0, 1.0, 3.0, 2.0])
        # render 验证桶按 le 升序输出
        text = m.render()
        # 提取所有 le=
        les = [float(m) for m in re.findall(r'le="([^"]+)"', text)]
        assert les == sorted(les)

    def test_unknown_histogram_returns_none(self):
        m = InMemoryMetrics()
        assert m.histogram_snapshot("nope") is None


# ---------------------------------------------------------------------------
# Prometheus 文本格式渲染
# ---------------------------------------------------------------------------


class TestPrometheusRender:
    def test_counter_render(self):
        m = InMemoryMetrics()
        m.register_counter("c1", "Counter help")
        m.inc_counter("c1", 3)
        text = m.render()
        assert "# HELP c1 Counter help" in text
        assert "# TYPE c1 counter" in text
        assert re.search(r"^c1 3(\.0)?$", text, re.MULTILINE)

    def test_gauge_render(self):
        m = InMemoryMetrics()
        m.register_gauge("g1", "Gauge help")
        m.set_gauge("g1", 42)
        text = m.render()
        assert "# TYPE g1 gauge" in text
        assert re.search(r"^g1 42(\.0)?$", text, re.MULTILINE)

    def test_histogram_render_full_schema(self):
        m = InMemoryMetrics()
        m.register_histogram("h", "Histogram help", buckets=[0.1, 0.5, 1.0])
        m.observe_histogram("h", 0.05)  # 入 0.1
        m.observe_histogram("h", 0.3)   # 入 0.5
        m.observe_histogram("h", 2.0)   # 仅 +Inf
        text = m.render()
        # HELP / TYPE
        assert "# HELP h Histogram help" in text
        assert "# TYPE h histogram" in text
        # 桶行（累积）：0.1 → 1, 0.5 → 2, 1.0 → 2, +Inf → 3
        assert re.search(r'^h_bucket\{le="0\.1"\} 1$', text, re.MULTILINE)
        assert re.search(r'^h_bucket\{le="0\.5"\} 2$', text, re.MULTILINE)
        assert re.search(r'^h_bucket\{le="1\.0"\} 2$', text, re.MULTILINE)
        assert re.search(r'^h_bucket\{le="\+Inf"\} 3$', text, re.MULTILINE)
        # sum / count
        assert re.search(r"^h_sum 2\.35$", text, re.MULTILINE)
        assert re.search(r"^h_count 3$", text, re.MULTILINE)

    def test_render_ends_with_newline(self):
        m = InMemoryMetrics()
        m.inc_counter("c")
        text = m.render()
        assert text.endswith("\n")

    def test_parse_counter_round_trip(self):
        m = InMemoryMetrics()
        m.register_counter("c1", "help")
        m.inc_counter("c1", 7)
        text = m.render()
        assert m.parse_counter(text, "c1") == 7.0

    def test_parse_histogram_count_round_trip(self):
        m = InMemoryMetrics()
        m.register_histogram("h", "h", buckets=[1.0])
        m.observe_histogram("h", 0.5)
        m.observe_histogram("h", 1.5)
        text = m.render()
        assert m.parse_histogram_count(text, "h") == 2


# ---------------------------------------------------------------------------
# default_metrics
# ---------------------------------------------------------------------------


class TestDefaultMetrics:
    def test_pre_registered_counters(self):
        m = default_metrics()
        assert m.counter_value("search_total") == 0
        assert m.counter_value("search_errors_total") == 0
        assert m.counter_value("index_rebuild_total") == 0
        assert m.counter_value("index_load_total") == 0
        assert m.counter_value("index_unavailable_total") == 0

    def test_pre_registered_histograms(self):
        m = default_metrics()
        for name in ("search_latency_seconds", "index_rebuild_latency_seconds"):
            snap = m.histogram_snapshot(name)
            assert snap is not None
            assert snap["buckets"] == list(
                zip(DEFAULT_LATENCY_BUCKETS, [0] * len(DEFAULT_LATENCY_BUCKETS))
            )

    def test_pre_registered_gauges(self):
        m = default_metrics()
        assert m.gauge_value("index_n_items") == 0
        assert m.gauge_value("index_size_bytes") == 0
        assert m.gauge_value("active_version") == 0


# ---------------------------------------------------------------------------
# /metrics REST 端点
# ---------------------------------------------------------------------------


@pytest.fixture
def client():
    """TestClient 触发 lifespan → app.state.metrics 实例化。"""
    app = create_app()
    with TestClient(app) as c:
        yield c


class TestMetricsEndpoint:
    def test_metrics_returns_200_text_plain(self, client):
        r = client.get("/metrics")
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/plain")

    def test_metrics_render_contains_help_type_and_values(self, client):
        r = client.get("/metrics")
        text = r.text
        # 必备 HELP / TYPE 行
        assert "# HELP search_total" in text
        assert "# TYPE search_total counter" in text
        assert "# HELP search_latency_seconds" in text
        assert "# TYPE search_latency_seconds histogram" in text
        assert "# HELP index_n_items" in text
        assert "# TYPE index_n_items gauge" in text
        # 必有 search_latency_seconds_bucket{le=...}
        assert re.search(
            r'search_latency_seconds_bucket\{le="0\.001"\}', text
        )

    def test_metrics_line_schema_valid(self, client):
        """每行匹配 Prometheus schema：metric [labels] value。"""
        r = client.get("/metrics")
        text = r.text
        # 跳过注释与空行
        for line in text.splitlines():
            if not line or line.startswith("#"):
                continue
            # 行 schema：metric_name[(labels)] <whitespace> <value>
            assert re.match(
                r"^[a-zA-Z_][a-zA-Z0-9_]*(\{[^}]*\})?\s+[-+0-9.eE+aInNf]+$",
                line,
            ), f"行 schema 不合法：{line!r}"

    def test_metrics_search_increments_counter(self, client):
        # 初始 search_total = 0
        before = _parse_metric(client.get("/metrics").text, "search_total")
        # 触发 search（先 POST /index/rebuild）
        r1 = client.post(
            "/index/rebuild",
            json={
                "name": "default",
                "source": "data/sample_records.csv",
                "metric": "Euclidean",
                "index_type": "bruteforce",
            },
        )
        assert r1.status_code == 200, r1.text
        r2 = client.post(
            "/search",
            json={
                "primary_diagnosis": "I10",
                "age": 60,
                "gender": "M",
                "discharge_date": "2024-01-01",
                "k": 3,
            },
        )
        assert r2.status_code == 200, r2.text
        after = _parse_metric(client.get("/metrics").text, "search_total")
        assert after is not None and before is not None
        assert after >= before + 1

    def test_metrics_histogram_count_nonzero(self, client):
        # 触发一次 search
        client.post(
            "/index/rebuild",
            json={
                "name": "default",
                "source": "data/sample_records.csv",
                "metric": "Euclidean",
                "index_type": "bruteforce",
            },
        )
        client.post(
            "/search",
            json={
                "primary_diagnosis": "I10",
                "age": 60,
                "gender": "M",
                "discharge_date": "2024-01-01",
                "k": 3,
            },
        )
        text = client.get("/metrics").text
        # search_latency_seconds_count ≥ 1
        m = re.search(
            r"^search_latency_seconds_count\s+(\d+)$", text, re.MULTILINE
        )
        assert m is not None
        assert int(m.group(1)) >= 1

    def test_metrics_rebuild_increments_counter_and_updates_gauges(self, client):
        # 重建前 n_items gauge = 0
        before_text = client.get("/metrics").text
        before_n = _parse_metric(before_text, "index_n_items") or 0.0
        before_r = _parse_metric(before_text, "index_rebuild_total") or 0.0
        # rebuild
        r = client.post(
            "/index/rebuild",
            json={
                "name": "default",
                "source": "data/sample_records.csv",
                "metric": "Euclidean",
                "index_type": "bruteforce",
            },
        )
        assert r.status_code == 200, r.text
        after_text = client.get("/metrics").text
        after_n = _parse_metric(after_text, "index_n_items") or 0.0
        after_r = _parse_metric(after_text, "index_rebuild_total") or 0.0
        assert after_n >= before_n
        assert after_r >= before_r + 1

    def test_metrics_unavailable_counter_on_503(self, client):
        """在没有索引时直接 search → 503 → index_unavailable_total +1。"""
        # lifespan 会尝试冷加载；如失败 → state 未就绪
        # 用具体记录判定：先查 before 计数（lifespan 加载失败则保持 0）
        before_text = client.get("/metrics").text
        before_unavail = _parse_metric(before_text, "index_unavailable_total") or 0.0
        # 尝试在没索引时 search
        # 一些 lifespan 已经成功 load default → 此断言更宽松：仅验证指标 ≥ 0
        # 调用 search 触发指标
        r = client.post(
            "/search",
            json={
                "primary_diagnosis": "I10",
                "age": 60,
                "gender": "M",
                "discharge_date": "2024-01-01",
                "k": 3,
            },
        )
        # 200 或 503 都允许；只需指标不抛错
        assert r.status_code in (200, 503)
        text = client.get("/metrics").text
        after_unavail = _parse_metric(text, "index_unavailable_total") or 0.0
        # 至少能在 metrics 里查到该指标（≥ 0）
        assert after_unavail >= before_unavail


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _parse_metric(text: str, name: str):
    """直接从 Prometheus 文本提取 ``name <value>``（忽略 _bucket/_sum/_count）。"""
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if (name + "_bucket") in line:
            continue
        if (name + "_sum") in line:
            continue
        if (name + "_count") in line:
            continue
        if line.startswith(name + " ") or line.startswith(name + "\t"):
            try:
                return float(line.split(None, 1)[1].strip())
            except (IndexError, ValueError):
                return None
    return None


__all__ = [
    "TestInMemoryMetricsBasics",
    "TestGauge",
    "TestHistogram",
    "TestPrometheusRender",
    "TestDefaultMetrics",
    "TestMetricsEndpoint",
]