"""可观测性模块：请求追踪、运行时指标、健康检查等。

子模块
------

- :mod:`src.observability.tracing`：端到端请求追踪（X-Request-ID + contextvars）
- :mod:`src.observability.metrics`：运行时指标（Counter / Histogram / Gauge，
  Prometheus 文本格式输出）

约束
----

- **不写回 HIS**：所有可观测性数据仅在本地文件系统 / 进程内留痕。
- **零外部依赖**：不依赖 prometheus_client / opentelemetry 等三方包；自实现
  轻量内存数据结构，便于医院侧单机部署 / 离线环境运行。
- **可测试**：所有功能均提供直接 Python API + 单元测试覆盖，不绑定 FastAPI。
"""

from __future__ import annotations

from src.observability.metrics import (
    CONTENT_TYPE,
    DEFAULT_LATENCY_BUCKETS,
    InMemoryMetrics,
    default_metrics,
)
from src.observability.tracing import (
    REQUEST_ID_HEADER,
    REQUEST_ID_PATTERN,
    TraceContext,
    get_request_id,
    new_request_id,
)

__all__ = [
    "TraceContext",
    "REQUEST_ID_HEADER",
    "REQUEST_ID_PATTERN",
    "get_request_id",
    "new_request_id",
    "InMemoryMetrics",
    "default_metrics",
    "DEFAULT_LATENCY_BUCKETS",
    "CONTENT_TYPE",
]