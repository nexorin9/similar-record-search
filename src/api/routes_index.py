"""索引管理路由 —— POST /index/rebuild + GET /healthz + GET /metrics。

设计要点
--------

- ``/index/rebuild``：指定 ``name`` + ``source`` + ``metric`` + ``index_type``
  → 调用 :class:`IndexRefresher.load_or_rebuild` → 重新 attach 到 AppState
- ``/healthz``：返回 200 + JSON（``status=ok/degraded/unavailable``）
- ``/metrics``：返回 200 + ``text/plain`` Prometheus 文本格式
  （Counter / Histogram / Gauge；不引入 prometheus_client 依赖）

明确不写入 HIS：本服务只重建本地索引文件，不调用任何 HIS 接口。

审计
----

- 成功 ``/index/rebuild`` → 写一条 ``index_rebuild`` 事件到 ``logs/audit.jsonl``
- 失败不写审计（避免错误事件被错误标记为成功）

指标
----

- ``index_rebuild_total`` Counter 在每次 rebuild 成功时自增
- ``index_rebuild_latency_seconds`` Histogram 记录 rebuild 耗时
- ``index_n_items`` / ``index_size_bytes`` / ``active_version`` Gauge 在
  rebuild 成功后更新
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, PlainTextResponse

from src.api.schemas import (
    HealthResponse,
    RebuildRequest,
    RebuildResponse,
)
from src.audit.log import AuditLogger, default_log_path
from src.core.metrics import Metric
from src.ingest.builder import BuilderConfig
from src.ingest.refresh import IndexRefresher, RefreshFailedError
from src.observability.metrics import CONTENT_TYPE, InMemoryMetrics


logger = logging.getLogger("similar_record_search.api.routes_index")


router = APIRouter(tags=["index"])


def _resolve_audit_logger(request: Request) -> AuditLogger:
    """优先取 app.state.audit_logger（lifespan 装配），否则使用默认路径。"""
    return getattr(request.app.state, "audit_logger", None) or AuditLogger(
        path=default_log_path()
    )


def _resolve_metrics(request: Request) -> InMemoryMetrics:
    """优先取 app.state.metrics（lifespan 装配），否则构造临时实例。

    测试场景（如 ``client_with_sample`` 直接挂载路由）若未触发 lifespan，
    路由层 fallback 到空 InMemoryMetrics（不会抛错）。
    """
    return getattr(request.app.state, "metrics", None) or InMemoryMetrics()


def _user_agent(request: Request) -> str:
    """``User-Agent`` 请求头提取；缺失时填 ``"unknown"``。"""
    return str(request.headers.get("user-agent") or "unknown")


def _update_gauges_after_attach(
    metrics: InMemoryMetrics, state: object, index_dir: str
) -> None:
    """attach 成功后同步刷新 index gauge。"""
    from src.api.app import _update_index_gauges

    active = bool(getattr(state, "is_loaded", lambda: False)())
    n_items = 0
    if active and getattr(state, "index", None) is not None:
        try:
            n_items = int(state.index.nodes_size())
        except Exception:  # pragma: no cover
            n_items = 0
    _update_index_gauges(metrics, index_dir, active, n_items)


# ---------------------------------------------------------------------------
# POST /index/rebuild
# ---------------------------------------------------------------------------


@router.post(
    "/index/rebuild",
    response_model=RebuildResponse,
    summary="从 source 重建指定库名索引并切换为激活",
)
def rebuild_index(req: RebuildRequest, request: Request) -> RebuildResponse:
    state = request.app.state.app_state
    audit = _resolve_audit_logger(request)
    metrics = _resolve_metrics(request)

    # ---- 1) 校验 metric / index_type ----
    try:
        metric = Metric.coerce(req.metric)
    except ValueError as exc:
        from fastapi import HTTPException

        raise HTTPException(status_code=400, detail=str(exc))

    if req.index_type not in ("bruteforce", "hnsw"):
        from fastapi import HTTPException

        raise HTTPException(
            status_code=400,
            detail=f"index_type 必须是 bruteforce 或 hnsw：{req.index_type!r}",
        )

    # ---- 2) 构建 BuilderConfig + IndexRefresher ----
    config = BuilderConfig(metric=metric, index_type=req.index_type)
    base_dir = "data/index"
    refresher = IndexRefresher(
        name=req.name,
        base_dir=base_dir,
        config=config,
    )

    # ---- 3) load_or_rebuild ----
    started = time.perf_counter()
    source_path = Path(req.source)
    if not source_path.exists():
        from fastapi import HTTPException

        raise HTTPException(
            status_code=400,
            detail=f"source 文件不存在：{source_path}",
        )
    try:
        index, scaler = refresher.load_or_rebuild(source_path)
    except RefreshFailedError as exc:
        from fastapi import HTTPException

        raise HTTPException(status_code=500, detail=str(exc))

    # ---- 4) attach 到 AppState（同时加载 metadata sidecar） ----
    idx_path, sc_path = refresher.paths()
    meta = refresher.load_metadata()
    state.attach(
        index=index,
        scaler=scaler,
        name=req.name,
        index_path=idx_path,
        scaler_path=sc_path,
        metric=metric.value,
        metadata=meta,
    )
    state.inc_rebuild()
    state.inc_load()
    metrics.inc_counter("index_rebuild_total")
    metrics.inc_counter("index_load_total")

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    metrics.observe_histogram("index_rebuild_latency_seconds", elapsed_ms / 1000.0)
    n_items = int(index.nodes_size())

    # 同步 Gauge
    _update_gauges_after_attach(metrics, state, base_dir)

    # ---- 5) 审计日志（仅追加，不改业务返回） ----
    try:
        audit.record_index_rebuild(
            endpoint="/index/rebuild",
            user_agent=_user_agent(request),
            index_name=req.name,
            metric=metric.value,
            index_type=req.index_type,
            n_items=n_items,
            elapsed_ms=elapsed_ms,
        )
    except Exception as exc:  # 审计失败不影响业务返回
        logger.warning("audit write_event (index_rebuild) failed: %s", exc)

    return RebuildResponse(
        name=req.name,
        source=req.source,
        metric=metric.value,
        index_type=req.index_type,
        n_records_input=n_items,  # IndexRefresher 不返回 raw → 用 n_items 近似
        n_patients=n_items,
        index_path=str(idx_path),
        scaler_path=str(sc_path),
        elapsed_ms=elapsed_ms,
        rebuilt=True,
    )


# ---------------------------------------------------------------------------
# GET /healthz
# ---------------------------------------------------------------------------


@router.get(
    "/healthz",
    response_model=HealthResponse,
    summary="健康检查",
)
def healthz(request: Request) -> HealthResponse:
    state = request.app.state.app_state
    if state.is_loaded():
        return HealthResponse(
            status="ok",
            index_loaded=True,
            index_name=state.index_name,
            index_n_items=int(state.index.nodes_size()) if state.index else None,
            index_dim=int(state.index.dimension()) if state.index else None,
            index_metric=state.metric,
            index_mtime=state.mtime,
        )
    return HealthResponse(
        status="unavailable",
        index_loaded=False,
    )


# ---------------------------------------------------------------------------
# GET /metrics（Prometheus 文本格式）
# ---------------------------------------------------------------------------


@router.get(
    "/metrics",
    summary="运行时指标（Prometheus 文本格式）",
    response_class=PlainTextResponse,
    responses={
        200: {
            "content": {
                "text/plain": {
                    "schema": {"type": "string"},
                    "example": (
                        "# HELP search_total Total successful search requests\n"
                        "# TYPE search_total counter\n"
                        "search_total 0\n"
                    ),
                }
            }
        }
    },
)
def metrics(request: Request) -> PlainTextResponse:
    """Prometheus 文本格式输出（``text/plain; version=0.0.4``）。

    包含 Counter（``search_total`` / ``search_errors_total`` 等）、
    Histogram（``search_latency_seconds`` /
    ``index_rebuild_latency_seconds``）与 Gauge（``index_n_items`` /
    ``index_size_bytes`` / ``active_version``）。
    """
    metrics_obj = _resolve_metrics(request)

    # 同步 Gauge（防止 lifespan 后未及时更新的情况）
    state = getattr(request.app.state, "app_state", None)
    if state is not None:
        from src.api.app import _update_index_gauges

        active = bool(getattr(state, "is_loaded", lambda: False)())
        n_items = 0
        if active and getattr(state, "index", None) is not None:
            try:
                n_items = int(state.index.nodes_size())
            except Exception:  # pragma: no cover
                n_items = 0
        # 沿用 lifespan 中使用的 index_dir（默认 data/index）
        _update_index_gauges(
            metrics_obj, os.environ.get("SRS_INDEX_DIR", "data/index"), active, n_items
        )

    body = metrics_obj.render()
    return PlainTextResponse(content=body, media_type=CONTENT_TYPE)


# ---------------------------------------------------------------------------
# 路由列表
# ---------------------------------------------------------------------------


__all__ = ["router"]


# 延迟导入（避免污染顶部 imports）
import os  # noqa: E402