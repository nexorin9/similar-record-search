"""POST /search 路由 —— 当前患者特征 → Top-K 相似既往病历。

主路径
------

```
SearchRequest (Pydantic)
        │
        ▼
record_dict
        │
        ▼
encoder.encode_record (异常 → 400)
        │
        ▼
split feature / mask
        │
        ▼
scaler.transform (只对 feature)
        │
        ▼
recombine (feature_z + mask)
        │
        ▼
index.search (异常 → 400)
        │
        ▼
SearchResponse (Top-K + similarity%)
```

错误映射
--------

- Pydantic 校验失败 → 422（FastAPI 自动）
- ``EncoderError`` / ``SchemaFieldError`` → 400 + 缺失字段清单
- ``DimensionMismatchError`` → 400 + 期望 / 实际维度
- ``IndexNotLoadedError`` → 503
- 其它 → 500

审计
----

- 成功 search → 写一条 ``search`` 事件到 ``logs/audit.jsonl``（含
  query_summary / query_dim / topk_ids / returned_distances / k / index_name /
  elapsed_ms / endpoint / user_agent）
- 失败 search → 写一条 ``search_error`` 事件
- 审计写入失败抛 500 阻断返回（异常路径已 ``try / except`` 包裹，
  不影响业务返回）
"""

from __future__ import annotations

import logging
import os
import time

from fastapi import APIRouter, Request

from src.api.query_cache import CachedHit, QueryCache, QueryCacheError
from src.api.schemas import HitItem, SearchRequest, SearchResponse
from src.api.state import IndexNotLoadedError
from src.audit.log import AuditLogger, EVENT_SEARCH_ERROR, default_log_path
from src.core.ann_index import DimensionMismatchError
from src.features.encoder import EncoderError, SchemaFieldError
from src.observability.metrics import InMemoryMetrics
from src.observability.tracing import get_request_id


logger = logging.getLogger("similar_record_search.api.routes_search")


router = APIRouter(tags=["search"])


# ---------------------------------------------------------------------------
# 审计 logger（可被 app.state 覆盖，否则用模块级默认）
# ---------------------------------------------------------------------------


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


def _query_summary(req: SearchRequest) -> str:
    """生成不含 PHI 的查询摘要（仅 patient_id 主键 + 临床结构化字段）。"""
    pid = req.patient_id or "__QUERY__"
    parts = [
        f"pid={pid}",
        f"age={req.age}",
        f"gender={req.gender}",
        f"dx={req.primary_diagnosis}",
    ]
    if req.other_diagnoses:
        parts.append(f"other={req.other_diagnoses!r}")
    return " ".join(parts)


def _record_search_event_or_warn(
    state: object,
    audit: AuditLogger,
    request: Request,
    req: SearchRequest,
    *,
    query_dim: int,
    topk_ids: list[str],
    returned_distances: list[float],
    elapsed_ms: float,
) -> None:
    """写一条 ``search`` 审计事件；写入失败仅 warn，不影响业务返回。"""
    try:
        audit.record_search(
            endpoint="/search",
            user_agent=_user_agent(request),
            query_summary=_query_summary(req),
            query_dim=query_dim,
            topk_ids=topk_ids,
            returned_distances=returned_distances,
            k=req.k,
            index_name=str(getattr(state, "index_name", "") or ""),
            elapsed_ms=elapsed_ms,
            request_id=get_request_id() or "",
        )
    except Exception as exc:  # 审计失败不影响业务返回
        logger.warning("audit write_event failed: %s", exc)


def _record_search_error_or_warn(
    audit: AuditLogger,
    request: Request,
    req: SearchRequest,
    *,
    error_type: str,
    error_message: str,
) -> None:
    """写一条 ``search_error`` 审计事件；写入失败仅 warn。"""
    try:
        audit.record_search_error(
            endpoint="/search",
            user_agent=_user_agent(request),
            error_type=error_type,
            error_message=error_message,
            query_summary=_query_summary(req) if req is not None else "",
            request_id=get_request_id() or "",
        )
    except Exception as exc:  # pragma: no cover - 写入失败仅 warn
        logger.warning("audit write_event (search_error) failed: %s", exc)


@router.post(
    "/search",
    response_model=SearchResponse,
    summary="相似病历 Top-K 检索",
)
def search_records(req: SearchRequest, request: Request) -> SearchResponse:
    """输入当前患者结构化病历字段，返回库内 Top-K 最相似既往病历。"""
    state = request.app.state.app_state
    audit = _resolve_audit_logger(request)
    metrics = _resolve_metrics(request)

    # ---- 0) 索引是否就绪 ----
    try:
        index, scaler = state.require_loaded()
    except IndexNotLoadedError:
        state.inc_unavailable()
        state.inc_search_error()
        metrics.inc_counter("index_unavailable_total")
        metrics.inc_counter("search_errors_total")
        metrics.observe_histogram("search_latency_seconds", 0.0)
        _record_search_error_or_warn(
            audit,
            request,
            req,
            error_type="IndexNotLoadedError",
            error_message="索引尚未加载",
        )
        # 503 由 FastAPI 异常处理统一映射
        from fastapi import HTTPException

        raise HTTPException(
            status_code=503,
            detail="索引尚未加载：请先调用 POST /index/rebuild 或等服务启动完成",
        )

    # ---- 1) 编码当前患者特征 ----
    started = time.perf_counter()
    record_dict = req.to_record_dict()
    # encoder 要求 patient_id 非空；缺失时用 ``__QUERY__`` 占位（仅审计用途）
    if not record_dict.get("patient_id"):
        record_dict["patient_id"] = "__QUERY__"
    try:
        _, vec = state.encoder.encode_record(record_dict)
    except SchemaFieldError as exc:
        state.inc_search_error()
        metrics.inc_counter("search_errors_total")
        missing = exc.missing or ([exc.field] if exc.field else [])
        _record_search_error_or_warn(
            audit,
            request,
            req,
            error_type="SchemaFieldError",
            error_message=str(exc),
        )
        from fastapi import HTTPException

        raise HTTPException(
            status_code=400,
            detail={
                "error": "missing_or_invalid_field",
                "message": str(exc),
                "missing_fields": missing,
            },
        )
    except EncoderError as exc:
        state.inc_search_error()
        metrics.inc_counter("search_errors_total")
        _record_search_error_or_warn(
            audit,
            request,
            req,
            error_type="EncoderError",
            error_message=str(exc),
        )
        from fastapi import HTTPException

        raise HTTPException(
            status_code=400,
            detail={
                "error": "encoder_error",
                "message": str(exc),
            },
        )

    # ---- 2) 拆 feature / mask，scaler 仅对 feature 段标准化 ----
    feat, mask = state.encoder.split_feature_mask(vec)
    try:
        feat_z = scaler.transform(feat)
    except Exception as exc:
        state.inc_search_error()
        metrics.inc_counter("search_errors_total")
        _record_search_error_or_warn(
            audit,
            request,
            req,
            error_type="ScalerTransformError",
            error_message=str(exc),
        )
        from fastapi import HTTPException

        raise HTTPException(
            status_code=400,
            detail={
                "error": "scaler_transform_failed",
                "message": str(exc),
            },
        )
    vec_z = state.encoder.recombine(feat_z, mask)

    # ---- 3) ANN 检索 ----
    try:
        results = index.search(vec_z, req.k)
    except DimensionMismatchError as exc:
        state.inc_search_error()
        metrics.inc_counter("search_errors_total")
        _record_search_error_or_warn(
            audit,
            request,
            req,
            error_type="DimensionMismatchError",
            error_message=str(exc),
        )
        from fastapi import HTTPException

        raise HTTPException(
            status_code=400,
            detail={
                "error": "dimension_mismatch",
                "expected": exc.expected,
                "actual": exc.actual,
                "message": str(exc),
            },
        )

    # ---- 4) 组装响应 ----
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    max_distance = max((d for _, d in results), default=1.0) or 1.0

    hits: list[HitItem] = []
    topk_ids: list[str] = []
    distances: list[float] = []
    cached_hits: list[CachedHit] = []
    metadata = getattr(state, "metadata", {}) or {}
    for rank, (pid, dist) in enumerate(results, start=1):
        # similarity_pct: (1 - d/max_d) * 100；保留 2 位小数
        sim_pct = round((1.0 - float(dist) / float(max_distance)) * 100.0, 2)
        hits.append(
            HitItem(
                rank=rank,
                patient_id=pid,
                distance=float(dist),
                similarity_pct=sim_pct,
            )
        )
        # enrich：metadata 中存在则填入临床字段；否则留空
        rec = metadata.get(pid) or {}
        cached_hits.append(
            CachedHit(
                rank=rank,
                patient_id=pid,
                distance=float(dist),
                similarity_pct=sim_pct,
                primary_diagnosis=str(rec.get("primary_diagnosis", "")),
                other_diagnoses=str(rec.get("other_diagnoses", "")),
                age=int(rec.get("age", 0) or 0),
                gender=str(rec.get("gender", "")),
                discharge_date=str(rec.get("discharge_date", "")),
            )
        )
        topk_ids.append(pid)
        distances.append(float(dist))

    state.inc_search()
    metrics.inc_counter("search_total")
    metrics.observe_histogram("search_latency_seconds", elapsed_ms / 1000.0)

    # ---- 4.5) query_id 缓存（用于后续 CSV 导出） ----
    query_id: str | None = None
    try:
        # 优先取 app.state.query_cache（lifespan 装配），否则构造默认路径
        cache = getattr(request.app.state, "query_cache", None)
        if cache is None:
            cache_dir = os.environ.get("SRS_QUERY_CACHE_DIR", "data/query_cache")
            cache = QueryCache(base_dir=cache_dir)
        cq = cache.put(
            hits=cached_hits,
            index_name=state.index_name or "",
            k=req.k,
            metric=state.metric or index.metric.value,
            query_summary=_query_summary(req),
        )
        query_id = cq.query_id
    except QueryCacheError as exc:  # 缓存失败不阻断返回
        logger.warning("query cache put failed: %s", exc)

    # ---- 5) 审计日志（仅追加，不改业务返回） ----
    _record_search_event_or_warn(
        state,
        audit,
        request,
        req,
        query_dim=int(vec_z.shape[0]) if hasattr(vec_z, "shape") else 0,
        topk_ids=topk_ids,
        returned_distances=distances,
        elapsed_ms=elapsed_ms,
    )

    return SearchResponse(
        query_patient_id=req.patient_id,
        query_id=query_id,
        k=req.k,
        n_results=len(hits),
        hits=hits,
        index_name=state.index_name or "",
        index_dim=int(index.dimension()),
        index_n_items=int(index.nodes_size()),
        metric=state.metric or index.metric.value,
        elapsed_ms=elapsed_ms,
    )


__all__ = [
    "router",
    "EVENT_SEARCH_ERROR",
]