"""GET /search/{query_id}/export —— 检索结果 CSV 导出。

主路径
======

```
GET /search/<query_id>/export?format=csv
        │
        ▼
QueryCache.get(query_id)
        │ ─ 命中且未过期 → 流式写 CSV（含 UTF-8 BOM）
        │ ─ 缺失 / 过期 → 404
        │
        ▼
Response(text/csv; charset=utf-8; filename=srs_<qid>.csv)
```

CSV 列顺序（与 :class:`CachedHit` 字段对齐）
----------------------------------------------

``rank, patient_id, primary_diagnosis, other_diagnoses, age, gender,
discharge_date, distance, similarity_pct``

- **UTF-8 with BOM**（``utf-8-sig``）：Excel 直接打开不乱码
- **空结果**返回表头 + 空行（HTTP 200），不抛 500
- **多诊断转义**：`other_diagnoses` 含 ``;`` 时保留原样（CSV 列分隔符为 ``,``，
  ; 在字段内安全；如需转义可用 ``csv.writer`` 的 quoting=QUOTE_MINIMAL）

明确不写入 HIS：本路由只读本地 ``data/query_cache/<qid>.json``，
从不回写任何 HIS 字段。
"""

from __future__ import annotations

import csv
import io
import logging
import os

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

from src.api.query_cache import (
    QueryCache,
    QueryCacheError,
    QueryCacheMissError,
)


logger = logging.getLogger("similar_record_search.api.routes_export")


router = APIRouter(tags=["export"])


# ---------------------------------------------------------------------------
# CSV 列约定（与 query_cache.CachedHit 对齐）
# ---------------------------------------------------------------------------


CSV_HEADER: list[str] = [
    "rank",
    "patient_id",
    "primary_diagnosis",
    "other_diagnoses",
    "age",
    "gender",
    "discharge_date",
    "distance",
    "similarity_pct",
]


# ---------------------------------------------------------------------------
# 路由
# ---------------------------------------------------------------------------


def _resolve_cache(request: Request) -> QueryCache:
    """优先取 app.state.query_cache（lifespan 装配），否则构造默认路径。"""
    cache = getattr(request.app.state, "query_cache", None)
    if cache is not None:
        return cache
    cache_dir = os.environ.get("SRS_QUERY_CACHE_DIR", "data/query_cache")
    return QueryCache(base_dir=cache_dir)


@router.get(
    "/search/{query_id}/export",
    summary="导出检索结果 CSV（UTF-8 BOM，Excel 兼容）",
    responses={
        200: {"content": {"text/csv": {}}},
        400: {"description": "format 参数非法"},
        404: {"description": "query_id 不存在或已过期"},
    },
)
def export_search_csv(
    query_id: str,
    request: Request,
    format: str = "csv",  # noqa: A002 - FastAPI path param 同名
) -> StreamingResponse:
    """导出指定 query_id 对应的检索结果为 CSV。

    - ``format`` 仅支持 ``"csv"``（其他 → 400）
    - 过期 / 缺失 → 404
    - 命中空 hits → 200 + 表头（不抛 500）
    """
    fmt = str(format or "csv").strip().lower()
    if fmt != "csv":
        raise HTTPException(
            status_code=400,
            detail=f"format 仅支持 'csv'，当前为 {fmt!r}",
        )

    cache = _resolve_cache(request)
    try:
        cq = cache.get(query_id)
    except QueryCacheMissError:
        raise HTTPException(
            status_code=404,
            detail=f"query_id {query_id!r} 不存在或已过期（TTL=1h）",
        )
    except QueryCacheError as exc:
        logger.warning("query cache get failed: %s", exc)
        raise HTTPException(
            status_code=500,
            detail=f"query cache 读取失败：{exc}",
        )

    # 流式生成 CSV（避免大 hits 时一次性拼字符串）
    def _iter_csv() -> "io.Iterator[bytes]":
        # BOM 仅在首行前出现（utf-8-sig 编码 BOM 后跟正文）
        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        writer.writerow(CSV_HEADER)
        # 首 chunk：BOM + 表头（utf-8-sig 会自动加 BOM）
        yield buf.getvalue().encode("utf-8-sig")
        buf.seek(0)
        buf.truncate(0)

        for h in cq.hits:
            writer.writerow(
                [
                    h.rank,
                    h.patient_id,
                    h.primary_diagnosis,
                    h.other_diagnoses,
                    h.age,
                    h.gender,
                    h.discharge_date,
                    f"{h.distance:.6f}",
                    f"{h.similarity_pct:.2f}",
                ]
            )
            # 后续行用 utf-8 编码（不再附加 BOM，避免污染每行首列）
            yield buf.getvalue().encode("utf-8")
            buf.seek(0)
            buf.truncate(0)

    headers = {
        "Content-Disposition": f'attachment; filename="srs_{query_id}.csv"',
        "X-Query-ID": query_id,
        "X-Index-Name": cq.index_name,
        "X-Metric": cq.metric,
        "Cache-Control": "no-store",
    }
    return StreamingResponse(
        _iter_csv(),
        media_type="text/csv; charset=utf-8",
        headers=headers,
    )


__all__ = ["router", "CSV_HEADER"]
