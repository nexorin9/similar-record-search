"""多版本索引管理路由 —— ``/versions``。

提供 list / activate / build / delete 四个子操作：

- ``GET /versions`` —— 列出所有版本 + 当前激活版本
- ``POST /versions/activate`` —— 切换激活版本
- ``POST /versions/build`` —— 构建新版本（自动激活首条）
- ``DELETE /versions/{name}`` —— 删除版本

设计要点
--------

- 复用 :class:`src.ingest.registry.IndexRegistry` 持久化逻辑
- ``/versions/build`` 与 ``/index/rebuild`` 共享底层 IndexBuilder
- 切换版本后立即 attach 到 AppState，``/search`` 立即使用新版本
- 明确不写回 HIS：所有操作只影响本地索引文件与 registry.json
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from src.api.state import AppState
from src.audit.log import AuditLogger, default_log_path
from src.core.metrics import Metric
from src.ingest.builder import BuilderConfig
from src.ingest.registry import IndexNotLoadedError, IndexRegistry

logger = logging.getLogger("similar_record_search.api.routes_versions")


router = APIRouter(prefix="/versions", tags=["versions"])


# ---------------------------------------------------------------------------
# Pydantic 模型
# ---------------------------------------------------------------------------


class VersionInfo(BaseModel):
    """单条版本元信息（响应）。"""

    name: str
    time_window: str = ""
    department: str = ""
    n_items: int
    mtime: float
    created_at: str
    metric: str
    index_type: str
    index_path: str
    norm_path: str


class VersionsListResponse(BaseModel):
    """``GET /versions`` 响应。"""

    active_version: str | None = None
    versions: list[VersionInfo] = Field(default_factory=list)


class ActivateRequest(BaseModel):
    """``POST /versions/activate`` 请求。"""

    name: str = Field(..., min_length=1, description="要激活的版本名")


class BuildRequest(BaseModel):
    """``POST /versions/build`` 请求。"""

    name: str = Field(..., min_length=1, description="新版本库名")
    source: str = Field(..., min_length=1, description="CSV / Parquet 路径")
    metric: str = Field("Euclidean", description="距离度量")
    index_type: str = Field("hnsw", description="bruteforce / hnsw")
    time_window: str = Field("", description="时间窗口标签")
    department: str = Field("", description="科室标签")


class BuildResponse(BaseModel):
    """``POST /versions/build`` 响应。"""

    name: str
    source: str
    metric: str
    index_type: str
    n_items: int
    active: bool  # 是否已自动激活为当前查询版本
    elapsed_ms: float


class DeleteResponse(BaseModel):
    """``DELETE /versions/{name}`` 响应。"""

    name: str
    deleted: bool
    active_version: str | None = None


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------


def _resolve_registry(request: Request) -> IndexRegistry:
    """从 lifespan 注入的 registry 获取实例。"""
    reg = getattr(request.app.state, "registry", None)
    if reg is None:
        raise HTTPException(
            status_code=503,
            detail="registry 未初始化（lifespan 失败）",
        )
    return reg


def _resolve_audit_logger(request: Request) -> AuditLogger:
    return getattr(request.app.state, "audit_logger", None) or AuditLogger(
        path=default_log_path()
    )


def _user_agent(request: Request) -> str:
    return str(request.headers.get("user-agent") or "unknown")


def _version_to_info(v: Any) -> VersionInfo:
    """IndexVersion dataclass → VersionInfo pydantic。"""
    return VersionInfo(
        name=v.name,
        time_window=v.time_window,
        department=v.department,
        n_items=v.n_items,
        mtime=v.mtime,
        created_at=v.created_at,
        metric=v.metric,
        index_type=v.index_type,
        index_path=v.index_path,
        norm_path=v.norm_path,
    )


# ---------------------------------------------------------------------------
# GET /versions
# ---------------------------------------------------------------------------


@router.get(
    "",
    response_model=VersionsListResponse,
    summary="列出所有索引版本与当前激活版本",
)
def list_versions(request: Request) -> VersionsListResponse:
    registry = _resolve_registry(request)
    return VersionsListResponse(
        active_version=registry.active_version(),
        versions=[_version_to_info(v) for v in registry.list_versions()],
    )


# ---------------------------------------------------------------------------
# POST /versions/activate
# ---------------------------------------------------------------------------


@router.post(
    "/activate",
    response_model=VersionInfo,
    summary="切换激活版本（立即影响 /search 查询）",
)
def activate_version(req: ActivateRequest, request: Request) -> VersionInfo:
    state: AppState = request.app.state.app_state
    registry = _resolve_registry(request)
    audit = _resolve_audit_logger(request)

    # 1) registry 切换
    try:
        version = registry.activate(req.name)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=410, detail=str(exc)) from exc

    # 2) 重新加载到 AppState
    try:
        index, scaler, _ = registry.load_active()
    except IndexNotLoadedError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    state.attach(
        index=index,
        scaler=scaler,
        name=version.name,
        index_path=Path(version.index_path),
        scaler_path=Path(version.norm_path),
        metric=version.metric,
    )
    state.inc_load()

    # 3) 审计
    try:
        audit.write(
            event_type="version_activate",
            endpoint="/versions/activate",
            user_agent=_user_agent(request),
            index_name=version.name,
            n_items=version.n_items,
            metric=version.metric,
            extra={"version_name": version.name},
        )
    except Exception as exc:  # 审计失败不影响业务返回
        logger.warning("audit write (version_activate) failed: %s", exc)

    return _version_to_info(version)


# ---------------------------------------------------------------------------
# POST /versions/build
# ---------------------------------------------------------------------------


@router.post(
    "/build",
    response_model=BuildResponse,
    summary="构建新版本索引（自动激活为首个版本）",
)
def build_version(req: BuildRequest, request: Request) -> BuildResponse:
    state: AppState = request.app.state.app_state
    registry = _resolve_registry(request)
    audit = _resolve_audit_logger(request)

    # 1) 校验 metric / index_type
    try:
        metric = Metric.coerce(req.metric)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if req.index_type not in ("bruteforce", "hnsw"):
        raise HTTPException(
            status_code=400,
            detail=f"index_type 必须是 bruteforce 或 hnsw：{req.index_type!r}",
        )

    # 2) source 存在性
    source_path = Path(req.source)
    if not source_path.exists():
        raise HTTPException(
            status_code=400,
            detail=f"source 文件不存在：{source_path}",
        )

    # 3) build
    config = BuilderConfig(metric=metric, index_type=req.index_type)
    started = time.perf_counter()
    try:
        version = registry.build(
            name=req.name,
            source=source_path,
            time_window=req.time_window,
            department=req.department,
            config=config,
        )
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    elapsed_ms = (time.perf_counter() - started) * 1000.0

    # 4) switch 到新版本（load_or_rebuild 路径）
    try:
        index, scaler, _ = registry.load_active()
    except IndexNotLoadedError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    state.attach(
        index=index,
        scaler=scaler,
        name=version.name,
        index_path=Path(version.index_path),
        scaler_path=Path(version.norm_path),
        metric=version.metric,
    )
    state.inc_rebuild()
    state.inc_load()

    # 5) 审计
    try:
        audit.record_index_rebuild(
            endpoint="/versions/build",
            user_agent=_user_agent(request),
            index_name=version.name,
            metric=version.metric,
            index_type=version.index_type,
            n_items=version.n_items,
            elapsed_ms=elapsed_ms,
        )
    except Exception as exc:
        logger.warning("audit write (versions_build) failed: %s", exc)

    return BuildResponse(
        name=version.name,
        source=str(source_path),
        metric=version.metric,
        index_type=version.index_type,
        n_items=version.n_items,
        active=True,
        elapsed_ms=elapsed_ms,
    )


# ---------------------------------------------------------------------------
# DELETE /versions/{name}
# ---------------------------------------------------------------------------


@router.delete(
    "/{name}",
    response_model=DeleteResponse,
    summary="删除指定版本（不影响其他版本）",
)
def delete_version(name: str, request: Request) -> DeleteResponse:
    state: AppState = request.app.state.app_state
    registry = _resolve_registry(request)
    audit = _resolve_audit_logger(request)

    deleted = registry.delete(name)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"版本 {name!r} 不存在")

    # 若当前激活版本被删，AppState 需要清空（或重新激活剩余版本）
    active_now = registry.active_version()
    if state.index_name == name:
        # 删除的就是当前激活 → 清空 AppState
        state.detach()
    # 尝试重新加载（若有 active 版本）
    if active_now is not None:
        try:
            index, scaler, version = registry.load_active()
            state.attach(
                index=index,
                scaler=scaler,
                name=version.name,
                index_path=Path(version.index_path),
                scaler_path=Path(version.norm_path),
                metric=version.metric,
            )
            state.inc_load()
        except IndexNotLoadedError:
            pass

    # 审计
    try:
        audit.write(
            event_type="version_delete",
            endpoint=f"/versions/{name}",
            user_agent=_user_agent(request),
            version_name=name,
            active_version=active_now,
        )
    except Exception as exc:
        logger.warning("audit write (version_delete) failed: %s", exc)

    return DeleteResponse(name=name, deleted=True, active_version=active_now)


__all__ = ["router"]
