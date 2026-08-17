"""FastAPI 应用工厂 —— 装配 lifespan、路由、静态文件。

启动时序
--------

1. lifespan startup → 加载 :class:`IndexRegistry`，按 ``active_version``
   加载对应版本索引（默认 ``data/index/registry.json``）
2. 失败 → 标记 index 未就绪；API /search 返回 503（不自动重建，避免冷启动慢）
3. /healthz 返回 ``status=ok / unavailable``
4. /index/rebuild 触发完整重建路径；/versions/* 切换激活版本

明确不写入 HIS：所有路由只读 ``data/index/``、``data/sample_records.csv``；
不调用任何 HIS / EMR / 病案库接口。

可观测性
--------

- :mod:`src.observability.tracing`：request_id 中间件（X-Request-ID）
- :mod:`src.observability.metrics`：运行时指标（Counter / Histogram / Gauge）
  —— 在 lifespan 启动时实例化，挂到 ``app.state.metrics``；路由层在每次
  search / rebuild 时记录，``GET /metrics`` 输出 Prometheus 文本格式
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from src.api.query_cache import QueryCache
from src.api.routes_export import router as export_router
from src.api.routes_index import router as index_router
from src.api.routes_versions import router as versions_router
from src.api.routes_search import router as search_router
from src.api.state import AppState
from src.core.metrics import Metric
from src.ingest.builder import BuilderConfig
from src.ingest.registry import IndexNotLoadedError, IndexRegistry
from src.ingest.refresh import IndexRefresher
from src.observability.metrics import InMemoryMetrics, default_metrics
from src.observability.tracing import request_id_middleware_factory


logger = logging.getLogger("similar_record_search.api.app")


# ---------------------------------------------------------------------------
# 默认配置（可通过环境变量覆盖，便于部署）
# ---------------------------------------------------------------------------


DEFAULT_INDEX_NAME = "default"
DEFAULT_FALLBACK_SOURCE = "data/sample_records.csv"


# ---------------------------------------------------------------------------
# Gauge 更新辅助
# ---------------------------------------------------------------------------


def _update_index_gauges(metrics: InMemoryMetrics, index_dir: str, active: bool, n_items: int) -> None:
    """设置 index_n_items / index_size_bytes / active_version Gauge。"""
    metrics.set_gauge("index_n_items", float(n_items) if active else 0.0)
    metrics.set_gauge("active_version", 1.0 if active else 0.0)
    # 索引文件总字节数（含 .bin + _norm.json + _meta.json）
    if active:
        size = 0
        for ext in (".bin", "_norm.json", "_meta.json"):
            for p in Path(index_dir).glob(f"*{ext}"):
                try:
                    size += p.stat().st_size
                except OSError:
                    pass
        metrics.set_gauge("index_size_bytes", float(size))
    else:
        metrics.set_gauge("index_size_bytes", 0.0)


# ---------------------------------------------------------------------------
# Lifespan
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """启动时按 registry active 版本加载索引；失败则标记 unavailable。

    注意：env vars 在每次调用时实时读取（避免模块导入时缓存导致测试失败）。
    """
    state = AppState()
    app.state.app_state = state

    # 运行时指标（Counter / Histogram / Gauge，Prometheus 文本格式输出）
    metrics: InMemoryMetrics = default_metrics()
    app.state.metrics = metrics

    # query cache（用于 CSV 导出）
    cache_dir = os.environ.get("SRS_QUERY_CACHE_DIR", "data/query_cache")
    app.state.query_cache = QueryCache(base_dir=cache_dir)

    # 实时读取 env vars（便于测试 / 部署覆盖）
    index_dir = os.environ.get("SRS_INDEX_DIR", "data/index")
    metric_str = os.environ.get("SRS_METRIC", "Euclidean")
    index_type_str = os.environ.get("SRS_INDEX_TYPE", "hnsw")

    config = BuilderConfig(
        metric=Metric.coerce(metric_str),
        index_type=index_type_str if index_type_str in ("bruteforce", "hnsw") else "hnsw",
    )
    registry = IndexRegistry(
        base_dir=index_dir,
        config=config,
    )
    app.state.registry = registry

    loaded = False
    loaded_name: str | None = None
    # 优先按 registry 的 active 版本加载
    if registry.active_version() is not None:
        try:
            index, scaler, version = registry.load_active()
            # 加载 metadata sidecar（缺失 / 损坏不阻断）
            meta = IndexRefresher(
                name=version.name,
                base_dir=index_dir,
                config=config,
            ).load_metadata()
            state.attach(
                index=index,
                scaler=scaler,
                name=version.name,
                index_path=Path(version.index_path),
                scaler_path=Path(version.norm_path),
                metric=version.metric,
                metadata=meta,
            )
            state.inc_load()
            loaded = True
            loaded_name = version.name
            logger.info(
                "loaded registry active version: name=%s n_items=%d metric=%s metadata=%d",
                version.name, version.n_items, version.metric, len(meta),
            )
        except (IndexNotLoadedError, FileNotFoundError) as exc:
            logger.warning("registry active load failed: %s", exc)
            state.detach()

    # 兼容旧部署：若 registry 没有 active 但 DEFAULT_INDEX_NAME 文件存在，尝试冷加载
    if not loaded:
        refresher = IndexRefresher(
            name=DEFAULT_INDEX_NAME,
            base_dir=index_dir,
            config=config,
        )
        if refresher.exists():
            try:
                index, scaler = refresher.load()
                meta = refresher.load_metadata()
                state.attach(
                    index=index,
                    scaler=scaler,
                    name=DEFAULT_INDEX_NAME,
                    index_path=refresher.index_path(),
                    scaler_path=refresher.scaler_path(),
                    metric=index.metric.value if hasattr(index, "metric") else metric_str,
                    metadata=meta,
                )
                state.inc_load()
                loaded = True
                loaded_name = DEFAULT_INDEX_NAME
                logger.info(
                    "loaded legacy default index: name=%s n_items=%d metadata=%d",
                    state.index_name, state.index.nodes_size(), len(meta),
                )
            except Exception as exc:  # 损坏 / 版本不兼容 → unavailable
                logger.warning("legacy default index load failed: %s", exc)
                state.detach()

    # Gauge 同步（无论是否加载，都暴露当前状态）
    if loaded and state.index is not None:
        n_items = int(state.index.nodes_size())
    else:
        n_items = 0
    _update_index_gauges(metrics, index_dir, loaded, n_items)

    if not loaded:
        logger.info(
            "no active index found; build via POST /index/rebuild or "
            "POST /versions/build (fallback=%s)",
            DEFAULT_FALLBACK_SOURCE,
        )
    else:
        # 把 loaded_name 暴露到 app.state 便于审计 / 排错
        app.state.loaded_index_name = loaded_name

    try:
        yield
    finally:
        # shutdown 不需要清理持久化文件 —— 索引是冷加载的
        pass


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------


def create_app() -> FastAPI:
    """创建 FastAPI 实例（lifespan + routes + static）。"""
    app = FastAPI(
        title="相似病历检索系统 / Similar Record Search",
        version="0.1.0",
        description=(
            "面向医生工作站与科研队列的相似病历 ANN 检索服务。"
            "输入当前患者结构化字段 → 1 秒内返回 Top-K 最相似既往病历。"
            "不写入 HIS。"
        ),
        lifespan=lifespan,
    )

    # 注册 request_id 中间件（透传或生成 X-Request-ID）
    app.middleware("http")(request_id_middleware_factory())

    # 注册路由
    app.include_router(search_router)
    app.include_router(index_router)
    app.include_router(versions_router)
    app.include_router(export_router)

    # 静态资源（医生工作站内嵌页面）
    static_dir = os.environ.get("SRS_STATIC_DIR", "src/web")
    if os.path.isdir(static_dir):
        app.mount("/web", StaticFiles(directory=static_dir, html=True), name="web")

    return app


# 模块级 app 实例（uvicorn 入口）
app = create_app()


__all__ = [
    "create_app",
    "app",
    "lifespan",
    "DEFAULT_INDEX_NAME",
    "DEFAULT_FALLBACK_SOURCE",
    "_update_index_gauges",
]