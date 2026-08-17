"""端到端请求追踪 —— 通过 ``contextvars`` 在 API / 检索 / 审计链路共享 ``request_id``。

设计目标
========

1. **同一请求贯穿** API 中间件 → 路由 → 检索 → 审计 → 响应头；任一环节都
   能读到当前 ``request_id``，便于排错时拉出整条链路。
2. **并发隔离**：使用 :mod:`contextvars` 而非线程局部变量。FastAPI / asyncio
   并发场景下各任务 ``contextvars.Context`` 独立，请求之间不会串扰。
3. **可透传 / 可生成**：若客户端传 ``X-Request-ID`` 头且格式合法则沿用，
   否则自动生成 UUID4（透传模式便于跨服务追踪）。
4. **格式白名单**：``request_id`` 仅接受字母 / 数字 / ``_`` / ``-``，长度
   ≤ 128；防止客户端注入恶意字符串污染审计 / 日志。
5. **零依赖**：仅依赖标准库 ``contextvars`` / ``uuid`` / ``re``，便于医院
   侧离线 / 国产化部署。

模块接口
--------

- :class:`TraceContext`：静态类，封装 request_id 上下文管理
- :func:`get_request_id`：便捷读取当前 request_id
- :func:`new_request_id`：便捷生成 UUID4
- :data:`REQUEST_ID_HEADER`：HTTP 头名称（``X-Request-ID``）
- :data:`REQUEST_ID_PATTERN``：格式校验正则

典型用法
--------

::

    # FastAPI middleware
    @app.middleware("http")
    async def rid_mw(request, call_next):
        incoming = request.headers.get(REQUEST_ID_HEADER)
        rid = TraceContext.resolve(incoming)
        token = TraceContext.set(rid)
        try:
            response = await call_next(request)
            response.headers[REQUEST_ID_HEADER] = rid
            return response
        finally:
            TraceContext.reset(token)

    # 业务代码 / 审计
    rid = get_request_id()
    audit.write(request_id=rid, ...)

    # CLI
    rid = args.request_id or new_request_id()
    with TraceContext().scope(rid):
        ...  # 整段 CLI 调用都共享同一 rid
"""

from __future__ import annotations

import contextvars
import re
import uuid
from contextlib import contextmanager
from typing import Iterator, Optional


# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

#: HTTP 头名称（外部约定）
REQUEST_ID_HEADER = "X-Request-ID"

#: request_id 合法字符集：字母 / 数字 / 下划线 / 短横线；长度 1–128
REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,128}$")

#: 默认 UUID4 生成器（便于测试 monkey-patch）
_default_uuid_factory = lambda: str(uuid.uuid4())  # noqa: E731


# ---------------------------------------------------------------------------
# contextvars 存储
# ---------------------------------------------------------------------------

# 当前请求的 request_id（每请求 / 每协程独立；缺省 None）
_request_id_var: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "srs_request_id", default=None
)


# ---------------------------------------------------------------------------
# TraceContext
# ---------------------------------------------------------------------------


class TraceContext:
    """端到端请求追踪上下文。

    所有方法均为静态方法，调用方直接使用 ``TraceContext.xxx()`` 即可。
    """

    # ------------------------------------------------------------------
    # 生成 / 校验
    # ------------------------------------------------------------------

    @staticmethod
    def new_request_id() -> str:
        """生成新的 UUID4 request_id。

        可通过 :func:`set_uuid_factory` 注入测试替身。
        """
        return _default_uuid_factory()

    @staticmethod
    def is_valid(request_id: object) -> bool:
        """校验 ``request_id`` 是否符合白名单格式。

        - 必须是 ``str``
        - 长度 1–128
        - 仅字母 / 数字 / 下划线 / 短横线

        失败常用于：拒绝客户端传入的恶意 X-Request-ID。
        """
        if not isinstance(request_id, str):
            return False
        if not request_id:
            return False
        return bool(REQUEST_ID_PATTERN.match(request_id))

    @staticmethod
    def resolve(incoming: Optional[str]) -> str:
        """解析客户端传入的 request_id。

        - ``incoming`` 合法 → 沿用
        - ``incoming`` 缺失 / 不合法 → 自动生成新 UUID4
        """
        if incoming is not None and TraceContext.is_valid(incoming):
            return incoming
        return TraceContext.new_request_id()

    # ------------------------------------------------------------------
    # contextvar 读写
    # ------------------------------------------------------------------

    @staticmethod
    def set(request_id: str) -> contextvars.Token:
        """设置当前请求的 request_id；返回 :class:`contextvars.Token` 用于后续 reset。

        与 :meth:`reset` 配合使用：

        ::

            token = TraceContext.set(rid)
            try:
                ...  # 业务逻辑
            finally:
                TraceContext.reset(token)
        """
        return _request_id_var.set(request_id)

    @staticmethod
    def get() -> Optional[str]:
        """获取当前请求的 request_id；未设置返回 ``None``。"""
        return _request_id_var.get()

    @staticmethod
    def reset(token: contextvars.Token) -> None:
        """把 contextvar 恢复到 token 之前的状态。

        与 :meth:`set` 配对使用。``token`` 由 :meth:`set` 返回。
        """
        _request_id_var.reset(token)

    @staticmethod
    def clear() -> None:
        """清空当前 request_id（设为 ``None``）。"""
        _request_id_var.set(None)

    # ------------------------------------------------------------------
    # 上下文管理器（scope）
    # ------------------------------------------------------------------

    @staticmethod
    @contextmanager
    def scope(request_id: Optional[str] = None) -> Iterator[str]:
        """临时设置 request_id 的上下文管理器。

        - 若 ``request_id`` 为空 → 自动生成新 UUID4
        - 进入 with 时 set；退出 with 时自动 reset
        - ``yield`` 当前生效的 rid（便于调用方记录）

        ::

            with TraceContext.scope() as rid:
                print(rid)  # 自动生成的 UUID4
                ...  # 整段业务共享同一 rid
        """
        rid = request_id if request_id else TraceContext.new_request_id()
        token = TraceContext.set(rid)
        try:
            yield rid
        finally:
            TraceContext.reset(token)


# ---------------------------------------------------------------------------
# 模块级便捷 API
# ---------------------------------------------------------------------------


def get_request_id() -> Optional[str]:
    """便捷获取当前 request_id（与 :meth:`TraceContext.get` 等价）。"""
    return TraceContext.get()


def new_request_id() -> str:
    """便捷生成新 request_id（与 :meth:`TraceContext.new_request_id` 等价）。"""
    return TraceContext.new_request_id()


def set_uuid_factory(factory) -> None:
    """注入自定义 UUID 工厂（**仅用于测试**）。

    接受 ``Callable[[], str]``；调用后 :meth:`TraceContext.new_request_id`
    将使用该工厂。常用于 deterministic UUID 测试。

    生产代码请勿调用本函数。
    """
    global _default_uuid_factory
    _default_uuid_factory = factory


def reset_uuid_factory() -> None:
    """恢复默认 UUID4 工厂（**仅用于测试**）。"""
    global _default_uuid_factory
    _default_uuid_factory = lambda: str(uuid.uuid4())  # noqa: E731


# ---------------------------------------------------------------------------
# FastAPI middleware 工厂
# ---------------------------------------------------------------------------


def request_id_middleware_factory():
    """构造一个 FastAPI / Starlette HTTP middleware：透传或生成 request_id。

    - 读取请求头 ``X-Request-ID``；合法则沿用，否则生成 UUID4
    - 通过 :class:`TraceContext` 跨层传递
    - 响应头 ``X-Request-ID`` 回传客户端
    - 异常路径也保证 contextvar 清理（try / finally）

    用法（在 :mod:`src.api.app` 注册）::

        from src.observability.tracing import request_id_middleware_factory

        app.middleware("http")(request_id_middleware_factory())
    """
    # 延迟 import：避免 observability 模块对 FastAPI 的硬依赖（CLI 场景不需要）
    try:
        from fastapi import Request  # type: ignore
    except ImportError as exc:  # pragma: no cover - FastAPI 必装
        raise RuntimeError(
            "request_id_middleware_factory 需要 FastAPI；请确保已安装 fastapi"
        ) from exc

    async def middleware(request: "Request", call_next):  # type: ignore[no-untyped-def]
        incoming = request.headers.get(REQUEST_ID_HEADER)
        rid = TraceContext.resolve(incoming)
        token = TraceContext.set(rid)
        try:
            response = await call_next(request)
            response.headers[REQUEST_ID_HEADER] = rid
            return response
        finally:
            TraceContext.reset(token)

    return middleware


__all__ = [
    "TraceContext",
    "REQUEST_ID_HEADER",
    "REQUEST_ID_PATTERN",
    "get_request_id",
    "new_request_id",
    "set_uuid_factory",
    "reset_uuid_factory",
    "request_id_middleware_factory",
]
