"""Append-only JSONL 审计日志 —— 检索 / 重建 / 导出事件留痕。

设计目标
========

1. **append-only**：`write_event` 只追加，不修改 / 删除历史；按行 JSONL 格式
   `{"timestamp": "...", "event": "...", "endpoint": "...", ...}`，每写一行
   ``flush`` 一次并 ``fsync``，进程崩溃前已发出请求不会丢失审计。
2. **可读取 / 可筛选**：提供 ``read_iter(...)`` 流式遍历；支持按
   ``patient_id``（在 ``query_summary`` / ``topk_ids`` 任一字段中匹配）与
   时间窗（``start`` / ``end``）筛选。
3. **本地文件系统留痕**：明确不写回 HIS / EMR / 病案库；不调用任何外部
   服务；产物仅服务本机 / 当前部署实例内的可审计性。
4. **不依赖全局状态**：``AuditLogger`` 由调用方显式传入 ``path`` / ``fp``，
   便于测试用临时文件隔离。

事件字段
========

参见 :class:`AuditEvent` 字段说明。所有事件含 ``timestamp`` (``ISO 8601``) 与
``event_type``；不同事件类型在其余字段上有所差异：

- ``search``：含 ``query_summary`` / ``query_dim`` / ``topk_ids`` /
  ``returned_distances`` / ``k`` / ``endpoint`` / ``user_agent`` / ``index_name``
- ``search_error``：含 ``query_summary`` / ``error_type`` / ``error_message`` /
  ``endpoint`` / ``user_agent``
- ``index_rebuild``：含 ``index_name`` / ``metric`` / ``index_type`` /
  ``n_items`` / ``elapsed_ms`` / ``endpoint``

模块内 :func:`default_log_path` 给出 ``logs/audit.jsonl`` 的默认路径；
调用方可通过 ``AuditLogger(path=...)`` 覆盖。
"""

from __future__ import annotations

import json
import os
import threading
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

# ---------------------------------------------------------------------------
# 异常
# ---------------------------------------------------------------------------


class AuditLogError(Exception):
    """审计日志写入 / 读取异常基类。"""


class AuditEventValidationError(AuditLogError):
    """事件字段不允许 / 缺失关键字段。"""


# ---------------------------------------------------------------------------
# 事件字段
# ---------------------------------------------------------------------------


# 已知事件类型常量（便于其它模块 import，避免字符串硬编码）
EVENT_SEARCH = "search"
EVENT_SEARCH_ERROR = "search_error"
EVENT_INDEX_REBUILD = "index_rebuild"
EVENT_INDEX_LOAD = "index_load"
EVENT_EXPORT = "export"
EVENT_VERSION_ACTIVATE = "version_activate"
EVENT_VERSION_DELETE = "version_delete"
EVENT_VERSION_BUILD = "version_build"

# event_type 白名单
EVENT_TYPES: frozenset[str] = frozenset(
    {
        EVENT_SEARCH,
        EVENT_SEARCH_ERROR,
        EVENT_INDEX_REBUILD,
        EVENT_INDEX_LOAD,
        EVENT_EXPORT,
        EVENT_VERSION_ACTIVATE,
        EVENT_VERSION_DELETE,
        EVENT_VERSION_BUILD,
    }
)


def _now_iso() -> str:
    """``ISO 8601 with UTC + microsecond``（如 ``2026-08-17T20:31:42.123456+00:00``）。"""
    return datetime.now(timezone.utc).isoformat()


@dataclass
class AuditEvent:
    """单条审计事件（dataclass 用于类型校验 + 字面序列化）。

    Attributes
    ----------
    event_type
        ``EVENT_SEARCH`` / ``EVENT_SEARCH_ERROR`` / ``EVENT_INDEX_REBUILD`` / ...
    timestamp
        ISO 8601 UTC 时间戳；缺省由 ``__post_init__`` 自动填
    endpoint
        触发事件的接口或子命令（REST 路径 / CLI 子命令）
    user_agent
        REST 请求头 ``User-Agent``；CLI 场景写 ``"cli/<subcmd>"`` 或 PID
    query_summary
        人类可读的查询摘要（不含 PHI；patient_id 可选；ICD-10 / 性别 / 年龄可写）
    query_dim
        检索向量维度（search 事件填）
    topk_ids
        命中病案号列表（search 事件填；list[str]）
    returned_distances
        命中距离列表（search 事件填；list[float]）
    k
        Top-K（search 事件填）
    index_name
        索引库名（search / index_rebuild 事件填）
    metric
        距离度量（仅 index_rebuild 事件填）
    index_type
        索引类型（仅 index_rebuild 事件填）
    n_items
        索引条目数（index_rebuild / index_load 事件填）
    elapsed_ms
        耗时 ms（search / index_rebuild 事件填）
    error_type
        错误类型字符串（search_error 事件填）
    error_message
        错误描述（search_error 事件填）
    request_id
        端到端追踪 ID（与 ``X-Request-ID`` 响应头对齐；通常由
        :class:`src.observability.tracing.TraceContext` 自动注入）
    extra
        扩展字段（不参与筛选；序列化时整体写入）
    """

    event_type: str
    endpoint: str = ""
    user_agent: str = ""
    timestamp: str = field(default_factory=_now_iso)
    query_summary: str = ""
    query_dim: Optional[int] = None
    topk_ids: list[str] = field(default_factory=list)
    returned_distances: list[float] = field(default_factory=list)
    k: Optional[int] = None
    index_name: str = ""
    metric: str = ""
    index_type: str = ""
    n_items: Optional[int] = None
    elapsed_ms: Optional[float] = None
    error_type: str = ""
    error_message: str = ""
    request_id: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.event_type not in EVENT_TYPES:
            raise AuditEventValidationError(
                f"event_type 必须是 {sorted(EVENT_TYPES)} 之一，实际为 {self.event_type!r}"
            )
        if not self.timestamp:
            self.timestamp = _now_iso()
        if not isinstance(self.topk_ids, list):
            raise AuditEventValidationError("topk_ids 必须是 list[str]")
        if not all(isinstance(x, str) for x in self.topk_ids):
            raise AuditEventValidationError("topk_ids 元素必须全部为 str")
        if not isinstance(self.returned_distances, list):
            raise AuditEventValidationError("returned_distances 必须是 list[float]")
        if not all(isinstance(x, (int, float)) for x in self.returned_distances):
            raise AuditEventValidationError("returned_distances 元素必须全部为数值")
        # 显式 float 化（兼容 int 输入）
        self.returned_distances = [float(x) for x in self.returned_distances]

    def to_dict(self) -> dict[str, Any]:
        """转可 JSON 序列化的 dict。"""
        d = asdict(self)
        # 过滤 None / 空值以减小日志体积
        return {k: v for k, v in d.items() if v not in (None, "", [], {}, 0) or k == "timestamp"}


# ---------------------------------------------------------------------------
# 默认路径
# ---------------------------------------------------------------------------


def default_log_path(base_dir: str | os.PathLike[str] = ".") -> Path:
    """默认审计日志路径：``<base_dir>/logs/audit.jsonl``。

    同一进程可重复调用；path 仅在 ``exists()`` 检查时解析。
    """
    p = Path(base_dir) / "logs" / "audit.jsonl"
    return p


# ---------------------------------------------------------------------------
# AuditLogger
# ---------------------------------------------------------------------------


class AuditLogger:
    """Append-only JSONL 审计日志。

    Parameters
    ----------
    path
        审计日志文件路径；缺省 ``logs/audit.jsonl``（相对当前工作目录）
    auto_create_dir
        父目录不存在时自动创建（默认 ``True``）
    fsync
        每次写入后调用 ``fsync``（默认 ``True``；保证进程崩溃前日志不丢）
    use_lock
        多线程安全（默认 ``True``）；测试场景可关闭以简化并发断言
    """

    def __init__(
        self,
        path: str | os.PathLike[str] | None = None,
        *,
        auto_create_dir: bool = True,
        fsync: bool = True,
        use_lock: bool = True,
    ) -> None:
        self._path = Path(path) if path is not None else default_log_path()
        self._auto_create_dir = auto_create_dir
        self._fsync = fsync
        self._use_lock = use_lock
        self._lock = threading.Lock() if use_lock else None

    # ------------------------------------------------------------------
    # 路径 / 元信息
    # ------------------------------------------------------------------

    @property
    def path(self) -> Path:
        """审计日志文件路径。"""
        return self._path

    def __repr__(self) -> str:  # pragma: no cover
        return f"AuditLogger(path={self._path!s})"

    # ------------------------------------------------------------------
    # 写
    # ------------------------------------------------------------------

    def write_event(self, event: AuditEvent | dict[str, Any]) -> None:
        """追加一条事件到 JSONL 文件。

        接受 :class:`AuditEvent` 或已构造的 ``dict``（仅做 ``json.dumps`` 校验）。

        Raises
        ------
        AuditEventValidationError
            字段非法 / event_type 不在白名单
        AuditLogError
            底层 I/O 失败
        """
        if isinstance(event, AuditEvent):
            payload = event.to_dict()
        elif isinstance(event, dict):
            # 构造 dataclass 以统一校验
            payload = AuditEvent(**event).to_dict()
        else:
            raise AuditEventValidationError(
                f"event 必须是 AuditEvent 或 dict，实际为 {type(event).__name__}"
            )

        line = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        try:
            if self._auto_create_dir and not self._path.parent.exists():
                self._path.parent.mkdir(parents=True, exist_ok=True)
            if self._lock is not None:
                with self._lock:
                    with self._path.open("a", encoding="utf-8") as f:
                        f.write(line + "\n")
                        if self._fsync:
                            f.flush()
                            os.fsync(f.fileno())
            else:
                with self._path.open("a", encoding="utf-8") as f:
                    f.write(line + "\n")
                    if self._fsync:
                        f.flush()
                        os.fsync(f.fileno())
        except OSError as exc:
            raise AuditLogError(f"写入审计日志失败：{exc}") from exc

    def write(self, **kwargs: Any) -> None:
        """``write_event`` 便捷语法：``write(event_type=..., ...)``。"""
        self.write_event(AuditEvent(**kwargs))

    # ------------------------------------------------------------------
    # 读 / 筛选
    # ------------------------------------------------------------------

    def read_iter(
        self,
        *,
        patient_id: str | None = None,
        start: str | datetime | None = None,
        end: str | datetime | None = None,
        event_type: str | None = None,
    ) -> Iterator[dict[str, Any]]:
        """按条件遍历审计日志。

        Parameters
        ----------
        patient_id
            若指定，匹配 ``query_summary`` 中包含该 ID，或 ``topk_ids`` 包含该 ID
        start
            下界时间戳（ISO 8601 str 或 ``datetime``；inclusive）
        end
            上界时间戳（ISO 8601 str 或 ``datetime``；inclusive）
        event_type
            仅匹配指定事件类型

        Yields
        ------
        dict
            单条事件（含全部原始字段）

        Notes
        -----
        任何一行 JSON 解析失败会被静默跳过（保留 len > 0 时的健壮性；调用方可
        以 ``read_all()`` 直接拿到原始 str 来自行决定）。
        """
        if not self._path.exists():
            return
        start_dt = _coerce_datetime(start) if start is not None else None
        end_dt = _coerce_datetime(end) if end is not None else None

        patient_id = str(patient_id) if patient_id is not None else None

        with self._path.open("r", encoding="utf-8") as f:
            for raw in f:
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    rec = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if event_type is not None and rec.get("event_type") != event_type:
                    continue
                ts = _coerce_datetime(rec.get("timestamp"))
                if start_dt is not None and (ts is None or ts < start_dt):
                    continue
                if end_dt is not None and (ts is None or ts > end_dt):
                    continue
                if patient_id is not None:
                    if not _matches_patient(rec, patient_id):
                        continue
                yield rec

    def read_all(self) -> list[dict[str, Any]]:
        """读全量审计日志（不解析失败则跳过；不做筛选）。"""
        return list(self.read_iter())

    # ------------------------------------------------------------------
    # 便捷工具
    # ------------------------------------------------------------------

    def record_search(
        self,
        *,
        endpoint: str,
        user_agent: str,
        query_summary: str,
        query_dim: int,
        topk_ids: list[str],
        returned_distances: list[float],
        k: int,
        index_name: str,
        elapsed_ms: float,
        request_id: str = "",
    ) -> None:
        """``search`` 事件便捷记录。"""
        self.write_event(
            AuditEvent(
                event_type=EVENT_SEARCH,
                endpoint=endpoint,
                user_agent=user_agent,
                query_summary=query_summary,
                query_dim=int(query_dim),
                topk_ids=list(topk_ids),
                returned_distances=list(returned_distances),
                k=int(k),
                index_name=index_name,
                elapsed_ms=float(elapsed_ms),
                request_id=request_id,
            )
        )

    def record_search_error(
        self,
        *,
        endpoint: str,
        user_agent: str,
        error_type: str,
        error_message: str,
        query_summary: str = "",
        request_id: str = "",
    ) -> None:
        """``search_error`` 事件便捷记录。"""
        self.write_event(
            AuditEvent(
                event_type=EVENT_SEARCH_ERROR,
                endpoint=endpoint,
                user_agent=user_agent,
                query_summary=query_summary,
                error_type=str(error_type),
                error_message=str(error_message),
                request_id=request_id,
            )
        )

    def record_index_rebuild(
        self,
        *,
        endpoint: str,
        user_agent: str,
        index_name: str,
        metric: str,
        index_type: str,
        n_items: int,
        elapsed_ms: float,
        request_id: str = "",
    ) -> None:
        """``index_rebuild`` 事件便捷记录。"""
        self.write_event(
            AuditEvent(
                event_type=EVENT_INDEX_REBUILD,
                endpoint=endpoint,
                user_agent=user_agent,
                index_name=index_name,
                metric=metric,
                index_type=index_type,
                n_items=int(n_items),
                elapsed_ms=float(elapsed_ms),
                request_id=request_id,
            )
        )


# ---------------------------------------------------------------------------
# 内部工具
# ---------------------------------------------------------------------------


def _coerce_datetime(v: Any) -> Optional[datetime]:
    """ISO 8601 字符串 / datetime / None → ``datetime``（保证 tz-aware UTC）。"""
    if v is None:
        return None
    if isinstance(v, datetime):
        dt = v
    elif isinstance(v, str):
        s = v.strip()
        if not s:
            return None
        # 兼容 ``Z`` 后缀
        try:
            dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        except ValueError:
            return None
    else:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _matches_patient(rec: dict[str, Any], patient_id: str) -> bool:
    """``rec`` 是否匹配 ``patient_id``（在 query_summary 或 topk_ids 中）。"""
    if not patient_id:
        return True
    qsum = str(rec.get("query_summary") or "")
    if patient_id in qsum:
        return True
    topk = rec.get("topk_ids") or []
    if any(str(x) == patient_id for x in topk):
        return True
    # 兼容 extra 字段中嵌套 patient_id
    extra = rec.get("extra") or {}
    if isinstance(extra, dict):
        if patient_id in str(extra.get("query_patient_id") or ""):
            return True
        if patient_id in str(extra.get("exclude_idx") or ""):
            return True
    return False


__all__ = [
    "AuditEvent",
    "AuditLogger",
    "AuditLogError",
    "AuditEventValidationError",
    "EVENT_SEARCH",
    "EVENT_SEARCH_ERROR",
    "EVENT_INDEX_REBUILD",
    "EVENT_INDEX_LOAD",
    "EVENT_EXPORT",
    "EVENT_TYPES",
    "default_log_path",
]
