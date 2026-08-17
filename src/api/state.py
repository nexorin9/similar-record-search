"""FastAPI 应用共享状态 —— 索引加载、计数器、生命周期。

职责
----
- :class:`AppState`：在 lifespan 启动时加载默认索引；持有 ``ANNIndex`` +
  ``StandardScaler`` + ``RecordEncoder`` + 元信息
- 简单计数器：search_total / search_errors_total / index_rebuild_total
- 提供 ``require_loaded()`` 入口，搜索路由在索引未加载时抛 503

设计要点
--------
- **不直接耦合 HIS**：本服务只读索引文件，从不写入任何 HIS 状态
- **不持久化计数器**：进程重启后归零（仅供 /metrics 健康观测）
- **不抛业务异常**：计数 / 状态变化在内部用 try/except 兜底
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from src.core.ann_index import ANNIndex
from src.features.encoder import RecordEncoder
from src.features.normalize import StandardScaler


# ---------------------------------------------------------------------------
# 异常
# ---------------------------------------------------------------------------


class IndexNotLoadedError(Exception):
    """索引尚未加载；HTTP 层映射为 503。"""


# ---------------------------------------------------------------------------
# AppState
# ---------------------------------------------------------------------------


@dataclass
class AppState:
    """FastAPI 共享状态。

    Attributes
    ----------
    index
        已加载的 ``ANNIndex``（``None`` 表示未加载）
    scaler
        对应的 ``StandardScaler``（与 ``index`` 配对；``None`` 表示未加载）
    encoder
        病历编码器；缺省用 :class:`RecordEncoder` 默认值
    index_name
        当前激活索引库名
    index_path
        索引文件路径
    scaler_path
        scaler 文件路径
    mtime
        索引文件 mtime（epoch 秒，浮点）
    metric
        距离度量字符串
    search_total
        成功 search 计数
    search_errors_total
        失败 search 计数（维度错误 / 索引未加载等）
    index_rebuild_total
        索引重建次数
    index_load_total
        索引加载次数
    index_unavailable_total
        索引不可用次数（503 命中）
    """

    index: Optional[ANNIndex] = None
    scaler: Optional[StandardScaler] = None
    encoder: RecordEncoder = field(default_factory=RecordEncoder)
    index_name: Optional[str] = None
    index_path: Optional[Path] = None
    scaler_path: Optional[Path] = None
    mtime: Optional[float] = None
    metric: Optional[str] = None
    # ---- 临床字段 metadata（patient_id → 字段映射；用于 CSV 导出） ----
    metadata: dict = field(default_factory=dict)
    # ---- 计数 ----
    search_total: int = 0
    search_errors_total: int = 0
    index_rebuild_total: int = 0
    index_load_total: int = 0
    index_unavailable_total: int = 0
    # ---- 线程锁（多 worker 安全） ----
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    # ------------------------------------------------------------------
    # 索引状态变更
    # ------------------------------------------------------------------

    def attach(
        self,
        index: ANNIndex,
        scaler: StandardScaler,
        *,
        name: str,
        index_path: Path,
        scaler_path: Path,
        metric: str,
        metadata: Optional[dict] = None,
    ) -> None:
        """绑定当前索引 + scaler + 元信息。"""
        with self._lock:
            self.index = index
            self.scaler = scaler
            self.index_name = name
            self.index_path = Path(index_path)
            self.scaler_path = Path(scaler_path)
            self.metric = metric
            self.metadata = dict(metadata) if metadata else {}
            try:
                self.mtime = self.index_path.stat().st_mtime
            except OSError:
                self.mtime = None

    def detach(self) -> None:
        """清空当前索引绑定。"""
        with self._lock:
            self.index = None
            self.scaler = None
            self.index_name = None
            self.index_path = None
            self.scaler_path = None
            self.mtime = None
            self.metric = None
            self.metadata = {}

    def is_loaded(self) -> bool:
        return self.index is not None and self.scaler is not None

    def require_loaded(self) -> tuple[ANNIndex, StandardScaler]:
        """检查索引已加载；否则抛 :class:`IndexNotLoadedError` 由路由层映射 503。"""
        if self.index is None or self.scaler is None:
            raise IndexNotLoadedError("索引尚未加载")
        return self.index, self.scaler

    # ------------------------------------------------------------------
    # 计数
    # ------------------------------------------------------------------

    def inc_search(self) -> None:
        with self._lock:
            self.search_total += 1

    def inc_search_error(self) -> None:
        with self._lock:
            self.search_errors_total += 1

    def inc_rebuild(self) -> None:
        with self._lock:
            self.index_rebuild_total += 1

    def inc_load(self) -> None:
        with self._lock:
            self.index_load_total += 1

    def inc_unavailable(self) -> None:
        with self._lock:
            self.index_unavailable_total += 1

    def counters_snapshot(self) -> dict:
        with self._lock:
            return {
                "search_total": self.search_total,
                "search_errors_total": self.search_errors_total,
                "index_rebuild_total": self.index_rebuild_total,
                "index_load_total": self.index_load_total,
                "index_unavailable_total": self.index_unavailable_total,
            }


__all__ = [
    "AppState",
    "IndexNotLoadedError",
]