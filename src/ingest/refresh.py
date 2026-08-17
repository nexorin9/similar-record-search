"""索引刷新器 —— 损坏检测 + 自动重建。

本模块提供 :class:`IndexRefresher`，封装「加载现有索引文件 / 损坏时自动
重建」的逻辑，对应 :class:`src.api.app` FastAPI lifespan 与 CLI
``similar-record-search build`` 的复用入口。

设计目标
--------
- **对调用方透明**：调用方只需要拿到 ``(index, scaler)``，无需关心
  是否触发了自动重建
- **可观测**：所有损坏检测 / 重建事件都通过 :class:`RefreshEvent` 暴露
  便于审计 / 日志
- **不静默回写业务状态**：若 ``source_csv`` 也不可用（reader 报错），
  则抛 :class:`RefreshFailedError`，由调用方决定是否启动

闭环节约
--------
- **幂等 / 失败恢复**：索引文件损坏 → 自动重建
- **审计**：重建事件记录（调用方传入 logger 或 callback）
- **不写回 HIS**：本模块不修改任何 HIS 字段 / 状态
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable

from src.core.ann_index import ANNIndex
from src.core.persistence import (
    CorruptedIndexError,
    IndexFileHeader,
    UnsupportedIndexVersionError,
    load_index,
    read_header,
)
from src.features.normalize import ScalerStateError, StandardScaler
from src.ingest.metadata import (
    CorruptedMetadataError,
    MetadataStore,
    metadata_path,
)

from src.ingest.builder import (
    BuiltIndex,
    BuilderConfig,
    IndexBuilder,
    index_paths,
)

logger = logging.getLogger("similar_record_search.ingest.refresh")


# ---------------------------------------------------------------------------
# 事件 / 异常
# ---------------------------------------------------------------------------


@dataclass
class RefreshEvent:
    """索引刷新事件，供审计 / 日志回调使用。

    Attributes
    ----------
    kind
        ``"loaded"`` / ``"rebuilt"`` / ``"rebuild_failed"``
    name
        库名
    detail
        附加信息（如损坏原因）
    timestamp
        事件时间戳（UTC，ISO 格式）
    """

    kind: str
    name: str
    detail: str
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class RefreshFailedError(Exception):
    """索引文件损坏 + 自动重建失败。"""


# ---------------------------------------------------------------------------
# IndexRefresher
# ---------------------------------------------------------------------------


class IndexRefresher:
    """索引刷新器：检测 + 自动重建。

    Parameters
    ----------
    name
        库名（决定索引 / scaler 路径）
    base_dir
        索引文件目录（默认 ``"data/index"``）
    config
        :class:`BuilderConfig`（重建时使用；可与初次构建不同）
    on_event
        事件回调 ``Callable[[RefreshEvent], None]``，供调用方记录审计
    """

    def __init__(
        self,
        name: str,
        base_dir: str | Path = "data/index",
        config: BuilderConfig | None = None,
        on_event: Callable[[RefreshEvent], None] | None = None,
    ) -> None:
        self.name = name
        self.base_dir = Path(base_dir)
        self.config = config or BuilderConfig()
        self._on_event = on_event or (lambda e: None)

    # ------------------------------------------------------------------
    # 路径与状态
    # ------------------------------------------------------------------

    def paths(self) -> tuple[Path, Path]:
        """``(index.bin, scaler.json)`` 路径。"""
        return index_paths(self.name, self.base_dir)

    def index_path(self) -> Path:
        return self.paths()[0]

    def scaler_path(self) -> Path:
        return self.paths()[1]

    def exists(self) -> bool:
        """两个文件是否都存在。"""
        idx_p, sc_p = self.paths()
        return idx_p.exists() and sc_p.exists()

    def metadata_path(self) -> Path:
        """sidecar metadata 文件路径（``<base>/<name>_meta.json``）。"""
        return metadata_path(self.name, self.base_dir)

    def load_metadata(self) -> dict[str, dict[str, object]]:
        """加载 patient_id → 临床字段映射；缺失 → ``{}``；损坏抛错。

        与索引加载解耦：metadata 是 CSV 导出的辅助数据，缺失 / 损坏
        不阻断索引加载，仅在 CSV 导出时该命中字段为空。
        """
        try:
            return MetadataStore(name=self.name, base_dir=self.base_dir).load()
        except CorruptedMetadataError as exc:
            logger.warning("metadata sidecar corrupted: %s", exc)
            return {}

    # ------------------------------------------------------------------
    # 损坏检测
    # ------------------------------------------------------------------

    def probe_index(self) -> IndexFileHeader | None:
        """快速读取索引头部，不加载 numpy 数据。

        Returns
        -------
        IndexFileHeader 或 None（文件不存在）
        """
        idx_p = self.index_path()
        if not idx_p.exists():
            return None
        try:
            return read_header(idx_p)
        except (CorruptedIndexError, UnsupportedIndexVersionError) as exc:
            logger.warning("index header probe failed: %s", exc)
            return None

    def check_health(self) -> tuple[bool, str | None]:
        """校验两个文件均可加载。

        Returns
        -------
        (is_healthy, error_msg)
            ``is_healthy=True`` 表示两个文件都可正常加载；
            否则 ``error_msg`` 是错误摘要
        """
        idx_p, sc_p = self.paths()
        if not idx_p.exists():
            return False, f"索引文件不存在：{idx_p}"
        if not sc_p.exists():
            return False, f"scaler 文件不存在：{sc_p}"
        try:
            load_index(idx_p)
        except (
            CorruptedIndexError,
            UnsupportedIndexVersionError,
        ) as exc:
            return False, f"索引文件加载失败：{exc}"
        try:
            StandardScaler.load(sc_p)
        except (ScalerStateError, ValueError) as exc:
            return False, f"scaler 加载失败：{exc}"
        return True, None

    # ------------------------------------------------------------------
    # 加载 / 重建
    # ------------------------------------------------------------------

    def load(self) -> tuple[ANNIndex, StandardScaler]:
        """加载现有索引文件。

        Raises
        ------
        FileNotFoundError
            路径不存在
        CorruptedIndexError / UnsupportedIndexVersionError
            文件损坏 / 版本不兼容
        ScalerStateError
            scaler 文件损坏
        """
        idx_p, sc_p = self.paths()
        index = load_index(idx_p)
        scaler = StandardScaler.load(sc_p)
        self._emit("loaded", "load 成功")
        return index, scaler

    def rebuild(
        self,
        source: str | Path | Iterable[dict],
    ) -> BuiltIndex:
        """从 ``source`` 重建索引（无条件覆盖现有文件）。

        Parameters
        ----------
        source
            CSV/Parquet 路径 / 病历 dict 可迭代对象

        Returns
        -------
        BuiltIndex
        """
        builder = IndexBuilder(
            name=self.name,
            base_dir=self.base_dir,
            config=self.config,
        )
        try:
            built = builder.build(source)
        except Exception as exc:
            self._emit("rebuild_failed", f"{type(exc).__name__}: {exc}")
            raise
        self._emit(
            "rebuilt",
            f"n_records_input={built.n_records_input} "
            f"n_patients={built.n_patients_aggregated}",
        )
        return built

    def load_or_rebuild(
        self,
        source: str | Path | Iterable[dict],
    ) -> tuple[ANNIndex, StandardScaler]:
        """加载现有索引；损坏或缺失时自动重建。

        这是 FastAPI lifespan 与 CLI ``serve`` 子命令的入口。

        Parameters
        ----------
        source
            同 :meth:`rebuild`

        Returns
        -------
        (index, scaler)

        Raises
        ------
        RefreshFailedError
            重建失败（source 不可用或 reader 报错）
        """
        if self.exists():
            healthy, err = self.check_health()
            if healthy:
                try:
                    return self.load()
                except Exception as exc:  # pragma: no cover - 防御兜底
                    logger.warning("load raised despite health check OK: %s", exc)
                    # 落到重建分支
            else:
                logger.warning("index unhealthy, will rebuild: %s", err)

        # 缺失或损坏 → 重建
        try:
            built = self.rebuild(source)
        except Exception as exc:
            raise RefreshFailedError(
                f"索引 {self.name!r} 损坏且自动重建失败：{exc}"
            ) from exc

        return built.index, built.scaler

    # ------------------------------------------------------------------
    # 事件回调
    # ------------------------------------------------------------------

    def _emit(self, kind: str, detail: str) -> None:
        event = RefreshEvent(kind=kind, name=self.name, detail=detail)
        try:
            self._on_event(event)
        except Exception:  # pragma: no cover - 回调失败不阻断主路径
            logger.exception("refresh event callback raised")


__all__ = [
    "RefreshEvent",
    "RefreshFailedError",
    "IndexRefresher",
]