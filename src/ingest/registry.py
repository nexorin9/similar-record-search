"""多版本索引注册表 —— 按时间窗 / 科室分别建库与切换。

设计目标
--------

- **多版本独立**：每个索引版本在 ``data/index/<name>.bin`` +
  ``data/index/<name>_norm.json`` 独立存在，版本之间互相不污染
- **元信息持久化**：每个版本记录 ``name / time_window / department /
  index_path / norm_path / mtime / n_items``，写回 ``data/registry.json``
- **激活切换**：`activate(name)` 切换当前激活版本；FastAPI lifespan 与 CLI
  共享同一个 registry（通过 JSON 持久化联动）
- **构建 / 删除**：`build(name, source)` 调用 :class:`IndexBuilder` 重建，
  `delete(name)` 删除文件 + 元信息并自动 fallback 到下一个可用版本
- **冷启动恢复**：从 ``data/registry.json`` 读取 active 版本；缺失时按
  ``active_version`` 字段（None = 需 ``activate`` 显式指定）

不写回 HIS：本模块只管理本地索引文件与 JSON 元信息，不调用任何 HIS 接口。
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional

from src.core.ann_index import ANNIndex
from src.core.persistence import (
    CorruptedIndexError,
    UnsupportedIndexVersionError,
    read_header,
)
from src.features.normalize import StandardScaler
from src.ingest.builder import BuilderConfig, IndexBuilder, index_paths
from src.ingest.refresh import IndexRefresher, RefreshFailedError

logger = logging.getLogger("similar_record_search.ingest.registry")


# ---------------------------------------------------------------------------
# 配置常量
# ---------------------------------------------------------------------------


DEFAULT_REGISTRY_FILENAME = "registry.json"


# ---------------------------------------------------------------------------
# 版本元信息
# ---------------------------------------------------------------------------


@dataclass
class IndexVersion:
    """单个索引版本的元信息。

    Attributes
    ----------
    name
        库名（与 ``data/index/<name>.bin`` 文件名对应）
    time_window
        该版本对应的时间窗口（如 ``"2023-2024"`` / ``"2024Q1"``），可空
    department
        科室标签（如 ``"cardiology"`` / ``"respiratory"``），可空
    index_path
        索引文件绝对路径
    norm_path
        scaler JSON 绝对路径
    mtime
        索引文件 mtime（epoch 秒）；运行时常更新
    n_items
        索引条目数（= 聚合后唯一病案号条数）
    created_at
        版本创建时间戳（ISO 8601 UTC）
    metric
        距离度量字符串（与 BuilderConfig.metric 对齐）
    index_type
        索引算法类型 (``"bruteforce"`` / ``"hnsw"``)
    """

    name: str
    index_path: str
    norm_path: str
    mtime: float
    n_items: int
    created_at: str
    metric: str = "Euclidean"
    index_type: str = "hnsw"
    time_window: str = ""
    department: str = ""

    def to_dict(self) -> dict:
        """序列化为 JSON 友好 dict。"""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "IndexVersion":
        """从 dict 还原（缺字段用默认）。"""
        return cls(
            name=str(data["name"]),
            index_path=str(data["index_path"]),
            norm_path=str(data["norm_path"]),
            mtime=float(data.get("mtime", 0.0)),
            n_items=int(data.get("n_items", 0)),
            created_at=str(data.get("created_at", "")),
            metric=str(data.get("metric", "Euclidean")),
            index_type=str(data.get("index_type", "hnsw")),
            time_window=str(data.get("time_window", "")),
            department=str(data.get("department", "")),
        )


# ---------------------------------------------------------------------------
# 注册表（持久化层）
# ---------------------------------------------------------------------------


@dataclass
class RegistrySnapshot:
    """注册表全量快照（读侧） —— 仅供 list_versions() 等查询使用。"""

    versions: list[IndexVersion] = field(default_factory=list)
    active_version: Optional[str] = None


class IndexRegistry:
    """多版本索引注册表。

    Parameters
    ----------
    base_dir
        索引文件目录（默认 ``"data/index"``）
    registry_filename
        registry JSON 文件名（默认 ``registry.json``）
    config
        :class:`BuilderConfig`（build 时用）；可被各版本覆盖
    """

    def __init__(
        self,
        base_dir: str | Path = "data/index",
        registry_filename: str = DEFAULT_REGISTRY_FILENAME,
        config: BuilderConfig | None = None,
    ) -> None:
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.registry_path = self.base_dir / registry_filename
        self.config = config or BuilderConfig()
        # 内存态
        self._versions: dict[str, IndexVersion] = {}
        self._active: Optional[str] = None
        # 启动时从磁盘恢复
        self._load()

    # ------------------------------------------------------------------
    # 持久化
    # ------------------------------------------------------------------

    def _load(self) -> None:
        """从 registry.json 恢复内存态；缺失或损坏则空表。"""
        if not self.registry_path.exists():
            return
        try:
            raw = json.loads(self.registry_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning(
                "registry.json 读取失败 / 损坏：%s；按空表初始化", exc
            )
            self._versions = {}
            self._active = None
            return

        versions_raw = raw.get("versions", [])
        if not isinstance(versions_raw, list):
            logger.warning("registry.json 中 versions 字段非列表；按空表初始化")
            versions_raw = []
        self._versions = {}
        for v in versions_raw:
            try:
                ver = IndexVersion.from_dict(v)
                self._versions[ver.name] = ver
            except (KeyError, TypeError, ValueError) as exc:
                logger.warning("registry 版本条目解析失败：%s", exc)
                continue

        active_raw = raw.get("active_version")
        if isinstance(active_raw, str) and active_raw in self._versions:
            self._active = active_raw
        else:
            self._active = None

    def _save(self) -> None:
        """原子写回 registry.json（先 .tmp 再 replace）。"""
        payload = {
            "version": 1,
            "active_version": self._active,
            "versions": [v.to_dict() for v in self._versions.values()],
        }
        tmp_path = self.registry_path.with_suffix(self.registry_path.suffix + ".tmp")
        tmp_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        os.replace(tmp_path, self.registry_path)

    # ------------------------------------------------------------------
    # 查询
    # ------------------------------------------------------------------

    def list_versions(self) -> list[IndexVersion]:
        """按 created_at 升序返回所有版本。"""
        return sorted(self._versions.values(), key=lambda v: v.created_at)

    def get_version(self, name: str) -> Optional[IndexVersion]:
        """按名取版本；缺失返回 None。"""
        return self._versions.get(name)

    def active_version(self) -> Optional[str]:
        """当前激活版本名（可能为 None）。"""
        return self._active

    def snapshot(self) -> RegistrySnapshot:
        """全量快照（不持有引用）。"""
        return RegistrySnapshot(
            versions=list(self.list_versions()),
            active_version=self._active,
        )

    # ------------------------------------------------------------------
    # 构建 / 激活 / 删除
    # ------------------------------------------------------------------

    def build(
        self,
        name: str,
        source: str | Path | Iterable[dict],
        *,
        time_window: str = "",
        department: str = "",
        config: BuilderConfig | None = None,
    ) -> IndexVersion:
        """构建（或覆盖）版本；落盘 + 更新 registry。

        Parameters
        ----------
        name
            库名（同 :class:`IndexBuilder.name` 校验：非空 + 字母/数字/下划线）
        source
            CSV / Parquet 路径或病历 dict 可迭代对象
        time_window
            时间窗口标签（如 ``"2024Q1"``）
        department
            科室标签
        config
            :class:`BuilderConfig`；为 None 时使用 self.config

        Returns
        -------
        IndexVersion
        """
        cfg = config or self.config
        _validate_name(name)

        builder = IndexBuilder(name=name, base_dir=self.base_dir, config=cfg)
        built = builder.build(source)

        # 探测器读取条目数与 mtime
        idx_path, sc_path = index_paths(name, self.base_dir)
        mtime = idx_path.stat().st_mtime
        n_items = int(built.n_patients_aggregated)

        version = IndexVersion(
            name=name,
            index_path=str(idx_path),
            norm_path=str(sc_path),
            mtime=mtime,
            n_items=n_items,
            created_at=datetime.now(timezone.utc).isoformat(),
            metric=cfg.metric.value,
            index_type=cfg.index_type,
            time_window=time_window,
            department=department,
        )
        self._versions[name] = version
        # 首次构建后自动激活；后续保留原激活
        if self._active is None:
            self._active = name
        self._save()
        logger.info(
            "registry build: name=%s n_items=%d mtime=%.0f active=%s",
            name, n_items, mtime, self._active,
        )
        return version

    def activate(self, name: str) -> IndexVersion:
        """切换激活版本。

        Raises
        ------
        KeyError
            版本不存在
        FileNotFoundError
            版本对应的索引 / scaler 文件已被外部删除
        """
        if name not in self._versions:
            raise KeyError(f"版本 {name!r} 不存在 registry 中")
        version = self._versions[name]
        idx_p = Path(version.index_path)
        sc_p = Path(version.norm_path)
        if not idx_p.exists() or not sc_p.exists():
            raise FileNotFoundError(
                f"版本 {name!r} 的索引文件已不存在：{idx_p} / {sc_p}"
            )
        # 探测 mtime（外部可能更新了文件）
        version.mtime = idx_p.stat().st_mtime
        self._active = name
        self._save()
        logger.info("registry activate: name=%s", name)
        return version

    def delete(self, name: str) -> bool:
        """删除版本（文件 + registry 条目）。

        - 若删除的是当前激活版本，自动选择「下一个可用版本」或置 None
        - 不会删除其他版本

        Returns
        -------
        bool
            是否确实删除了一条记录
        """
        if name not in self._versions:
            return False
        version = self._versions[name]
        # 尝试删除两个文件（缺失也无所谓）
        for p in (Path(version.index_path), Path(version.norm_path)):
            try:
                if p.exists():
                    p.unlink()
            except OSError as exc:
                logger.warning("delete file failed: %s (%s)", p, exc)
        del self._versions[name]
        # 若删除激活版本，选择下一个可用版本（按 created_at 升序首个）
        if self._active == name:
            remaining = self.list_versions()
            self._active = remaining[0].name if remaining else None
        self._save()
        logger.info("registry delete: name=%s active_now=%s", name, self._active)
        return True

    # ------------------------------------------------------------------
    # 加载入口（与 IndexRefresher 协作）
    # ------------------------------------------------------------------

    def load_active(
        self,
    ) -> tuple[ANNIndex, StandardScaler, IndexVersion]:
        """加载当前激活版本索引（冷启动 / 切换后检索前调用）。

        Returns
        -------
        (index, scaler, version)

        Raises
        ------
        IndexNotLoadedError
            没有激活版本或激活版本不可用
        """
        if self._active is None:
            raise IndexNotLoadedError("registry 没有 active 版本")
        if self._active not in self._versions:
            raise IndexNotLoadedError(
                f"激活版本 {self._active!r} 已不在 registry 中"
            )
        version = self._versions[self._active]
        refresher = IndexRefresher(
            name=self._active,
            base_dir=self.base_dir,
            config=self.config,
        )
        try:
            index, scaler = refresher.load()
        except (RefreshFailedError, CorruptedIndexError,
                UnsupportedIndexVersionError, FileNotFoundError) as exc:
            raise IndexNotLoadedError(
                f"激活版本 {self._active!r} 加载失败：{exc}"
            ) from exc
        # 同步 mtime
        try:
            version.mtime = Path(version.index_path).stat().st_mtime
            self._save()
        except OSError:
            pass
        return index, scaler, version

    def probe_active(self) -> Optional[IndexVersion]:
        """快速读取激活版本头部（不反序列化 numpy）。缺失或损坏返回 None。"""
        if self._active is None or self._active not in self._versions:
            return None
        version = self._versions[self._active]
        idx_p = Path(version.index_path)
        if not idx_p.exists():
            return None
        try:
            read_header(idx_p)
        except (CorruptedIndexError, UnsupportedIndexVersionError):
            return None
        # 同步 mtime（外部可能更新了文件）
        try:
            version.mtime = idx_p.stat().st_mtime
        except OSError:
            pass
        return version


# ---------------------------------------------------------------------------
# 异常
# ---------------------------------------------------------------------------


class IndexNotLoadedError(Exception):
    """registry 加载索引失败（无激活版本 / 文件缺失 / 损坏）。"""


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------


def _validate_name(name: str) -> None:
    """库名校验：与 IndexBuilder 一致（非空 + 字母/数字/下划线）。"""
    if not name or not isinstance(name, str):
        raise ValueError(f"name 必须是非空 str，实际为 {name!r}")
    if not name.replace("_", "").isalnum():
        raise ValueError(f"name 只能包含字母 / 数字 / 下划线：{name!r}")


__all__ = [
    "IndexRegistry",
    "IndexVersion",
    "RegistrySnapshot",
    "IndexNotLoadedError",
    "DEFAULT_REGISTRY_FILENAME",
]
