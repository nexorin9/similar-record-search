"""检索结果 query_id 缓存 —— TTL 1 小时落盘到 data/query_cache/。

设计目标
========

1. **POST /search 响应携带 query_id**（UUID4）；客户端用 query_id 在 1 小时内
   通过 ``GET /search/{query_id}/export?format=csv`` 导出 CSV。
2. **TTL 1 小时**：过期 / 缺失 → 404（不允许过期数据被误用为「决策依据」）。
3. **append 落盘**：每个 query_id 一个 ``data/query_cache/<qid>.json``；
   写盘采用 ``tmp + rename`` 原子替换，进程崩溃不会产生半截文件。
4. **lazy 清理**：读取时若发现已过期，返回 None 并删除落盘文件；
   避免后台清理线程与请求线程抢锁。
5. **不写回 HIS**：仅本地文件系统留痕。

缓存条目结构
============

::

    {
      "query_id": "uuid4",
      "created_at": "2025-01-01T12:34:56.789+00:00",
      "ttl_seconds": 3600,
      "expires_at": "2025-01-01T13:34:56.789+00:00",
      "index_name": "default",
      "k": 10,
      "metric": "Euclidean",
      "query_summary": "pid=EXAMPLE_000001 ...",
      "hits": [
        {
          "rank": 1,
          "patient_id": "EXAMPLE_000123",
          "distance": 0.1234,
          "similarity_pct": 87.65,
          "primary_diagnosis": "I10",
          "other_diagnoses": "E11.9",
          "age": 65,
          "gender": "M",
          "discharge_date": "2024-08-15"
        },
        ...
      ]
    }

CSV 列顺序（与 spec.md / README 一致）
======================================

``rank, patient_id, primary_diagnosis, other_diagnoses, age, gender,
discharge_date, distance, similarity_pct``
"""

from __future__ import annotations

import json
import logging
import os
import threading
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator, Optional, Sequence


logger = logging.getLogger("similar_record_search.api.query_cache")


# ---------------------------------------------------------------------------
# 异常
# ---------------------------------------------------------------------------


class QueryCacheError(Exception):
    """query cache 写入 / 读取异常基类。"""


class QueryCacheMissError(QueryCacheError):
    """query_id 不存在或已过期；HTTP 层映射为 404。"""


# ---------------------------------------------------------------------------
# 默认配置
# ---------------------------------------------------------------------------


DEFAULT_TTL_SECONDS = 3600  # 1 小时
DEFAULT_CACHE_DIRNAME = "query_cache"


# ---------------------------------------------------------------------------
# 数据模型
# ---------------------------------------------------------------------------


@dataclass
class CachedHit:
    """单条命中（含用于 CSV 导出的完整字段）。

    Attributes
    ----------
    rank
        1-based 排名
    patient_id
        命中病案号
    distance
        距离值
    similarity_pct
        ``(1 - d / max_d) * 100``，保留 2 位小数
    primary_diagnosis
        主要诊断 ICD-10（来自源数据；命中时已 enrich）
    other_diagnoses
        其他诊断 ``;`` 分隔字符串
    age
        年龄 0-120
    gender
        ``M`` / ``F``
    discharge_date
        ``YYYY-MM-DD``
    """

    rank: int
    patient_id: str
    distance: float
    similarity_pct: float
    primary_diagnosis: str = ""
    other_diagnoses: str = ""
    age: int = 0
    gender: str = ""
    discharge_date: str = ""


@dataclass
class CachedQuery:
    """单个查询的缓存条目（含 TTL）。"""

    query_id: str
    created_at: str
    ttl_seconds: int
    expires_at: str
    index_name: str
    k: int
    metric: str
    query_summary: str
    hits: list[CachedHit] = field(default_factory=list)

    def is_expired(self, now: Optional[datetime] = None) -> bool:
        """``now >= expires_at`` 即过期。"""
        ts = now or datetime.now(timezone.utc)
        try:
            exp = datetime.fromisoformat(self.expires_at)
        except ValueError:
            return True
        if exp.tzinfo is None:
            exp = exp.replace(tzinfo=timezone.utc)
        return ts >= exp

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "created_at": self.created_at,
            "ttl_seconds": self.ttl_seconds,
            "expires_at": self.expires_at,
            "index_name": self.index_name,
            "k": self.k,
            "metric": self.metric,
            "query_summary": self.query_summary,
            "hits": [asdict(h) for h in self.hits],
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "CachedQuery":
        hits_raw = raw.get("hits") or []
        hits = [
            CachedHit(
                rank=int(h.get("rank", 0)),
                patient_id=str(h.get("patient_id", "")),
                distance=float(h.get("distance", 0.0)),
                similarity_pct=float(h.get("similarity_pct", 0.0)),
                primary_diagnosis=str(h.get("primary_diagnosis", "")),
                other_diagnoses=str(h.get("other_diagnoses", "")),
                age=int(h.get("age", 0)),
                gender=str(h.get("gender", "")),
                discharge_date=str(h.get("discharge_date", "")),
            )
            for h in hits_raw
        ]
        return cls(
            query_id=str(raw.get("query_id", "")),
            created_at=str(raw.get("created_at", "")),
            ttl_seconds=int(raw.get("ttl_seconds", DEFAULT_TTL_SECONDS)),
            expires_at=str(raw.get("expires_at", "")),
            index_name=str(raw.get("index_name", "")),
            k=int(raw.get("k", 0)),
            metric=str(raw.get("metric", "")),
            query_summary=str(raw.get("query_summary", "")),
            hits=hits,
        )


# ---------------------------------------------------------------------------
# QueryCache
# ---------------------------------------------------------------------------


class QueryCache:
    """query_id → CachedQuery 缓存；落盘到 ``<base_dir>/<query_id>.json``。

    Parameters
    ----------
    base_dir
        缓存目录（默认 ``data/query_cache``）；不存在会自动创建
    default_ttl_seconds
        默认 TTL（默认 3600s = 1h）
    """

    def __init__(
        self,
        base_dir: str | Path = DEFAULT_CACHE_DIRNAME,
        default_ttl_seconds: int = DEFAULT_TTL_SECONDS,
    ) -> None:
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.default_ttl_seconds = int(default_ttl_seconds)
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # 生成
    # ------------------------------------------------------------------

    @staticmethod
    def new_query_id() -> str:
        """生成 UUID4（去连字符，hex 32 字符）。"""
        return uuid.uuid4().hex

    # ------------------------------------------------------------------
    # 写入
    # ------------------------------------------------------------------

    def put(
        self,
        *,
        hits: Sequence[CachedHit | dict[str, Any]],
        index_name: str,
        k: int,
        metric: str,
        query_summary: str = "",
        ttl_seconds: Optional[int] = None,
        query_id: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> CachedQuery:
        """写入一条缓存并落盘。

        Parameters
        ----------
        hits
            命中行（``CachedHit`` 或 dict）；dict 形态字段名同 :class:`CachedHit`
        index_name
            索引库名（用于 audit / 排错）
        k
            Top-K 大小
        metric
            距离度量字符串
        query_summary
            查询摘要（不含 PHI 的 pid / 临床字段拼串）
        ttl_seconds
            自定义 TTL；默认 1 小时
        query_id
            自定义 query_id（默认 UUID4 随机生成）
        now
            自定义当前时间（便于测试；默认 UTC now）
        """
        ts = now or datetime.now(timezone.utc)
        ttl = int(ttl_seconds) if ttl_seconds is not None else self.default_ttl_seconds
        qid = query_id or self.new_query_id()
        expires_at = ts + timedelta(seconds=ttl)

        hit_objs: list[CachedHit] = []
        for h in hits:
            if isinstance(h, CachedHit):
                hit_objs.append(h)
            else:
                hit_objs.append(
                    CachedHit(
                        rank=int(h.get("rank", 0)),
                        patient_id=str(h.get("patient_id", "")),
                        distance=float(h.get("distance", 0.0)),
                        similarity_pct=float(h.get("similarity_pct", 0.0)),
                        primary_diagnosis=str(h.get("primary_diagnosis", "")),
                        other_diagnoses=str(h.get("other_diagnoses", "")),
                        age=int(h.get("age", 0)),
                        gender=str(h.get("gender", "")),
                        discharge_date=str(h.get("discharge_date", "")),
                    )
                )

        cq = CachedQuery(
            query_id=qid,
            created_at=ts.isoformat(),
            ttl_seconds=ttl,
            expires_at=expires_at.isoformat(),
            index_name=index_name,
            k=k,
            metric=metric,
            query_summary=query_summary,
            hits=hit_objs,
        )
        self._atomic_write(cq)
        return cq

    # ------------------------------------------------------------------
    # 读取
    # ------------------------------------------------------------------

    def get(self, query_id: str) -> CachedQuery:
        """读缓存；过期或缺失抛 :class:`QueryCacheMissError`。

        - 命中 → 返回 :class:`CachedQuery`
        - 过期 → 删除落盘文件 + 抛 404 等价异常
        - 缺失 → 抛 :class:`QueryCacheMissError`
        """
        path = self._path_for(query_id)
        if not path.exists():
            raise QueryCacheMissError(f"query_id {query_id!r} 不存在")
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise QueryCacheError(
                f"query_id {query_id!r} 缓存文件损坏：{exc}"
            ) from exc
        cq = CachedQuery.from_dict(raw)
        if cq.is_expired():
            # 过期 → lazy 清理
            try:
                path.unlink()
            except OSError:
                pass
            raise QueryCacheMissError(
                f"query_id {query_id!r} 已过期（TTL={cq.ttl_seconds}s）"
            )
        return cq

    # ------------------------------------------------------------------
    # 删除 / 遍历
    # ------------------------------------------------------------------

    def delete(self, query_id: str) -> bool:
        """删除一条缓存（缺失返回 False）。"""
        path = self._path_for(query_id)
        if not path.exists():
            return False
        try:
            path.unlink()
            return True
        except OSError as exc:
            logger.warning("delete query cache failed: %s", exc)
            return False

    def iter_ids(self) -> Iterator[str]:
        """遍历所有缓存文件中的 query_id（不读 hits）。"""
        if not self.base_dir.exists():
            return iter(())
        for p in sorted(self.base_dir.glob("*.json")):
            yield p.stem

    # ------------------------------------------------------------------
    # 工具
    # ------------------------------------------------------------------

    def _path_for(self, query_id: str) -> Path:
        """query_id → 文件路径（防止路径穿越）。"""
        if not query_id or not isinstance(query_id, str):
            raise ValueError(f"query_id 必须是非空 str，实际为 {query_id!r}")
        # 防御：禁止 `..` / `/` / `\` 字符
        if any(c in query_id for c in ("..", "/", "\\", "\0")):
            raise ValueError(f"query_id 含非法字符：{query_id!r}")
        return self.base_dir / f"{query_id}.json"

    def _atomic_write(self, cq: CachedQuery) -> None:
        """``tmp + rename`` 原子写盘。"""
        path = self._path_for(cq.query_id)
        tmp = path.with_suffix(path.suffix + ".tmp")
        payload = json.dumps(cq.to_dict(), ensure_ascii=False, indent=2)
        with self._lock:
            with tmp.open("w", encoding="utf-8") as f:
                f.write(payload)
                f.flush()
                try:
                    os.fsync(f.fileno())
                except OSError:
                    # 某些文件系统不支持 fsync；不阻断
                    pass
            tmp.replace(path)


__all__ = [
    "QueryCache",
    "CachedHit",
    "CachedQuery",
    "QueryCacheError",
    "QueryCacheMissError",
    "DEFAULT_TTL_SECONDS",
    "DEFAULT_CACHE_DIRNAME",
]
