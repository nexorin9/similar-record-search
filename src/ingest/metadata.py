"""索引元数据 sidecar —— ``data/index/<name>_meta.json``。

用途
====

索引 (``<name>.bin``) 只持久化 ``patient_id`` → 数值向量；不含原始临床字段。
检索结果导出 CSV 时需要每个命中病案号的人口学 / 诊断字段
（``primary_diagnosis / other_diagnoses / age / gender / discharge_date``），
本模块提供**轻量 sidecar** 持久化 + 加载机制：

- **写入**（``IndexBuilder.build`` 末尾）：把聚合后 ``patient_id`` → 临床字段
  dict 落到 ``<base>/<name>_meta.json``（UTF-8 JSON，原子写）
- **加载**（``IndexRefresher.load``）：与 ``<name>.bin`` + ``<name>_norm.json``
  一起读出，返回 ``dict[str, dict]``
- **缺失兼容**：sidecar 文件不存在时返回 ``{}``（不阻断索引加载）；
  旧版本库迁移过来时自动补齐

不写回 HIS：本模块仅本地文件读写，不调用任何 HIS 接口。
"""

from __future__ import annotations

import json
import logging
import os
import threading
from pathlib import Path
from typing import Any, Iterable, Optional


logger = logging.getLogger("similar_record_search.ingest.metadata")


# ---------------------------------------------------------------------------
# 异常
# ---------------------------------------------------------------------------


class MetadataStoreError(Exception):
    """元数据读写异常基类。"""


class CorruptedMetadataError(MetadataStoreError):
    """sidecar JSON 损坏或字段缺失。"""


# ---------------------------------------------------------------------------
# 路径
# ---------------------------------------------------------------------------


def metadata_path(name: str, base_dir: str | Path) -> Path:
    """库名 → ``<base>/<name>_meta.json`` 路径。"""
    base = Path(base_dir)
    return base / f"{name}_meta.json"


# ---------------------------------------------------------------------------
# MetadataStore
# ---------------------------------------------------------------------------


class MetadataStore:
    """索引侧车元数据 store；纯函数式，文件路径由调用方传入。"""

    def __init__(self, name: str, base_dir: str | Path) -> None:
        if not name or not isinstance(name, str):
            raise ValueError(f"name 必须是非空 str，实际为 {name!r}")
        self.name = name
        self.base_dir = Path(base_dir)

    # ------------------------------------------------------------------
    # 写入
    # ------------------------------------------------------------------

    def save(self, records: Iterable[dict[str, Any]]) -> Path:
        """把 ``records`` 聚合为 ``patient_id → {临床字段}`` 后原子写盘。

        Parameters
        ----------
        records
            病历 dict 列表（每条至少含 patient_id + primary_diagnosis + age +
            gender + discharge_date；可选 other_diagnoses）
        """
        mapping: dict[str, dict[str, Any]] = {}
        # 同人多住院聚合：取最新出院时间（与 encoder 保持一致）
        latest: dict[str, str] = {}
        for rec in records:
            pid = str(rec.get("patient_id", "")).strip()
            if not pid:
                continue
            d = str(rec.get("discharge_date", "") or "")
            existing = latest.get(pid)
            if existing is None or (d and d > existing):
                latest[pid] = d
                mapping[pid] = {
                    "primary_diagnosis": str(rec.get("primary_diagnosis", "")),
                    "other_diagnoses": str(rec.get("other_diagnoses", "")),
                    "age": int(rec.get("age", 0) or 0),
                    "gender": str(rec.get("gender", "")),
                    "discharge_date": d,
                }
        self._atomic_write(mapping)
        return metadata_path(self.name, self.base_dir)

    # ------------------------------------------------------------------
    # 读取
    # ------------------------------------------------------------------

    def load(self) -> dict[str, dict[str, Any]]:
        """加载 sidecar；缺失返回 ``{}``；损坏抛 :class:`CorruptedMetadataError`。

        与索引加载语义保持一致：缺失 → 空字典（不阻断），损坏 → 异常。

        兼容两种文件格式：
        - ``{"schema_version": 1, "records": {pid: {...}, ...}}``（本模块默认）
        - 直接 ``{pid: {...}, ...}``（迁移友好）
        """
        path = metadata_path(self.name, self.base_dir)
        if not path.exists():
            return {}
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise CorruptedMetadataError(
                f"metadata file 损坏：{path} ({exc})"
            ) from exc
        if not isinstance(raw, dict):
            raise CorruptedMetadataError(
                f"metadata root 不是 dict：{path}"
            )
        # 兼容 schema_version 包裹
        if "records" in raw and isinstance(raw["records"], dict):
            raw = raw["records"]
        # 容错：每条记录缺字段时填默认值（不抛错）
        result: dict[str, dict[str, Any]] = {}
        for pid, fields in raw.items():
            if not isinstance(fields, dict):
                continue
            result[str(pid)] = {
                "primary_diagnosis": str(fields.get("primary_diagnosis", "")),
                "other_diagnoses": str(fields.get("other_diagnoses", "")),
                "age": int(fields.get("age", 0) or 0),
                "gender": str(fields.get("gender", "")),
                "discharge_date": str(fields.get("discharge_date", "")),
            }
        return result

    # ------------------------------------------------------------------
    # 工具
    # ------------------------------------------------------------------

    def _atomic_write(self, mapping: dict[str, dict[str, Any]]) -> None:
        """``tmp + rename`` 原子写盘。"""
        path = metadata_path(self.name, self.base_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        payload = json.dumps(
            {"schema_version": 1, "records": mapping},
            ensure_ascii=False,
            indent=2,
        )
        with tmp.open("w", encoding="utf-8") as f:
            f.write(payload)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
        tmp.replace(path)


__all__ = [
    "MetadataStore",
    "metadata_path",
    "MetadataStoreError",
    "CorruptedMetadataError",
]
