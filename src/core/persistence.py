"""索引序列化持久化 —— pickle + magic header + CRC32 校验和。

本模块对照上游参考仓库 ``github_ref/hora/src/index/hnsw_idx.rs`` 的
``#[derive(Serialize, Deserialize)]`` 模式，把 ANN 索引（含邻居图结构、
metric、维度、配置）序列化到磁盘，供后续 ``IndexBuilder`` 与 FastAPI
lifespan 冷启动时加载。

文件格式（little-endian）
-------------------------

```
+--------+--------+--------------+------------------------+
| MAGIC  | VER    | CHECKSUM     | PICKLE PAYLOAD          |
| 4 byte | 4 byte | 4 byte       | <variable>              |
+--------+--------+--------------+------------------------+
```

- **MAGIC** ：4 字节 ASCII ``b"SRSI"``（**S**imilar **R**ecord **S**earch
  **I**ndex），用于快速识别「这是不是我们的索引文件」
- **VER**   ：4 字节 uint32 little-endian，当前为 ``1``
- **CHECKSUM** ：CRC32 of payload（与 magic + version 字段无关，仅覆盖
  payload，便于后续换算法时只校验数据完整性）
- **PAYLOAD** ：``pickle.dumps(state_dict)``，每个索引子类负责准备自己的
  ``state_dict``（包括维度、metric、节点、邻居、配置等）

错误语义
--------

- 文件不存在 → ``FileNotFoundError``（自然抛出，不包装）
- 文件 magic 不匹配 → ``CorruptedIndexError("magic header mismatch")``
- 文件版本号不兼容 → ``UnsupportedIndexVersionError``
- pickle 损坏或校验和不匹配 → ``CorruptedIndexError("checksum mismatch")``
- 反序列化后内部一致性缺失（如 dimension <= 0）→ ``CorruptedIndexError``

源码溯源
--------

上游 ``hnsw_idx.rs::HNSWIndex`` 通过 ``#[derive(Serialize, Deserialize)]``
+ ``#[serde(skip_serializing, skip_deserializing)]`` 控制哪些字段落盘
（运行时缓存如 ``_id2neighbor`` 不写，靠反序列化时按顺序重建）。本项目
用 ``__getstate__`` / ``__setstate__`` + pickle 等价表达。
"""

from __future__ import annotations

import io
import pickle
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Tuple

from src.core.ann_index import ANNIndex
from src.core.bruteforce import BruteForceIndex
from src.core.hnsw import HNSWConfig, HNSWIndex
from src.core.metrics import Metric


# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------


#: 文件 magic header —— 4 字节 ASCII
MAGIC = b"SRSI"

#: 当前序列化格式版本（升级算法 / 字段时 +1）
CURRENT_VERSION: int = 1

#: 支持的最大版本号（向上兼容窗口）
SUPPORTED_MIN_VERSION: int = 1
SUPPORTED_MAX_VERSION: int = 1

#: 文件头大小：magic(4) + version(4) + checksum(4) = 12 bytes
HEADER_SIZE: int = 12


# ---------------------------------------------------------------------------
# 异常类
# ---------------------------------------------------------------------------


class CorruptedIndexError(Exception):
    """索引文件损坏 —— magic 缺失 / 校验和不匹配 / pickle 解析失败。

    上游 hora 在 ``deserialize`` 失败时仅返回 ``Err``；本项目把它翻译为
    Python 异常，REST 层映射为 500 + 「建议重新建库」。
    """


class UnsupportedIndexVersionError(Exception):
    """索引文件版本不在当前支持范围 —— 拒绝加载。"""


# ---------------------------------------------------------------------------
# 序列化协议（头部 + payload 编码）
# ---------------------------------------------------------------------------


def _pack_header(checksum: int) -> bytes:
    """打包 magic + version + checksum 为 12 字节小端二进制头。"""
    return struct.pack("<4sII", MAGIC, CURRENT_VERSION, checksum)


def _parse_header(header: bytes) -> int:
    """解析头部，校验 magic 与版本；返回 payload 起始偏移。

    Raises
    ------
    CorruptedIndexError
        magic 不匹配
    UnsupportedIndexVersionError
        版本不在 ``[SUPPORTED_MIN_VERSION, SUPPORTED_MAX_VERSION]``
    """
    if len(header) != HEADER_SIZE:
        raise CorruptedIndexError(
            f"索引文件头部大小异常：期望 {HEADER_SIZE} 字节，实际 {len(header)} 字节"
        )
    magic, version, _checksum = struct.unpack("<4sII", header)
    if magic != MAGIC:
        raise CorruptedIndexError(
            f"索引文件 magic 不匹配：期望 {MAGIC!r}，实际 {magic!r}"
        )
    if version < SUPPORTED_MIN_VERSION or version > SUPPORTED_MAX_VERSION:
        raise UnsupportedIndexVersionError(
            f"索引文件版本 {version} 不在当前支持范围 "
            f"[{SUPPORTED_MIN_VERSION}, {SUPPORTED_MAX_VERSION}]"
        )
    return 0


def _compute_checksum(payload: bytes) -> int:
    """CRC32 校验和 —— 上游 hora 用 serde 字节流，等价用 zlib.crc32。"""
    return zlib.crc32(payload) & 0xFFFFFFFF


# ---------------------------------------------------------------------------
# 索引子类的 state 协议（与 src/core/{bruteforce,hnsw}.py 紧耦合）
# ---------------------------------------------------------------------------


def _dump_bruteforce(index: BruteForceIndex) -> dict:
    """``BruteForceIndex`` → state dict。

    上游 ``BruteForceIndex`` 通过 ``bincode`` 序列化 ``nodes: Vec<Node>``；
    本项目落盘：(dimension, metric, idx[], matrix float32)。
    """
    if not index.built() and index._matrix is None and index._idx:
        # 未 build 但有数据：自动 build 一次，保证 matrix 与 idx 一致
        index.build()
    return {
        "kind": "BruteForceIndex",
        "version": 1,
        "dimension": int(index.dimension()),
        "metric": index.metric.value,
        "idx": list(index._idx),
        "matrix": None if index._matrix is None else index._matrix.copy(),
    }


def _load_bruteforce(state: dict) -> BruteForceIndex:
    bf = BruteForceIndex(dim=state["dimension"], metric=state["metric"])
    matrix = state["matrix"]
    if matrix is not None and matrix.size > 0:
        # 直接复用反序列化出的 numpy 矩阵，避免重复打包
        bf._matrix = np.ascontiguousarray(matrix.astype(np.float32, copy=False))
        bf._idx = list(state["idx"])
        bf._vecs = [bf._matrix[i].copy() for i in range(bf._matrix.shape[0])]
    else:
        bf._idx = []
        bf._vecs = []
        bf._matrix = np.zeros((0, bf._dim), dtype=np.float32)
    bf._built = True
    return bf


def _dump_hnsw(index: HNSWIndex) -> dict:
    """``HNSWIndex`` → state dict。

    上游 ``HNSWIndex`` 通过 ``#[derive(Serialize, Deserialize)]`` 落盘
    ``_id2neighbor_tmp`` / ``_nodes_tmp`` / ``_item2id_tmp`` 等中间结构，
    并 ``#[serde(skip_serializing)]`` 跳过运行时缓存。本项目等价落盘
    ``_id2neighbor`` / ``_id2neighbor0`` / ``_id2level`` / ``_root_id`` /
    ``_cur_level`` / ``_nodes`` / ``_id_by_idx`` / config 字段；运行时
    RNG 与 ``_built`` 状态由加载端重新建立。
    """
    if not index.built():
        index.build()
    # _id2neighbor 是 List[List[List[str]]] —— 落盘
    # HNSWIndex 用 _metric 私有属性（与 BruteForceIndex 的 @property 形态不同）
    return {
        "kind": "HNSWIndex",
        "version": 1,
        "dimension": int(index.dimension()),
        "metric": index._metric.value,
        "config": {
            "M": index.M,
            "M0": index.M0,
            "ef_build": index.ef_build,
            "ef_search": index.ef_search,
            "max_level": index.max_level,
            "seed": index._config.seed,
        },
        "root_id": index._root_id,
        "cur_level": index._cur_level,
        "id2level": list(index._id2level),
        "id2neighbor": [list(map(list, lvl)) for lvl in index._id2neighbor],
        "id2neighbor0": [list(nb) for nb in index._id2neighbor0],
        "nodes": [
            (str(idx), vec.copy()) for idx, vec in index._nodes
        ],
        "id_by_idx": {k: int(v) for k, v in index._id_by_idx.items()},
    }


def _load_hnsw(state: dict) -> HNSWIndex:
    cfg_state = state["config"]
    config = HNSWConfig(
        M=cfg_state["M"],
        M0=cfg_state["M0"],
        ef_build=cfg_state["ef_build"],
        ef_search=cfg_state["ef_search"],
        max_level=cfg_state["max_level"],
        seed=cfg_state["seed"],
    )
    hnsw = HNSWIndex(
        dim=state["dimension"],
        metric=state["metric"],
        config=config,
    )
    hnsw._root_id = int(state["root_id"])
    hnsw._cur_level = int(state["cur_level"])
    hnsw._id2level = [int(x) for x in state["id2level"]]
    hnsw._id2neighbor = [
        [[str(x) for x in lvl] for lvl in node_nb]
        for node_nb in state["id2neighbor"]
    ]
    hnsw._id2neighbor0 = [
        [str(x) for x in nb] for nb in state["id2neighbor0"]
    ]
    hnsw._nodes = [(str(idx), vec.copy()) for idx, vec in state["nodes"]]
    hnsw._id_by_idx = {str(k): int(v) for k, v in state["id_by_idx"].items()}
    hnsw._built = True
    return hnsw


# ---------------------------------------------------------------------------
# 公共 API：save_index / load_index
# ---------------------------------------------------------------------------


def _state_dict(index: ANNIndex) -> dict:
    """根据索引类型分派到具体 dump 实现。"""
    if isinstance(index, BruteForceIndex):
        return _dump_bruteforce(index)
    if isinstance(index, HNSWIndex):
        return _dump_hnsw(index)
    raise TypeError(
        f"不支持的索引类型用于持久化：{type(index).__name__}。"
        f"请使用 BruteForceIndex 或 HNSWIndex"
    )


def _index_from_state(state: dict) -> ANNIndex:
    """根据 ``state['kind']`` 分派到具体 load 实现。"""
    kind = state.get("kind")
    if kind == "BruteForceIndex":
        return _load_bruteforce(state)
    if kind == "HNSWIndex":
        return _load_hnsw(state)
    raise CorruptedIndexError(f"未知的索引 kind：{kind!r}")


def save_index(index: ANNIndex, path: "str | Path") -> None:
    """把 ANN 索引（含 metric / 维度 / 邻居 / 节点）序列化到磁盘。

    Parameters
    ----------
    index
        ``BruteForceIndex`` 或 ``HNSWIndex`` 实例；其它类型抛 ``TypeError``
    path
        目标文件路径；父目录不存在时自动创建

    Raises
    ------
    TypeError
        索引类型不支持
    OSError
        文件系统写入失败（透传）
    """
    state = _state_dict(index)
    payload = pickle.dumps(state, protocol=pickle.HIGHEST_PROTOCOL)
    checksum = _compute_checksum(payload)
    header = _pack_header(checksum)

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # 原子写：先写到临时文件，再 rename —— 避免索引写到一半被打断
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        f.write(header)
        f.write(payload)
    tmp.replace(out_path)


def load_index(path: "str | Path") -> ANNIndex:
    """从磁盘加载索引。

    Parameters
    ----------
    path
        索引文件路径

    Returns
    -------
    ``BruteForceIndex`` 或 ``HNSWIndex`` 实例（具体类型由文件中
    ``state['kind']`` 决定）

    Raises
    ------
    FileNotFoundError
        路径不存在
    CorruptedIndexError
        magic 不匹配 / 校验和不匹配 / pickle 解析失败 / 内部一致性缺失
    UnsupportedIndexVersionError
        版本不在当前支持范围
    """
    in_path = Path(path)
    with open(in_path, "rb") as f:
        raw = f.read()

    if len(raw) < HEADER_SIZE:
        raise CorruptedIndexError(
            f"索引文件过短：{len(raw)} 字节，至少 {HEADER_SIZE} 字节头部"
        )

    header = raw[:HEADER_SIZE]
    payload = raw[HEADER_SIZE:]
    _parse_header(header)
    _magic_b, _version, expected_checksum = struct.unpack(
        "<4sII", header
    )
    actual_checksum = _compute_checksum(payload)
    if actual_checksum != expected_checksum:
        raise CorruptedIndexError(
            f"索引文件校验和不匹配：期望 {expected_checksum:08x}，"
            f"实际 {actual_checksum:08x}（可能磁盘损坏或写入未完成）"
        )

    try:
        state: dict = pickle.loads(payload)
    except Exception as exc:
        raise CorruptedIndexError(f"pickle 解析失败：{exc}") from exc

    if not isinstance(state, dict):
        raise CorruptedIndexError("索引文件 payload 顶层不是 dict")

    try:
        index = _index_from_state(state)
    except CorruptedIndexError:
        raise
    except Exception as exc:
        raise CorruptedIndexError(f"索引重建失败：{exc}") from exc

    # 一致性校验
    if index.dimension() <= 0:
        raise CorruptedIndexError(
            f"索引内部 dimension={index.dimension()} 异常"
        )

    return index


# ---------------------------------------------------------------------------
# 元信息工具（无需加载整个 payload）
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class IndexFileHeader:
    """只读头部 —— 用于索引注册表扫描 / 健康检查。"""

    magic: bytes
    version: int
    checksum: int
    payload_size: int


def read_header(path: "str | Path") -> IndexFileHeader:
    """只读取头部，不反序列化 numpy 数据。

    用于 ``IndexRegistry.list_versions()`` 扫描所有索引文件的元信息。
    """
    in_path = Path(path)
    with open(in_path, "rb") as f:
        header = f.read(HEADER_SIZE)
    if len(header) != HEADER_SIZE:
        raise CorruptedIndexError(
            f"索引文件头部大小异常：{len(header)} 字节"
        )
    magic, version, checksum = struct.unpack("<4sII", header)
    if magic != MAGIC:
        raise CorruptedIndexError(
            f"索引文件 magic 不匹配：{magic!r}"
        )
    size = in_path.stat().st_size
    return IndexFileHeader(
        magic=magic,
        version=version,
        checksum=checksum,
        payload_size=size - HEADER_SIZE,
    )


# numpy 局部导入（避免顶部 import 在缺 numpy 时加载失败）
import numpy as np


__all__ = [
    "MAGIC",
    "CURRENT_VERSION",
    "HEADER_SIZE",
    "CorruptedIndexError",
    "UnsupportedIndexVersionError",
    "IndexFileHeader",
    "save_index",
    "load_index",
    "read_header",
]