"""索引序列化持久化测试 —— magic / version / checksum / round-trip 损坏检测。

源码溯源：对照上游 ``github_ref/hora/src/index/hnsw_idx.rs`` 的
``#[derive(Serialize, Deserialize)]`` 模式，本项目翻译为 pickle +
magic + version + CRC32 checksum。

测试范围
--------

- BruteForceIndex / HNSWIndex round-trip：保存 → 加载 → 检索结果一致
- magic header 损坏 → ``CorruptedIndexError``
- checksum 损坏 → ``CorruptedIndexError``
- pickle payload 损坏 → ``CorruptedIndexError``
- 版本号不兼容 → ``UnsupportedIndexVersionError``
- 短文件 → ``CorruptedIndexError``
- 元信息读取 ``read_header``
- 异常类语义（``CorruptedIndexError`` 不是 ``ValueError``）
- 不同 metric / 维度分别 round-trip 不串
"""

from __future__ import annotations

import struct
import tempfile
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pytest

from src.core.ann_index import ANNIndex
from src.core.bruteforce import BruteForceIndex
from src.core.hnsw import HNSWConfig, HNSWIndex
from src.core.metrics import Metric
from src.core.persistence import (
    CURRENT_VERSION,
    HEADER_SIZE,
    MAGIC,
    CorruptedIndexError,
    IndexFileHeader,
    UnsupportedIndexVersionError,
    load_index,
    read_header,
    save_index,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def tmp_index_path(tmp_path: Path) -> Path:
    """临时索引文件路径（不存在）。"""
    return tmp_path / "indexes" / "test.bin"


@pytest.fixture
def bf_index() -> BruteForceIndex:
    """5 个 4 维向量的 BruteForceIndex（Euclidean）。"""
    idx = BruteForceIndex(dim=4, metric=Metric.EUCLIDEAN)
    vecs = [
        ([0.0, 0.0, 0.0, 0.0], "EXAMPLE_000001"),
        ([1.0, 0.0, 0.0, 0.0], "EXAMPLE_000002"),
        ([0.0, 1.0, 0.0, 0.0], "EXAMPLE_000003"),
        ([2.0, 2.0, 0.0, 0.0], "EXAMPLE_000004"),
        ([0.5, 0.5, 0.5, 0.5], "EXAMPLE_000005"),
    ]
    for v, i in vecs:
        idx.add(v, i)
    idx.build()
    return idx


@pytest.fixture
def hnsw_index() -> HNSWIndex:
    """20 个 8 维向量的 HNSWIndex（小库，便于 round-trip 后查 recall）。"""
    rng = np.random.default_rng(42)
    vecs = rng.random((20, 8), dtype=np.float32)
    idx = HNSWIndex(
        dim=8,
        metric=Metric.EUCLIDEAN,
        config=HNSWConfig(M=4, ef_build=50, ef_search=20, max_level=4, seed=42),
    )
    for i, v in enumerate(vecs):
        idx.add(v, f"EXAMPLE_{i:06d}")
    idx.build()
    return idx


# ---------------------------------------------------------------------------
# Round-trip 测试
# ---------------------------------------------------------------------------


class TestBruteForceRoundTrip:
    """BruteForceIndex → 保存 → 加载 → 行为一致。"""

    def test_basic_round_trip(self, bf_index: BruteForceIndex, tmp_index_path: Path) -> None:
        save_index(bf_index, tmp_index_path)
        loaded = load_index(tmp_index_path)
        assert isinstance(loaded, BruteForceIndex)
        assert loaded.dimension() == 4
        assert loaded.metric == Metric.EUCLIDEAN
        assert loaded.built()
        assert len(loaded) == 5

    def test_search_results_match(self, bf_index: BruteForceIndex, tmp_index_path: Path) -> None:
        query = [0.1, 0.1, 0.1, 0.1]
        expected = bf_index.search(query, k=3)

        save_index(bf_index, tmp_index_path)
        loaded = load_index(tmp_index_path)
        actual = loaded.search(query, k=3)

        assert len(actual) == len(expected)
        for (e_idx, e_dist), (a_idx, a_dist) in zip(expected, actual):
            assert e_idx == a_idx
            assert abs(e_dist - a_dist) < 1e-5

    def test_each_metric_round_trip(self, tmp_index_path: Path) -> None:
        """Euclidean / Cosine / Manhattan / DotProduct 都正确往返。"""
        for metric in [
            Metric.EUCLIDEAN,
            Metric.COSINE,
            Metric.MANHATTAN,
            Metric.DOT_PRODUCT,
        ]:
            idx = BruteForceIndex(dim=3, metric=metric)
            idx.add([1.0, 0.0, 0.0], "EXAMPLE_A")
            idx.add([0.0, 1.0, 0.0], "EXAMPLE_B")
            idx.add([1.0, 1.0, 0.0], "EXAMPLE_C")
            idx.build()

            save_index(idx, tmp_index_path)
            loaded = load_index(tmp_index_path)
            assert loaded.metric == metric
            assert loaded.search([0.5, 0.5, 0.0], k=2) == idx.search(
                [0.5, 0.5, 0.0], k=2
            )


class TestHNSWRoundTrip:
    """HNSWIndex → 保存 → 加载 → 邻居结构与检索一致。"""

    def test_basic_round_trip(self, hnsw_index: HNSWIndex, tmp_index_path: Path) -> None:
        save_index(hnsw_index, tmp_index_path)
        loaded = load_index(tmp_index_path)
        assert isinstance(loaded, HNSWIndex)
        assert loaded.dimension() == 8
        assert loaded._metric == Metric.EUCLIDEAN
        assert loaded.built()
        assert len(loaded) == 20

    def test_config_preserved(self, hnsw_index: HNSWIndex, tmp_index_path: Path) -> None:
        save_index(hnsw_index, tmp_index_path)
        loaded = load_index(tmp_index_path)
        cfg = loaded.config
        assert cfg.M == hnsw_index.config.M
        assert cfg.M0 == hnsw_index.config.M0
        assert cfg.ef_build == hnsw_index.config.ef_build
        assert cfg.ef_search == hnsw_index.config.ef_search
        assert cfg.max_level == hnsw_index.config.max_level

    def test_graph_state_preserved(
        self, hnsw_index: HNSWIndex, tmp_index_path: Path
    ) -> None:
        save_index(hnsw_index, tmp_index_path)
        loaded = load_index(tmp_index_path)
        # _id2level / _id2neighbor / _id2neighbor0 / _root_id / _cur_level
        assert loaded._id2level == hnsw_index._id2level
        assert loaded._root_id == hnsw_index._root_id
        assert loaded._cur_level == hnsw_index._cur_level
        assert len(loaded._id2neighbor) == len(hnsw_index._id2neighbor)
        assert len(loaded._id2neighbor0) == len(hnsw_index._id2neighbor0)
        # 邻居列表元素一致（str）
        for src, dst in zip(hnsw_index._id2neighbor, loaded._id2neighbor):
            assert len(src) == len(dst)
            for lvl_src, lvl_dst in zip(src, dst):
                assert set(lvl_src) == set(lvl_dst)

    def test_search_results_match(
        self, hnsw_index: HNSWIndex, tmp_index_path: Path
    ) -> None:
        rng = np.random.default_rng(7)
        query = rng.random(8, dtype=np.float32)
        expected = hnsw_index.search(query, k=5)

        save_index(hnsw_index, tmp_index_path)
        loaded = load_index(tmp_index_path)
        actual = loaded.search(query, k=5)

        # 距离值精确匹配（同一图结构）
        for (e_idx, e_dist), (a_idx, a_dist) in zip(expected, actual):
            assert e_idx == a_idx
            assert abs(e_dist - a_dist) < 1e-5


# ---------------------------------------------------------------------------
# 损坏检测
# ---------------------------------------------------------------------------


class TestCorruptionDetection:
    """索引文件被破坏时正确报错。"""

    def _make_valid_file(self, idx: BruteForceIndex, path: Path) -> bytes:
        save_index(idx, path)
        return path.read_bytes()

    def test_magic_corruption(
        self, bf_index: BruteForceIndex, tmp_index_path: Path
    ) -> None:
        raw = self._make_valid_file(bf_index, tmp_index_path)
        # 把 magic 改坏
        corrupted = b"BAD!" + raw[4:]
        tmp_index_path.write_bytes(corrupted)
        with pytest.raises(CorruptedIndexError, match="magic"):
            load_index(tmp_index_path)

    def test_checksum_corruption(
        self, bf_index: BruteForceIndex, tmp_index_path: Path
    ) -> None:
        raw = self._make_valid_file(bf_index, tmp_index_path)
        # 把 checksum 改坏（第 8–11 字节）
        corrupted = bytearray(raw)
        corrupted[9] ^= 0xFF
        tmp_index_path.write_bytes(bytes(corrupted))
        with pytest.raises(CorruptedIndexError, match="校验和"):
            load_index(tmp_index_path)

    def test_pickle_corruption(
        self, bf_index: BruteForceIndex, tmp_index_path: Path
    ) -> None:
        raw = self._make_valid_file(bf_index, tmp_index_path)
        # payload 中部改坏（保留 header）
        corrupted = bytearray(raw)
        # header 12 字节后，篡改 payload 第 4 字节
        corrupted[HEADER_SIZE + 4] ^= 0xFF
        tmp_index_path.write_bytes(bytes(corrupted))
        with pytest.raises(CorruptedIndexError, match="校验和|pickle"):
            load_index(tmp_index_path)

    def test_short_file_raises(self, bf_index: BruteForceIndex, tmp_index_path: Path) -> None:
        save_index(bf_index, tmp_index_path)
        # 截断到 5 字节（不够 header）
        tmp_index_path.write_bytes(b"abcde")
        with pytest.raises(CorruptedIndexError, match="过短"):
            load_index(tmp_index_path)

    def test_truncated_payload_raises(
        self, bf_index: BruteForceIndex, tmp_index_path: Path
    ) -> None:
        save_index(bf_index, tmp_index_path)
        # 截断到 100 字节（header 完整但 payload 不完整）
        raw = tmp_index_path.read_bytes()
        if len(raw) > 100:
            tmp_index_path.write_bytes(raw[:100])
        with pytest.raises(CorruptedIndexError):
            load_index(tmp_index_path)

    def test_file_not_found(self, tmp_index_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_index(tmp_index_path)


class TestVersionMismatch:
    """版本号不兼容时拒绝加载。"""

    def test_unsupported_version(
        self, bf_index: BruteForceIndex, tmp_index_path: Path
    ) -> None:
        save_index(bf_index, tmp_index_path)
        raw = bytearray(tmp_index_path.read_bytes())
        # 把 version 改为 999（超 SUPPORTED_MAX_VERSION）
        struct.pack_into("<I", raw, 4, 999)
        tmp_index_path.write_bytes(bytes(raw))
        with pytest.raises(UnsupportedIndexVersionError, match="版本"):
            load_index(tmp_index_path)

    def test_too_old_version(
        self, bf_index: BruteForceIndex, tmp_index_path: Path
    ) -> None:
        save_index(bf_index, tmp_index_path)
        raw = bytearray(tmp_index_path.read_bytes())
        # 把 version 改为 0（低于 SUPPORTED_MIN_VERSION）
        struct.pack_into("<I", raw, 4, 0)
        tmp_index_path.write_bytes(bytes(raw))
        with pytest.raises(UnsupportedIndexVersionError):
            load_index(tmp_index_path)


# ---------------------------------------------------------------------------
# 元信息读取
# ---------------------------------------------------------------------------


class TestReadHeader:
    """只读取头部信息，不反序列化 numpy。"""

    def test_read_header_basic(
        self, bf_index: BruteForceIndex, tmp_index_path: Path
    ) -> None:
        save_index(bf_index, tmp_index_path)
        hdr = read_header(tmp_index_path)
        assert isinstance(hdr, IndexFileHeader)
        assert hdr.magic == MAGIC
        assert hdr.version == CURRENT_VERSION
        assert hdr.payload_size > 0

    def test_read_header_corrupted_magic(
        self, bf_index: BruteForceIndex, tmp_index_path: Path
    ) -> None:
        save_index(bf_index, tmp_index_path)
        raw = bytearray(tmp_index_path.read_bytes())
        raw[0:4] = b"XXXX"
        tmp_index_path.write_bytes(bytes(raw))
        with pytest.raises(CorruptedIndexError):
            read_header(tmp_index_path)


# ---------------------------------------------------------------------------
# 异常语义
# ---------------------------------------------------------------------------


class TestExceptionSemantics:
    """异常类的继承 / 语义正确。"""

    def test_corrupted_index_error_is_exception(self) -> None:
        # 不是 ValueError（避免 REST 层误映射为 400）
        assert issubclass(CorruptedIndexError, Exception)
        assert not issubclass(CorruptedIndexError, ValueError)

    def test_unsupported_version_is_exception(self) -> None:
        assert issubclass(UnsupportedIndexVersionError, Exception)


# ---------------------------------------------------------------------------
# 边界与错误处理
# ---------------------------------------------------------------------------


class TestErrorHandling:
    """写入 / 加载流程中的边界处理。"""

    def test_unsupported_index_type_rejected(self, tmp_index_path: Path) -> None:
        """非 BruteForce / HNSW 的 ANNIndex 子类拒绝持久化。"""

        class _ForeignIndex(ANNIndex):
            def __init__(self) -> None:
                self._dim = 2
                self._built = True

            def build(self) -> None:
                pass

            def add(self, vec, idx) -> None:
                pass

            def search(self, query, k):
                return []

            def built(self) -> bool:
                return True

            def dimension(self) -> int:
                return self._dim

            def name(self) -> str:
                return "Foreign"

        with pytest.raises(TypeError, match="不支持的索引类型"):
            save_index(_ForeignIndex(), tmp_index_path)

    def test_empty_index_round_trip(self, tmp_index_path: Path) -> None:
        """空库 round-trip：load 后仍然可搜索（返回 []）。"""
        empty = BruteForceIndex(dim=3, metric=Metric.EUCLIDEAN)
        empty.build()
        save_index(empty, tmp_index_path)
        loaded = load_index(tmp_index_path)
        assert len(loaded) == 0
        assert loaded.search([0.0, 0.0, 0.0], k=5) == []

    def test_parent_directory_created(self, tmp_path: Path) -> None:
        """父目录不存在时自动创建。"""
        path = tmp_path / "a" / "b" / "c" / "idx.bin"
        idx = BruteForceIndex(dim=2, metric=Metric.EUCLIDEAN)
        idx.add([0.0, 0.0], "EXAMPLE_X")
        idx.build()
        save_index(idx, path)
        assert path.exists()
        loaded = load_index(path)
        assert len(loaded) == 1

    def test_overwrite_existing_file(self, bf_index: BruteForceIndex, tmp_index_path: Path) -> None:
        """覆盖写：先写一个 2 点的索引，再写 5 点的，load 后是 5 点。"""
        small = BruteForceIndex(dim=4, metric=Metric.EUCLIDEAN)
        small.add([0.0, 0.0, 0.0, 0.0], "EXAMPLE_OLD1")
        small.add([1.0, 0.0, 0.0, 0.0], "EXAMPLE_OLD2")
        small.build()
        save_index(small, tmp_index_path)

        save_index(bf_index, tmp_index_path)  # 覆盖
        loaded = load_index(tmp_index_path)
        assert len(loaded) == 5
        assert "EXAMPLE_000001" in loaded._idx
        assert "EXAMPLE_OLD1" not in loaded._idx


# ---------------------------------------------------------------------------
# BruteForce 矩阵 dtype / 完整性
# ---------------------------------------------------------------------------


class TestMatrixIntegrity:
    """BruteForceIndex round-trip 后矩阵 dtype 与数据完整性。"""

    def test_matrix_dtype_is_float32(
        self, bf_index: BruteForceIndex, tmp_index_path: Path
    ) -> None:
        save_index(bf_index, tmp_index_path)
        loaded = load_index(tmp_index_path)
        assert loaded._matrix.dtype == np.float32
        assert loaded._matrix.shape == (5, 4)

    def test_matrix_data_preserved(
        self, bf_index: BruteForceIndex, tmp_index_path: Path
    ) -> None:
        save_index(bf_index, tmp_index_path)
        loaded = load_index(tmp_index_path)
        np.testing.assert_allclose(
            loaded._matrix,
            np.array(
                [
                    [0.0, 0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [2.0, 2.0, 0.0, 0.0],
                    [0.5, 0.5, 0.5, 0.5],
                ],
                dtype=np.float32,
            ),
            atol=1e-6,
        )


# ---------------------------------------------------------------------------
# 不同维度分别 round-trip 不串
# ---------------------------------------------------------------------------


class TestDimensionIsolation:
    """不同维度索引分别 round-trip，索引状态不互相污染。"""

    def test_two_dimensions_isolated(self, tmp_index_path: Path) -> None:
        a = BruteForceIndex(dim=3, metric=Metric.EUCLIDEAN)
        a.add([1.0, 2.0, 3.0], "EXAMPLE_A")
        a.build()
        save_index(a, tmp_index_path)

        b = BruteForceIndex(dim=5, metric=Metric.EUCLIDEAN)
        b.add([4.0, 5.0, 6.0, 7.0, 8.0], "EXAMPLE_B")
        b.build()
        save_index(b, tmp_index_path)

        loaded = load_index(tmp_index_path)
        assert loaded.dimension() == 5
        assert len(loaded) == 1
        assert loaded._idx[0] == "EXAMPLE_B"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))