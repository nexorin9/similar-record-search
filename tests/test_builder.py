"""索引构建器测试 —— CSV 端到端 + 损坏自动重建。

覆盖范围（对应 task 11）：

- :class:`src.ingest.reader.read_csv_records`：风格 A（JSON 字段）/ 风格 B
  （扁平字段）/ 必填字段缺失报错
- :class:`src.ingest.builder.IndexBuilder`：端到端 CSV → 索引 → 反序列化
  → 检索一致
- :class:`src.ingest.refresh.IndexRefresher`：损坏检测 / 自动重建
- BruteForceIndex 与 HNSWIndex 都能通过 builder 构建
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from src.core.bruteforce import BruteForceIndex
from src.core.hnsw import HNSWIndex
from src.core.metrics import Metric
from src.core.persistence import MAGIC, load_index
from src.features.normalize import StandardScaler
from src.ingest.builder import (
    BuiltIndex,
    BuilderConfig,
    IndexBuilder,
    index_paths,
)
from src.ingest.reader import (
    FieldMappingError,
    MissingValueError,
    read_csv_records,
)
from src.ingest.refresh import (
    IndexRefresher,
    RefreshFailedError,
)


# ---------------------------------------------------------------------------
# CSV reader 测试
# ---------------------------------------------------------------------------


@pytest.fixture
def json_style_csv(tmp_path: Path) -> Path:
    """风格 A：``labs_json`` / ``medications_json``。"""
    p = tmp_path / "records_a.csv"
    rows = [
        {
            "patient_id": "EXAMPLE_000001",
            "discharge_date": "2024-03-15",
            "primary_diagnosis": "I10",
            "other_diagnoses": "E11.9;J18.9",
            "age": "65",
            "gender": "M",
            "labs_json": json.dumps(
                {"lab_wbc": 7.2, "lab_hgb": 130.0, "lab_glu": 5.8},
                ensure_ascii=False,
            ),
            "medications_json": json.dumps(["A10BA02", "C09AA02"]),
        },
        {
            "patient_id": "EXAMPLE_000002",
            "discharge_date": "2024-04-01",
            "primary_diagnosis": "J18",
            "other_diagnoses": "",
            "age": "70",
            "gender": "F",
            "labs_json": json.dumps({}, ensure_ascii=False),
            "medications_json": json.dumps([], ensure_ascii=False),
        },
    ]
    with p.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "patient_id",
                "discharge_date",
                "primary_diagnosis",
                "other_diagnoses",
                "age",
                "gender",
                "labs_json",
                "medications_json",
            ],
        )
        w.writeheader()
        w.writerows(rows)
    return p


@pytest.fixture
def flat_style_csv(tmp_path: Path) -> Path:
    """风格 B：``lab_*`` 独立列 + ``medications`` ``;`` 分隔。"""
    p = tmp_path / "records_b.csv"
    rows = [
        {
            "patient_id": "EXAMPLE_000010",
            "discharge_date": "2024-03-15",
            "primary_diagnosis": "I10",
            "other_diagnoses": "J18",
            "age": "55",
            "gender": "M",
            "lab_wbc": "7.0",
            "lab_hgb": "135.0",
            "lab_glu": "5.5",
            "lab_crea": "80.0",
            "lab_plt": "230.0",
            "lab_rbc": "4.5",
            "lab_lymph_pct": "30.0",
            "lab_neut_pct": "60.0",
            "medications": "A10BA02;C09AA02",
        },
    ]
    with p.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "patient_id",
                "discharge_date",
                "primary_diagnosis",
                "other_diagnoses",
                "age",
                "gender",
                "lab_wbc",
                "lab_hgb",
                "lab_glu",
                "lab_crea",
                "lab_plt",
                "lab_rbc",
                "lab_lymph_pct",
                "lab_neut_pct",
                "medications",
            ],
        )
        w.writeheader()
        w.writerows(rows)
    return p


class TestReadCsvRecords:
    """``read_csv_records`` 双风格兼容。"""

    def test_json_style(self, json_style_csv: Path) -> None:
        records = read_csv_records(json_style_csv)
        assert len(records) == 2
        assert records[0]["patient_id"] == "EXAMPLE_000001"
        assert records[0]["age"] == "65"  # 字符串原样返回；encoder 端转 int
        assert records[0]["labs"]["lab_wbc"] == 7.2
        assert records[0]["medications"] == ["A10BA02", "C09AA02"]
        # 第二条 labs 为空字典 / meds 为空 list
        assert records[1]["labs"] == {}
        assert records[1]["medications"] == []

    def test_flat_style(self, flat_style_csv: Path) -> None:
        records = read_csv_records(flat_style_csv)
        assert len(records) == 1
        rec = records[0]
        assert rec["patient_id"] == "EXAMPLE_000010"
        # 扁平字段聚合到 labs dict
        assert rec["labs"]["lab_wbc"] == 7.0
        assert rec["labs"]["lab_hgb"] == 135.0
        assert rec["labs"]["lab_neut_pct"] == 60.0
        # medications 按 ; 分隔
        assert rec["medications"] == ["A10BA02", "C09AA02"]

    def test_missing_required_field(self, tmp_path: Path) -> None:
        """缺必填字段（patient_id 空）→ 抛 MissingValueError。"""
        p = tmp_path / "bad.csv"
        with p.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(
                f,
                fieldnames=[
                    "patient_id",
                    "discharge_date",
                    "primary_diagnosis",
                    "other_diagnoses",
                    "age",
                    "gender",
                    "labs_json",
                    "medications_json",
                ],
            )
            w.writeheader()
            w.writerow(
                {
                    "patient_id": "",  # 缺
                    "discharge_date": "2024-03-15",
                    "primary_diagnosis": "I10",
                    "other_diagnoses": "",
                    "age": "65",
                    "gender": "M",
                    "labs_json": "{}",
                    "medications_json": "[]",
                }
            )
        with pytest.raises(MissingValueError, match="patient_id"):
            read_csv_records(p)

    def test_unknown_style_raises(self, tmp_path: Path) -> None:
        """没有 labs_json 也没有 lab_* → FieldMappingError。"""
        p = tmp_path / "unknown.csv"
        with p.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["patient_id", "age"])
            w.writeheader()
            w.writerow({"patient_id": "X", "age": "30"})
        with pytest.raises(FieldMappingError, match="无法识别"):
            read_csv_records(p)


# ---------------------------------------------------------------------------
# IndexBuilder 端到端
# ---------------------------------------------------------------------------


@pytest.fixture
def small_sample_csv(tmp_path: Path) -> Path:
    """50 条小样例，足够触发 HNSW 多层。"""
    from scripts.generate_sample import generate

    out = tmp_path / "sample.csv"
    generate(out, n=50, seed=42)
    return out


class TestIndexBuilder:
    """端到端：reader → builder → 索引 → 检索一致。"""

    def test_bruteforce_round_trip(self, tmp_path: Path, small_sample_csv: Path) -> None:
        builder = IndexBuilder(
            name="test_bf",
            base_dir=tmp_path / "idx",
            config=BuilderConfig(metric=Metric.EUCLIDEAN, index_type="bruteforce"),
        )
        built = builder.build(small_sample_csv)
        assert isinstance(built, BuiltIndex)
        assert isinstance(built.index, BruteForceIndex)
        assert built.n_records_input == 50
        assert built.n_patients_aggregated == 50
        assert built.index_path.exists()
        assert built.scaler_path.exists()
        assert built.feature_dim == 51
        assert built.mask_dim == 8

        # 加载回索引 + scaler → 检索一致
        loaded_idx = load_index(built.index_path)
        loaded_scaler = StandardScaler.load(built.scaler_path)
        assert loaded_idx.dimension() == built.index.dimension()

        # 用同一条 query 检索
        rng = np.random.default_rng(7)
        q = rng.random(built.feature_dim + built.mask_dim, dtype=np.float32)
        q_scaled = loaded_scaler.transform(
            q[: built.feature_dim].reshape(1, -1)
        ).reshape(-1)
        q_scaled = np.concatenate([q_scaled, q[built.feature_dim :]])
        results_loaded = loaded_idx.search(q_scaled, k=5)
        # 不抛错 + 返回 5 条 + idx 都是原库病案号
        assert len(results_loaded) == 5
        for pid, _dist in results_loaded:
            assert pid.startswith("EXAMPLE_")

    def test_hnsw_round_trip(self, tmp_path: Path, small_sample_csv: Path) -> None:
        builder = IndexBuilder(
            name="test_hnsw",
            base_dir=tmp_path / "idx",
            config=BuilderConfig(metric=Metric.EUCLIDEAN, index_type="hnsw"),
        )
        built = builder.build(small_sample_csv)
        assert isinstance(built.index, HNSWIndex)
        assert built.n_records_input == 50

        # 加载 + 检索
        loaded_idx = load_index(built.index_path)
        rng = np.random.default_rng(7)
        q = rng.random(built.feature_dim + built.mask_dim, dtype=np.float32)
        loaded_scaler = StandardScaler.load(built.scaler_path)
        q_scaled = loaded_scaler.transform(
            q[: built.feature_dim].reshape(1, -1)
        ).reshape(-1)
        q_scaled = np.concatenate([q_scaled, q[built.feature_dim :]])
        results = loaded_idx.search(q_scaled, k=5)
        assert len(results) == 5

    def test_metric_cosine(self, tmp_path: Path, small_sample_csv: Path) -> None:
        """Cosine 距离同样可建库。"""
        builder = IndexBuilder(
            name="test_cos",
            base_dir=tmp_path / "idx",
            config=BuilderConfig(metric=Metric.COSINE, index_type="bruteforce"),
        )
        built = builder.build(small_sample_csv)
        assert built.index.metric == Metric.COSINE

    def test_aggregate_same_patient(self, tmp_path: Path) -> None:
        """同人多住院 → 聚合到 1 条。"""
        p = tmp_path / "dup.csv"
        rows = []
        for i, d in enumerate(["2024-01-01", "2024-03-01", "2024-06-01"]):
            rows.append(
                {
                    "patient_id": "DUP_001",
                    "discharge_date": d,
                    "primary_diagnosis": "I10",
                    "other_diagnoses": "",
                    "age": str(60 + i),
                    "gender": "M",
                    "labs_json": "{}",
                    "medications_json": "[]",
                }
            )
        with p.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(
                f,
                fieldnames=[
                    "patient_id",
                    "discharge_date",
                    "primary_diagnosis",
                    "other_diagnoses",
                    "age",
                    "gender",
                    "labs_json",
                    "medications_json",
                ],
            )
            w.writeheader()
            w.writerows(rows)
        builder = IndexBuilder(
            name="dup",
            base_dir=tmp_path / "idx",
            config=BuilderConfig(index_type="bruteforce"),
        )
        built = builder.build(p)
        assert built.n_records_input == 3
        assert built.n_patients_aggregated == 1
        assert len(built.index) == 1

    def test_empty_records_raises(self, tmp_path: Path) -> None:
        """reader 返回空列表 → builder 抛错。"""
        p = tmp_path / "empty.csv"
        with p.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(
                f,
                fieldnames=[
                    "patient_id",
                    "discharge_date",
                    "primary_diagnosis",
                    "other_diagnoses",
                    "age",
                    "gender",
                    "labs_json",
                    "medications_json",
                ],
            )
            w.writeheader()
        builder = IndexBuilder(
            name="empty",
            base_dir=tmp_path / "idx",
        )
        with pytest.raises(ValueError, match="0 条"):
            builder.build(p)

    def test_invalid_index_type_raises(self, tmp_path: Path) -> None:
        """未知 index_type → 抛错。"""
        builder = IndexBuilder(
            name="bad_type",
            base_dir=tmp_path / "idx",
            config=BuilderConfig(index_type="bogus"),  # type: ignore[arg-type]
        )
        with pytest.raises(ValueError, match="未知 index_type"):
            builder.build([])

    def test_records_iterable_input(self, tmp_path: Path) -> None:
        """records 直接传入 dict 可迭代对象，跳过 reader。"""
        records = [
            {
                "patient_id": f"EXAMPLE_{i:06d}",
                "discharge_date": "2024-03-15",
                "primary_diagnosis": "I10",
                "other_diagnoses": "",
                "age": 60 + i,
                "gender": "M" if i % 2 == 0 else "F",
                "labs": {},
                "medications": [],
            }
            for i in range(10)
        ]
        builder = IndexBuilder(
            name="iterable",
            base_dir=tmp_path / "idx",
            config=BuilderConfig(index_type="bruteforce"),
        )
        built = builder.build(records)
        assert built.n_records_input == 10
        assert built.n_patients_aggregated == 10

    def test_index_paths_helper(self, tmp_path: Path) -> None:
        """``index_paths`` 正确拼接文件名。"""
        idx_p, sc_p = index_paths("demo", tmp_path)
        assert idx_p.name == "demo.bin"
        assert sc_p.name == "demo_norm.json"
        assert idx_p.parent.exists()


# ---------------------------------------------------------------------------
# IndexRefresher 损坏检测 + 自动重建
# ---------------------------------------------------------------------------


class TestIndexRefresher:
    """损坏检测 + 重建。"""

    def test_load_or_rebuild_when_missing(
        self, tmp_path: Path, small_sample_csv: Path
    ) -> None:
        events: list[tuple[str, str]] = []

        def _on(ev) -> None:
            events.append((ev.kind, ev.detail))

        ref = IndexRefresher(
            name="refresh_test",
            base_dir=tmp_path / "idx",
            on_event=_on,
        )
        assert not ref.exists()
        index, scaler = ref.load_or_rebuild(small_sample_csv)
        assert isinstance(index, HNSWIndex)
        assert scaler.fitted
        assert ref.exists()
        # 应有 rebuilt 事件
        assert any(kind == "rebuilt" for kind, _ in events)

    def test_load_or_rebuild_when_corrupted(
        self,
        tmp_path: Path,
        small_sample_csv: Path,
    ) -> None:
        # 1) 先正常构建
        ref = IndexRefresher(name="corrupt_test", base_dir=tmp_path / "idx")
        built = ref.rebuild(small_sample_csv)
        assert built.index_path.exists()

        # 2) 把 magic 改坏
        idx_p = built.index_path
        raw = bytearray(idx_p.read_bytes())
        raw[0:4] = b"XXXX"  # 改 magic
        idx_p.write_bytes(bytes(raw))

        # 3) load_or_rebuild → 检测为损坏 → 自动重建
        events: list[tuple[str, str]] = []

        def _on(ev) -> None:
            events.append((ev.kind, ev.detail))

        ref2 = IndexRefresher(
            name="corrupt_test",
            base_dir=tmp_path / "idx",
            on_event=_on,
        )
        index, scaler = ref2.load_or_rebuild(small_sample_csv)
        assert isinstance(index, HNSWIndex)
        assert scaler.fitted
        assert any(kind == "rebuilt" for kind, _ in events)

    def test_load_or_rebuild_when_source_fails(self, tmp_path: Path) -> None:
        """索引缺失 + source 不可用 → RefreshFailedError。"""
        ref = IndexRefresher(name="no_source", base_dir=tmp_path / "idx")
        with pytest.raises(RefreshFailedError):
            ref.load_or_rebuild(tmp_path / "does_not_exist.csv")

    def test_check_health_reports_corruption(
        self, tmp_path: Path, small_sample_csv: Path
    ) -> None:
        ref = IndexRefresher(name="health", base_dir=tmp_path / "idx")
        ref.rebuild(small_sample_csv)
        # 损坏 magic
        idx_p, _ = ref.paths()
        raw = bytearray(idx_p.read_bytes())
        raw[0:4] = b"BAD!"
        idx_p.write_bytes(bytes(raw))

        healthy, msg = ref.check_health()
        assert not healthy
        assert msg is not None
        assert "magic" in msg or "索引" in msg

    def test_probe_index_returns_header(
        self, tmp_path: Path, small_sample_csv: Path
    ) -> None:
        ref = IndexRefresher(name="probe", base_dir=tmp_path / "idx")
        ref.rebuild(small_sample_csv)
        hdr = ref.probe_index()
        assert hdr is not None
        assert hdr.magic == MAGIC

    def test_probe_index_returns_none_on_missing(self, tmp_path: Path) -> None:
        ref = IndexRefresher(name="missing", base_dir=tmp_path / "idx")
        assert ref.probe_index() is None


if __name__ == "__main__":
    import sys
    raise SystemExit(pytest.main([__file__, "-v"]))