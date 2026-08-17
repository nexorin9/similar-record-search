"""检索结果 CSV 导出测试 —— REST + CLI + cache。

覆盖维度（与 task 26 spec.md 一致）
---------------------------------

1. CSV **头顺序**严格 = ``rank, patient_id, primary_diagnosis, other_diagnoses,
   age, gender, discharge_date, distance, similarity_pct``
2. **UTF-8 with BOM**（``\\xef\\xbb\\xbf``）—— Excel 直接打开不乱码
3. **空结果** → 200 + 仅表头（不抛 500）
4. **多诊断** ``;`` 在字段内安全保留（CSV 列分隔符为 ``,``）
5. **距离排序稳定** —— hits 按 rank 升序写出
6. **query_id 不存在 / 已过期** → 404
7. **format=json** 等非法 format → 400
8. **CLI export** 子命令：从 cache 读 + 写 CSV + 退出码 0
9. **CLI export 缺失 query_id** → 退出码 3（``EXIT_INDEX_MISSING``）
10. **QueryCache** TTL 过期 → lazy 清理 + miss
11. **round-trip**：POST /search 拿 query_id → GET /search/{qid}/export CSV
    与 POST /search hits 字段一致
"""

from __future__ import annotations

import csv
import io
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.api.query_cache import (
    CachedHit,
    QueryCache,
    QueryCacheError,
    QueryCacheMissError,
    DEFAULT_TTL_SECONDS,
)
from src.api.routes_export import CSV_HEADER
from src.api.routes_index import router as index_router
from src.api.routes_search import router as search_router
from src.api.state import AppState
from src.core.bruteforce import BruteForceIndex
from src.core.metrics import Metric
from src.features.encoder import RecordEncoder
from src.features.normalize import StandardScaler
from src.ingest.metadata import MetadataStore


PROJECT_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def tmp_cache_dir(tmp_path):
    """隔离的 query cache 目录（每个 test 一个）。"""
    d = tmp_path / "query_cache"
    d.mkdir(parents=True, exist_ok=True)
    return d


@pytest.fixture
def tmp_index_dir(tmp_path):
    """隔离的索引目录 + 已构造的 BruteForceIndex（带 metadata）。"""
    d = tmp_path / "data" / "index"
    d.mkdir(parents=True, exist_ok=True)

    # 3 条样例病历（含 ; 多诊断）
    records = [
        {
            "patient_id": "EXAMPLE_A001",
            "discharge_date": "2024-01-15",
            "primary_diagnosis": "I10",
            "other_diagnoses": "E11.9;I25.1",
            "age": 65,
            "gender": "M",
            "labs": {"lab_wbc": 7.0, "lab_hgb": 140.0},
            "medications": ["C09AA02"],
        },
        {
            "patient_id": "EXAMPLE_A002",
            "discharge_date": "2024-02-20",
            "primary_diagnosis": "J18.9",
            "other_diagnoses": "I10",
            "age": 72,
            "gender": "F",
            "labs": {"lab_wbc": 12.0, "lab_hgb": 120.0},
            "medications": ["J01CA04"],
        },
        {
            "patient_id": "EXAMPLE_A003",
            "discharge_date": "2024-03-10",
            "primary_diagnosis": "K80.0",
            "other_diagnoses": "",
            "age": 45,
            "gender": "M",
            "labs": {"lab_wbc": 5.5, "lab_hgb": 150.0},
            "medications": ["A02BC01"],
        },
    ]

    # 建索引
    encoder = RecordEncoder()
    aggregated = RecordEncoder.aggregate_by_patient(records)
    idx_list, mat = encoder.encode_records(aggregated)
    feat = mat[:, : encoder.feature_dim]
    mask = mat[:, encoder.feature_dim :]
    scaler = StandardScaler(feature_names=None)
    feat_z = scaler.fit_transform(feat)
    vec_z = encoder.recombine(feat_z, mask)

    name = "default"
    idx_path = d / f"{name}.bin"
    sc_path = d / f"{name}_norm.json"
    idx = BruteForceIndex(dim=vec_z.shape[1], metric=Metric.EUCLIDEAN)
    idx.madd(vec_z, idx_list)
    idx.build()

    from src.core.persistence import save_index

    save_index(idx, idx_path)
    scaler.save(sc_path)

    # 写 metadata sidecar
    MetadataStore(name=name, base_dir=d).save(records)

    return d


def _build_query_body(
    primary_diagnosis: str = "I10",
    other_diagnoses: str = "",
    age: int = 65,
    gender: str = "M",
    discharge_date: str = "2024-01-15",
    k: int = 3,
) -> dict:
    return {
        "primary_diagnosis": primary_diagnosis,
        "other_diagnoses": other_diagnoses,
        "age": age,
        "gender": gender,
        "discharge_date": discharge_date,
        "labs": {"lab_wbc": 7.0, "lab_hgb": 140.0},
        "medications": ["C09AA02"],
        "k": k,
    }


def _make_test_app(tmp_index_dir, tmp_cache_dir) -> FastAPI:
    """手工装配 FastAPI（不走 lifespan，避免冷启动依赖）。"""
    from src.api.routes_export import router as export_router

    app = FastAPI()
    state = AppState()
    # 直接加载 metadata（模拟 lifespan）
    meta = MetadataStore(name="default", base_dir=tmp_index_dir).load()
    state.metadata = meta
    app.state.app_state = state
    app.state.query_cache = QueryCache(base_dir=str(tmp_cache_dir))
    app.include_router(search_router)
    app.include_router(index_router)
    app.include_router(export_router)
    return app


@pytest.fixture
def client(tmp_index_dir, tmp_cache_dir):
    """FastAPI TestClient（隔离索引 + cache 目录）。"""
    app = _make_test_app(tmp_index_dir, tmp_cache_dir)
    return TestClient(app)


# ---------------------------------------------------------------------------
# (1) QueryCache 单元测试
# ---------------------------------------------------------------------------


class TestQueryCacheUnit:
    """QueryCache 单测：put / get / TTL / miss / 安全。"""

    def test_put_and_get_roundtrip(self, tmp_cache_dir):
        cache = QueryCache(base_dir=str(tmp_cache_dir))
        hits = [
            CachedHit(
                rank=1,
                patient_id="EXAMPLE_X",
                distance=0.5,
                similarity_pct=75.0,
                primary_diagnosis="I10",
                other_diagnoses="E11.9",
                age=60,
                gender="M",
                discharge_date="2024-01-01",
            )
        ]
        cq = cache.put(
            hits=hits,
            index_name="default",
            k=1,
            metric="Euclidean",
            query_summary="pid=__QUERY__ age=60",
        )
        assert len(cq.query_id) == 32  # UUID4 hex
        cached = cache.get(cq.query_id)
        assert cached.query_id == cq.query_id
        assert len(cached.hits) == 1
        h = cached.hits[0]
        assert h.patient_id == "EXAMPLE_X"
        assert h.primary_diagnosis == "I10"
        assert h.other_diagnoses == "E11.9"
        assert h.age == 60
        assert h.gender == "M"
        assert h.discharge_date == "2024-01-01"

    def test_get_missing_raises(self, tmp_cache_dir):
        cache = QueryCache(base_dir=str(tmp_cache_dir))
        with pytest.raises(QueryCacheMissError):
            cache.get("deadbeef" * 4)

    def test_ttl_expiry_raises_and_deletes(self, tmp_cache_dir):
        """过期 → QueryCacheMissError 且落盘文件被 lazy 删除。"""
        cache = QueryCache(base_dir=str(tmp_cache_dir))
        # 用一个过去的时间戳写
        past = datetime.now(timezone.utc) - timedelta(seconds=7200)
        hits = [CachedHit(rank=1, patient_id="X", distance=0.1, similarity_pct=99.0)]
        cq = cache.put(
            hits=hits,
            index_name="default",
            k=1,
            metric="Euclidean",
            ttl_seconds=3600,
            now=past,  # 创建时间在过去 → 立即过期
        )
        qid = cq.query_id
        # 文件存在
        path = tmp_cache_dir / f"{qid}.json"
        assert path.exists()
        # 读取应抛 miss + lazy 清理
        with pytest.raises(QueryCacheMissError):
            cache.get(qid)
        assert not path.exists()

    def test_put_with_dict_hits(self, tmp_cache_dir):
        """``hits`` 接受 dict 列表（不强制 CachedHit）。"""
        cache = QueryCache(base_dir=str(tmp_cache_dir))
        cq = cache.put(
            hits=[
                {
                    "rank": 1,
                    "patient_id": "A",
                    "distance": 0.3,
                    "similarity_pct": 80.0,
                    "primary_diagnosis": "I10",
                }
            ],
            index_name="default",
            k=1,
            metric="Euclidean",
        )
        cached = cache.get(cq.query_id)
        assert cached.hits[0].patient_id == "A"
        assert cached.hits[0].primary_diagnosis == "I10"
        assert cached.hits[0].other_diagnoses == ""

    def test_path_traversal_rejected(self, tmp_cache_dir):
        """防御路径穿越：query_id 含 ``..`` / ``/`` 抛 ValueError。"""
        cache = QueryCache(base_dir=str(tmp_cache_dir))
        with pytest.raises(ValueError):
            cache.get("../etc/passwd")
        with pytest.raises(ValueError):
            cache.get("foo/bar")

    def test_delete(self, tmp_cache_dir):
        cache = QueryCache(base_dir=str(tmp_cache_dir))
        cq = cache.put(
            hits=[],
            index_name="default",
            k=0,
            metric="Euclidean",
        )
        assert cache.delete(cq.query_id) is True
        assert cache.delete(cq.query_id) is False  # idempotent


# ---------------------------------------------------------------------------
# (2) REST 集成：POST /search → GET /search/{qid}/export
# ---------------------------------------------------------------------------


class TestRestExport:
    """REST /search + /search/{qid}/export 端到端。"""

    def _post_search(self, client, body: dict):
        return client.post("/search", json=body)

    def test_roundtrip_search_to_export(self, client, tmp_index_dir, tmp_cache_dir):
        """POST /search 拿 query_id → GET export CSV → 校验字段一致。"""
        # attach index to state（绕开 lifespan）
        from fastapi.testclient import TestClient
        from src.core.persistence import load_index
        from src.features.normalize import StandardScaler

        state = client.app.state.app_state
        idx = load_index(tmp_index_dir / "default.bin")
        scaler = StandardScaler.load(tmp_index_dir / "default_norm.json")
        state.attach(
            index=idx,
            scaler=scaler,
            name="default",
            index_path=tmp_index_dir / "default.bin",
            scaler_path=tmp_index_dir / "default_norm.json",
            metric="Euclidean",
            metadata=state.metadata,
        )

        resp = self._post_search(client, _build_query_body())
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert "query_id" in data and len(data["query_id"]) == 32

        # 导出 CSV
        exp = client.get(f"/search/{data['query_id']}/export?format=csv")
        assert exp.status_code == 200
        body = exp.content
        # BOM
        assert body.startswith(b"\xef\xbb\xbf")
        # 解析
        text = body.decode("utf-8-sig")
        reader = csv.DictReader(io.StringIO(text))
        rows = list(reader)
        # 至少 1 行（最多 k=3）
        assert 1 <= len(rows) <= 3
        # 头顺序
        assert reader.fieldnames == CSV_HEADER
        # 列名严格一致
        for h in CSV_HEADER:
            assert h in rows[0]
        # rank 升序
        ranks = [int(r["rank"]) for r in rows]
        assert ranks == sorted(ranks)

    def test_csv_header_order(self, client, tmp_index_dir):
        """表头顺序严格 = CSV_HEADER（与 spec.md / README 一致）。"""
        from src.core.persistence import load_index
        from src.features.normalize import StandardScaler

        state = client.app.state.app_state
        idx = load_index(tmp_index_dir / "default.bin")
        scaler = StandardScaler.load(tmp_index_dir / "default_norm.json")
        state.attach(
            index=idx,
            scaler=scaler,
            name="default",
            index_path=tmp_index_dir / "default.bin",
            scaler_path=tmp_index_dir / "default_norm.json",
            metric="Euclidean",
            metadata=state.metadata,
        )
        resp = client.post("/search", json=_build_query_body())
        assert resp.status_code == 200
        qid = resp.json()["query_id"]

        exp = client.get(f"/search/{qid}/export?format=csv")
        assert exp.status_code == 200
        text = exp.content.decode("utf-8-sig")
        first_line = text.splitlines()[0]
        expected = ",".join(CSV_HEADER)
        assert first_line == expected

    def test_utf8_bom(self, client, tmp_index_dir):
        """BOM 必须在响应首部 3 字节（utf-8-sig）。"""
        from src.core.persistence import load_index
        from src.features.normalize import StandardScaler

        state = client.app.state.app_state
        idx = load_index(tmp_index_dir / "default.bin")
        scaler = StandardScaler.load(tmp_index_dir / "default_norm.json")
        state.attach(
            index=idx,
            scaler=scaler,
            name="default",
            index_path=tmp_index_dir / "default.bin",
            scaler_path=tmp_index_dir / "default_norm.json",
            metric="Euclidean",
            metadata=state.metadata,
        )
        resp = client.post("/search", json=_build_query_body())
        qid = resp.json()["query_id"]
        exp = client.get(f"/search/{qid}/export?format=csv")
        # 前 3 字节 = BOM
        assert exp.content[:3] == b"\xef\xbb\xbf"
        # Content-Type 包含 text/csv
        assert "text/csv" in exp.headers.get("content-type", "")

    def test_multi_diagnoses_preserved(self, client, tmp_index_dir):
        """``;`` 多诊断在 CSV 字段内安全保留。"""
        from src.core.persistence import load_index
        from src.features.normalize import StandardScaler

        state = client.app.state.app_state
        idx = load_index(tmp_index_dir / "default.bin")
        scaler = StandardScaler.load(tmp_index_dir / "default_norm.json")
        state.attach(
            index=idx,
            scaler=scaler,
            name="default",
            index_path=tmp_index_dir / "default.bin",
            scaler_path=tmp_index_dir / "default_norm.json",
            metric="Euclidean",
            metadata=state.metadata,
        )
        resp = client.post("/search", json=_build_query_body())
        qid = resp.json()["query_id"]
        exp = client.get(f"/search/{qid}/export?format=csv")
        text = exp.content.decode("utf-8-sig")
        reader = csv.DictReader(io.StringIO(text))
        rows = list(reader)
        # 检查至少有一行 other_diagnoses 含 ``;``
        has_semicolon = any(";" in r["other_diagnoses"] for r in rows)
        # 数据集中 EXAMPLE_A001 有 "E11.9;I25.1"
        assert has_semicolon, f"expected ; in some row's other_diagnoses, got {rows}"

    def test_distance_sort_stable(self, client, tmp_index_dir):
        """CSV 行按 rank 升序（= 距离从小到大）排列。"""
        from src.core.persistence import load_index
        from src.features.normalize import StandardScaler

        state = client.app.state.app_state
        idx = load_index(tmp_index_dir / "default.bin")
        scaler = StandardScaler.load(tmp_index_dir / "default_norm.json")
        state.attach(
            index=idx,
            scaler=scaler,
            name="default",
            index_path=tmp_index_dir / "default.bin",
            scaler_path=tmp_index_dir / "default_norm.json",
            metric="Euclidean",
            metadata=state.metadata,
        )
        resp = client.post("/search", json=_build_query_body(k=3))
        qid = resp.json()["query_id"]
        exp = client.get(f"/search/{qid}/export?format=csv")
        text = exp.content.decode("utf-8-sig")
        reader = csv.DictReader(io.StringIO(text))
        rows = list(reader)
        distances = [float(r["distance"]) for r in rows]
        assert distances == sorted(distances), f"distance not sorted: {distances}"
        ranks = [int(r["rank"]) for r in rows]
        assert ranks == sorted(ranks)

    def test_query_id_missing_returns_404(self, client):
        """不存在的 query_id → 404。"""
        exp = client.get("/search/deadbeef00000000deadbeef00000000/export?format=csv")
        assert exp.status_code == 404

    def test_invalid_format_returns_400(self, client, tmp_index_dir):
        """``format=json`` 等非法 format → 400。"""
        from src.core.persistence import load_index
        from src.features.normalize import StandardScaler

        state = client.app.state.app_state
        idx = load_index(tmp_index_dir / "default.bin")
        scaler = StandardScaler.load(tmp_index_dir / "default_norm.json")
        state.attach(
            index=idx,
            scaler=scaler,
            name="default",
            index_path=tmp_index_dir / "default.bin",
            scaler_path=tmp_index_dir / "default_norm.json",
            metric="Euclidean",
            metadata=state.metadata,
        )
        resp = client.post("/search", json=_build_query_body())
        qid = resp.json()["query_id"]
        exp = client.get(f"/search/{qid}/export?format=json")
        assert exp.status_code == 400

    def test_empty_hits_returns_header_only(self, tmp_index_dir, tmp_cache_dir):
        """空 hits → 200 + 仅表头（不抛 500）。"""
        cache = QueryCache(base_dir=str(tmp_cache_dir))
        cq = cache.put(
            hits=[],
            index_name="default",
            k=10,
            metric="Euclidean",
        )
        app = _make_test_app(tmp_index_dir, tmp_cache_dir)
        client = TestClient(app)
        exp = client.get(f"/search/{cq.query_id}/export?format=csv")
        assert exp.status_code == 200
        text = exp.content.decode("utf-8-sig")
        # 仅一行表头
        lines = text.splitlines()
        assert len(lines) == 1
        assert lines[0] == ",".join(CSV_HEADER)


# ---------------------------------------------------------------------------
# (3) CLI export 子命令
# ---------------------------------------------------------------------------


class TestCliExport:
    """CLI ``export`` 子命令端到端。"""

    def test_cli_export_help(self):
        """``export --help`` 不报错。"""
        proc = subprocess.run(
            [sys.executable, "-m", "src.cli.main", "export", "--help"],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0
        assert "--query-id" in proc.stdout
        assert "--out" in proc.stdout or "--out-csv" in proc.stdout

    def test_cli_export_writes_csv(self, tmp_cache_dir):
        """CLI export 从 cache 写出 CSV（BOM + 列对齐全）。"""
        # 直接构造 cache 条目
        cache = QueryCache(base_dir=str(tmp_cache_dir))
        cq = cache.put(
            hits=[
                CachedHit(
                    rank=1,
                    patient_id="EXAMPLE_Z",
                    distance=0.42,
                    similarity_pct=88.5,
                    primary_diagnosis="I10",
                    other_diagnoses="E11.9;I25.1",
                    age=70,
                    gender="F",
                    discharge_date="2024-08-15",
                )
            ],
            index_name="default",
            k=1,
            metric="Euclidean",
        )

        out_path = tmp_cache_dir / "out.csv"
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "src.cli.main",
                "export",
                "--query-id",
                cq.query_id,
                "--out",
                str(out_path),
                "--cache-dir",
                str(tmp_cache_dir),
            ],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr or proc.stdout
        assert out_path.exists()

        # 读出验证
        with out_path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        assert reader.fieldnames == CSV_HEADER
        assert len(rows) == 1
        assert rows[0]["patient_id"] == "EXAMPLE_Z"
        assert rows[0]["primary_diagnosis"] == "I10"
        assert rows[0]["other_diagnoses"] == "E11.9;I25.1"
        assert rows[0]["age"] == "70"
        assert rows[0]["gender"] == "F"

    def test_cli_export_missing_query_id_exits_3(self, tmp_cache_dir):
        """缺失 query_id → 退出码 3（EXIT_INDEX_MISSING）。"""
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "src.cli.main",
                "export",
                "--query-id",
                "deadbeef" * 4,
                "--out",
                str(tmp_cache_dir / "out.csv"),
                "--cache-dir",
                str(tmp_cache_dir),
            ],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 3


# ---------------------------------------------------------------------------
# (4) 静态断言：CSV_HEADER 真源一致性
# ---------------------------------------------------------------------------


def test_csv_header_constant_matches_expected():
    """CSV_HEADER 真源与 spec.md / README 列顺序一致。"""
    expected = [
        "rank",
        "patient_id",
        "primary_diagnosis",
        "other_diagnoses",
        "age",
        "gender",
        "discharge_date",
        "distance",
        "similarity_pct",
    ]
    assert CSV_HEADER == expected
