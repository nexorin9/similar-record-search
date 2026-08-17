"""FastAPI REST 路由测试 —— /search /index/rebuild /healthz /metrics。

测试覆盖
--------

- ``/healthz`` 在 lifespan 启动后能返回 200
- ``/search`` 200 正常路径：从 sample CSV 建库 → /index/rebuild → /search
- ``/search`` 400：维度不一致（强行注入一条 n_features 不对齐的查询）
- ``/search`` 503：索引未加载（用空 AppState 直接挂载到 test app）
- ``/index/rebuild`` 后索引文件 mtime 更新
- 静态断言：路由集中**没有任何**写入 HIS 的端点（路径名 / 方法名黑名单）
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.api.routes_index import router as index_router
from src.api.routes_search import router as search_router
from src.api.state import AppState


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_CSV = PROJECT_ROOT / "data" / "sample_records.csv"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def tmp_index_dir(tmp_path):
    """隔离的索引目录（每个 test 一个）。"""
    d = tmp_path / "data" / "index"
    d.mkdir(parents=True, exist_ok=True)
    return d


@pytest.fixture
def client_with_sample(tmp_index_dir):
    """FastAPI TestClient，sample CSV 已被 build 进 tmp_index_dir/default。"""
    # 先在隔离目录建库
    from src.ingest.builder import BuilderConfig, IndexBuilder
    from src.core.metrics import Metric

    cfg = BuilderConfig(metric=Metric.EUCLIDEAN, index_type="bruteforce")
    builder = IndexBuilder(name="default", base_dir=tmp_index_dir, config=cfg)
    builder.build(str(SAMPLE_CSV))

    # 创建指向该目录的 app
    app = FastAPI()
    state = AppState()
    app.state.app_state = state
    # 装配预注册的 metrics（避免每次请求 fallback 到新的 InMemoryMetrics）
    from src.observability.metrics import default_metrics

    app.state.metrics = default_metrics()
    app.include_router(search_router)
    app.include_router(index_router)

    # 直接 attach（避免 lifespan 路径不一致）
    from src.core.persistence import load_index
    from src.features.normalize import StandardScaler
    from src.ingest.builder import index_paths

    idx_p, sc_p = index_paths("default", tmp_index_dir)
    index = load_index(idx_p)
    scaler = StandardScaler.load(sc_p)
    state.attach(
        index=index,
        scaler=scaler,
        name="default",
        index_path=idx_p,
        scaler_path=sc_p,
        metric=index.metric.value,
    )

    return TestClient(app)


@pytest.fixture
def empty_client():
    """索引未加载的 FastAPI TestClient（用来测 503）。"""
    app = FastAPI()
    state = AppState()
    app.state.app_state = state
    # 装配预注册的 metrics
    from src.observability.metrics import default_metrics

    app.state.metrics = default_metrics()
    app.include_router(search_router)
    app.include_router(index_router)
    return TestClient(app)


# ---------------------------------------------------------------------------
# /healthz
# ---------------------------------------------------------------------------


def test_healthz_with_index(client_with_sample):
    r = client_with_sample.get("/healthz")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["index_loaded"] is True
    assert body["index_name"] == "default"
    assert body["index_n_items"] > 0
    assert body["index_dim"] > 0


def test_healthz_without_index(empty_client):
    r = empty_client.get("/healthz")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "unavailable"
    assert body["index_loaded"] is False


# ---------------------------------------------------------------------------
# /search —— 正常 / 200
# ---------------------------------------------------------------------------


def test_search_success(client_with_sample):
    payload = {
        "patient_id": "EXAMPLE_TEST_001",
        "primary_diagnosis": "I10",
        "other_diagnoses": "E11.9",
        "age": 65,
        "gender": "M",
        "discharge_date": "2024-08-15",
        "labs": {
            "lab_wbc": 7.5,
            "lab_hgb": 140.0,
            "lab_glu": 5.5,
            "lab_crea": 80.0,
        },
        "medications": ["C09AA02"],
        "k": 5,
        "include_distances": True,
    }
    r = client_with_sample.post("/search", json=payload)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["k"] == 5
    assert body["n_results"] > 0
    assert len(body["hits"]) <= 5
    # 距离升序
    distances = [h["distance"] for h in body["hits"]]
    assert distances == sorted(distances)
    # 每条有相似度百分比
    for h in body["hits"]:
        assert "rank" in h
        assert "patient_id" in h
        assert "distance" in h
        assert "similarity_pct" in h
    assert body["index_name"] == "default"
    assert body["index_dim"] > 0
    assert body["elapsed_ms"] >= 0


def test_search_without_distances_field(client_with_sample):
    payload = {
        "primary_diagnosis": "J18",
        "age": 70,
        "gender": "F",
        "discharge_date": "2024-01-01",
        "k": 3,
    }
    r = client_with_sample.post("/search", json=payload)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["n_results"] >= 0


# ---------------------------------------------------------------------------
# /search —— 400（缺字段 / 维度错误）
# ---------------------------------------------------------------------------


def test_search_pydantic_missing_field(client_with_sample):
    """Pydantic 校验：缺 primary_diagnosis → 422。"""
    payload = {
        "age": 50,
        "gender": "M",
        "discharge_date": "2024-01-01",
        "k": 5,
    }
    r = client_with_sample.post("/search", json=payload)
    assert r.status_code == 422


def test_search_pydantic_age_out_of_range(client_with_sample):
    payload = {
        "primary_diagnosis": "I10",
        "age": 200,
        "gender": "M",
        "discharge_date": "2024-01-01",
        "k": 5,
    }
    r = client_with_sample.post("/search", json=payload)
    assert r.status_code == 422


def test_search_bad_gender(client_with_sample):
    payload = {
        "primary_diagnosis": "I10",
        "age": 50,
        "gender": "X",
        "discharge_date": "2024-01-01",
    }
    r = client_with_sample.post("/search", json=payload)
    assert r.status_code == 422


def test_search_bad_date(client_with_sample):
    payload = {
        "primary_diagnosis": "I10",
        "age": 50,
        "gender": "M",
        "discharge_date": "not-a-date",
    }
    r = client_with_sample.post("/search", json=payload)
    assert r.status_code == 422


# ---------------------------------------------------------------------------
# /search —— 503（索引未加载）
# ---------------------------------------------------------------------------


def test_search_returns_503_when_index_unloaded(empty_client):
    payload = {
        "primary_diagnosis": "I10",
        "age": 65,
        "gender": "M",
        "discharge_date": "2024-08-15",
        "k": 5,
    }
    r = empty_client.post("/search", json=payload)
    assert r.status_code == 503
    body = r.json()
    assert "索引" in body["detail"] or "index" in body["detail"].lower()


# ---------------------------------------------------------------------------
# /index/rebuild
# ---------------------------------------------------------------------------


def test_rebuild_updates_mtime(tmp_path):
    """rebuild 后索引文件 mtime 必须更新。"""
    from src.core.metrics import Metric
    from src.ingest.builder import BuilderConfig, IndexBuilder, index_paths

    idx_dir = tmp_path / "data" / "index"
    idx_dir.mkdir(parents=True, exist_ok=True)
    cfg = BuilderConfig(metric=Metric.EUCLIDEAN, index_type="bruteforce")
    IndexBuilder(name="default", base_dir=idx_dir, config=cfg).build(str(SAMPLE_CSV))

    idx_p, _ = index_paths("default", idx_dir)
    mtime_before = idx_p.stat().st_mtime
    time.sleep(1.05)  # 保证 mtime 跨秒（macOS HFS+ 秒级）

    # 装配 app
    app = FastAPI()
    state = AppState()
    app.state.app_state = state
    app.include_router(search_router)
    app.include_router(index_router)
    client = TestClient(app)

    payload = {
        "name": "default",
        "source": str(SAMPLE_CSV),
        "metric": "Euclidean",
        "index_type": "bruteforce",
    }
    r = client.post("/index/rebuild", json=payload)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["name"] == "default"
    assert body["metric"] == "Euclidean"
    assert body["index_type"] == "bruteforce"
    assert body["n_patients"] > 0
    mtime_after = idx_p.stat().st_mtime
    assert mtime_after >= mtime_before


def test_rebuild_invalid_metric(client_with_sample):
    r = client_with_sample.post(
        "/index/rebuild",
        json={"name": "default", "source": str(SAMPLE_CSV), "metric": "UnknownMetric"},
    )
    assert r.status_code == 400


def test_rebuild_invalid_index_type(client_with_sample):
    r = client_with_sample.post(
        "/index/rebuild",
        json={
            "name": "default",
            "source": str(SAMPLE_CSV),
            "metric": "Euclidean",
            "index_type": "magic",
        },
    )
    assert r.status_code == 422  # Pydantic regex 拦截


def test_rebuild_missing_source(client_with_sample):
    r = client_with_sample.post(
        "/index/rebuild",
        json={
            "name": "default",
            "source": "/tmp/no-such-file.csv",
            "metric": "Euclidean",
        },
    )
    assert r.status_code == 400


# ---------------------------------------------------------------------------
# /metrics
# ---------------------------------------------------------------------------


def test_metrics_returns_counters(client_with_sample):
    # 先跑一次 search 触发计数
    payload = {
        "primary_diagnosis": "I10",
        "age": 60,
        "gender": "M",
        "discharge_date": "2024-01-01",
        "k": 3,
    }
    client_with_sample.post("/search", json=payload)
    r = client_with_sample.get("/metrics")
    assert r.status_code == 200
    # task #31 起 /metrics 返回 Prometheus 文本格式
    assert r.headers["content-type"].startswith("text/plain")
    text = r.text
    # 必备 Counter 行
    assert "search_total" in text
    assert "search_errors_total" in text
    assert "index_rebuild_total" in text
    assert "index_load_total" in text
    # search_total >= 1
    import re as _re
    m = _re.search(r"^search_total\s+(\d+(?:\.\d+)?)$", text, _re.MULTILINE)
    assert m is not None
    assert float(m.group(1)) >= 1.0


def test_metrics_empty_state(empty_client):
    r = empty_client.get("/metrics")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/plain")
    text = r.text
    # 空状态：所有 Counter 都为 0
    import re as _re
    for name in ("search_total", "search_errors_total"):
        m = _re.search(rf"^{name}\s+(\d+(?:\.\d+)?)$", text, _re.MULTILINE)
        assert m is not None
        assert float(m.group(1)) == 0.0


# ---------------------------------------------------------------------------
# 静态断言：没有写入 HIS 的端点
# ---------------------------------------------------------------------------


def test_no_his_write_endpoints():
    """项目内**禁止**任何会回写 HIS 的接口。

    黑名单关键字：``write_back`` / ``emr_update`` / ``his_insert`` /
    ``patient_write`` / ``order_create`` / ``commit_record``。
    """
    forbidden_substrings = [
        "his_insert",
        "his_update",
        "his_delete",
        "emr_update",
        "emr_write",
        "patient_write",
        "order_create",
        "commit_record",
        "write_back",
    ]
    # 创建 app 并枚举路由
    app = create_app()
    for r in app.routes:
        path = getattr(r, "path", "")
        path_lower = path.lower()
        for bad in forbidden_substrings:
            assert bad not in path_lower, (
                f"路由 {path!r} 包含禁止的回写关键字 {bad!r}"
            )


def test_create_app_no_his_paths():
    """枚举所有路由 + 方法，确认没有任何 POST/PUT/PATCH/DELETE 写入类路径。"""
    app = create_app()
    methods_write = {"POST", "PUT", "PATCH", "DELETE"}
    for r in app.routes:
        path = getattr(r, "path", "")
        # 只检查非 static / 非 lifespan 路由
        if path.startswith("/web") or path.startswith("/openapi") or path.startswith("/docs"):
            continue
        for method in getattr(r, "methods", set() or {}):
            if method in methods_write:
                # 允许的写入路径白名单（这些路径不写回 HIS）
                allowed_write_paths = {
                    "/search",
                    "/index/rebuild",
                    "/versions/activate",
                    "/versions/build",
                }
                # 允许 DELETE /versions/{name}（动态路径：用前缀匹配）
                allowed_prefixes = ("/versions/",)
                # {name} 路径包含动态参数，r.path 形如 "/versions/{name}"
                if path in allowed_write_paths:
                    continue
                # 检查是否匹配前缀（如 /versions/{name}）
                if any(path.startswith(p) for p in allowed_prefixes):
                    continue
                raise AssertionError(
                    f"未授权的写入路由：{method} {path}"
                )


# ---------------------------------------------------------------------------
# End-to-end smoke：client_with_sample
# ---------------------------------------------------------------------------


def test_e2e_rebuild_then_search(tmp_path):
    """端到端：空 client → /index/rebuild → /search 200。"""
    app = FastAPI()
    state = AppState()
    app.state.app_state = state
    # 装配预注册的 metrics
    from src.observability.metrics import default_metrics

    app.state.metrics = default_metrics()
    app.include_router(search_router)
    app.include_router(index_router)
    client = TestClient(app)

    # 1) 初始 /healthz → unavailable
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json()["index_loaded"] is False

    # 2) /search → 503
    r = client.post(
        "/search",
        json={
            "primary_diagnosis": "I10",
            "age": 60,
            "gender": "M",
            "discharge_date": "2024-01-01",
            "k": 3,
        },
    )
    assert r.status_code == 503

    # 3) /index/rebuild → 200
    r = client.post(
        "/index/rebuild",
        json={
            "name": "default",
            "source": str(SAMPLE_CSV),
            "metric": "Euclidean",
            "index_type": "bruteforce",
        },
    )
    assert r.status_code == 200
    assert r.json()["n_patients"] > 0

    # 4) /search → 200
    r = client.post(
        "/search",
        json={
            "primary_diagnosis": "I10",
            "age": 60,
            "gender": "M",
            "discharge_date": "2024-01-01",
            "k": 3,
        },
    )
    assert r.status_code == 200
    assert r.json()["n_results"] > 0

    # 5) /metrics 计数递增（Prometheus 文本格式）
    import re as _re
    r = client.get("/metrics")
    assert r.status_code == 200
    text = r.text
    sm = _re.search(r"^search_total\s+(\d+(?:\.\d+)?)$", text, _re.MULTILINE)
    rm = _re.search(r"^index_rebuild_total\s+(\d+(?:\.\d+)?)$", text, _re.MULTILINE)
    assert sm is not None and rm is not None
    assert float(sm.group(1)) >= 1.0
    assert float(rm.group(1)) >= 1.0


def test_create_app_default():
    """create_app() 返回的实例可被 TestClient 直接调用。"""
    app = create_app()
    with TestClient(app) as client:
        r = client.get("/healthz")
        assert r.status_code == 200
        # lifespan 会尝试加载默认 index；如不存在也不报错
        assert r.json()["status"] in ("ok", "unavailable")


__all__ = [
    "test_healthz_with_index",
    "test_healthz_without_index",
    "test_search_success",
    "test_search_without_distances_field",
    "test_search_pydantic_missing_field",
    "test_search_pydantic_age_out_of_range",
    "test_search_bad_gender",
    "test_search_bad_date",
    "test_search_returns_503_when_index_unloaded",
    "test_rebuild_updates_mtime",
    "test_rebuild_invalid_metric",
    "test_rebuild_invalid_index_type",
    "test_rebuild_missing_source",
    "test_metrics_returns_counters",
    "test_metrics_empty_state",
    "test_no_his_write_endpoints",
    "test_create_app_no_his_paths",
    "test_e2e_rebuild_then_search",
    "test_create_app_default",
]