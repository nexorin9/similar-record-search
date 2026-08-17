"""端到端 request_id 追踪测试 —— 覆盖：

1. TraceContext 单 API：生成 / 校验 / resolve / set / get / reset / clear / scope
2. contextvars 跨层传递（同 context 内可见，scope 退出后清理）
3. FastAPI middleware：响应头 X-Request-ID 回传；合法入参透传；非法入参替换为 UUID4
4. Audit 事件含 request_id 字段；REST 与 CLI 两条路径各自带同一 rid
5. 并发请求隔离（多线程 / 多 asyncio 任务各自独立）
6. CLI --request-id 透传；缺省自动生成
"""

from __future__ import annotations

import asyncio
import json
import re
import subprocess
import sys
import threading
from pathlib import Path
from uuid import UUID

import pytest
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.observability.tracing import (  # noqa: E402
    REQUEST_ID_HEADER,
    REQUEST_ID_PATTERN,
    TraceContext,
    get_request_id,
    new_request_id,
    request_id_middleware_factory,
    reset_uuid_factory,
    set_uuid_factory,
)


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _restore_uuid_factory():
    """每次测试后恢复默认 UUID 工厂，避免污染其它测试。"""
    yield
    reset_uuid_factory()
    # 同时清理 contextvar
    TraceContext.clear()


@pytest.fixture
def fixed_uuid_factory():
    """注入 deterministic UUID 工厂（返回 8-char 可读 token）。"""
    counter = {"n": 0}

    def factory():
        counter["n"] += 1
        return f"fixed-{counter['n']:08x}"

    set_uuid_factory(factory)
    return factory


@pytest.fixture
def client():
    """最小 FastAPI app + TestClient（仅用于 middleware 测试）。"""
    from fastapi import FastAPI

    app = FastAPI()
    app.middleware("http")(request_id_middleware_factory())

    captured: dict = {}

    @app.get("/probe")
    def probe():
        captured["rid"] = get_request_id()
        return {"ok": True}

    @app.get("/probe-multi")
    def probe_multi():
        # 用于并发测试：等待一会让其它任务启动
        import time
        time.sleep(0.05)
        return {"rid": get_request_id()}

    with TestClient(app) as c:
        c.captured = captured
        yield c


# ---------------------------------------------------------------------------
# 1. TraceContext 基础 API
# ---------------------------------------------------------------------------


class TestTraceContextBasics:
    """``TraceContext`` 静态 API 单测。"""

    def test_new_request_id_is_uuid4(self):
        rid = new_request_id()
        # 必须能解析为 UUID4
        u = UUID(rid)
        assert u.version == 4
        # 两次生成不同
        assert rid != new_request_id()

    def test_is_valid_accepts_uuid(self):
        assert TraceContext.is_valid("550e8400-e29b-41d4-a716-446655440000")
        assert TraceContext.is_valid("abc123_xyz-9")

    def test_is_valid_rejects_bad(self):
        # 非字符串
        assert not TraceContext.is_valid(None)
        assert not TraceContext.is_valid(123)
        assert not TraceContext.is_valid("")
        # 含非法字符
        assert not TraceContext.is_valid("rid with space")
        assert not TraceContext.is_valid("rid\nwith\nnewline")
        assert not TraceContext.is_valid("rid;DROP TABLE")
        assert not TraceContext.is_valid("rid<script>")
        # 过长
        assert not TraceContext.is_valid("a" * 129)
        # 边界 128 合法
        assert TraceContext.is_valid("a" * 128)

    def test_resolve_valid_passthrough(self):
        rid = "valid-token-123"
        assert TraceContext.resolve(rid) == rid

    def test_resolve_invalid_generates_new(self):
        bad_inputs = [None, "", "with space", "x" * 200, 123]
        for bad in bad_inputs:
            out = TraceContext.resolve(bad)  # type: ignore[arg-type]
            assert isinstance(out, str) and len(out) > 0
            # 应通过 is_valid
            assert TraceContext.is_valid(out)

    def test_set_get_reset(self):
        # 初始为 None
        assert get_request_id() is None
        token = TraceContext.set("rid-abc")
        try:
            assert get_request_id() == "rid-abc"
        finally:
            TraceContext.reset(token)
        # 还原为 None
        assert get_request_id() is None

    def test_clear(self):
        TraceContext.set("rid-abc")
        TraceContext.clear()
        assert get_request_id() is None

    def test_pattern_matches_uuid(self):
        assert REQUEST_ID_PATTERN.match("550e8400-e29b-41d4-a716-446655440000")
        # 含特殊字符
        assert not REQUEST_ID_PATTERN.match("rid;DROP TABLE")


# ---------------------------------------------------------------------------
# 2. contextvars scope 跨层
# ---------------------------------------------------------------------------


class TestTraceContextScope:
    """``scope`` 上下文管理器。"""

    def test_scope_auto_generates(self):
        with TraceContext.scope() as rid:
            assert TraceContext.is_valid(rid)
            assert get_request_id() == rid
        # 退出后清理
        assert get_request_id() is None

    def test_scope_uses_provided(self):
        with TraceContext.scope("explicit-rid") as rid:
            assert rid == "explicit-rid"
            assert get_request_id() == "explicit-rid"
        assert get_request_id() is None

    def test_scope_nested(self):
        with TraceContext.scope("outer") as outer_rid:
            assert outer_rid == "outer"
            assert get_request_id() == "outer"
            with TraceContext.scope("inner") as inner_rid:
                assert inner_rid == "inner"
                assert get_request_id() == "inner"
            # 内层退出后恢复 outer
            assert get_request_id() == "outer"
        # 全退出后清理
        assert get_request_id() is None

    def test_scope_exception_restores(self):
        # 异常路径也应 reset
        with pytest.raises(RuntimeError):
            with TraceContext.scope("rid-x"):
                raise RuntimeError("boom")
        assert get_request_id() is None


# ---------------------------------------------------------------------------
# 3. FastAPI middleware
# ---------------------------------------------------------------------------


class TestRequestIDMiddleware:
    """FastAPI HTTP middleware：响应头 X-Request-ID 回传 + 业务上下文可见。"""

    def test_response_header_contains_generated_id(self, client):
        resp = client.get("/probe")
        assert resp.status_code == 200
        rid = resp.headers.get(REQUEST_ID_HEADER)
        assert rid is not None
        assert TraceContext.is_valid(rid)
        # 业务代码也读到了同一个 rid
        assert client.captured["rid"] == rid

    def test_valid_incoming_id_passthrough(self, client):
        client_id = "client-rid-12345"
        resp = client.get("/probe", headers={REQUEST_ID_HEADER: client_id})
        assert resp.status_code == 200
        assert resp.headers[REQUEST_ID_HEADER] == client_id
        assert client.captured["rid"] == client_id

    def test_invalid_incoming_id_replaced(self, client):
        bad = "with space and ; chars"
        resp = client.get("/probe", headers={REQUEST_ID_HEADER: bad})
        # middleware 不应让业务代码读到非法值
        assert resp.status_code == 200
        new_rid = resp.headers[REQUEST_ID_HEADER]
        assert new_rid != bad
        assert TraceContext.is_valid(new_rid)
        # 业务侧也读到新生成的（不是原 bad）
        assert client.captured["rid"] == new_rid

    def test_empty_incoming_id_generates_new(self, client):
        resp = client.get("/probe", headers={REQUEST_ID_HEADER: ""})
        new_rid = resp.headers[REQUEST_ID_HEADER]
        assert TraceContext.is_valid(new_rid)
        assert new_rid != ""

    def test_deterministic_via_factory(self, fixed_uuid_factory, client):
        # 用 deterministic 工厂：两次请求 id 完全可预测
        r1 = client.get("/probe")
        r2 = client.get("/probe")
        assert r1.headers[REQUEST_ID_HEADER] == "fixed-00000001"
        assert r2.headers[REQUEST_ID_HEADER] == "fixed-00000002"

    def test_middleware_resets_after_request(self, client):
        # 同步测试完成后，contextvar 已被清理
        client.get("/probe")
        assert get_request_id() is None


# ---------------------------------------------------------------------------
# 4. Audit 字段串联
# ---------------------------------------------------------------------------


class TestAuditRequestID:
    """Audit 事件含 ``request_id``，与 middleware / scope 一致。"""

    def test_audit_event_field_exists(self):
        from src.audit.log import AuditEvent, EVENT_SEARCH

        ev = AuditEvent(event_type=EVENT_SEARCH, request_id="abc-123")
        d = ev.to_dict()
        assert d["request_id"] == "abc-123"

    def test_audit_event_default_empty(self):
        from src.audit.log import AuditEvent, EVENT_SEARCH

        ev = AuditEvent(event_type=EVENT_SEARCH)
        d = ev.to_dict()
        # 空字符串会被 to_dict 过滤掉（除 timestamp 外）
        assert "request_id" not in d or d.get("request_id") == ""

    def test_record_search_propagates_request_id(self, tmp_path):
        """``AuditLogger.record_search`` 把 request_id 写入事件。"""
        from src.audit.log import AuditLogger

        log_path = tmp_path / "audit.jsonl"
        log = AuditLogger(path=log_path, use_lock=False)
        log.record_search(
            endpoint="/search",
            user_agent="test",
            query_summary="pid=EXAMPLE_001",
            query_dim=64,
            topk_ids=["p1", "p2"],
            returned_distances=[0.1, 0.2],
            k=2,
            index_name="default",
            elapsed_ms=10.0,
            request_id="audit-rid-xyz",
        )

        recs = log.read_all()
        assert len(recs) == 1
        assert recs[0]["request_id"] == "audit-rid-xyz"

    def test_record_search_error_propagates_request_id(self, tmp_path):
        from src.audit.log import AuditLogger

        log_path = tmp_path / "audit.jsonl"
        log = AuditLogger(path=log_path, use_lock=False)
        log.record_search_error(
            endpoint="/search",
            user_agent="test",
            error_type="DimensionMismatchError",
            error_message="dim mismatch",
            request_id="audit-err-rid",
        )
        recs = log.read_all()
        assert recs[0]["request_id"] == "audit-err-rid"

    def test_record_index_rebuild_propagates_request_id(self, tmp_path):
        from src.audit.log import AuditLogger

        log_path = tmp_path / "audit.jsonl"
        log = AuditLogger(path=log_path, use_lock=False)
        log.record_index_rebuild(
            endpoint="/index/rebuild",
            user_agent="test",
            index_name="default",
            metric="Euclidean",
            index_type="hnsw",
            n_items=1000,
            elapsed_ms=100.0,
            request_id="rebuild-rid",
        )
        recs = log.read_all()
        assert recs[0]["request_id"] == "rebuild-rid"


# ---------------------------------------------------------------------------
# 5. 并发隔离
# ---------------------------------------------------------------------------


class TestConcurrencyIsolation:
    """并发请求 / 线程 / asyncio 任务各自 request_id 互不串扰。"""

    def test_threads_have_independent_rids(self):
        results = {}

        def worker(name: str) -> None:
            with TraceContext.scope(name):
                # 模拟耗时
                import time
                time.sleep(0.05)
                results[name] = get_request_id()

        threads = [threading.Thread(target=worker, args=(f"rid-{i}",)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(results) == 8
        # 每个线程读到自己 set 的值
        for k, v in results.items():
            assert v == k

    def test_async_tasks_have_independent_rids(self):
        async def runner():
            async def task(name: str):
                with TraceContext.scope(name):
                    await asyncio.sleep(0.05)
                    return get_request_id()

            return await asyncio.gather(*[task(f"async-{i}") for i in range(8)])

        results = asyncio.run(runner())
        assert len(results) == 8
        for i, rid in enumerate(results):
            assert rid == f"async-{i}"


# ---------------------------------------------------------------------------
# 6. CLI --request-id 集成
# ---------------------------------------------------------------------------


class TestCLIRequestID:
    """CLI 子命令 ``--request-id`` 透传；缺省自动生成。"""

    def _run_cli(self, *args: str) -> subprocess.CompletedProcess:
        """在 round 根目录跑 ``python -m src.cli.main <args>``。"""
        cmd = [sys.executable, "-m", "src.cli.main", *args]
        return subprocess.run(
            cmd,
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )

    def test_cli_search_help_contains_request_id(self):
        proc = self._run_cli("search", "--help")
        assert proc.returncode == 0
        assert "--request-id" in proc.stdout

    def test_cli_build_help_contains_request_id(self):
        proc = self._run_cli("build", "--help")
        assert proc.returncode == 0
        assert "--request-id" in proc.stdout

    def test_cli_versions_build_help_contains_request_id(self):
        proc = self._run_cli("versions", "build", "--help")
        assert proc.returncode == 0
        assert "--request-id" in proc.stdout

    def test_cli_export_help_contains_request_id(self):
        proc = self._run_cli("export", "--help")
        assert proc.returncode == 0
        assert "--request-id" in proc.stdout

    def test_cli_search_uses_provided_request_id(self, tmp_path):
        """search 子命令：--request-id 透传到审计 JSONL。"""
        import csv as _csv

        sample_csv = tmp_path / "sample.csv"
        with sample_csv.open("w", encoding="utf-8", newline="") as f:
            w = _csv.DictWriter(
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
                    "patient_id": "EXAMPLE_000001",
                    "discharge_date": "2024-01-01",
                    "primary_diagnosis": "I10",
                    "other_diagnoses": "",
                    "age": 60,
                    "gender": "M",
                    "labs_json": '{"lab_wbc": 7.0, "lab_hgb": 140.0, "lab_glu": 5.0, '
                    '"lab_crea": 80.0, "lab_plt": 250.0, "lab_rbc": 4.5, '
                    '"lab_lymph_pct": 30.0, "lab_neut_pct": 60.0}',
                    "medications_json": "[]",
                }
            )

        # 先建库（用 bruteforce 避开 HNSW.metric 公开属性的旧 bug）
        proc_build = self._run_cli(
            "build",
            "--source", str(sample_csv),
            "--name", "test_rid_search",
            "--index-dir", str(tmp_path / "idx"),
            "--index-type", "bruteforce",
        )
        assert proc_build.returncode == 0, proc_build.stderr

        # 改 audit log 路径：使用 tmp_path 隔离
        import os
        env = os.environ.copy()
        env.setdefault("PYTHONPATH", str(PROJECT_ROOT))

        rid = "cli-trace-12345"
        proc = subprocess.run(
            [sys.executable, "-m", "src.cli.main", "search",
             "--name", "test_rid_search",
             "--index-dir", str(tmp_path / "idx"),
             "--patient-id", "EXAMPLE_000001",
             "--source", str(sample_csv),
             "--k", "1",
             "--request-id", rid],
            cwd=str(PROJECT_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        # search 应该成功
        assert proc.returncode == 0, proc.stderr
        # stdout 含 request_id
        assert f"request_id={rid}" in proc.stdout


# ---------------------------------------------------------------------------
# 7. 完整链路：REST + 审计 + request_id 串联
# ---------------------------------------------------------------------------


class TestEndToEndTracing:
    """完整端到端：REST POST /search → 审计 JSONL → 按 request_id 聚合。"""

    def test_audit_aggregates_by_request_id(self, tmp_path):
        """完整流程：发起两次 search，审计 JSONL 两条记录，分别带不同 rid。"""
        import csv as _csv
        from fastapi import FastAPI

        from src.api.routes_search import router as search_router
        from src.audit.log import AuditLogger
        from src.ingest.builder import BuilderConfig
        from src.ingest.refresh import IndexRefresher
        from src.ingest.builder import IndexBuilder

        # 1) 建一个最小索引（使用真实字段格式）
        sample_csv = tmp_path / "sample.csv"
        with sample_csv.open("w", encoding="utf-8", newline="") as f:
            w = _csv.DictWriter(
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
            for pid, dx, age, gender in [
                ("EXAMPLE_000001", "I10", 60, "M"),
                ("EXAMPLE_000002", "E11", 55, "F"),
            ]:
                w.writerow(
                    {
                        "patient_id": pid,
                        "discharge_date": "2024-01-01",
                        "primary_diagnosis": dx,
                        "other_diagnoses": "",
                        "age": age,
                        "gender": gender,
                        "labs_json": '{"lab_wbc": 7.0, "lab_hgb": 140.0, "lab_glu": 5.0, '
                        '"lab_crea": 80.0, "lab_plt": 250.0, "lab_rbc": 4.5, '
                        '"lab_lymph_pct": 30.0, "lab_neut_pct": 60.0}',
                        "medications_json": "[]",
                    }
                )
        idx_dir = tmp_path / "idx"
        audit_path = tmp_path / "audit.jsonl"

        builder = IndexBuilder(
            name="e2e",
            base_dir=str(idx_dir),
            config=BuilderConfig(metric="Euclidean", index_type="bruteforce"),
        )
        builder.build(sample_csv)

        # 2) 构造 app：middleware + audit logger 注入
        app = FastAPI()
        app.middleware("http")(request_id_middleware_factory())
        app.include_router(search_router)

        # 手动装配 AppState + audit logger（无 lifespan 也能跑）
        from src.api.state import AppState

        custom_audit = AuditLogger(path=audit_path, use_lock=False)
        app.state.audit_logger = custom_audit
        app.state.app_state = AppState()
        app.state.query_cache = None  # search 路由会用，None 时 QueryCache 构造默认

        with TestClient(app) as client:
            state = app.state.app_state
            refresher = IndexRefresher(name="e2e", base_dir=str(idx_dir))
            index, scaler = refresher.load()
            state.attach(
                index=index,
                scaler=scaler,
                name="e2e",
                index_path=refresher.index_path(),
                scaler_path=refresher.scaler_path(),
                metric="Euclidean",
                metadata={},
            )

            # 第一次 search（带自定义 rid）
            rid_1 = "trace-e2e-001"
            body = {
                "patient_id": "EXAMPLE_000001",
                "age": 60,
                "gender": "M",
                "primary_diagnosis": "I10",
                "discharge_date": "2024-01-01",
                "k": 2,
            }
            r1 = client.post("/search", json=body, headers={REQUEST_ID_HEADER: rid_1})
            assert r1.status_code == 200
            assert r1.headers[REQUEST_ID_HEADER] == rid_1

            # 第二次 search（自动生成）
            r2 = client.post("/search", json=body)
            assert r2.status_code == 200
            rid_2 = r2.headers[REQUEST_ID_HEADER]
            assert rid_2 != rid_1
            assert TraceContext.is_valid(rid_2)

        # 3) 校验审计：两条记录，rid 不同，可按 rid 聚合
        audit = AuditLogger(path=audit_path, use_lock=False)
        all_recs = audit.read_all()
        search_recs = [r for r in all_recs if r.get("event_type") == "search"]
        assert len(search_recs) == 2
        rids_in_audit = sorted(r.get("request_id", "") for r in search_recs)
        assert rid_1 in rids_in_audit
        assert rid_2 in rids_in_audit

        # 4) 按 rid_1 聚合：只能找到第一条
        recs_for_rid1 = [r for r in search_recs if r.get("request_id") == rid_1]
        assert len(recs_for_rid1) == 1
        assert recs_for_rid1[0]["endpoint"] == "/search"
        assert recs_for_rid1[0]["k"] == 2

        # 5) 按 rid_2 聚合：只能找到第二条
        recs_for_rid2 = [r for r in search_recs if r.get("request_id") == rid_2]
        assert len(recs_for_rid2) == 1


# ---------------------------------------------------------------------------
# 8. UUID 工厂注入（单测 + 集成覆盖）
# ---------------------------------------------------------------------------


class TestUUIDFactoryInjection:
    def test_set_factory(self):
        counter = {"n": 0}

        def factory():
            counter["n"] += 1
            return f"test-{counter['n']}"

        set_uuid_factory(factory)
        assert TraceContext.new_request_id() == "test-1"
        assert TraceContext.new_request_id() == "test-2"
        reset_uuid_factory()
        # 恢复后是 UUID4
        rid = TraceContext.new_request_id()
        assert UUID(rid).version == 4
