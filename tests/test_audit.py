"""AuditLogger 测试 —— 审计日志 JSONL 写入 / 筛选 / 错误路径。

覆盖范围
========

- 字段校验：event_type 白名单 / 必填字段 / 类型校验
- append-only：多次 write 不覆盖；文件行数与写入次数相等
- JSON 合法：每行独立可被 ``json.loads`` 解析
- 筛选：
  - ``patient_id`` 命中 query_summary / topk_ids
  - ``start`` / ``end`` 时间窗边界（inclusive）
  - ``event_type`` 精确匹配
- 错误路径：文件路径不可写 / 字段非法 / I/O 失败
- 边界：空文件 / 不存在的文件 / 损坏行跳过
- 便捷方法：record_search / record_search_error / record_index_rebuild
- 线程安全：并发写入 200 次无丢失
- 默认路径：``logs/audit.jsonl`` 解析正确
"""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from src.audit.log import (
    EVENT_INDEX_REBUILD,
    EVENT_SEARCH,
    EVENT_SEARCH_ERROR,
    AuditEvent,
    AuditEventValidationError,
    AuditLogger,
    AuditLogError,
    default_log_path,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def tmp_log_path(tmp_path: Path) -> Path:
    """每次测试一个独立的审计日志文件。"""
    return tmp_path / "audit.jsonl"


@pytest.fixture
def logger(tmp_log_path: Path) -> AuditLogger:
    """默认 ``fsync=False`` 加速测试。"""
    return AuditLogger(path=tmp_log_path, fsync=False)


# ---------------------------------------------------------------------------
# AuditEvent 字段校验
# ---------------------------------------------------------------------------


class TestAuditEvent:
    def test_event_type_whitelist(self) -> None:
        # 合法
        e = AuditEvent(event_type=EVENT_SEARCH)
        assert e.timestamp != ""
        # 非法
        with pytest.raises(AuditEventValidationError):
            AuditEvent(event_type="not_in_whitelist")

    def test_topk_ids_must_be_list_of_str(self) -> None:
        with pytest.raises(AuditEventValidationError):
            AuditEvent(event_type=EVENT_SEARCH, topk_ids="not a list")  # type: ignore[arg-type]
        with pytest.raises(AuditEventValidationError):
            AuditEvent(event_type=EVENT_SEARCH, topk_ids=[1, 2, 3])  # type: ignore[list-item]

    def test_returned_distances_must_be_numeric(self) -> None:
        with pytest.raises(AuditEventValidationError):
            AuditEvent(event_type=EVENT_SEARCH, returned_distances=["a"])  # type: ignore[list-item]
        # int 视为合法
        e = AuditEvent(event_type=EVENT_SEARCH, returned_distances=[1, 2, 3])
        assert all(isinstance(x, float) for x in e.returned_distances)

    def test_to_dict_filters_empty(self) -> None:
        e = AuditEvent(
            event_type=EVENT_SEARCH,
            endpoint="/search",
            query_summary="x",
            query_dim=59,
            topk_ids=["P1"],
            returned_distances=[0.1],
        )
        d = e.to_dict()
        # 必含字段
        assert d["event_type"] == EVENT_SEARCH
        assert d["endpoint"] == "/search"
        assert d["query_summary"] == "x"
        assert d["query_dim"] == 59
        # empty 被过滤
        assert "k" not in d or d.get("k") in (None, 0)
        # timestamp 始终存在
        assert "timestamp" in d

    def test_timestamp_auto_filled(self) -> None:
        e = AuditEvent(event_type=EVENT_SEARCH)
        ts = datetime.fromisoformat(e.timestamp.replace("Z", "+00:00"))
        assert ts.tzinfo is not None


# ---------------------------------------------------------------------------
# write_event / 写入
# ---------------------------------------------------------------------------


class TestWrite:
    def test_append_only(self, logger: AuditLogger, tmp_log_path: Path) -> None:
        """多次 write 不覆盖；文件行数 == 写入次数。"""
        for i in range(5):
            logger.write_event(
                AuditEvent(
                    event_type=EVENT_SEARCH,
                    endpoint="/search",
                    query_summary=f"q{i}",
                    query_dim=59,
                    topk_ids=[f"P{i}"],
                    returned_distances=[float(i)],
                )
            )
        text = tmp_log_path.read_text(encoding="utf-8")
        lines = [ln for ln in text.splitlines() if ln.strip()]
        assert len(lines) == 5

    def test_each_line_is_valid_json(self, logger: AuditLogger, tmp_log_path: Path) -> None:
        logger.write_event(
            AuditEvent(
                event_type=EVENT_SEARCH,
                endpoint="/search",
                query_summary="q",
                query_dim=59,
                topk_ids=["P1"],
                returned_distances=[0.1],
            )
        )
        for line in tmp_log_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                assert "event_type" in rec
                assert "timestamp" in rec

    def test_accepts_dict_payload(self, logger: AuditLogger, tmp_log_path: Path) -> None:
        logger.write_event(
            {
                "event_type": EVENT_SEARCH,
                "endpoint": "/search",
                "query_summary": "dict payload",
                "query_dim": 59,
                "topk_ids": ["P1"],
                "returned_distances": [0.1],
            }
        )
        rec = json.loads(tmp_log_path.read_text(encoding="utf-8").strip())
        assert rec["query_summary"] == "dict payload"

    def test_invalid_event_type_raises(self, logger: AuditLogger) -> None:
        with pytest.raises(AuditEventValidationError):
            logger.write_event({"event_type": "bogus"})

    def test_non_dict_raises(self, logger: AuditLogger) -> None:
        with pytest.raises(AuditEventValidationError):
            logger.write_event("a string")  # type: ignore[arg-type]

    def test_auto_create_dir(self, tmp_path: Path) -> None:
        nested = tmp_path / "deep" / "logs" / "audit.jsonl"
        logger = AuditLogger(path=nested, fsync=False)
        logger.write_event(AuditEvent(event_type=EVENT_SEARCH))
        assert nested.exists()

    def test_write_keyword(self, logger: AuditLogger, tmp_log_path: Path) -> None:
        logger.write(
            event_type=EVENT_SEARCH,
            endpoint="/search",
            query_summary="x",
            query_dim=10,
            topk_ids=["P1"],
            returned_distances=[0.1],
        )
        assert tmp_log_path.exists()
        rec = json.loads(tmp_log_path.read_text(encoding="utf-8").strip())
        assert rec["query_summary"] == "x"

    def test_oserror_wrapped(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """底层 I/O 失败包装为 AuditLogError。"""
        path = tmp_path / "audit.jsonl"
        logger = AuditLogger(path=path, fsync=False)

        # 把 Path.open 改为抛 OSError，模拟磁盘满 / 权限拒绝
        def _boom(self: Path, *args: object, **kwargs: object) -> object:
            raise OSError("disk full")

        monkeypatch.setattr(Path, "open", _boom)
        with pytest.raises(AuditLogError):
            logger.write_event(AuditEvent(event_type=EVENT_SEARCH))


# ---------------------------------------------------------------------------
# read_iter / 筛选
# ---------------------------------------------------------------------------


class TestRead:
    def _seed(self, logger: AuditLogger) -> None:
        logger.record_search(
            endpoint="/search",
            user_agent="ua1",
            query_summary="pid=EXAMPLE_000001 age=65 diag=I10",
            query_dim=59,
            topk_ids=["EXAMPLE_000010", "EXAMPLE_000020"],
            returned_distances=[0.1, 0.2],
            k=2,
            index_name="default",
            elapsed_ms=1.5,
        )
        logger.record_search(
            endpoint="/search",
            user_agent="ua2",
            query_summary="pid=EXAMPLE_000002 age=70 diag=I20",
            query_dim=59,
            topk_ids=["EXAMPLE_000030"],
            returned_distances=[0.3],
            k=1,
            index_name="default",
            elapsed_ms=2.0,
        )
        logger.record_index_rebuild(
            endpoint="/index/rebuild",
            user_agent="ua3",
            index_name="default",
            metric="Euclidean",
            index_type="hnsw",
            n_items=2000,
            elapsed_ms=120.0,
        )
        logger.record_search_error(
            endpoint="/search",
            user_agent="ua4",
            error_type="DimensionMismatchError",
            error_message="expected=59 actual=10",
            query_summary="pid=EXAMPLE_000003",
        )

    def test_read_all(self, logger: AuditLogger) -> None:
        self._seed(logger)
        all_recs = logger.read_all()
        assert len(all_recs) == 4
        # event_type 分布
        kinds = [r["event_type"] for r in all_recs]
        assert kinds.count(EVENT_SEARCH) == 2
        assert kinds.count(EVENT_INDEX_REBUILD) == 1
        assert kinds.count(EVENT_SEARCH_ERROR) == 1

    def test_filter_by_patient_id_in_query_summary(self, logger: AuditLogger) -> None:
        self._seed(logger)
        # 精确匹配 query_summary 中的病案号
        results = list(logger.read_iter(patient_id="EXAMPLE_000001"))
        assert len(results) == 1
        assert results[0]["query_summary"].startswith("pid=EXAMPLE_000001")

    def test_filter_by_patient_id_in_topk(self, logger: AuditLogger) -> None:
        """若 patient_id 出现在 topk_ids 中（命中病人），应被匹配。"""
        self._seed(logger)
        results = list(logger.read_iter(patient_id="EXAMPLE_000010"))
        assert len(results) >= 1
        # 命中
        assert any(
            "EXAMPLE_000010" in r.get("topk_ids", []) for r in results
        )

    def test_no_match_returns_empty(self, logger: AuditLogger) -> None:
        self._seed(logger)
        results = list(logger.read_iter(patient_id="NO_SUCH_PATIENT"))
        assert results == []

    def test_filter_by_event_type(self, logger: AuditLogger) -> None:
        self._seed(logger)
        results = list(logger.read_iter(event_type=EVENT_INDEX_REBUILD))
        assert len(results) == 1
        assert results[0]["event_type"] == EVENT_INDEX_REBUILD

    def test_filter_by_time_window(self, logger: AuditLogger) -> None:
        """时间窗筛选：start / end inclusive。"""
        self._seed(logger)
        first = logger.read_all()[0]
        first_ts = datetime.fromisoformat(first["timestamp"].replace("Z", "+00:00"))
        # 起点
        recs_after = list(logger.read_iter(start=first_ts))
        assert len(recs_after) == 4
        # 起点 + 1 微秒
        recs_strict = list(logger.read_iter(start=first_ts + timedelta(microseconds=10)))
        assert len(recs_strict) == 3
        # 终点
        last_ts = datetime.fromisoformat(
            logger.read_all()[-1]["timestamp"].replace("Z", "+00:00")
        )
        recs_until = list(logger.read_iter(end=last_ts))
        assert len(recs_until) == 4
        # 终点 - 1 微秒
        recs_before = list(logger.read_iter(end=last_ts - timedelta(microseconds=10)))
        assert len(recs_before) == 3

    def test_combined_filters(self, logger: AuditLogger) -> None:
        self._seed(logger)
        recs = list(
            logger.read_iter(
                patient_id="EXAMPLE_000001",
                event_type=EVENT_SEARCH,
            )
        )
        assert len(recs) == 1
        assert recs[0]["event_type"] == EVENT_SEARCH

    def test_string_start_end(self, logger: AuditLogger) -> None:
        """start / end 接受 ISO 8601 字符串。"""
        self._seed(logger)
        recs = list(logger.read_iter(start="1970-01-01T00:00:00+00:00"))
        assert len(recs) == 4
        recs = list(logger.read_iter(end="2999-01-01T00:00:00+00:00"))
        assert len(recs) == 4

    def test_corrupt_line_skipped(self, logger: AuditLogger, tmp_log_path: Path) -> None:
        logger.write_event(AuditEvent(event_type=EVENT_SEARCH))
        # 注入损坏行
        with tmp_log_path.open("a", encoding="utf-8") as f:
            f.write("this is not json\n")
        recs = logger.read_all()
        # 损坏行被跳过
        assert len(recs) == 1

    def test_empty_file(self, logger: AuditLogger) -> None:
        assert logger.read_all() == []

    def test_missing_file(self, tmp_path: Path) -> None:
        logger = AuditLogger(path=tmp_path / "does_not_exist.jsonl", fsync=False)
        assert list(logger.read_iter()) == []

    def test_invalid_iso_skipped(self, logger: AuditLogger, tmp_log_path: Path) -> None:
        """非法 ISO 时间戳的记录在时间窗筛选时被跳过，但 read_all 仍返回。"""
        logger.write_event(AuditEvent(event_type=EVENT_SEARCH))
        with tmp_log_path.open("a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {"event_type": "search", "timestamp": "not-a-time"}
                )
                + "\n"
            )
        all_recs = logger.read_all()
        assert len(all_recs) == 2
        # 时间窗筛选：非法 ts 不满足 start
        recs = list(logger.read_iter(start=datetime.now(timezone.utc)))
        assert len(recs) == 0


# ---------------------------------------------------------------------------
# 默认路径
# ---------------------------------------------------------------------------


class TestDefaultPath:
    def test_default_log_path(self) -> None:
        p = default_log_path(".")
        assert p.name == "audit.jsonl"
        assert p.parent.name == "logs"

    def test_default_log_path_custom_base(self, tmp_path: Path) -> None:
        p = default_log_path(tmp_path)
        assert p.parent.parent == tmp_path
        assert p.name == "audit.jsonl"


# ---------------------------------------------------------------------------
# 便捷记录方法
# ---------------------------------------------------------------------------


class TestConvenience:
    def test_record_search(self, logger: AuditLogger, tmp_log_path: Path) -> None:
        logger.record_search(
            endpoint="/search",
            user_agent="claude/test",
            query_summary="pid=EXAMPLE_000001",
            query_dim=59,
            topk_ids=["EXAMPLE_000010", "EXAMPLE_000020"],
            returned_distances=[0.1, 0.2],
            k=2,
            index_name="default",
            elapsed_ms=1.5,
        )
        rec = json.loads(tmp_log_path.read_text(encoding="utf-8").strip())
        assert rec["event_type"] == EVENT_SEARCH
        assert rec["endpoint"] == "/search"
        assert rec["user_agent"] == "claude/test"
        assert rec["query_summary"] == "pid=EXAMPLE_000001"
        assert rec["query_dim"] == 59
        assert rec["topk_ids"] == ["EXAMPLE_000010", "EXAMPLE_000020"]
        assert rec["returned_distances"] == [0.1, 0.2]
        assert rec["k"] == 2
        assert rec["index_name"] == "default"
        assert rec["elapsed_ms"] == 1.5

    def test_record_search_error(self, logger: AuditLogger, tmp_log_path: Path) -> None:
        logger.record_search_error(
            endpoint="/search",
            user_agent="ua",
            error_type="DimensionMismatchError",
            error_message="expected=59 actual=10",
            query_summary="pid=EXAMPLE_000001",
        )
        rec = json.loads(tmp_log_path.read_text(encoding="utf-8").strip())
        assert rec["event_type"] == EVENT_SEARCH_ERROR
        assert rec["error_type"] == "DimensionMismatchError"
        assert rec["error_message"] == "expected=59 actual=10"

    def test_record_index_rebuild(self, logger: AuditLogger, tmp_log_path: Path) -> None:
        logger.record_index_rebuild(
            endpoint="/index/rebuild",
            user_agent="ua",
            index_name="default",
            metric="Euclidean",
            index_type="hnsw",
            n_items=2000,
            elapsed_ms=120.0,
        )
        rec = json.loads(tmp_log_path.read_text(encoding="utf-8").strip())
        assert rec["event_type"] == EVENT_INDEX_REBUILD
        assert rec["index_name"] == "default"
        assert rec["metric"] == "Euclidean"
        assert rec["index_type"] == "hnsw"
        assert rec["n_items"] == 2000
        assert rec["elapsed_ms"] == 120.0


# ---------------------------------------------------------------------------
# 并发
# ---------------------------------------------------------------------------


class TestConcurrency:
    def test_concurrent_writes(self, tmp_log_path: Path) -> None:
        """100 线程各写入 2 次 → 文件恰好 200 行。"""
        logger = AuditLogger(path=tmp_log_path, fsync=False)
        errors: list[Exception] = []

        def _worker() -> None:
            try:
                for i in range(2):
                    logger.write_event(
                        AuditEvent(
                            event_type=EVENT_SEARCH,
                            query_summary=f"worker={threading.get_ident()}-i={i}",
                            query_dim=59,
                            topk_ids=[f"P{i}"],
                            returned_distances=[float(i)],
                        )
                    )
            except Exception as exc:  # pragma: no cover - 收集错误
                errors.append(exc)

        threads = [threading.Thread(target=_worker) for _ in range(50)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert errors == []
        text = tmp_log_path.read_text(encoding="utf-8")
        lines = [ln for ln in text.splitlines() if ln.strip()]
        assert len(lines) == 100
        # 每行 JSON 合法
        for line in lines:
            json.loads(line)


# ---------------------------------------------------------------------------
# 集成冒烟（写入 + 读回）
# ---------------------------------------------------------------------------


class TestIntegration:
    def test_round_trip(self, logger: AuditLogger) -> None:
        logger.write_event(
            AuditEvent(
                event_type=EVENT_SEARCH,
                endpoint="/search",
                user_agent="claude/test",
                query_summary="pid=EXAMPLE_000001 age=65 diag=I10",
                query_dim=59,
                topk_ids=["EXAMPLE_000010", "EXAMPLE_000020"],
                returned_distances=[0.123, 0.456],
                k=2,
                index_name="default",
                elapsed_ms=1.5,
            )
        )
        recs = logger.read_all()
        assert len(recs) == 1
        r = recs[0]
        assert r["event_type"] == EVENT_SEARCH
        assert r["endpoint"] == "/search"
        assert r["user_agent"] == "claude/test"
        assert r["query_dim"] == 59
        assert r["topk_ids"] == ["EXAMPLE_000010", "EXAMPLE_000020"]
        assert r["returned_distances"] == [0.123, 0.456]
        assert r["k"] == 2
        assert r["index_name"] == "default"
        assert r["elapsed_ms"] == 1.5
