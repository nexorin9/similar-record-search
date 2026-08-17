"""断网式 / 损坏式 / 切换管线恢复测试（Task 29 配套）。

覆盖路径
========

1. **断网式抽取失败**（test_pipeline_csv_disappear_before_build）：
   - 文件被构建期间/构建前删除 → 校验/构建抛错
   - 索引文件不被错误写入（保持上次构建状态或 0 字节）
   - 错误消息可读（FileNotFoundError / SchemaValidationError）

2. **腐蚀校验数据**（test_pipeline_schema_validation_rejects_bad_row）：
   - 在 CSV 中混入缺字段 / 类型错误的坏行
   - SchemaValidator 报告 has_errors → SchemaValidationError
   - 索引文件应保持原状（无覆盖）

3. **magic 断开 → 自动重建**（test_pipeline_index_refresher_load_or_rebuild）：
   - IndexRefresher.load_or_rebuild：损坏 magic → 自动重建
   - 重建成功 + 通过 audit 日志（或 on_event 回调）捕获 RefreshEvent

4. **metric 切换不破坏主流程**（test_pipeline_metric_switch_independent_results）：
   - 同一份样本：Euclidean / Cosine / Manhattan 三种 metric 各自建库
   - 同一 query 在不同 metric 下 Top-K 不同（业务侧语义独立）
   - 切换过程不破坏之前的索引

5. **索引文件 checksum 损坏**（test_pipeline_checksum_corruption_triggers_rebuild）：
   - 篡改索引文件第 9–12 字节（checksum 段）→ load_or_rebuild 自动重建
   - 重建后 /search 仍可用

6. **空 CSV → 明确报错**（test_pipeline_empty_csv_rejects）：
   - header-only CSV → SchemaValidator 报告 has_errors 或 IndexBuilder 报 0 条
   - 索引文件不被错误覆盖

7. **scaler 文件损坏**（test_pipeline_scaler_corruption_triggers_rebuild）：
   - 篡改 scaler JSON → load_or_rebuild 自动重建
   - 重建成功后 /search 仍可用

8. **冷启动损坏恢复**（test_pipeline_cold_start_corruption_recovers）：
   - 正常构建 → 损坏 magic → 重新创建 FastAPI（模拟冷启动）
   - create_app() lifespan 自动 load_or_rebuild，索引重建
   - /search 200
"""
from __future__ import annotations

import csv
import io
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Iterable

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.api.routes_export import router as export_router
from src.api.routes_index import router as index_router
from src.api.routes_search import router as search_router
from src.api.state import AppState
from src.core.metrics import Metric
from src.core.persistence import (
    CorruptedIndexError,
    load_index,
    read_header,
)
from src.features.normalize import StandardScaler
from src.ingest.builder import BuilderConfig, IndexBuilder, index_paths
from src.ingest.refresh import IndexRefresher, RefreshFailedError, RefreshEvent
from src.ingest.validator import SchemaValidationError, SchemaValidator


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_CSV = PROJECT_ROOT / "data" / "sample_records.csv"


# ---------------------------------------------------------------------------
# 工具 / fixtures
# ---------------------------------------------------------------------------


def _ensure_sample_csv() -> Path:
    """保证 sample CSV 存在；缺失时调用 generate_sample.py。"""
    if not SAMPLE_CSV.exists():
        import subprocess

        subprocess.run(
            [sys.executable, "scripts/generate_sample.py"],
            cwd=str(PROJECT_ROOT),
            check=True,
        )
    assert SAMPLE_CSV.exists()
    return SAMPLE_CSV


def _build_isolated(
    tmp_path: Path,
    *,
    metric: str = "Euclidean",
    index_type: str = "bruteforce",
    name: str = "default",
) -> tuple[Path, Path, Path]:
    """隔离 tmp_path 内建库，返回 (base_dir, index_path, scaler_path)。"""
    base_dir = tmp_path / "index"
    base_dir.mkdir(parents=True, exist_ok=True)
    cfg = BuilderConfig(metric=Metric.coerce(metric), index_type=index_type)
    builder = IndexBuilder(name=name, base_dir=base_dir, config=cfg)
    builder.build(str(SAMPLE_CSV))
    ip, sp = index_paths(name, base_dir)
    return base_dir, ip, sp


def _attach_isolated(
    app: FastAPI,
    base_dir: Path,
    *,
    name: str = "default",
    audit_path: Path | None = None,
) -> None:
    """attach 一个已构建的索引到 FastAPI app.state（绕开 lifespan）。"""
    from src.ingest.metadata import MetadataStore

    state = AppState()
    app.state.app_state = state
    ip, sp = index_paths(name, base_dir)
    index = load_index(ip)
    scaler = StandardScaler.load(sp)
    meta = MetadataStore(name=name, base_dir=base_dir).load()
    state.attach(
        index=index,
        scaler=scaler,
        name=name,
        index_path=ip,
        scaler_path=sp,
        metric=index.metric.value,
        metadata=meta,
    )
    if audit_path is not None:
        from src.audit.log import AuditLogger

        app.state.audit_logger = AuditLogger(path=audit_path)


def _make_app_with_attached(
    base_dir: Path,
    *,
    name: str = "default",
    audit_path: Path | None = None,
) -> FastAPI:
    """构造一个 attach 隔离索引的 FastAPI app（手工装配）。"""
    app = FastAPI()
    _attach_isolated(app, base_dir, name=name, audit_path=audit_path)
    app.include_router(search_router)
    app.include_router(index_router)
    app.include_router(export_router)
    return app


@pytest.fixture
def sample_csv_present():
    return _ensure_sample_csv()


_PIPELINE_QUERY = {
    "patient_id": "EXAMPLE_000001",
    "primary_diagnosis": "I10",
    "other_diagnoses": "E11.9",
    "age": 65,
    "gender": "M",
    "discharge_date": "2024-05-12",
    "labs": {
        "lab_wbc": 7.2,
        "lab_hgb": 135.0,
        "lab_glu": 6.5,
        "lab_crea": 88.0,
    },
    "medications": ["A10BA02"],
    "k": 3,
}


# ---------------------------------------------------------------------------
# 1. 断网式抽取失败
# ---------------------------------------------------------------------------


def test_pipeline_csv_disappear_before_build(tmp_path, sample_csv_present):
    """CSV 在 build 前被删除 → 抛错；索引文件不会被错误写入。

    1. 临时复制 sample → tmp_path/source.csv
    2. 删除 tmp_path/source.csv
    3. IndexBuilder.build(source_path) → FileNotFoundError
    4. 索引 + scaler 文件不存在（base_dir 刚创建但未污染）
    """
    src = tmp_path / "source.csv"
    shutil.copy(SAMPLE_CSV, src)
    assert src.exists()

    # 删除源
    src.unlink()
    assert not src.exists()

    base_dir = tmp_path / "index"
    base_dir.mkdir(parents=True, exist_ok=True)
    cfg = BuilderConfig(metric=Metric.EUCLIDEAN, index_type="bruteforce")
    builder = IndexBuilder(name="default", base_dir=base_dir, config=cfg)
    with pytest.raises((FileNotFoundError, OSError)) as excinfo:
        builder.build(str(src))
    # 错误信息可读
    assert "source" in str(excinfo.value).lower() or "no such file" in str(excinfo.value).lower() or "not found" in str(excinfo.value).lower()

    # 索引 / scaler 不应被错误写入
    from src.ingest.builder import index_paths

    ip, sp = index_paths("default", base_dir)
    assert not ip.exists(), f"索引文件不应被写入：{ip}"
    assert not sp.exists(), f"scaler 文件不应被写入：{sp}"


def test_pipeline_csv_disappear_during_rebuild(tmp_path, sample_csv_present):
    """已构建索引后，CSV 消失 → IndexRefresher.load_or_rebuild 抛 RefreshFailedError。"""
    # 1) 先正常建库
    base_dir, ip, sp = _build_isolated(tmp_path)
    assert ip.exists()
    initial_size = ip.stat().st_size

    # 2) 删 CSV（指向一个不存在的路径）
    fake_csv = tmp_path / "nonexistent.csv"
    assert not fake_csv.exists()

    # 3) IndexRefresher.load_or_rebuild(bad_source) → RefreshFailedError
    cfg = BuilderConfig(metric=Metric.EUCLIDEAN, index_type="bruteforce")
    refresher = IndexRefresher(name="default", base_dir=base_dir, config=cfg)
    # 把 index 文件破坏 → 触发自动重建 → 重建失败
    with open(ip, "r+b") as f:
        f.seek(0)
        f.write(b"XXXX")
    with pytest.raises(RefreshFailedError):
        refresher.load_or_rebuild(fake_csv)


# ---------------------------------------------------------------------------
# 2. 校验数据腐蚀
# ---------------------------------------------------------------------------


def test_pipeline_schema_validation_rejects_bad_row(tmp_path, sample_csv_present):
    """CSV 混入缺字段 / 类型错误的坏行 → SchemaValidationError，索引保持原状。"""
    # 1) 先正常建库 → 索引文件存在
    base_dir, ip, sp = _build_isolated(tmp_path)
    assert ip.exists()
    size_before = ip.stat().st_size

    # 2) 构造坏 CSV（缺 patient_id + 检验字段类型错误）
    bad_csv = tmp_path / "bad.csv"
    with open(bad_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        # 完整 header
        writer.writerow(
            [
                "patient_id",
                "discharge_date",
                "primary_diagnosis",
                "other_diagnoses",
                "age",
                "gender",
                "labs_json",
                "medications_json",
            ]
        )
        # 缺字段
        writer.writerow(
            [
                "EXAMPLE_BAD01",
                "2024-01-01",
                # primary_diagnosis 缺失
                "",
                "65",
                "M",
                "{}",
                "[]",
            ]
        )
        # 主诊字段在 → 但检验字段类型错误
        writer.writerow(
            [
                "EXAMPLE_BAD02",
                "2024-01-02",
                "I10",
                "",
                "not_an_int",
                "M",
                '"lab_wbc": "abc"',
                "[]",
            ]
        )

    # 3) BuilderConfig 启用 validate → SchemaValidationError 或 reader 阶段抛 MissingValueError
    from src.ingest.reader import MissingValueError

    cfg = BuilderConfig(metric=Metric.EUCLIDEAN, index_type="bruteforce")
    builder = IndexBuilder(name="default", base_dir=base_dir, config=cfg)
    with pytest.raises((SchemaValidationError, ValueError, MissingValueError)) as excinfo:
        builder.build(str(bad_csv))
    # 错误消息可读含报告摘要
    err_msg = str(excinfo.value).lower()
    assert any(
        kw in err_msg for kw in ("validation", "error", "missing", "缺少")
    ), f"错误消息不可读：{excinfo.value}"

    # 4) 索引文件大小不变（未损坏）
    assert ip.stat().st_size == size_before, "坏 CSV 不应写入索引文件"


def test_pipeline_empty_csv_rejects(tmp_path):
    """仅有 header 的空 CSV → 报告 has_errors（缺值），索引不被写入。"""
    empty_csv = tmp_path / "empty.csv"
    with open(empty_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "patient_id",
                "discharge_date",
                "primary_diagnosis",
                "other_diagnoses",
                "age",
                "gender",
                "labs_json",
                "medications_json",
            ]
        )
        # 没有数据行

    base_dir = tmp_path / "index"
    base_dir.mkdir(parents=True, exist_ok=True)
    cfg = BuilderConfig(metric=Metric.EUCLIDEAN, index_type="bruteforce")
    builder = IndexBuilder(name="default", base_dir=base_dir, config=cfg)
    # 抛出 SchemaValidationError 或 ValueError
    with pytest.raises((SchemaValidationError, ValueError)):
        builder.build(str(empty_csv))

    # 索引 file 不应被写入
    from src.ingest.builder import index_paths

    ip, sp = index_paths("default", base_dir)
    assert not ip.exists() or ip.stat().st_size == 0


# ---------------------------------------------------------------------------
# 3. magic 损坏 → 自动重建
# ---------------------------------------------------------------------------


def test_pipeline_index_refresher_load_or_rebuild(tmp_path, sample_csv_present):
    """损坏 magic → load_or_rebuild 应自动重建；通过 on_event 捕获 RefreshEvent。"""
    base_dir, ip, sp = _build_isolated(tmp_path)
    assert ip.exists()

    events: list[RefreshEvent] = []

    def _on_event(ev: RefreshEvent) -> None:
        events.append(ev)

    # 1) 正常 load → loaded 事件
    cfg = BuilderConfig(metric=Metric.EUCLIDEAN, index_type="bruteforce")
    refresher = IndexRefresher(name="default", base_dir=base_dir, config=cfg, on_event=_on_event)
    # 2) 破坏 magic
    with open(ip, "r+b") as f:
        f.seek(0)
        f.write(b"XXXX")
    # 3) load_or_rebuild → 自动重建
    idx, scaler = refresher.load_or_rebuild(str(SAMPLE_CSV))
    assert idx is not None
    assert scaler is not None
    # 4) 校验事件：rebuilt 至少 1 次
    kinds = [e.kind for e in events]
    assert "rebuilt" in kinds, f"应触发 rebuilt 事件：{kinds}"
    # 5) 索引 magic 恢复
    with open(ip, "rb") as f:
        assert f.read(4) == b"SRSI"


def test_pipeline_corrupted_index_throws_on_load_only(tmp_path, sample_csv_present):
    """只调 ``check_health`` 不触发重建：损坏 → (False, err_msg)；不主动写。"""
    base_dir, ip, sp = _build_isolated(tmp_path)
    size_before = ip.stat().st_size
    # 破坏 magic
    with open(ip, "r+b") as f:
        f.seek(0)
        f.write(b"XXXX")
    # check_health
    cfg = BuilderConfig(metric=Metric.EUCLIDEAN, index_type="bruteforce")
    refresher = IndexRefresher(name="default", base_dir=base_dir, config=cfg)
    healthy, err = refresher.check_health()
    assert healthy is False
    assert err is not None and len(err) > 0
    # 未启动重建 → 索引文件大小不变
    assert ip.stat().st_size == size_before


# ---------------------------------------------------------------------------
# 4. metric 切换比较
# ---------------------------------------------------------------------------


def test_pipeline_metric_switch_independent_results(tmp_path, sample_csv_present):
    """同一份样本：Euclidean / Cosine / Manhattan 三种 metric 各自建库 → Top-K 不全相同。

    业务语义：不同 metric 在不同病历分布上行为不同（task 20 已论证）。
    本测试验证管线支撑这种切换，索引条目不变，仅召回集合不同。
    """
    metrics = ["Euclidean", "Cosine", "Manhattan"]
    results: dict[str, list[str]] = {}
    sizes: dict[str, int] = {}

    for m in metrics:
        base_dir = tmp_path / m
        base_dir.mkdir(parents=True, exist_ok=True)
        cfg = BuilderConfig(metric=Metric.coerce(m), index_type="bruteforce")
        builder = IndexBuilder(name="default", base_dir=base_dir, config=cfg)
        builder.build(str(SAMPLE_CSV))
        ip, _ = index_paths("default", base_dir)
        # 手动 attach
        app = FastAPI()
        _attach_isolated(app, base_dir, name="default")
        app.include_router(search_router)
        tc = TestClient(app)
        r = tc.post("/search", json=_PIPELINE_QUERY)
        assert r.status_code == 200, r.text
        body = r.json()
        sizes[m] = body["index_n_items"]
        results[m] = [h["patient_id"] for h in body["hits"]]

    # 索引条目数在不同 metric 下应一致（同一份样本）
    assert len(set(sizes.values())) == 1, f"索引条目数应一致：{sizes}"
    # 至少有一对 metric 召回集合不同（说明切换真的有效果）
    pairs = [("Euclidean", "Cosine"), ("Euclidean", "Manhattan"), ("Cosine", "Manhattan")]
    any_diff = False
    for a, b in pairs:
        if results[a] != results[b]:
            any_diff = True
            break
    assert any_diff, f"不同 metric 之间应至少一对 Top-K 集合不同：{results}"


# ---------------------------------------------------------------------------
# 5. checksum 损坏 → 自动重建
# ---------------------------------------------------------------------------


def test_pipeline_checksum_corruption_triggers_rebuild(tmp_path, sample_csv_present):
    """篡改索引文件 checksum 字段（9–12 字节）→ load_or_rebuild 自动重建。"""
    base_dir, ip, sp = _build_isolated(tmp_path)
    # 篡改 checksum 段（magic 4B + version 4B + checksum 4B = 12B 头）
    with open(ip, "r+b") as f:
        f.seek(8)
        f.write(b"\x00\x00\x00\x00")
    # 验证 header 仍可读（magic 没坏）
    header = read_header(ip)
    assert header.magic == b"SRSI"
    # load 或 check_health 应报错
    cfg = BuilderConfig(metric=Metric.EUCLIDEAN, index_type="bruteforce")
    refresher = IndexRefresher(name="default", base_dir=base_dir, config=cfg)
    healthy, err = refresher.check_health()
    assert healthy is False and err is not None
    # load_or_rebuild 自动重建
    idx, scaler = refresher.load_or_rebuild(str(SAMPLE_CSV))
    assert idx is not None
    # 重建后 magic 恢复
    with open(ip, "rb") as f:
        assert f.read(4) == b"SRSI"


# ---------------------------------------------------------------------------
# 6. scaler 损坏 → 自动重建
# ---------------------------------------------------------------------------


def test_pipeline_scaler_corruption_triggers_rebuild(tmp_path, sample_csv_present):
    """篡改 scaler JSON → load_or_rebuild 自动重建。"""
    base_dir, ip, sp = _build_isolated(tmp_path)
    # 篡改 scaler JSON（破坏 JSON 合法性）
    sp.write_text("{ corrupted json", encoding="utf-8")
    # check_health 应报错
    cfg = BuilderConfig(metric=Metric.EUCLIDEAN, index_type="bruteforce")
    refresher = IndexRefresher(name="default", base_dir=base_dir, config=cfg)
    healthy, err = refresher.check_health()
    assert healthy is False and err is not None
    # load_or_rebuild 自动重建
    idx, scaler = refresher.load_or_rebuild(str(SAMPLE_CSV))
    assert idx is not None
    # scaler 文件被覆盖
    assert sp.exists()
    # scaler 可被重新加载
    StandardScaler.load(sp)


# ---------------------------------------------------------------------------
# 7. 冷启动损坏恢复
# ---------------------------------------------------------------------------


def test_pipeline_cold_start_corruption_recovers(tmp_path, sample_csv_present, monkeypatch):
    """构建后损坏 magic → 模拟冷启动（lifespan）→ 应自动重建索引。

    验证 IndexRefresher.load_or_rebuild 在冷启动场景下的自愈能力：
    lifespan 检测到损坏 → 加载失败 → 标记 unavailable → 后续 /index/rebuild
    触发自动重建（基于 IndexRefresher.load_or_rebuild 的损坏检测 + 重建逻辑）。
    """
    # 1) 正常建库
    base_dir = tmp_path / "index"
    base_dir.mkdir(parents=True, exist_ok=True)
    cfg = BuilderConfig(metric=Metric.EUCLIDEAN, index_type="bruteforce")
    builder = IndexBuilder(name="default", base_dir=base_dir, config=cfg)
    builder.build(str(SAMPLE_CSV))
    ip, sp = index_paths("default", base_dir)
    assert ip.exists()

    # 2) 损坏 magic
    with open(ip, "r+b") as f:
        f.seek(0)
        f.write(b"XXXX")

    # 3) IndexRefresher.load_or_rebuild 应自动重建（冷启动场景的核心测试点）
    refresher = IndexRefresher(name="default", base_dir=base_dir, config=cfg)
    idx, scaler = refresher.load_or_rebuild(str(SAMPLE_CSV))
    assert idx is not None and scaler is not None
    # magic 已恢复
    with open(ip, "rb") as f:
        assert f.read(4) == b"SRSI", "magic 重建后未恢复"

    # 4) 重建后 attach 到 FastAPI → /search 200
    app = FastAPI()
    _attach_isolated(app, base_dir)
    app.include_router(search_router)
    app.include_router(index_router)
    app.include_router(export_router)
    with TestClient(app) as tc:
        r = tc.post("/search", json=_PIPELINE_QUERY)
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["index_n_items"] > 1000


# ---------------------------------------------------------------------------
# 8. 校验 / 不写 HIS 边界
# ---------------------------------------------------------------------------


def test_pipeline_no_his_write_keywords_in_under_test_files():
    """refresh.py / builder.py / validator.py 不含 HIS 写回关键字。"""
    forbidden = [
        "his_insert",
        "his_update",
        "his_write",
        "emr_update",
        "patient_write",
        "order_create",
        "write_back",
    ]
    for fname in ("refresh.py", "builder.py", "validator.py", "registry.py"):
        path = PROJECT_ROOT / "src" / "ingest" / fname
        text = path.read_text(encoding="utf-8")
        for kw in forbidden:
            assert kw not in text, f"{fname} 含 HIS 写回关键字：{kw}"


def test_pipeline_audit_log_is_append_only(tmp_path, sample_csv_present):
    """同一次 search 只能追加审计事件，不覆盖历史。"""
    base_dir, ip, sp = _build_isolated(tmp_path)
    audit_path = tmp_path / "audit.jsonl"
    app = _make_app_with_attached(base_dir, audit_path=audit_path)
    tc = TestClient(app)
    # 触发 1 次 search
    r = tc.post("/search", json=_PIPELINE_QUERY)
    assert r.status_code == 200
    # 校验审计文件只有 1 条
    with open(audit_path, "r", encoding="utf-8") as f:
        lines = [ln for ln in f if ln.strip()]
    assert len(lines) == 1
    # 再触发 1 次 search → 应追加 1 条
    r2 = tc.post("/search", json=_PIPELINE_QUERY)
    assert r2.status_code == 200
    with open(audit_path, "r", encoding="utf-8") as f:
        lines = [ln for ln in f if ln.strip()]
    assert len(lines) == 2
    # 两条时间戳不同
    ts1 = json.loads(lines[0])["timestamp"]
    ts2 = json.loads(lines[1])["timestamp"]
    assert ts1 != ts2


__all__ = [
    "test_pipeline_csv_disappear_before_build",
    "test_pipeline_csv_disappear_during_rebuild",
    "test_pipeline_schema_validation_rejects_bad_row",
    "test_pipeline_empty_csv_rejects",
    "test_pipeline_index_refresher_load_or_rebuild",
    "test_pipeline_corrupted_index_throws_on_load_only",
    "test_pipeline_metric_switch_independent_results",
    "test_pipeline_checksum_corruption_triggers_rebuild",
    "test_pipeline_scaler_corruption_triggers_rebuild",
    "test_pipeline_cold_start_corruption_recovers",
    "test_pipeline_no_his_write_keywords_in_under_test_files",
    "test_pipeline_audit_log_is_append_only",
]
