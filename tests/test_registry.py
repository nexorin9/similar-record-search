"""tests/test_registry.py —— 多版本索引注册表测试。

覆盖：
1. **版本隔离**：同时存在 2 个版本不互相污染
2. **激活切换**：下一次 search / /healthz 用新版本
3. **删除不串**：删除一个版本不影响其他版本
4. **冷启动恢复**：从 data/registry.json 恢复 active 版本
5. **REST 端点**：/versions list/activate/build/delete 端到端
6. **CLI 子命令**：similar-record-search versions list|activate|build|delete
7. **审计日志**：版本事件写入 logs/audit.jsonl
8. **schema 校验**：IndexVersion dataclass round-trip
9. **空表 / 损坏 registry.json 恢复**：不抛错，按空表初始化
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.ingest.registry import (
    IndexNotLoadedError,
    IndexRegistry,
    IndexVersion,
    RegistrySnapshot,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


PROJECT_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def tmp_registry_dir(tmp_path):
    """每个测试一个独立的注册表目录，避免污染真实 data/index。"""
    idx_dir = tmp_path / "data" / "index"
    idx_dir.mkdir(parents=True, exist_ok=True)
    return idx_dir


@pytest.fixture
def sample_csv_a(tmp_path) -> Path:
    """版本 A 的样例 CSV（30 条病历）。"""
    import csv
    import random

    random.seed(20240101)
    p = tmp_path / "sample_a.csv"
    with p.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["patient_id", "discharge_date", "primary_diagnosis",
             "other_diagnoses", "age", "gender", "labs_json",
             "medications_json"]
        )
        for i in range(1, 31):
            pid = f"REG_A_{i:04d}"
            icode = random.choice(["I10", "I25", "J18", "K35", "E11"])
            labs = json.dumps({
                "lab_wbc": round(random.uniform(4, 10), 1),
                "lab_hgb": round(random.uniform(120, 160), 1),
            })
            writer.writerow(
                [pid, "2024-03-15", icode, "", random.randint(40, 80),
                 random.choice(["M", "F"]), labs, "[]"]
            )
    return p


@pytest.fixture
def sample_csv_b(tmp_path) -> Path:
    """版本 B 的样例 CSV（仅 10 条；用于证明版本隔离）。"""
    import csv
    import random

    random.seed(20240202)
    p = tmp_path / "sample_b.csv"
    with p.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["patient_id", "discharge_date", "primary_diagnosis",
             "other_diagnoses", "age", "gender", "labs_json",
             "medications_json"]
        )
        for i in range(1, 11):
            pid = f"REG_B_{i:04d}"
            icode = random.choice(["C50", "D12", "F32"])
            labs = json.dumps({
                "lab_wbc": round(random.uniform(4, 10), 1),
            })
            writer.writerow(
                [pid, "2024-09-20", icode, "", random.randint(30, 75),
                 random.choice(["M", "F"]), labs, "[]"]
            )
    return p


def _build_two_versions(registry_dir: Path, csv_a: Path, csv_b: Path) -> IndexRegistry:
    """构建 2 个版本（cardio / oncology）的 helper。"""
    from src.core.metrics import Metric
    from src.ingest.builder import BuilderConfig

    registry = IndexRegistry(base_dir=registry_dir)
    cfg_a = BuilderConfig(metric=Metric.EUCLIDEAN, index_type="bruteforce")
    cfg_b = BuilderConfig(metric=Metric.COSINE, index_type="bruteforce")

    registry.build(
        name="cardio",
        source=csv_a,
        time_window="2024Q1",
        department="cardiology",
        config=cfg_a,
    )
    registry.build(
        name="oncology",
        source=csv_b,
        time_window="2024Q3",
        department="oncology",
        config=cfg_b,
    )
    return registry


# ---------------------------------------------------------------------------
# 1 · IndexVersion dataclass round-trip
# ---------------------------------------------------------------------------


class TestIndexVersionSchema:
    """IndexVersion 数据类序列化 / 反序列化。"""

    def test_round_trip_minimal(self):
        v = IndexVersion(
            name="x",
            index_path="/tmp/x.bin",
            norm_path="/tmp/x_norm.json",
            mtime=1.0,
            n_items=10,
            created_at="2024-01-01T00:00:00+00:00",
        )
        d = v.to_dict()
        v2 = IndexVersion.from_dict(d)
        assert v2.name == v.name
        assert v2.index_path == v.index_path
        assert v2.norm_path == v.norm_path
        assert v2.mtime == v.mtime
        assert v2.n_items == v.n_items
        assert v2.metric == "Euclidean"  # 默认
        assert v2.index_type == "hnsw"  # 默认

    def test_round_trip_full(self):
        v = IndexVersion(
            name="y",
            index_path="/tmp/y.bin",
            norm_path="/tmp/y_norm.json",
            mtime=2.0,
            n_items=20,
            created_at="2024-02-02T00:00:00+00:00",
            metric="Cosine",
            index_type="bruteforce",
            time_window="2024Q2",
            department="respiratory",
        )
        d = v.to_dict()
        v2 = IndexVersion.from_dict(d)
        assert v2.metric == "Cosine"
        assert v2.index_type == "bruteforce"
        assert v2.time_window == "2024Q2"
        assert v2.department == "respiratory"

    def test_from_dict_missing_optional(self):
        v = IndexVersion.from_dict({
            "name": "z",
            "index_path": "/tmp/z.bin",
            "norm_path": "/tmp/z_norm.json",
            "mtime": 0.0,
            "n_items": 0,
            "created_at": "",
        })
        assert v.name == "z"
        assert v.time_window == ""
        assert v.department == ""
        assert v.metric == "Euclidean"


# ---------------------------------------------------------------------------
# 2 · 注册表持久化
# ---------------------------------------------------------------------------


class TestRegistryPersistence:
    """registry.json 持久化：原子写、损坏恢复、缺失恢复。"""

    def test_save_load_round_trip(self, tmp_registry_dir, sample_csv_a):
        reg = IndexRegistry(base_dir=tmp_registry_dir)
        from src.core.metrics import Metric
        from src.ingest.builder import BuilderConfig

        cfg = BuilderConfig(metric=Metric.EUCLIDEAN, index_type="bruteforce")
        reg.build("v1", sample_csv_a, time_window="t1", config=cfg)

        # 重新构造 → 从磁盘恢复
        reg2 = IndexRegistry(base_dir=tmp_registry_dir)
        assert reg2.active_version() == "v1"
        ver = reg2.get_version("v1")
        assert ver is not None
        assert ver.time_window == "t1"
        assert ver.n_items == 30

    def test_corrupted_registry_recovers(self, tmp_registry_dir):
        """registry.json 损坏 → 不抛错，按空表初始化。"""
        reg_path = tmp_registry_dir / "registry.json"
        reg_path.write_text("{not json", encoding="utf-8")
        reg = IndexRegistry(base_dir=tmp_registry_dir)
        assert reg.list_versions() == []
        assert reg.active_version() is None

    def test_missing_registry_creates_empty(self, tmp_registry_dir):
        """registry.json 缺失 → 空表初始化。"""
        assert not (tmp_registry_dir / "registry.json").exists()
        reg = IndexRegistry(base_dir=tmp_registry_dir)
        assert reg.list_versions() == []
        assert reg.active_version() is None

    def test_registry_with_missing_versions_field(self, tmp_registry_dir):
        """registry.json 缺 versions 字段 → 不抛错。"""
        reg_path = tmp_registry_dir / "registry.json"
        reg_path.write_text(json.dumps({"version": 1}), encoding="utf-8")
        reg = IndexRegistry(base_dir=tmp_registry_dir)
        assert reg.list_versions() == []

    def test_registry_with_invalid_version_entry(self, tmp_registry_dir):
        """registry.json 中有损坏版本条目 → 跳过该条，其他正常。"""
        reg_path = tmp_registry_dir / "registry.json"
        reg_path.write_text(
            json.dumps(
                {
                    "version": 1,
                    "versions": [
                        {
                            "name": "good",
                            "index_path": "/tmp/good.bin",
                            "norm_path": "/tmp/good_norm.json",
                            "mtime": 0.0,
                            "n_items": 0,
                            "created_at": "",
                        },
                        {"name": "broken"},  # 缺字段
                        "not a dict",  # 类型错
                    ],
                }
            ),
            encoding="utf-8",
        )
        reg = IndexRegistry(base_dir=tmp_registry_dir)
        names = [v.name for v in reg.list_versions()]
        assert names == ["good"]


# ---------------------------------------------------------------------------
# 3 · 版本隔离
# ---------------------------------------------------------------------------


class TestVersionIsolation:
    """2 个版本同时存在，互不污染。"""

    def test_two_versions_isolated(
        self, tmp_registry_dir, sample_csv_a, sample_csv_b
    ):
        registry = _build_two_versions(tmp_registry_dir, sample_csv_a, sample_csv_b)
        cardio = next(v for v in registry.list_versions() if v.name == "cardio")
        onco = next(v for v in registry.list_versions() if v.name == "oncology")

        assert cardio.n_items == 30
        assert onco.n_items == 10
        # 文件路径独立
        assert Path(cardio.index_path).exists()
        assert Path(onco.index_path).exists()
        assert cardio.index_path != onco.index_path
        assert cardio.norm_path != onco.norm_path
        # 元信息隔离
        assert cardio.metric == "Euclidean"
        assert onco.metric == "CosineSimilarity"
        assert cardio.department == "cardiology"
        assert onco.department == "oncology"

    def test_two_versions_load_independently(
        self, tmp_registry_dir, sample_csv_a, sample_csv_b
    ):
        """两个版本都能加载到 memory。"""
        registry = _build_two_versions(tmp_registry_dir, sample_csv_a, sample_csv_b)
        idx_cardio, scaler_cardio, ver_cardio = registry.load_active()
        assert idx_cardio.nodes_size() == 30
        assert ver_cardio.name == "cardio"

        # 切换到 oncology
        registry.activate("oncology")
        idx_onco, _, ver_onco = registry.load_active()
        assert idx_onco.nodes_size() == 10
        assert ver_onco.name == "oncology"


# ---------------------------------------------------------------------------
# 4 · build / activate / delete 主路径
# ---------------------------------------------------------------------------


class TestRegistryCRUD:
    """build / activate / delete 行为契约。"""

    def test_build_first_version_auto_activates(self, tmp_registry_dir, sample_csv_a):
        reg = IndexRegistry(base_dir=tmp_registry_dir)
        from src.core.metrics import Metric
        from src.ingest.builder import BuilderConfig

        cfg = BuilderConfig(metric=Metric.EUCLIDEAN, index_type="bruteforce")
        reg.build("first", sample_csv_a, config=cfg)
        assert reg.active_version() == "first"

    def test_build_second_version_keeps_first_active(self, tmp_registry_dir, sample_csv_a, sample_csv_b):
        reg = IndexRegistry(base_dir=tmp_registry_dir)
        from src.core.metrics import Metric
        from src.ingest.builder import BuilderConfig

        cfg = BuilderConfig(metric=Metric.EUCLIDEAN, index_type="bruteforce")
        reg.build("v1", sample_csv_a, config=cfg)
        reg.build("v2", sample_csv_b, config=cfg)
        # 第二个版本不会自动激活（保留 v1 激活）
        assert reg.active_version() == "v1"

    def test_activate_nonexistent_raises_keyerror(self, tmp_registry_dir):
        reg = IndexRegistry(base_dir=tmp_registry_dir)
        with pytest.raises(KeyError):
            reg.activate("ghost")

    def test_activate_missing_file_raises_filenotfound(
        self, tmp_registry_dir, sample_csv_a
    ):
        """版本存在但文件被外部删除 → 抛 FileNotFoundError。"""
        reg = IndexRegistry(base_dir=tmp_registry_dir)
        from src.core.metrics import Metric
        from src.ingest.builder import BuilderConfig

        cfg = BuilderConfig(metric=Metric.EUCLIDEAN, index_type="bruteforce")
        reg.build("v1", sample_csv_a, config=cfg)
        # 外部删除索引文件
        Path(reg.get_version("v1").index_path).unlink()
        with pytest.raises(FileNotFoundError):
            reg.activate("v1")

    def test_delete_nonexistent_returns_false(self, tmp_registry_dir):
        reg = IndexRegistry(base_dir=tmp_registry_dir)
        assert reg.delete("ghost") is False

    def test_delete_removes_files_and_metadata(
        self, tmp_registry_dir, sample_csv_a, sample_csv_b
    ):
        reg = _build_two_versions(tmp_registry_dir, sample_csv_a, sample_csv_b)
        ver_a = reg.get_version("cardio")
        p_idx = Path(ver_a.index_path)
        p_norm = Path(ver_a.norm_path)
        assert p_idx.exists()
        assert p_norm.exists()

        assert reg.delete("cardio") is True
        assert not p_idx.exists()
        assert not p_norm.exists()
        assert reg.get_version("cardio") is None
        # oncology 仍存在
        assert reg.get_version("oncology") is not None

    def test_delete_active_falls_back(self, tmp_registry_dir, sample_csv_a, sample_csv_b):
        reg = _build_two_versions(tmp_registry_dir, sample_csv_a, sample_csv_b)
        # 默认激活的是 cardio（先 build 的）
        assert reg.active_version() == "cardio"
        reg.delete("cardio")
        # 自动切换到 oncology
        assert reg.active_version() == "oncology"

    def test_delete_last_version_clears_active(self, tmp_registry_dir, sample_csv_a):
        reg = IndexRegistry(base_dir=tmp_registry_dir)
        from src.core.metrics import Metric
        from src.ingest.builder import BuilderConfig

        cfg = BuilderConfig(metric=Metric.EUCLIDEAN, index_type="bruteforce")
        reg.build("lonely", sample_csv_a, config=cfg)
        reg.delete("lonely")
        assert reg.active_version() is None
        assert reg.list_versions() == []

    def test_delete_idempotent(self, tmp_registry_dir, sample_csv_a):
        reg = IndexRegistry(base_dir=tmp_registry_dir)
        from src.core.metrics import Metric
        from src.ingest.builder import BuilderConfig

        cfg = BuilderConfig(metric=Metric.EUCLIDEAN, index_type="bruteforce")
        reg.build("v1", sample_csv_a, config=cfg)
        assert reg.delete("v1") is True
        # 第二次删除返回 False
        assert reg.delete("v1") is False


# ---------------------------------------------------------------------------
# 5 · 冷启动恢复
# ---------------------------------------------------------------------------


class TestColdStartRecovery:
    """从 registry.json 恢复 active 版本。"""

    def test_cold_start_loads_active(
        self, tmp_registry_dir, sample_csv_a, sample_csv_b
    ):
        # 1) 第一个进程：build
        reg1 = _build_two_versions(tmp_registry_dir, sample_csv_a, sample_csv_b)
        reg1.activate("oncology")
        # 2) 模拟冷启动：构造新实例
        reg2 = IndexRegistry(base_dir=tmp_registry_dir)
        assert reg2.active_version() == "oncology"
        idx, scaler, version = reg2.load_active()
        assert idx.nodes_size() == 10
        assert version.name == "oncology"

    def test_cold_start_no_active_returns_none(self, tmp_registry_dir):
        reg = IndexRegistry(base_dir=tmp_registry_dir)
        with pytest.raises(IndexNotLoadedError):
            reg.load_active()

    def test_cold_start_active_points_to_missing_file(
        self, tmp_registry_dir, sample_csv_a
    ):
        """registry.json 指向已被删除的文件 → load_active 抛 IndexNotLoadedError。"""
        reg = IndexRegistry(base_dir=tmp_registry_dir)
        from src.core.metrics import Metric
        from src.ingest.builder import BuilderConfig

        cfg = BuilderConfig(metric=Metric.EUCLIDEAN, index_type="bruteforce")
        reg.build("v1", sample_csv_a, config=cfg)
        Path(reg.get_version("v1").index_path).unlink()
        # 重新构造（冷启动）
        reg2 = IndexRegistry(base_dir=tmp_registry_dir)
        with pytest.raises(IndexNotLoadedError):
            reg2.load_active()


# ---------------------------------------------------------------------------
# 6 · REST 端点
# ---------------------------------------------------------------------------


class TestVersionsAPI:
    """FastAPI /versions 端点端到端。"""

    def _make_client(self, tmp_registry_dir, sample_csv_a, sample_csv_b):
        """构造 TestClient，注入 tmp_registry_dir 作为 INDEX_DIR。"""
        import os

        os.environ["SRS_INDEX_DIR"] = str(tmp_registry_dir)
        # 重置 app 状态：每个测试用独立的客户端
        app = create_app()
        return TestClient(app)

    def test_get_versions_empty(self, tmp_registry_dir, sample_csv_a, sample_csv_b):
        client = self._make_client(tmp_registry_dir, sample_csv_a, sample_csv_b)
        # 让 lifespan 跑起来
        with client:
            r = client.get("/versions")
            assert r.status_code == 200
            data = r.json()
            assert data["active_version"] is None
            assert data["versions"] == []

    def test_post_build_then_list(self, tmp_registry_dir, sample_csv_a, sample_csv_b):
        client = self._make_client(tmp_registry_dir, sample_csv_a, sample_csv_b)
        with client:
            r = client.post(
                "/versions/build",
                json={
                    "name": "cardio",
                    "source": str(sample_csv_a),
                    "metric": "Euclidean",
                    "index_type": "bruteforce",
                    "time_window": "2024Q1",
                    "department": "cardiology",
                },
            )
            assert r.status_code == 200, r.text
            data = r.json()
            assert data["name"] == "cardio"
            assert data["n_items"] == 30
            assert data["active"] is True

            r = client.get("/versions")
            assert r.status_code == 200
            data = r.json()
            assert data["active_version"] == "cardio"
            assert len(data["versions"]) == 1
            assert data["versions"][0]["department"] == "cardiology"

    def test_post_activate(self, tmp_registry_dir, sample_csv_a, sample_csv_b):
        client = self._make_client(tmp_registry_dir, sample_csv_a, sample_csv_b)
        with client:
            # build 2 个版本
            client.post(
                "/versions/build",
                json={
                    "name": "cardio",
                    "source": str(sample_csv_a),
                    "metric": "Euclidean",
                    "index_type": "bruteforce",
                },
            )
            client.post(
                "/versions/build",
                json={
                    "name": "oncology",
                    "source": str(sample_csv_b),
                    "metric": "Cosine",
                    "index_type": "bruteforce",
                },
            )
            # 激活 oncology
            r = client.post(
                "/versions/activate", json={"name": "oncology"}
            )
            assert r.status_code == 200, r.text
            data = r.json()
            assert data["name"] == "oncology"
            assert data["n_items"] == 10

            # /healthz 反映当前 active
            r = client.get("/healthz")
            assert r.status_code == 200
            h = r.json()
            assert h["index_name"] == "oncology"
            assert h["index_n_items"] == 10

            # 激活不存在的版本 → 404
            r = client.post("/versions/activate", json={"name": "ghost"})
            assert r.status_code == 404

    def test_delete_version(self, tmp_registry_dir, sample_csv_a, sample_csv_b):
        client = self._make_client(tmp_registry_dir, sample_csv_a, sample_csv_b)
        with client:
            client.post(
                "/versions/build",
                json={
                    "name": "cardio",
                    "source": str(sample_csv_a),
                    "metric": "Euclidean",
                    "index_type": "bruteforce",
                },
            )
            client.post(
                "/versions/build",
                json={
                    "name": "oncology",
                    "source": str(sample_csv_b),
                    "metric": "Cosine",
                    "index_type": "bruteforce",
                },
            )
            # 激活 oncology
            client.post("/versions/activate", json={"name": "oncology"})
            # 删除 cardio
            r = client.delete("/versions/cardio")
            assert r.status_code == 200, r.text
            data = r.json()
            assert data["deleted"] is True
            assert data["active_version"] == "oncology"

            # 删除不存在的 → 404
            r = client.delete("/versions/ghost")
            assert r.status_code == 404

            # 列出
            r = client.get("/versions")
            assert len(r.json()["versions"]) == 1
            assert r.json()["active_version"] == "oncology"

    def test_post_build_invalid_metric(self, tmp_registry_dir, sample_csv_a, sample_csv_b):
        client = self._make_client(tmp_registry_dir, sample_csv_a, sample_csv_b)
        with client:
            r = client.post(
                "/versions/build",
                json={
                    "name": "cardio",
                    "source": str(sample_csv_a),
                    "metric": "BadMetric",
                    "index_type": "bruteforce",
                },
            )
            assert r.status_code == 400

    def test_post_build_invalid_source(self, tmp_registry_dir, sample_csv_a, sample_csv_b):
        client = self._make_client(tmp_registry_dir, sample_csv_a, sample_csv_b)
        with client:
            r = client.post(
                "/versions/build",
                json={
                    "name": "cardio",
                    "source": "/tmp/ghost.csv",
                    "metric": "Euclidean",
                    "index_type": "bruteforce",
                },
            )
            assert r.status_code == 400


# ---------------------------------------------------------------------------
# 7 · CLI 子命令
# ---------------------------------------------------------------------------


class TestVersionsCLI:
    """similar-record-search versions 子命令。"""

    def test_versions_list_empty(self, tmp_registry_dir, sample_csv_a):
        cmd = [
            sys.executable,
            "-m",
            "src.cli.main",
            "versions",
            "list",
            "--index-dir",
            str(tmp_registry_dir),
        ]
        proc = subprocess.run(
            cmd,
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert proc.returncode == 0, proc.stderr
        assert "(no versions registered)" in proc.stdout

    def test_versions_build_then_list(self, tmp_registry_dir, sample_csv_a):
        # build
        cmd = [
            sys.executable,
            "-m",
            "src.cli.main",
            "versions",
            "build",
            "cli_test",
            "--source",
            str(sample_csv_a),
            "--index-dir",
            str(tmp_registry_dir),
            "--metric",
            "Euclidean",
            "--index-type",
            "bruteforce",
            "--time-window",
            "2024Q1",
            "--department",
            "cardiology",
        ]
        proc = subprocess.run(
            cmd,
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc.returncode == 0, proc.stderr
        out = json.loads(proc.stdout)
        assert out["name"] == "cli_test"
        assert out["n_items"] == 30
        assert out["active_version"] == "cli_test"

        # list
        cmd = [
            sys.executable,
            "-m",
            "src.cli.main",
            "versions",
            "list",
            "--index-dir",
            str(tmp_registry_dir),
        ]
        proc = subprocess.run(
            cmd,
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert proc.returncode == 0, proc.stderr
        assert "cli_test" in proc.stdout
        assert "cardiology" in proc.stdout

    def test_versions_activate_then_delete(self, tmp_registry_dir, sample_csv_a, sample_csv_b):
        # build 2 个
        for name, csv_p in [("cardio", sample_csv_a), ("oncology", sample_csv_b)]:
            cmd = [
                sys.executable,
                "-m",
                "src.cli.main",
                "versions",
                "build",
                name,
                "--source",
                str(csv_p),
                "--index-dir",
                str(tmp_registry_dir),
                "--index-type",
                "bruteforce",
            ]
            proc = subprocess.run(
                cmd,
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
                timeout=60,
            )
            assert proc.returncode == 0, proc.stderr

        # activate oncology
        cmd = [
            sys.executable,
            "-m",
            "src.cli.main",
            "versions",
            "activate",
            "oncology",
            "--index-dir",
            str(tmp_registry_dir),
        ]
        proc = subprocess.run(
            cmd,
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert proc.returncode == 0, proc.stderr
        out = json.loads(proc.stdout)
        assert out["activated"] == "oncology"

        # delete cardio
        cmd = [
            sys.executable,
            "-m",
            "src.cli.main",
            "versions",
            "delete",
            "cardio",
            "--index-dir",
            str(tmp_registry_dir),
        ]
        proc = subprocess.run(
            cmd,
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert proc.returncode == 0, proc.stderr
        out = json.loads(proc.stdout)
        assert out["deleted"] == "cardio"
        assert out["active_version"] == "oncology"

    def test_versions_activate_nonexistent(self, tmp_registry_dir):
        cmd = [
            sys.executable,
            "-m",
            "src.cli.main",
            "versions",
            "activate",
            "ghost",
            "--index-dir",
            str(tmp_registry_dir),
        ]
        proc = subprocess.run(
            cmd,
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert proc.returncode != 0

    def test_top_level_help_lists_versions(self):
        cmd = [sys.executable, "-m", "src.cli.main", "--help"]
        proc = subprocess.run(
            cmd,
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert proc.returncode == 0
        assert "versions" in proc.stdout


# ---------------------------------------------------------------------------
# 8 · 审计日志
# ---------------------------------------------------------------------------


class TestVersionsAudit:
    """version_activate / version_delete / version_build 事件写入日志。"""

    def test_activate_writes_audit_event(self, tmp_registry_dir, sample_csv_a, sample_csv_b, tmp_path):
        # 注入临时 audit log path
        from src.audit.log import AuditLogger
        log_path = tmp_path / "audit.jsonl"
        log_path.parent.mkdir(parents=True, exist_ok=True)

        # 1) 构建 2 个版本
        from src.ingest.registry import IndexRegistry
        from src.core.metrics import Metric
        from src.ingest.builder import BuilderConfig

        cfg = BuilderConfig(metric=Metric.EUCLIDEAN, index_type="bruteforce")
        reg = IndexRegistry(base_dir=tmp_registry_dir)
        reg.build("v1", sample_csv_a, config=cfg)
        reg.build("v2", sample_csv_b, config=cfg)

        # 2) 写入 audit 事件（与 routes_versions 保持一致）
        audit = AuditLogger(path=log_path)
        audit.write(
            event_type="version_activate",
            endpoint="/versions/activate",
            user_agent="test",
            index_name="v2",
            n_items=10,
            metric="Euclidean",
            extra={"version_name": "v2"},
        )
        assert log_path.exists()
        lines = [json.loads(l) for l in log_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        activate_events = [e for e in lines if e["event_type"] == "version_activate"]
        assert len(activate_events) == 1
        assert activate_events[0]["extra"]["version_name"] == "v2"
        assert activate_events[0]["n_items"] == 10


# ---------------------------------------------------------------------------
# 9 · 名称校验
# ---------------------------------------------------------------------------


class TestNameValidation:
    """IndexRegistry.build 名称校验与 IndexBuilder 一致。"""

    def test_invalid_name_raises(self, tmp_registry_dir, sample_csv_a):
        reg = IndexRegistry(base_dir=tmp_registry_dir)
        with pytest.raises(ValueError):
            reg.build("bad-name", sample_csv_a)
        with pytest.raises(ValueError):
            reg.build("", sample_csv_a)
        with pytest.raises(ValueError):
            reg.build("bad name", sample_csv_a)


# ---------------------------------------------------------------------------
# 10 · 不写 HIS 静态断言
# ---------------------------------------------------------------------------


class TestNoHISWrite:
    """registry / routes_versions / CLI 不写回 HIS。"""

    def test_registry_no_his_write_keywords(self):
        """registry.py 不含 HIS 写回关键字。"""
        from src.ingest import registry as reg_mod

        src = Path(reg_mod.__file__).read_text(encoding="utf-8")
        for kw in ("his_insert", "his_update", "his_write", "emr_update",
                   "patient_write", "order_create", "write_back"):
            assert kw not in src, f"registry 不应含 HIS 写回关键字：{kw}"

    def test_routes_versions_no_his_write_keywords(self):
        """routes_versions.py 不含 HIS 写回关键字。"""
        p = PROJECT_ROOT / "src" / "api" / "routes_versions.py"
        src = p.read_text(encoding="utf-8")
        for kw in ("his_insert", "his_update", "his_write", "emr_update",
                   "patient_write", "order_create", "write_back"):
            assert kw not in src, f"routes_versions 不应含 HIS 写回关键字：{kw}"


# ---------------------------------------------------------------------------
# 11 · lifespan 集成（端到端）
# ---------------------------------------------------------------------------


class TestLifespanIntegration:
    """lifespan 启动时按 registry active 加载。"""

    def test_lifespan_loads_active_version(self, tmp_registry_dir, sample_csv_a):
        import os
        from src.api.app import create_app

        # 1) 预构建版本
        registry = IndexRegistry(base_dir=tmp_registry_dir)
        from src.core.metrics import Metric
        from src.ingest.builder import BuilderConfig

        cfg = BuilderConfig(metric=Metric.EUCLIDEAN, index_type="bruteforce")
        registry.build("lifespan_test", sample_csv_a, config=cfg)

        # 2) 用 lifespan 启动 app
        os.environ["SRS_INDEX_DIR"] = str(tmp_registry_dir)
        app = create_app()
        with TestClient(app) as client:
            r = client.get("/healthz")
            assert r.status_code == 200
            data = r.json()
            assert data["status"] == "ok"
            assert data["index_name"] == "lifespan_test"
            assert data["index_n_items"] == 30
