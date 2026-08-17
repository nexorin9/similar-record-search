"""HNSW 参数调优脚本验收测试 —— 任务 19。

验收要点（与 task.json 描述一致）
--------------------------------
- 调优脚本 ``scripts/hnsw_tune.py`` 可独立运行（``--quick`` 模式加速）
- 输出 Markdown 表头含 **recall@10** / **latency p95** / **内存峰值**
- 推荐配置段落存在（或明确说明默认即帕累托最优）
- ``HNSWConfig.update`` / ``set_M`` / ``set_ef_search`` 等 setter 工作正常
- 网格评估函数对同一组参数输出稳定（确定性 seed）
"""

from __future__ import annotations

import json
import sys
import subprocess
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.hnsw import HNSWConfig, HNSWIndex  # noqa: E402
from src.core.metrics import Metric  # noqa: E402
from scripts.hnsw_tune import (  # noqa: E402
    DEFAULT_EF_SEARCH, DEFAULT_M, DEFAULT_EF_BUILD, DEFAULT_PY_HNSW,
    evaluate_config, make_dataset, pick_recommended, render_markdown,
    run_grid,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def tune_dataset():
    """5000 × 64 fixture（与 task 8 / task 19 复用）。"""
    X, queries, bf = make_dataset(n_points=5000, dim=64, seed=42)
    return {"X": X, "queries": queries, "bf": bf}


# ---------------------------------------------------------------------------
# 1. HNSWConfig setter 行为
# ---------------------------------------------------------------------------


def test_hnswconfig_update_changes_values():
    """HNSWConfig.update 应能修改 M / ef_build / ef_search，且更新派生量。"""
    cfg = HNSWConfig(M=16, ef_build=200, ef_search=50)
    original_ml = cfg._mL

    cfg.update(M=32, ef_search=100, ef_build=300)

    assert cfg.M == 32
    # M 变更 → M0 自动派生为 2*M
    assert cfg.M0 == 64
    assert cfg.ef_search == 100
    assert cfg.ef_build == 300
    # mL 应随 M 更新（1/ln(32) vs 1/ln(16)）
    assert cfg._mL != original_ml
    import math
    assert abs(cfg._mL - 1.0 / math.log(32)) < 1e-9


def test_hnswconfig_update_rejects_invalid():
    """update 应对非法值抛 ValueError。"""
    cfg = HNSWConfig(M=16)
    with pytest.raises(ValueError, match="M 必须 > 0"):
        cfg.update(M=0)
    with pytest.raises(ValueError, match="ef_search 必须 > 0"):
        cfg.update(ef_search=-1)
    with pytest.raises(ValueError, match="ef_build 必须 > 0"):
        cfg.update(ef_build=0)
    with pytest.raises(ValueError, match="M0 .* 必须 >= M"):
        cfg.update(M0=4)  # M=16 时 M0=4 非法


def test_hnswconfig_individual_setters():
    """set_M / set_ef_build / set_ef_search 应可用。"""
    cfg = HNSWConfig()
    cfg.set_M(24)
    assert cfg.M == 24
    cfg.set_ef_build(150)
    assert cfg.ef_build == 150
    cfg.set_ef_search(80)
    assert cfg.ef_search == 80


def test_hnswindex_config_setter_reachable():
    """HNSWIndex.config 应暴露 HNSWConfig 供外部 setter 修改。"""
    idx = HNSWIndex(dim=4, metric=Metric.EUCLIDEAN)
    assert idx.config.M == 16  # 默认
    idx.config.set_ef_search(120)
    assert idx.ef_search == 120  # 通过 property 也能读到
    # 反向：直接赋值也应生效
    idx.config.ef_build = 250
    assert idx.ef_build == 250


# ---------------------------------------------------------------------------
# 2. evaluate_config 行为
# ---------------------------------------------------------------------------


def test_evaluate_config_returns_required_fields(tune_dataset):
    """evaluate_config 应返回包含 recall@10 / latency_p95 / memory_peak_kb 的 dict。"""
    row = evaluate_config(
        tune_dataset["X"], tune_dataset["queries"], tune_dataset["bf"],
        ef_search=100, M=16, ef_build=200, seed=42,
    )
    assert "recall_at_10" in row
    assert "recall_at_100" in row
    assert "latency_mean_ms" in row
    assert "latency_p50_ms" in row
    assert "latency_p95_ms" in row
    assert "memory_peak_kb" in row
    assert "build_seconds" in row
    assert row["ef_search"] == 100
    assert row["M"] == 16
    assert row["ef_build"] == 200
    assert 0.0 <= row["recall_at_10"] <= 1.0
    assert row["latency_mean_ms"] > 0.0
    assert row["memory_peak_kb"] > 0.0


def test_evaluate_config_is_deterministic(tune_dataset):
    """同一 seed 下 evaluate_config 应输出相同结果（确定性）。

    - **recall** 必须严格相等（HNSW 图结构 + beam search 决定，与系统负载无关）
    - **latency** 量级稳定即可（wall-clock 受系统负载影响）
    - **memory_peak_kb** 量级稳定即可（tracemalloc 跟踪 Python 堆，
      受其他进程 / 全局缓存状态影响，但同一数据集 + 同一构建路径
      应当在同一量级）
    """
    row1 = evaluate_config(
        tune_dataset["X"], tune_dataset["queries"], tune_dataset["bf"],
        ef_search=100, M=16, ef_build=200, seed=42,
    )
    row2 = evaluate_config(
        tune_dataset["X"], tune_dataset["queries"], tune_dataset["bf"],
        ef_search=100, M=16, ef_build=200, seed=42,
    )
    # recall 必须严格确定
    assert row1["recall_at_10"] == row2["recall_at_10"]
    assert row1["recall_at_100"] == row2["recall_at_100"]
    # latency 量级稳定（壁钟受系统负载影响）
    assert abs(row1["latency_mean_ms"] - row2["latency_mean_ms"]) < 50.0
    # memory peak 量级稳定（误差容忍 10%）
    base = max(row1["memory_peak_kb"], row2["memory_peak_kb"], 1.0)
    assert abs(row1["memory_peak_kb"] - row2["memory_peak_kb"]) / base < 0.10


# ---------------------------------------------------------------------------
# 3. pick_recommended 选择逻辑
# ---------------------------------------------------------------------------


def test_pick_recommended_returns_none_when_default_optimal():
    """当所有候选都不满足 recall +5% / latency -30% 时返回 None + 帕累托说明。"""
    default_row = {
        "ef_search": 50, "M": 16, "ef_build": 200,
        "recall_at_10": 0.5, "recall_at_100": 0.6,
        "latency_mean_ms": 10.0, "latency_p50_ms": 9.0, "latency_p95_ms": 12.0,
        "memory_peak_kb": 100.0, "build_seconds": 1.0,
    }
    # 候选 recall 提升 < 5% 且 latency 降低 < 30%
    candidates = [
        {"ef_search": 100, "M": 16, "ef_build": 200,
         "recall_at_10": 0.52, "latency_mean_ms": 8.0,
         "recall_at_100": 0.6, "latency_p50_ms": 7.0, "latency_p95_ms": 10.0,
         "memory_peak_kb": 100.0, "build_seconds": 1.0},
        default_row,
    ]
    best, reason = pick_recommended(candidates, default_row)
    # 候选 recall 提升 0.02 < 5%；latency 降低 20% < 30%
    assert best is None
    assert "帕累托最优" in reason or "未发现" in reason


def test_pick_recommended_finds_recall_lift():
    """recall 提升 ≥ 5% 的候选应被选中。"""
    default_row = {
        "ef_search": 50, "M": 16, "ef_build": 200,
        "recall_at_10": 0.5, "recall_at_100": 0.6,
        "latency_mean_ms": 10.0, "latency_p50_ms": 9.0, "latency_p95_ms": 12.0,
        "memory_peak_kb": 100.0, "build_seconds": 1.0,
    }
    candidate = {
        "ef_search": 200, "M": 16, "ef_build": 200,
        "recall_at_10": 0.6,  # +10% 提升 ≥ 5%
        "latency_mean_ms": 15.0,  # latency 上升
        "recall_at_100": 0.7, "latency_p50_ms": 14.0, "latency_p95_ms": 18.0,
        "memory_peak_kb": 120.0, "build_seconds": 1.5,
    }
    best, reason = pick_recommended([default_row, candidate], default_row)
    assert best is candidate
    assert "recall" in reason.lower() or "提升" in reason


def test_pick_recommended_finds_latency_reduction():
    """latency 降低 ≥ 30% 的候选应被选中。"""
    default_row = {
        "ef_search": 50, "M": 16, "ef_build": 200,
        "recall_at_10": 0.5, "recall_at_100": 0.6,
        "latency_mean_ms": 10.0, "latency_p50_ms": 9.0, "latency_p95_ms": 12.0,
        "memory_peak_kb": 100.0, "build_seconds": 1.0,
    }
    candidate = {
        "ef_search": 10, "M": 16, "ef_build": 200,
        "recall_at_10": 0.51,  # 几乎不变
        "latency_mean_ms": 5.0,  # -50% latency 降低 ≥ 30%
        "recall_at_100": 0.61, "latency_p50_ms": 4.0, "latency_p95_ms": 7.0,
        "memory_peak_kb": 90.0, "build_seconds": 0.8,
    }
    best, reason = pick_recommended([default_row, candidate], default_row)
    assert best is candidate
    assert "latency" in reason.lower() or "降低" in reason


# ---------------------------------------------------------------------------
# 4. Markdown 报告输出格式
# ---------------------------------------------------------------------------


def test_render_markdown_contains_required_headers():
    """Markdown 表头必须含 recall@10 / latency p95 / 内存峰值。"""
    rows = [
        {"ef_search": 50, "M": 16, "ef_build": 200,
         "recall_at_10": 0.5, "recall_at_100": 0.6,
         "latency_mean_ms": 10.0, "latency_p50_ms": 9.0, "latency_p95_ms": 12.0,
         "memory_peak_kb": 100.0, "build_seconds": 1.0},
    ]
    default_row = rows[0]
    md = render_markdown(
        rows, default_row, default_row, "默认即帕累托最优",
        n_points=5000, dim=64, n_queries=100,
    )
    # 表头含三关键指标
    assert "recall@10" in md
    assert "p95" in md
    assert "内存峰值" in md
    # 推荐配置段存在
    assert "推荐配置" in md
    # ★ 标记（默认行）
    assert "★" in md


def test_render_markdown_with_recommended():
    """有推荐配置时，Markdown 应列出参数 + 选择理由。"""
    rows = [
        {"ef_search": 50, "M": 16, "ef_build": 200,
         "recall_at_10": 0.5, "recall_at_100": 0.6,
         "latency_mean_ms": 10.0, "latency_p50_ms": 9.0, "latency_p95_ms": 12.0,
         "memory_peak_kb": 100.0, "build_seconds": 1.0},
        {"ef_search": 200, "M": 16, "ef_build": 200,
         "recall_at_10": 0.65, "recall_at_100": 0.75,
         "latency_mean_ms": 15.0, "latency_p50_ms": 14.0, "latency_p95_ms": 18.0,
         "memory_peak_kb": 120.0, "build_seconds": 1.5},
    ]
    md = render_markdown(
        rows, rows[0], rows[1], "recall@10 提升 +0.1500",
        n_points=5000, dim=64, n_queries=100,
    )
    assert "ef_search = **200**" in md or "ef_search = 200" in md or "200" in md
    assert "recall" in md
    assert "选择理由" in md


# ---------------------------------------------------------------------------
# 5. 端到端：脚本可独立运行（subprocess 跑 --quick）
# ---------------------------------------------------------------------------


def test_hnsw_tune_script_runs():
    """scripts/hnsw_tune.py --quick 可独立运行；落盘 Markdown + JSON。"""
    script = PROJECT_ROOT / "scripts" / "hnsw_tune.py"
    assert script.exists(), f"脚本不存在：{script}"

    out_md = PROJECT_ROOT / "docs" / "hnsw_tune_report.md"
    out_json = PROJECT_ROOT / "docs" / "hnsw_tune_raw.json"
    # 备份当前可能存在的文件（避免测试污染）
    md_backup = None
    json_backup = None
    if out_md.exists():
        md_backup = out_md.read_text(encoding="utf-8")
    if out_json.exists():
        json_backup = out_json.read_text(encoding="utf-8")

    try:
        proc = subprocess.run(
            [
                sys.executable, str(script),
                "--quick", "--n-points", "500", "--dim", "16",
                "--seed", "42",
                "--out-md", str(out_md),
                "--out-json", str(out_json),
            ],
            cwd=str(PROJECT_ROOT),
            capture_output=True, text=True, timeout=180,
        )
        assert proc.returncode == 0, (
            f"hnsw_tune.py 退出码 {proc.returncode}；\n"
            f"stdout:\n{proc.stdout[-2000:]}\n"
            f"stderr:\n{proc.stderr[-2000:]}"
        )

        # 报告文件落盘 + 含关键表头
        assert out_md.exists(), f"未生成 {out_md}"
        md_content = out_md.read_text(encoding="utf-8")
        assert "recall@10" in md_content
        assert "p95" in md_content
        assert "内存峰值" in md_content
        assert "推荐配置" in md_content

        # JSON 落盘 + 默认行存在
        assert out_json.exists(), f"未生成 {out_json}"
        raw = json.loads(out_json.read_text(encoding="utf-8"))
        assert "rows" in raw
        assert "default" in raw
        assert raw["default"]["ef_search"] == 50
        assert raw["default"]["M"] == 16
    finally:
        # 恢复（或清理）
        if md_backup is not None:
            out_md.write_text(md_backup, encoding="utf-8")
        if json_backup is not None:
            out_json.write_text(json_backup, encoding="utf-8")


# ---------------------------------------------------------------------------
# 6. 网格规模常量
# ---------------------------------------------------------------------------


def test_grid_defaults_match_spec():
    """默认网格应覆盖 spec 描述的 ef_search ∈ [10, 50, 100, 200, 500] /
    M ∈ [8, 16, 32] / ef_build ∈ [50, 100, 200]。"""
    assert DEFAULT_EF_SEARCH == [10, 50, 100, 200, 500]
    assert DEFAULT_M == [8, 16, 32]
    assert DEFAULT_EF_BUILD == [50, 100, 200]
    # 默认对照配置
    assert DEFAULT_PY_HNSW == dict(ef_search=50, M=16, ef_build=200)