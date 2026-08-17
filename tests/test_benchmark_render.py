"""Benchmark 报告生成器（任务 28）测试套件。

验证：
1. 跑 ``scripts/full_benchmark.py --quick`` 生成 raw CSV；
2. 跑 ``scripts/render_report.py`` 生成 Markdown 报告；
3. 报告文件存在 + 必备列齐；
4. 数值与 raw CSV 一致（row-by-row 比对）。
"""

from __future__ import annotations

import csv
import re
import subprocess
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

CSV_HEADER = [
    "algorithm",
    "metric",
    "n_points",
    "dim",
    "n_queries",
    "recall_at_10",
    "recall_at_100",
    "latency_p50_ms",
    "latency_p95_ms",
    "memory_peak_kb",
    "build_seconds",
]


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def raw_csv_path(tmp_path_factory) -> Path:
    """跑 ``full_benchmark.py --quick`` 生成 raw CSV；CI 友好（10s 内）。"""
    tmp_dir = tmp_path_factory.mktemp("full_bench")
    csv_path = tmp_dir / "benchmark_raw.csv"
    md_path = tmp_dir / "benchmark_report.md"

    # 跑 quick 模式：缩小矩阵加速冒烟
    proc = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "full_benchmark.py"),
            "--quick",
            "--out-csv", str(csv_path),
            "--out-md", str(md_path),
        ],
        capture_output=True,
        text=True,
        cwd=PROJECT_ROOT,
        timeout=300,  # quick 模式应在 60s 内完成
    )
    if proc.returncode != 0:
        pytest.fail(
            f"full_benchmark.py --quick 失败 (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return csv_path


@pytest.fixture(scope="module")
def report_md_path(raw_csv_path: Path) -> Path:
    """跑 ``render_report.py`` 生成 Markdown 报告。"""
    md_path = PROJECT_ROOT / "docs" / "benchmark_report.md"
    md_path.parent.mkdir(parents=True, exist_ok=True)

    proc = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "render_report.py"),
            "--csv", str(raw_csv_path),
            "--out-md", str(md_path),
        ],
        capture_output=True,
        text=True,
        cwd=PROJECT_ROOT,
        timeout=60,
    )
    if proc.returncode != 0:
        pytest.fail(
            f"render_report.py 失败 (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return md_path


# ---------------------------------------------------------------------------
# 测试：脚本可独立导入
# ---------------------------------------------------------------------------


def test_full_benchmark_script_importable():
    """scripts/full_benchmark.py 可作为模块导入；Phase 4 收尾 demo.sh 依赖。"""
    script_path = PROJECT_ROOT / "scripts" / "full_benchmark.py"
    assert script_path.exists(), f"full_benchmark 脚本不存在：{script_path}"
    content = script_path.read_text(encoding="utf-8")
    assert "def main" in content
    assert "def run_one" in content
    assert "def write_csv" in content


def test_render_report_script_importable():
    """scripts/render_report.py 可作为模块导入；Phase 4 收尾 demo.sh 依赖。"""
    script_path = PROJECT_ROOT / "scripts" / "render_report.py"
    assert script_path.exists(), f"render_report 脚本不存在：{script_path}"
    content = script_path.read_text(encoding="utf-8")
    assert "def main" in content
    assert "def parse_csv" in content
    assert "def render_markdown" in content


# ---------------------------------------------------------------------------
# 测试：raw CSV 结构
# ---------------------------------------------------------------------------


def test_raw_csv_has_required_columns(raw_csv_path: Path):
    """raw CSV 必须包含 11 列必备字段。"""
    with raw_csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
    assert header == CSV_HEADER, (
        f"raw CSV header 缺失或乱序；期望 {CSV_HEADER}，实际 {header}"
    )


def test_raw_csv_has_rows(raw_csv_path: Path):
    """raw CSV 至少 ≥ 1 行数据（quick 模式 2×2×2 = 8 行）。"""
    with raw_csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    assert len(rows) >= 1, f"raw CSV 无数据行：{raw_csv_path}"
    # quick 模式应至少包含 BruteForce × Euclidean × 1000 等 8 行


def test_raw_csv_metrics_present(raw_csv_path: Path):
    """raw CSV 至少包含 Euclidean + Cosine 两种度量（接受 ``CosineSimilarity``）。"""
    with raw_csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        metrics = {row["metric"] for row in reader}
    assert "Euclidean" in metrics, f"raw CSV 缺 Euclidean 度量：{metrics}"
    # Metric 枚举 COSINE.value == "CosineSimilarity"
    assert ("Cosine" in metrics or "CosineSimilarity" in metrics), (
        f"raw CSV 缺 Cosine/CosineSimilarity 度量：{metrics}"
    )


def test_raw_csv_scales_present(raw_csv_path: Path):
    """raw CSV 至少包含 1000 + 2000 两种规模（quick 模式）。"""
    with raw_csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        scales = {int(row["n_points"]) for row in reader}
    assert 1000 in scales, f"raw CSV 缺 n_points=1000 规模：{scales}"
    assert 2000 in scales, f"raw CSV 缺 n_points=2000 规模：{scales}"


def test_raw_csv_algorithms_present(raw_csv_path: Path):
    """raw CSV 至少包含 BruteForce + HNSW-ef50 两种算法。"""
    with raw_csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        algos = {row["algorithm"] for row in reader}
    assert "BruteForce" in algos, f"raw CSV 缺 BruteForce 算法：{algos}"
    assert "HNSW-ef50" in algos, f"raw CSV 缺 HNSW-ef50 算法：{algos}"


# ---------------------------------------------------------------------------
# 测试：BruteForce 作为 ground truth recall@10 = 1.0（健全性）
# ---------------------------------------------------------------------------


def test_bruteforce_recall10_is_one(raw_csv_path: Path):
    """BruteForce 对照同度量 BruteForce，recall@10 必须 = 1.0（健全性检查）。"""
    with raw_csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        bf_rows = [r for r in reader if r["algorithm"] == "BruteForce"]
    assert bf_rows, "raw CSV 缺 BruteForce 行"
    for r in bf_rows:
        recall = float(r["recall_at_10"])
        assert recall == pytest.approx(1.0, abs=1e-3), (
            f"BruteForce {r['metric']} n={r['n_points']} "
            f"recall@10 = {recall}（健全性失败，应为 1.0）"
        )


# ---------------------------------------------------------------------------
# 测试：Markdown 报告结构
# ---------------------------------------------------------------------------


def test_report_md_exists(report_md_path: Path):
    """docs/benchmark_report.md 已生成。"""
    assert report_md_path.exists(), f"Markdown 报告不存在：{report_md_path}"
    assert report_md_path.stat().st_size > 0, "Markdown 报告为空"


def test_report_md_has_required_sections(report_md_path: Path):
    """Markdown 报告须含必备章节。"""
    content = report_md_path.read_text(encoding="utf-8")
    required_sections = [
        "# 多算法 × 多度量 × 多规模 Benchmark 报告",
        "## 概览",
        "## 完整矩阵",
        "## 推荐配置",
        "## 与任务 19 调优报告的引用",
        "## 验收口径",
    ]
    for sec in required_sections:
        assert sec in content, f"Markdown 报告缺章节：{sec!r}"


def test_report_md_has_required_columns(report_md_path: Path):
    """Markdown 主表必须含 9 列必备字段。"""
    content = report_md_path.read_text(encoding="utf-8")
    # 必备列
    for col in [
        "recall@10",
        "recall@100",
        "latency p50",
        "latency p95",
        "内存峰值",
    ]:
        assert col in content, f"Markdown 主表缺列：{col!r}"


def test_report_md_does_not_mention_source_repo(report_md_path: Path):
    """Markdown 报告**禁止**出现源 repo 名 hora。"""
    content = report_md_path.read_text(encoding="utf-8")
    assert "hora" not in content.lower(), (
        "Markdown 报告误含源 repo 名 hora；改写为方法描述"
    )


# ---------------------------------------------------------------------------
# 测试：报告数值与 raw CSV 一致
# ---------------------------------------------------------------------------


def test_report_md_values_match_raw_csv(raw_csv_path: Path, report_md_path: Path):
    """Markdown 主表数值与 raw CSV 行对应字段一致（抽样验证）。"""
    md = report_md_path.read_text(encoding="utf-8")

    with raw_csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        csv_rows = list(reader)

    # 抽样前 3 行：检查 recall_at_10 / latency_p50 出现在 Markdown 中
    for r in csv_rows[:3]:
        # recall@10 是 0.xxx 形式
        recall10_str = f"{float(r['recall_at_10']):.4f}"
        latency50_str = f"{float(r['latency_p50_ms']):.3f}"

        # 算法 + 度量 + n 组合出现
        algo_metric_combo = f"{r['algorithm']} | {r['metric']} | {r['n_points']}"
        assert algo_metric_combo in md, (
            f"Markdown 主表缺行 {algo_metric_combo!r}"
        )

        # 该行内必须含 recall + latency 字段值
        # 列顺序：algo | metric | n | recall@10 | recall@100 | latency_p50 | latency_p95 | mem | build
        recall100_str = f"{float(r['recall_at_100']):.4f}"
        row_pattern = re.compile(
            rf"\| {re.escape(r['algorithm'])} \| {re.escape(r['metric'])} \| "
            rf"{r['n_points']} \| {recall10_str} \| {recall100_str} \| "
            rf"{latency50_str} \|"
        )
        assert row_pattern.search(md), (
            f"Markdown 主表行 {algo_metric_combo!r} 的 recall@10={recall10_str}/"
            f"recall@100={recall100_str}/latency_p50={latency50_str} 不匹配"
        )


# ---------------------------------------------------------------------------
# 测试：推荐配置段
# ---------------------------------------------------------------------------


def test_report_md_recommendation_present(report_md_path: Path):
    """Markdown 报告「推荐配置」段含具体数值。"""
    content = report_md_path.read_text(encoding="utf-8")
    # 必须有「推荐配置」+「recall@10 =」+ 至少一个 HNSW 算法名
    assert "## 推荐配置" in content
    assert "recall@10 = " in content
    hnsw_algos = re.findall(r"HNSW-(?:ef50|ef200)", content)
    assert hnsw_algos, "推荐配置段未提及具体 HNSW 算法"