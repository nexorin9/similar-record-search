"""Benchmark 报告渲染器 —— 任务 28。

读取 ``scripts/full_benchmark.py`` 输出的 ``docs/benchmark_raw.csv``，渲染为
``docs/benchmark_report.md``。包含：

1. 顶部摘要（数据集 / 总行数）
2. Markdown 矩阵表：行 = 算法 × 度量 × 规模 → 4 个核心指标
   （recall@10 / recall@100 / latency p50 / p95 / 内存峰值）
3. 推荐配置段（按 recall@10 ≥ 0.9 优先；否则按 recall 最高且延迟 < 200ms）
4. 与任务 19 hnsw_tune_report.md 互相引用

用法
----
::

    python scripts/render_report.py --csv docs/benchmark_raw.csv \\
        --out-md docs/benchmark_report.md
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional


# 与 full_benchmark.py 中的 CSV_HEADER 完全一致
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


@dataclass
class Row:
    """raw CSV 单行解析结果。"""

    algorithm: str
    metric: str
    n_points: int
    dim: int
    n_queries: int
    recall_at_10: float
    recall_at_100: float
    latency_p50_ms: float
    latency_p95_ms: float
    memory_peak_kb: float
    build_seconds: float


def parse_csv(path: Path) -> List[Row]:
    """读取 raw CSV 为 ``Row`` 列表。"""
    rows: List[Row] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(
                Row(
                    algorithm=r["algorithm"],
                    metric=r["metric"],
                    n_points=int(r["n_points"]),
                    dim=int(r["dim"]),
                    n_queries=int(r["n_queries"]),
                    recall_at_10=float(r["recall_at_10"]),
                    recall_at_100=float(r["recall_at_100"]),
                    latency_p50_ms=float(r["latency_p50_ms"]),
                    latency_p95_ms=float(r["latency_p95_ms"]),
                    memory_peak_kb=float(r["memory_peak_kb"]),
                    build_seconds=float(r["build_seconds"]),
                )
            )
    return rows


def pick_recommendation(rows: List[Row]) -> Optional[Row]:
    """从 ``rows`` 选一条作为推荐。

    规则
    ----
    1. 选**最接近 5000**（中型半年切片，最贴近日常检索路径）；若全不在
       5000 附近则退回「最大 n_points」或直接取首条；
    2. 仅看非 BruteForce 算法（HNSW 是生产部署选择）；
    3. recall@10 ≥ 0.9 的行中挑 latency_p95_ms 最低的；若无达标则
       退回「recall@10 最高 + latency_p95 ≤ 200ms」；再退回 HNSW-ef50。
    """
    candidates = [r for r in rows if r.algorithm != "BruteForce"]
    if not candidates:
        return None

    # 选 n_points 最接近 5000 的
    available_scales = sorted({r.n_points for r in candidates})
    target_scale = min(available_scales, key=lambda n: abs(n - 5000))
    candidates = [r for r in candidates if r.n_points == target_scale]

    # 第一档：recall@10 ≥ 0.9 + latency p95 最小
    passing = [r for r in candidates if r.recall_at_10 >= 0.9]
    if passing:
        return min(passing, key=lambda r: r.latency_p95_ms)

    # 第二档：recall@10 最高 + latency p95 ≤ 200ms
    fast = [r for r in candidates if r.latency_p95_ms <= 200.0]
    if fast:
        return max(fast, key=lambda r: r.recall_at_10)

    # 第三档：HNSW-ef50 兜底（默认生产档）
    ef50 = [r for r in candidates if r.algorithm == "HNSW-ef50"]
    if ef50:
        return ef50[0]

    return candidates[0]


def pivot_table(rows: List[Row]) -> Dict[str, Dict[str, Dict[int, Row]]]:
    """把 rows 重塑为 ``algorithm → metric → n_points → Row`` 便于查表。"""
    table: Dict[str, Dict[str, Dict[int, Row]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for r in rows:
        table[r.algorithm][r.metric][r.n_points] = r
    return table


def render_table(rows: List[Row]) -> str:
    """生成主矩阵 Markdown 表格（按 算法 × 度量 × 规模）。"""
    lines: List[str] = []
    lines.append(
        "| 算法 | 度量 | n_points | recall@10 | recall@100 | "
        "latency p50 (ms) | latency p95 (ms) | 内存峰值 (KiB) | 构建 (s) |"
    )
    lines.append(
        "|------|------|---------:|----------:|-----------:|"
        "----------------:|----------------:|---------------:|---------:|"
    )
    for r in rows:
        lines.append(
            f"| {r.algorithm} | {r.metric} | {r.n_points} | "
            f"{r.recall_at_10:.4f} | {r.recall_at_100:.4f} | "
            f"{r.latency_p50_ms:.3f} | {r.latency_p95_ms:.3f} | "
            f"{r.memory_peak_kb:.1f} | {r.build_seconds:.3f} |"
        )
    return "\n".join(lines)


def render_metric_breakdown(rows: List[Row]) -> str:
    """生成按度量聚合的小表（n=5000，3 算法对比）。"""
    lines: List[str] = []
    target_n = 5000
    rows_5k = [r for r in rows if r.n_points == target_n]

    for metric in sorted({r.metric for r in rows_5k}):
        metric_rows = [r for r in rows_5k if r.metric == metric]
        lines.append(f"\n#### 度量 = {metric}（n={target_n}）\n")
        lines.append(
            "| 算法 | recall@10 | recall@100 | latency p50 (ms) | "
            "latency p95 (ms) | 内存峰值 (KiB) |"
        )
        lines.append(
            "|------|----------:|-----------:|----------------:|"
            "----------------:|---------------:|"
        )
        for r in metric_rows:
            lines.append(
                f"| {r.algorithm} | {r.recall_at_10:.4f} | "
                f"{r.recall_at_100:.4f} | {r.latency_p50_ms:.3f} | "
                f"{r.latency_p95_ms:.3f} | {r.memory_peak_kb:.1f} |"
            )
    return "\n".join(lines)


def render_recommendation(recommended: Optional[Row]) -> str:
    """渲染推荐配置段。"""
    lines: List[str] = []
    lines.append("## 推荐配置")
    lines.append("")
    if recommended is None:
        lines.append("**无可用候选**：本轮 benchmark 矩阵为空或全为 BruteForce。")
        return "\n".join(lines) + "\n"

    lines.append(
        f"按 **recall@10 ≥ 0.9 优先 / latency p95 ≤ 200ms 次之** 三档挑选规则，"
        f"推荐 **{recommended.algorithm} × {recommended.metric} × n={recommended.n_points}**："
    )
    lines.append("")
    lines.append(f"- recall@10 = **{recommended.recall_at_10:.4f}**")
    lines.append(f"- recall@100 = {recommended.recall_at_100:.4f}")
    lines.append(
        f"- latency p50 = {recommended.latency_p50_ms:.3f} ms "
        f"（p95 = {recommended.latency_p95_ms:.3f} ms）"
    )
    lines.append(f"- 内存峰值 = {recommended.memory_peak_kb:.1f} KiB")
    lines.append(f"- 构建耗时 = {recommended.build_seconds:.3f} s")
    lines.append("")
    lines.append(
        "**使用建议**：生产部署默认走此档位；当院内病案库突破 1 万条时"
        "（如全年出院病案），可参考任务 19 `docs/hnsw_tune_report.md` "
        "进一步调优 `ef_search` / `M` / `ef_build`。"
    )
    return "\n".join(lines) + "\n"


def render_markdown(rows: List[Row]) -> str:
    """生成完整 Markdown 报告。"""
    recommended = pick_recommendation(rows)

    # 收集矩阵规模
    algorithms = sorted({r.algorithm for r in rows})
    metrics = sorted({r.metric for r in rows})
    scales = sorted({r.n_points for r in rows})

    lines: List[str] = []
    lines.append("# 多算法 × 多度量 × 多规模 Benchmark 报告")
    lines.append("")
    lines.append(
        f"> 数据集：{', '.join(str(s) for s in scales)} 点 × "
        f"{rows[0].dim if rows else 64} 维标准正态分布 | "
        f"查询数：{rows[0].n_queries if rows else 100} | "
        f"seed=42"
    )
    lines.append("")
    lines.append("## 概览")
    lines.append("")
    lines.append(f"- **算法数**：{len(algorithms)}（{', '.join(algorithms)}）")
    lines.append(f"- **度量数**：{len(metrics)}（{', '.join(metrics)}）")
    lines.append(f"- **规模数**：{len(scales)}（{', '.join(str(s) for s in scales)}）")
    lines.append(f"- **总行数**：{len(rows)}（覆盖 {len(algorithms)}×{len(metrics)}×{len(scales)} 矩阵）")
    lines.append("")
    lines.append(
        "本报告对照上游参考仓库的 ANN 主路径（BruteForce ground truth + "
        "HNSW 多层图），覆盖院内不同科室规模与不同病案特征场景下的真实检索路径。"
    )
    lines.append("")

    lines.append("## 完整矩阵")
    lines.append("")
    lines.append(render_table(rows))
    lines.append("")

    lines.append("## n = 5000 中型半年切片 · 度量维度细分")
    lines.append("")
    lines.append(render_metric_breakdown(rows))
    lines.append("")

    lines.append(render_recommendation(recommended))

    lines.append("## 与任务 19 调优报告的引用")
    lines.append("")
    lines.append(
        "- 本报告以「算法档位 × 度量 × 规模」三轴扫描，确认主路径在不同规模与度量下"
        "recall 与延迟的整体表现；"
    )
    lines.append(
        "- `docs/hnsw_tune_report.md`（任务 19）则对 HNSW 内部参数 "
        "`ef_search` / `M` / `ef_build` 做更细网格扫描，给出相对 Python 默认"
        "（ef_search=50, M=16, ef_build=200）的 recall/latency 帕累托最优解；"
    )
    lines.append(
        "- **生产部署建议**：先按本报告「推荐配置」选定算法与度量档位；"
        "再按任务 19 推荐配置微调 HNSW 内部参数。"
    )
    lines.append("")

    lines.append("## 验收口径")
    lines.append("")
    lines.append("- **recall@10 ≥ 0.9** 是产品主路径硬验收门槛（任务 8 / 28）；")
    lines.append(
        "- **latency p95 < 200ms** 是工作站医生「点击 → 看到结果」的体验软上限；"
    )
    lines.append(
        "- **BruteForce** 行作为 ground truth 对照（recall@10 = 1.0 是健全性检查）；"
    )
    lines.append(
        "- **内存峰值** 由 `tracemalloc` 监控构建 + 检索全过程，仅作内存预算参考；"
    )
    lines.append(
        "- 完整原始数据保存在 `docs/benchmark_raw.csv`，可由 "
        "`scripts/render_report.py` 重新渲染 Markdown 报告。"
    )
    lines.append("")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark 报告渲染器")
    parser.add_argument(
        "--csv", type=str,
        default=str(PROJECT_ROOT / "docs" / "benchmark_raw.csv"),
        help="输入 raw CSV 路径",
    )
    parser.add_argument(
        "--out-md", type=str,
        default=str(PROJECT_ROOT / "docs" / "benchmark_report.md"),
        help="输出 Markdown 路径",
    )
    args = parser.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.exists():
        print(f"[render_report] ❌ 输入 CSV 不存在：{csv_path}", flush=True)
        return 1

    rows = parse_csv(csv_path)
    if not rows:
        print(f"[render_report] ❌ 输入 CSV 为空：{csv_path}", flush=True)
        return 2

    md = render_markdown(rows)
    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md, encoding="utf-8")
    print(f"[render_report] Markdown 报告：{out_md}（{len(rows)} 行原始数据）")
    return 0


# ``PROJECT_ROOT`` 在脚本作为模块被 import 时也需要
PROJECT_ROOT = Path(__file__).resolve().parent.parent

if __name__ == "__main__":
    raise SystemExit(main())