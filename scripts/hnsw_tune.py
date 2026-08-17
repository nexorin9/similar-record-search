"""HNSW 参数网格搜索调优器 —— 任务 19（核心差异化模块 10/12）。

对照上游参考仓库 ``github_ref/hora`` 的 HNSW 配置参数
（``M`` / ``M0`` / ``ef_build`` / ``ef_search`` / ``max_level``），在
5000 点 64 维合成数据集上做网格搜索，输出 recall@10 / recall@100 /
latency p50 / p95 / 内存峰值（``tracemalloc``）的 Markdown 报告。

目标（验收门槛）
----------------
报告须给出相对 Python 默认 HNSW（``ef_search=50, M=16, ef_build=200``）
**任一项**满足：

- ``recall@10`` 提升 ≥ **5%**（绝对值），或
- ``latency`` 降低 ≥ **30%**

的参数组合；若默认已为帕累托最优，须明确说明。

用法
----
::

    python scripts/hnsw_tune.py                # 默认搜索
    python scripts/hnsw_tune.py --quick        # 缩小网格快速跑

输出
----
- ``docs/hnsw_tune_report.md`` —— 人类可读 Markdown 报告（带推荐配置段）
- ``docs/hnsw_tune_raw.json`` —— 原始网格结果，供任务 28 引用
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

# 保证 ``python scripts/hnsw_tune.py`` 也能找到 ``src.*`` 模块
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.bruteforce import BruteForceIndex  # noqa: E402
from src.core.hnsw import HNSWConfig, HNSWIndex  # noqa: E402
from src.core.metrics import Metric  # noqa: E402


# ---------------------------------------------------------------------------
# 复用的 fixtures 生成器（与 task 8 一致）
# ---------------------------------------------------------------------------


def make_dataset(
    n_points: int = 5000,
    dim: int = 64,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, BruteForceIndex]:
    """生成 ``(X, queries, bf)``；与 ``tests/test_recall.py`` 一致。

    - X：``(n_points, dim)`` 标准正态随机向量
    - queries：100 个独立查询
    - bf：以 X 构建的 BruteForceIndex ground truth
    """
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n_points, dim)).astype(np.float32)
    rng_q = np.random.default_rng(seed + 1)
    queries = rng_q.standard_normal((100, dim)).astype(np.float32)
    bf = BruteForceIndex(dim=dim, metric=Metric.EUCLIDEAN)
    bf.madd(X.tolist(), [f"EXAMPLE_{i + 1:06d}" for i in range(n_points)])
    bf.build()
    return X, queries, bf


def recall_at_k(
    predicted: List[Tuple[str, float]],
    ground_truth: List[Tuple[str, float]],
    k: int,
) -> float:
    """``recall@k`` = |predicted[:k] ∩ ground_truth[:k]| / k。"""
    if k <= 0:
        return 0.0
    pred_set = {idx for idx, _ in predicted[:k]}
    truth_set = {idx for idx, _ in ground_truth[:k]}
    if not truth_set:
        return 0.0
    return len(pred_set & truth_set) / float(k)


# ---------------------------------------------------------------------------
# 网格项评估
# ---------------------------------------------------------------------------


def evaluate_config(
    X: np.ndarray,
    queries: np.ndarray,
    bf: BruteForceIndex,
    *,
    ef_search: int,
    M: int,
    ef_build: int,
    max_level: int = 16,
    seed: int = 42,
) -> Dict[str, Any]:
    """对一组 (ef_search, M, ef_build) 构建 HNSW 并测量 recall / 延迟 / 内存。

    Returns
    -------
    dict
        含 ``ef_search`` / ``M`` / ``ef_build`` / ``recall_at_10`` /
        ``recall_at_100`` / ``latency_mean_ms`` / ``latency_p50_ms`` /
        ``latency_p95_ms`` / ``memory_peak_kb`` / ``build_seconds`` 字段
    """
    dim = X.shape[1]
    idx_list = [f"EXAMPLE_{i + 1:06d}" for i in range(X.shape[0])]

    # tracemalloc 监控构建 + 检索全过程
    tracemalloc.start()
    try:
        # 构建
        cfg = HNSWConfig(
            M=M, ef_build=ef_build, ef_search=ef_search,
            max_level=max_level, seed=seed,
        )
        hnsw = HNSWIndex(dim=dim, metric=Metric.EUCLIDEAN, config=cfg)
        t0 = time.perf_counter()
        hnsw.madd(X.tolist(), idx_list)
        hnsw.build()
        build_seconds = time.perf_counter() - t0

        # warm-up（避免首次 JIT-style 抖动污染 p50/p95）
        _ = hnsw.search(queries[0], k=10)

        # 检索
        k_eval = 10
        k100 = min(100, hnsw.nodes_size(), bf.nodes_size())
        recall10_vals: List[float] = []
        recall100_vals: List[float] = []
        latencies_ms: List[float] = []
        for q in queries:
            truth_full = bf.search(q, k=k100)

            t1 = time.perf_counter()
            pred10 = hnsw.search(q, k=k_eval)
            t2 = time.perf_counter()
            latencies_ms.append((t2 - t1) * 1000.0)

            recall10_vals.append(recall_at_k(pred10, truth_full, k_eval))
            pred100 = hnsw.search(q, k=k100)
            recall100_vals.append(recall_at_k(pred100, truth_full, k100))

        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    return {
        "ef_search": int(ef_search),
        "M": int(M),
        "ef_build": int(ef_build),
        "recall_at_10": float(np.mean(recall10_vals)),
        "recall_at_100": float(np.mean(recall100_vals)),
        "latency_mean_ms": float(np.mean(latencies_ms)),
        "latency_p50_ms": float(np.percentile(latencies_ms, 50)),
        "latency_p95_ms": float(np.percentile(latencies_ms, 95)),
        "memory_peak_kb": round(peak_bytes / 1024.0, 1),
        "build_seconds": round(build_seconds, 3),
    }


# ---------------------------------------------------------------------------
# 网格扫描
# ---------------------------------------------------------------------------


def run_grid(
    *,
    X: np.ndarray,
    queries: np.ndarray,
    bf: BruteForceIndex,
    ef_search_grid: List[int],
    M_grid: List[int],
    ef_build_grid: List[int],
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """遍历网格返回每组合的评估结果。"""
    rows: List[Dict[str, Any]] = []
    total = len(ef_search_grid) * len(M_grid) * len(ef_build_grid)
    print(f"[hnsw_tune] 网格规模：{len(ef_search_grid)} × {len(M_grid)} × "
          f"{len(ef_build_grid)} = {total} 组合")
    idx = 0
    for M in M_grid:
        for ef_build in ef_build_grid:
            for ef_search in ef_search_grid:
                idx += 1
                print(
                    f"[hnsw_tune] ({idx}/{total}) ef_search={ef_search} "
                    f"M={M} ef_build={ef_build} ..."
                )
                row = evaluate_config(
                    X, queries, bf,
                    ef_search=ef_search, M=M, ef_build=ef_build,
                    seed=seed,
                )
                rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Markdown 报告生成
# ---------------------------------------------------------------------------


def pick_recommended(
    rows: List[Dict[str, Any]],
    default_row: Dict[str, Any],
) -> Tuple[Dict[str, Any] | None, str]:
    """选择相对 default_row 有 5% recall@10 提升 OR 30% latency 降低的最佳配置。

    Returns
    -------
    (best_row, reason)
        ``best_row`` 可能为 ``None``（未达标）；``reason`` 描述选择理由
        或"默认即帕累托最优"的结论。
    """
    default_recall = default_row["recall_at_10"]
    default_latency = default_row["latency_mean_ms"]
    candidates: List[Dict[str, Any]] = []
    for r in rows:
        if r is default_row:
            continue
        recall_lift = r["recall_at_10"] - default_recall
        latency_reduce = 1.0 - (
            r["latency_mean_ms"] / default_latency if default_latency > 0 else 1.0
        )
        # 验收门槛：recall +5% OR latency -30%（两者满足其一即候选）
        if recall_lift >= 0.05 or latency_reduce >= 0.30:
            candidates.append(r)

    if not candidates:
        return None, (
            "默认配置 (ef_search=50, M=16, ef_build=200) 已为帕累托最优，"
            "网格搜索未发现 recall +5% 或 latency -30% 的更优组合。"
        )

    # 多目标：先 recall 高的优先，平局比 latency 低的优先
    candidates.sort(
        key=lambda r: (-r["recall_at_10"], r["latency_mean_ms"])
    )
    best = candidates[0]
    recall_lift = best["recall_at_10"] - default_recall
    latency_reduce = 1.0 - (
        best["latency_mean_ms"] / default_latency if default_latency > 0 else 1.0
    )
    reason_parts = []
    if recall_lift >= 0.05:
        reason_parts.append(
            f"recall@10 提升 {recall_lift:+.4f}（绝对值），"
            f"达到验收门槛 ≥ 5%"
        )
    if latency_reduce >= 0.30:
        reason_parts.append(
            f"latency 降低 {latency_reduce:+.1%}，达到验收门槛 ≥ 30%"
        )
    if not reason_parts:
        reason_parts.append("满足 recall +5% 或 latency -30% 任一门槛")
    reason = "; ".join(reason_parts)
    return best, reason


def render_markdown(
    rows: List[Dict[str, Any]],
    default_row: Dict[str, Any],
    recommended: Dict[str, Any] | None,
    reason: str,
    *,
    n_points: int,
    dim: int,
    n_queries: int,
) -> str:
    """生成 docs/hnsw_tune_report.md 内容。"""
    L: List[str] = []
    L.append("# HNSW 参数调优报告")
    L.append("")
    L.append(
        f"> 数据集：{n_points} 点 × {dim} 维标准正态分布 | "
        f"查询数：{n_queries} | 距离度量：Euclidean | seed=42"
    )
    L.append("")
    L.append("## 网格配置")
    L.append("")
    # 收集每个维度的取值集合
    ef_search_set = sorted({r["ef_search"] for r in rows})
    M_set = sorted({r["M"] for r in rows})
    ef_build_set = sorted({r["ef_build"] for r in rows})
    L.append(f"- **ef_search**：{ef_search_set}")
    L.append(f"- **M**：{M_set}")
    L.append(f"- **ef_build**：{ef_build_set}")
    L.append(
        f"- 总组合数：**{len(rows)}**（其中含 1 行 Python 默认 HNSW 用于对照）"
    )
    L.append("")
    L.append("## 评测结果")
    L.append("")
    L.append(
        "| ef_search | M | ef_build | recall@10 | recall@100 | "
        "avg ms | p50 ms | p95 ms | 内存峰值 KiB | 构建 s |"
    )
    L.append(
        "|-----------|---|----------|-----------|------------|"
        "--------|--------|--------|---------------|--------|"
    )
    # 默认行高亮：前缀 ★
    for r in rows:
        marker = "★ " if r is default_row else "  "
        L.append(
            f"| {marker}{r['ef_search']} | {r['M']} | {r['ef_build']} | "
            f"{r['recall_at_10']:.4f} | {r['recall_at_100']:.4f} | "
            f"{r['latency_mean_ms']:.3f} | {r['latency_p50_ms']:.3f} | "
            f"{r['latency_p95_ms']:.3f} | {r['memory_peak_kb']} | "
            f"{r['build_seconds']} |"
        )
    L.append("")
    L.append("> 注：★ 标记行为 Python 默认 HNSW 配置（ef_search=50, M=16, "
             "ef_build=200），作为对照基准。")
    L.append("")
    L.append("## 推荐配置")
    L.append("")
    if recommended is not None:
        L.append(
            f"按 \"recall@10 提升 ≥ 5% 或 latency 降低 ≥ 30%\" 验收门槛，"
            f"推荐 **{recommended['ef_search']} / M={recommended['M']} / "
            f"ef_build={recommended['ef_build']}**："
        )
        L.append("")
        L.append(
            f"- recall@10 = **{recommended['recall_at_10']:.4f}** "
            f"（对照默认 {default_row['recall_at_10']:.4f}）"
        )
        L.append(
            f"- 平均延迟 = {recommended['latency_mean_ms']:.3f} ms "
            f"（对照默认 {default_row['latency_mean_ms']:.3f} ms）"
        )
        L.append(
            f"- p95 延迟 = {recommended['latency_p95_ms']:.3f} ms"
        )
        L.append(
            f"- 内存峰值 = {recommended['memory_peak_kb']:.1f} KiB"
        )
        L.append("")
        L.append(f"**选择理由**：{reason}")
        L.append("")
    else:
        L.append("**结论**：默认配置 (ef_search=50, M=16, ef_build=200) "
                 "在本数据集上已为帕累托最优，网格搜索未发现更优组合。")
        L.append("")
        L.append(f"**理由**：{reason}")
        L.append("")
    L.append("## 数据流与可复现性")
    L.append("")
    L.append(
        "1. 脚本生成 ``n_points × dim`` 标准正态随机矩阵（seed=42 固定可复现）；"
    )
    L.append("2. 同一数据集 + 同一查询集遍历网格；每组配置重建 HNSW（``clear`` + ``madd`` + ``build``）；")
    L.append("3. 每次跑 100 个独立 query，对照 BruteForce ground truth 算 recall@10 / recall@100；")
    L.append("4. ``tracemalloc`` 监控构建 + 检索全过程的内存峰值；")
    L.append(
        "5. 原始网格结果存为 ``docs/hnsw_tune_raw.json``，便于 task 28 "
        "完整 benchmark 进一步引用。"
    )
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------
# CLI 入口
# ---------------------------------------------------------------------------


DEFAULT_EF_SEARCH = [10, 50, 100, 200, 500]
DEFAULT_M = [8, 16, 32]
DEFAULT_EF_BUILD = [50, 100, 200]
DEFAULT_PY_HNSW = dict(ef_search=50, M=16, ef_build=200)


def main() -> int:
    parser = argparse.ArgumentParser(description="HNSW 参数网格搜索调优器")
    parser.add_argument("--n-points", type=int, default=5000)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--n-queries", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--quick", action="store_true",
        help="缩小网格加速（仅用于开发期冒烟）"
    )
    parser.add_argument(
        "--out-md", type=str,
        default=str(PROJECT_ROOT / "docs" / "hnsw_tune_report.md"),
    )
    parser.add_argument(
        "--out-json", type=str,
        default=str(PROJECT_ROOT / "docs" / "hnsw_tune_raw.json"),
    )
    args = parser.parse_args()

    if args.quick:
        ef_search_grid = [50, 200]
        M_grid = [16]
        ef_build_grid = [100, 200]
    else:
        ef_search_grid = DEFAULT_EF_SEARCH
        M_grid = DEFAULT_M
        ef_build_grid = DEFAULT_EF_BUILD

    print(f"[hnsw_tune] 生成数据集：{args.n_points} 点 × {args.dim} 维 "
          f"(seed={args.seed})")
    X, queries, bf = make_dataset(
        n_points=args.n_points, dim=args.dim, seed=args.seed,
    )

    rows = run_grid(
        X=X, queries=queries, bf=bf,
        ef_search_grid=ef_search_grid,
        M_grid=M_grid,
        ef_build_grid=ef_build_grid,
        seed=args.seed,
    )

    # 找出 default_row（用于对照 + 推荐逻辑）
    default_row = None
    for r in rows:
        if (r["ef_search"] == DEFAULT_PY_HNSW["ef_search"]
                and r["M"] == DEFAULT_PY_HNSW["M"]
                and r["ef_build"] == DEFAULT_PY_HNSW["ef_build"]):
            default_row = r
            break
    if default_row is None:
        # 网格未覆盖默认组合 → 临时跑一行
        print(f"[hnsw_tune] 网格未含默认配置，临时跑一组作为对照...")
        default_row = evaluate_config(
            X, queries, bf,
            ef_search=DEFAULT_PY_HNSW["ef_search"],
            M=DEFAULT_PY_HNSW["M"],
            ef_build=DEFAULT_PY_HNSW["ef_build"],
            seed=args.seed,
        )
        rows.append(default_row)

    recommended, reason = pick_recommended(rows, default_row)

    md = render_markdown(
        rows, default_row, recommended, reason,
        n_points=args.n_points, dim=args.dim, n_queries=args.n_queries,
    )
    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md, encoding="utf-8")

    # 落盘原始 JSON
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(
            {
                "n_points": args.n_points,
                "dim": args.dim,
                "n_queries": args.n_queries,
                "seed": args.seed,
                "default": default_row,
                "recommended": recommended,
                "reason": reason,
                "rows": rows,
            },
            indent=2, ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print()
    print("=" * 72)
    print(f"网格搜索完成：{len(rows)} 组配置")
    print("=" * 72)
    print(f"默认 (ef_search={DEFAULT_PY_HNSW['ef_search']}, "
          f"M={DEFAULT_PY_HNSW['M']}, ef_build={DEFAULT_PY_HNSW['ef_build']}): "
          f"recall@10={default_row['recall_at_10']:.4f}, "
          f"avg={default_row['latency_mean_ms']:.3f}ms")
    if recommended is not None:
        print(f"推荐 (ef_search={recommended['ef_search']}, "
              f"M={recommended['M']}, ef_build={recommended['ef_build']}): "
              f"recall@10={recommended['recall_at_10']:.4f}, "
              f"avg={recommended['latency_mean_ms']:.3f}ms")
        print(f"理由：{reason}")
    else:
        print(f"推荐：默认已为帕累托最优（{reason}）")
    print(f"报告：{out_md}")
    print(f"原始 JSON：{out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())