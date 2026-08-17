"""多算法 × 多度量 × 多规模完整 benchmark —— 任务 28。

对照上游参考仓库 ``github_ref/hora`` 的 ANN 主路径（BruteForce ground truth +
HNSW 多层图），在 **3 算法 × 3 度量 × 3 规模 = 27 组合** 上跑 ``recall@10`` /
``recall@100`` / latency p50 / p95 / 内存峰值，输出 ``docs/benchmark_raw.csv``，
由 ``scripts/render_report.py`` 进一步渲染为 ``docs/benchmark_report.md``。

与 ``scripts/benchmark.py``（任务 8，单度量 HNSW 主验收）与
``scripts/hnsw_tune.py``（任务 19，HNSW 参数网格）的区别：

- 任务 8：单度量（Euclidean）× 3 ef_search 档位，主验收门槛 recall@10 ≥ 0.9
- 任务 19：单度量 × ef_search × M × ef_build 网格，推荐配置
- **任务 28**：**3 算法（BruteForce / HNSW-默认 / HNSW-高召回）× 3 度量
  （Euclidean / Cosine / Manhattan）× 3 规模（1000 / 5000 / 10000）完整
  对比表**，供 `docs/benchmark_report.md` 一次性给出推荐。

用法
----
::

    python scripts/full_benchmark.py            # 默认完整扫描
    python scripts/full_benchmark.py --quick    # 缩小规模加速冒烟
    python scripts/full_benchmark.py --csv-only # 仅写 raw CSV，不渲染 Markdown

输出
----
- ``docs/benchmark_raw.csv``：每行 = (algorithm, metric, n_points, dim,
  n_queries, recall@10, recall@100, latency_p50_ms, latency_p95_ms,
  memory_peak_kb, build_seconds)
- ``docs/benchmark_report.md``（由 ``render_report.py`` 生成）：含 Markdown
  表格 + 推荐配置段 + 与任务 19 调优报告互相引用
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
import tracemalloc
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

# 保证 ``python scripts/full_benchmark.py`` 也能找到 ``src.*`` 模块
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.bruteforce import BruteForceIndex  # noqa: E402
from src.core.hnsw import HNSWConfig, HNSWIndex  # noqa: E402
from src.core.metrics import Metric  # noqa: E402


# ---------------------------------------------------------------------------
# 评估参数
# ---------------------------------------------------------------------------


# 3 算法：以「生产部署档位」区分而非不同实现，避免无限扩张
ALGORITHMS: List[Tuple[str, Dict[str, int]]] = [
    ("BruteForce", {}),
    ("HNSW-ef50", {"M": 16, "ef_build": 200, "ef_search": 50}),
    ("HNSW-ef200", {"M": 16, "ef_build": 200, "ef_search": 200}),
]

# 3 度量（生产环境最常用的 3 种；DotProduct 不常用故不放进完整 benchmark）
METRICS: List[Metric] = [Metric.EUCLIDEAN, Metric.COSINE, Metric.MANHATTAN]

# 3 规模：小型科室 / 中型半年切片 / 中型全年切片
SCALES: List[int] = [1000, 5000, 10000]

# 评估参数
DIM = 64
N_QUERIES = 100
SEED = 42
K_EVAL = 10
K100_CAP = 100  # recall@100 截断上限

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
# 数据结构
# ---------------------------------------------------------------------------


@dataclass
class BenchRow:
    """一行 benchmark 结果（与 CSV header 一一对应）。"""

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

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------


def generate_dataset(n_points: int, dim: int, seed: int) -> np.ndarray:
    """生成 ``(n_points, dim)`` 标准正态随机向量。"""
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n_points, dim)).astype(np.float32)


def idx_list(n: int) -> List[str]:
    """生成 ``EXAMPLE_<NNNNNN>`` 占位病案号。"""
    return [f"EXAMPLE_{i + 1:06d}" for i in range(n)]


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


def build_bruteforce(X: np.ndarray, metric: Metric) -> Tuple[BruteForceIndex, float]:
    """构建 BruteForceIndex 并返回 ``(index, build_seconds)``。"""
    dim = X.shape[1]
    idx = BruteForceIndex(dim=dim, metric=metric)
    t0 = time.perf_counter()
    idx.madd(X.tolist(), idx_list(X.shape[0]))
    idx.build()
    elapsed = time.perf_counter() - t0
    return idx, elapsed


def build_hnsw(
    X: np.ndarray,
    metric: Metric,
    params: Dict[str, int],
) -> Tuple[HNSWIndex, float]:
    """构建 HNSWIndex（按 params 给定 ef_search / M / ef_build）。"""
    dim = X.shape[1]
    cfg = HNSWConfig(
        M=params.get("M", 16),
        ef_build=params.get("ef_build", 200),
        ef_search=params.get("ef_search", 50),
        max_level=16,
        seed=SEED,
    )
    hnsw = HNSWIndex(dim=dim, metric=metric, config=cfg)
    t0 = time.perf_counter()
    hnsw.madd(X.tolist(), idx_list(X.shape[0]))
    hnsw.build()
    elapsed = time.perf_counter() - t0
    return hnsw, elapsed


def evaluate(
    index,
    bf: BruteForceIndex,
    queries: np.ndarray,
    k_eval: int,
) -> Tuple[float, float, float, float]:
    """对所有 query 跑 ``index.search``，对照 ``bf.search`` 计算 recall 与延迟。

    Returns
    -------
    (recall_at_10, recall_at_100, latency_p50_ms, latency_p95_ms)
    """
    k100 = min(K100_CAP, index.nodes_size(), bf.nodes_size())
    recall10_vals: List[float] = []
    recall100_vals: List[float] = []
    latencies_ms: List[float] = []

    # warm-up
    _ = index.search(queries[0], k=k_eval)

    for q in queries:
        truth_full = bf.search(q, k=k100)

        t0 = time.perf_counter()
        pred10 = index.search(q, k=k_eval)
        t1 = time.perf_counter()
        latencies_ms.append((t1 - t0) * 1000.0)

        recall10_vals.append(recall_at_k(pred10, truth_full, k_eval))
        pred100 = index.search(q, k=k100)
        recall100_vals.append(recall_at_k(pred100, truth_full, k100))

    return (
        float(np.mean(recall10_vals)),
        float(np.mean(recall100_vals)),
        float(np.percentile(latencies_ms, 50)),
        float(np.percentile(latencies_ms, 95)),
    )


# ---------------------------------------------------------------------------
# 单组合跑分
# ---------------------------------------------------------------------------


def run_one(
    algorithm: str,
    params: Dict[str, int],
    metric: Metric,
    n_points: int,
) -> BenchRow:
    """跑 ``(algorithm, metric, n_points)`` 单一组合，返回 BenchRow。

    对 BruteForce：直接以 BruteForce 与「更精确的 BruteForce」对照（构造时
    就完全一致；recall@10 == 1.0 是 ground truth 验证，作为健全性检查）。
    对 HNSW：以 BruteForce 作为 ground truth 对照。
    """
    print(
        f"[full_benchmark] {algorithm} / {metric.value} / "
        f"n={n_points} ...",
        flush=True,
    )

    X = generate_dataset(n_points, DIM, SEED)
    rng_q = np.random.default_rng(SEED + 1)
    queries = rng_q.standard_normal((N_QUERIES, DIM)).astype(np.float32)

    tracemalloc.start()
    try:
        # BruteForce ground truth（与 metric 同款）
        bf, bf_build_s = build_bruteforce(X, metric)

        if algorithm == "BruteForce":
            # 健全性：BruteForce 对照「同 metric 的 BruteForce」recall@10 == 1.0
            idx, idx_build_s = bf, bf_build_s
        else:
            idx, idx_build_s = build_hnsw(X, metric, params)

        recall10, recall100, lat_p50, lat_p95 = evaluate(idx, bf, queries, K_EVAL)

        # tracemalloc 在 evaluate 之后取峰值（构建 + 检索）
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    return BenchRow(
        algorithm=algorithm,
        metric=metric.value,
        n_points=n_points,
        dim=DIM,
        n_queries=N_QUERIES,
        recall_at_10=round(recall10, 4),
        recall_at_100=round(recall100, 4),
        latency_p50_ms=round(lat_p50, 3),
        latency_p95_ms=round(lat_p95, 3),
        memory_peak_kb=round(peak_bytes / 1024.0, 1),
        build_seconds=round(idx_build_s, 3),
    )


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------


def run_all(
    algorithms: List[Tuple[str, Dict[str, int]]],
    metrics: List[Metric],
    scales: List[int],
) -> List[BenchRow]:
    """跑全矩阵，返回 ``BenchRow`` 列表。"""
    rows: List[BenchRow] = []
    total = len(algorithms) * len(metrics) * len(scales)
    idx = 0
    for algo_name, params in algorithms:
        for metric in metrics:
            for n_points in scales:
                idx += 1
                print(
                    f"[full_benchmark] ({idx}/{total}) "
                    f"{algo_name} × {metric.value} × n={n_points}",
                    flush=True,
                )
                row = run_one(algo_name, params, metric, n_points)
                rows.append(row)
    return rows


def write_csv(rows: List[BenchRow], path: Path) -> None:
    """把 ``rows`` 落盘为 CSV（含 header）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_HEADER)
        for r in rows:
            writer.writerow([r.to_dict()[k] for k in CSV_HEADER])
    print(f"[full_benchmark] raw CSV: {path} ({len(rows)} 行)", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="多算法×多度量×多规模完整 benchmark")
    parser.add_argument("--quick", action="store_true", help="缩小规模加速冒烟")
    parser.add_argument(
        "--csv-only", action="store_true",
        help="仅写 raw CSV，不调用 render_report.py"
    )
    parser.add_argument(
        "--out-csv",
        type=str,
        default=str(PROJECT_ROOT / "docs" / "benchmark_raw.csv"),
    )
    parser.add_argument(
        "--out-md",
        type=str,
        default=str(PROJECT_ROOT / "docs" / "benchmark_report.md"),
    )
    args = parser.parse_args()

    if args.quick:
        scales = [1000, 2000]
        metrics = [Metric.EUCLIDEAN, Metric.COSINE]
        algorithms = [
            ("BruteForce", {}),
            ("HNSW-ef50", {"M": 16, "ef_build": 200, "ef_search": 50}),
        ]
    else:
        scales = SCALES
        metrics = METRICS
        algorithms = ALGORITHMS

    print(
        f"[full_benchmark] 矩阵：{len(algorithms)} 算法 × {len(metrics)} 度量 "
        f"× {len(scales)} 规模 = {len(algorithms) * len(metrics) * len(scales)} 组合",
        flush=True,
    )

    rows = run_all(algorithms, metrics, scales)

    out_csv = Path(args.out_csv)
    write_csv(rows, out_csv)

    if not args.csv_only:
        # 调用 render_report.py 渲染 Markdown
        import subprocess
        render_script = PROJECT_ROOT / "scripts" / "render_report.py"
        print(f"[full_benchmark] 调用 render_report.py 渲染 Markdown ...", flush=True)
        rc = subprocess.run(
            [
                sys.executable, str(render_script),
                "--csv", str(out_csv),
                "--out-md", str(args.out_md),
            ],
            check=False,
        ).returncode
        if rc != 0:
            print(f"[full_benchmark] ⚠ render_report.py 返回非零退出码 {rc}", flush=True)
            return rc

    print("[full_benchmark] 完成。", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())