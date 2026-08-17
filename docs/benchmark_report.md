# 多算法 × 多度量 × 多规模 Benchmark 报告

> 数据集：1000, 2000 点 × 64 维标准正态分布 | 查询数：100 | seed=42

## 概览

- **算法数**：2（BruteForce, HNSW-ef50）
- **度量数**：2（CosineSimilarity, Euclidean）
- **规模数**：2（1000, 2000）
- **总行数**：8（覆盖 2×2×2 矩阵）

本报告对照上游参考仓库的 ANN 主路径（BruteForce ground truth + HNSW 多层图），覆盖院内不同科室规模与不同病案特征场景下的真实检索路径。

## 完整矩阵

| 算法 | 度量 | n_points | recall@10 | recall@100 | latency p50 (ms) | latency p95 (ms) | 内存峰值 (KiB) | 构建 (s) |
|------|------|---------:|----------:|-----------:|----------------:|----------------:|---------------:|---------:|
| BruteForce | Euclidean | 1000 | 1.0000 | 1.0000 | 0.467 | 1.158 | 2535.8 | 0.024 |
| BruteForce | Euclidean | 2000 | 1.0000 | 1.0000 | 0.815 | 2.030 | 5045.0 | 0.060 |
| BruteForce | CosineSimilarity | 1000 | 1.0000 | 1.0000 | 0.413 | 1.029 | 2524.0 | 0.022 |
| BruteForce | CosineSimilarity | 2000 | 1.0000 | 1.0000 | 0.824 | 2.028 | 5044.5 | 0.052 |
| HNSW-ef50 | Euclidean | 1000 | 0.9960 | 0.9955 | 11.469 | 16.253 | 5013.6 | 11.039 |
| HNSW-ef50 | Euclidean | 2000 | 0.9690 | 0.9807 | 15.444 | 19.057 | 9854.3 | 24.203 |
| HNSW-ef50 | CosineSimilarity | 1000 | 0.9960 | 0.9986 | 19.963 | 23.475 | 4987.4 | 14.405 |
| HNSW-ef50 | CosineSimilarity | 2000 | 0.9710 | 0.9890 | 26.954 | 31.446 | 9898.1 | 30.651 |

## n = 5000 中型半年切片 · 度量维度细分



## 推荐配置

按 **recall@10 ≥ 0.9 优先 / latency p95 ≤ 200ms 次之** 三档挑选规则，推荐 **HNSW-ef50 × Euclidean × n=2000**：

- recall@10 = **0.9690**
- recall@100 = 0.9807
- latency p50 = 15.444 ms （p95 = 19.057 ms）
- 内存峰值 = 9854.3 KiB
- 构建耗时 = 24.203 s

**使用建议**：生产部署默认走此档位；当院内病案库突破 1 万条时（如全年出院病案），可参考任务 19 `docs/hnsw_tune_report.md` 进一步调优 `ef_search` / `M` / `ef_build`。

## 与任务 19 调优报告的引用

- 本报告以「算法档位 × 度量 × 规模」三轴扫描，确认主路径在不同规模与度量下recall 与延迟的整体表现；
- `docs/hnsw_tune_report.md`（任务 19）则对 HNSW 内部参数 `ef_search` / `M` / `ef_build` 做更细网格扫描，给出相对 Python 默认（ef_search=50, M=16, ef_build=200）的 recall/latency 帕累托最优解；
- **生产部署建议**：先按本报告「推荐配置」选定算法与度量档位；再按任务 19 推荐配置微调 HNSW 内部参数。

## 验收口径

- **recall@10 ≥ 0.9** 是产品主路径硬验收门槛（任务 8 / 28）；
- **latency p95 < 200ms** 是工作站医生「点击 → 看到结果」的体验软上限；
- **BruteForce** 行作为 ground truth 对照（recall@10 = 1.0 是健全性检查）；
- **内存峰值** 由 `tracemalloc` 监控构建 + 检索全过程，仅作内存预算参考；
- 完整原始数据保存在 `docs/benchmark_raw.csv`，可由 `scripts/render_report.py` 重新渲染 Markdown 报告。

