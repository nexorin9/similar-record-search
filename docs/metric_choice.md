# 距离度量选型指南（metric_choice）

> **目标读者**：信息科 / 算法工程师 / 临床研究工程师  
> **适用产品**：相似病历检索系统（similar-record-search）  
> **本文件对应代码**：`src/core/metrics.py::Metric`、`src/core/bruteforce.py::BruteForceIndex`

---

## 一、4 种距离度量一览

本系统支持 4 种距离度量（`Metric` 枚举）。**返回值越小代表越相似**（Cosine / DotProduct 已取负号，与上游惯例一致）：

| 度量 | 公式 | 关注点 | 计算成本 |
|------|------|--------|----------|
| **Euclidean（欧氏）** | ‖x − y‖₂ | 数值绝对差 | 低（展开公式 + numpy） |
| **Manhattan（曼哈顿）** | Σ \|xᵢ − yᵢ\| | 数值绝对差总和 | 中（broadcast abs） |
| **CosineSimilarity（余弦）** | − x·y / (‖x‖·‖y‖) | **方向**（对幅值不敏感） | 中（需 norm） |
| **DotProduct（点积）** | − x·y | **同时关注方向 + 幅值** | 低（一次矩阵乘） |

数值稳定性约束：

- **Cosine 零向量保护**：分母为 0 时距离返回 `1.0`（最不相似），不出现 NaN
- **Euclidean 不溢出**：先算 ‖x−y‖² 再开平方，大维度向量亦安全
- **Manhattan `float64` 累加**：千维以上向量求和不会因累加误差漂移

---

## 二、按场景推荐 metric

| 业务场景 | 典型输入形态 | 推荐 metric | 理由 | 替代方案 |
|----------|--------------|-------------|------|----------|
| **检验数值归一化后**（白细胞、血红蛋白、血糖、肌酐等） | 连续 float，已 z-score 或 min-max | **Euclidean** | 各维度量纲统一，欧氏距离即几何最近邻；与 Cosine 在 z-score 后行为近似一致 | Cosine（当想忽略个体基线差异时） |
| **ICD-10 主诊编码**（按章节 one-hot） | 稀疏 0/1 向量（22 章节左右） | **Cosine** | 关注诊断「方向」（共诊章节分布）而非各章节绝对计数 | Manhattan / DotProduct |
| **ATC 多值用药**（前 5 类 multi-hot） | 稀疏 0/1 高维（5 位编码） | **Manhattan** | 高维稀疏下 Manhattan 关注「共同位数 + 差异」，对 ATC 共用模式敏感；与 Euclidean 在稀疏数据下 Top-K 重合率 < 50% | DotProduct（如同时关心用药组合的整体强度） |
| **嵌入特征 / 表征向量**（向量 norm 有业务意义，如严重度打分） | 连续 float，norm 跨数量级 | **DotProduct** | norm 携带临床严重度语义，DotProduct 同时看方向 + 幅值；Euclidean 不关注 norm 会被刷掉 | Cosine（若希望忽略 norm 差异） |
| **混合特征**（检验 + ICD + ATC 拼接） | 拼接后未重新归一化 | **Euclidean**（须先 z-score）+ **Manhattan**（保留 ATC 段原比例） | 拼接空间难以整体归一；分块各自选择最合适的 metric 后做加权拼接 | 视拼接策略调整 |
| **零向量 / 大量缺失字段** | 大量 NaN / 缺失 | Cosine（带零向量保护） | 不抛 NaN，距离统一为 `1.0`（最不相似） | — |

> **默认 metric**：构造索引时未指定 → `Metric.EUCLIDEAN`。  
> **何时显式选择**：在 `IndexBuilder.build(metric=...)`、`API POST /search {"metric": "CosineSimilarity"}`、CLI `similar-record-search search --metric Cosine` 中指定。

---

## 三、行为差异证据

下表由 `tests/test_metric_behavior.py` 自动产出（1000 点 × 50 query，固定随机种子 `np.random.default_rng(42)`）。

### 场景 A · 标准化连续数据（z-score 后）

| metric 对比 | 平均 Top-10 重合率 | 解读 |
|-------------|-------------------:|------|
| Euclidean ↔ Cosine | **≥ 0.7** | 数值稳定后两个度量等价；推荐任选其一 |
| Euclidean ↔ Manhattan | 0.3–1.0 | 仍较接近 |
| Euclidean ↔ DotProduct | 较低（具体看分布） | 方向 + 幅值同时参与 |

### 场景 B · 稀疏 + 连续混合分布（256 维二值拼接 + 256 维 N(0, 1) |.|）

| metric 对比 | 平均 Top-10 重合率 | 解读 |
|-------------|-------------------:|------|
| **Manhattan ↔ Euclidean** | **< 0.5** | 混合分布下二者关注不同结构，业务语义区分明显 |
| Cosine ↔ Manhattan | < 0.7 | Cosine 退化为「共同位数 / sqrt(自身位数)」 |
| 至少 3 对 metric 之间差异 | ≥ 0.1（max - min） | 4 种 metric 行为确实不同 |

### 场景 C · 幅值差异大数据（嵌入风格：log-uniform scale 0.2×~5×）

| metric 对比 | 平均 Top-10 重合率 | 解读 |
|-------------|-------------------:|------|
| **DotProduct ↔ Euclidean** | **< 0.7** | 幅值主导排序，欧氏不关心 → 显著不同 |
| DotProduct ↔ Cosine | < 0.7 | Cosine 排除幅值 → 显著不同 |
| Euclidean ↔ Cosine | 0.0–0.95（视分布而定） | 视具体分布 |

---

## 四、常见误区

1. **「欧氏距离够通用」**——在幅值差异大的向量（嵌入特征）上，欧氏会把 norm 大的样本刷掉，与业务直觉相反。
2. **「Cosine 永远比欧氏好」**——Cosine 排除幅值信息；若业务语义包含幅值（如检验异常偏离程度），欧氏更合适。
3. **「Manhattan 与欧氏没区别」**——在低维稠密数据上确实接近，但在高维稀疏 multi-hot 数据上二者 Top-K 重合率 < 50%。
4. **「点积就是负余弦」**——只有当所有向量已 L2 归一化时点积 ≈ 余弦；未归一化的嵌入特征下点积与余弦显著不同。
5. **「越复杂的 metric 越好」**——选 metric 的核心是匹配业务语义，不是追求数学复杂度。

---

## 五、与产品工作流的衔接

- **建库时**：`IndexBuilder.build(metric="Euclidean")` —— 选定后整个索引沿用同一 metric
- **检索时**：`POST /search {"metric": "CosineSimilarity", ...}` —— 不同检索可临时切 metric（参见 task #25 多版本索引管理，按科室 / 业务分库以避开全局切换）
- **多版本**：用 `IndexRegistry.activate(name)` 切换不同 metric / 数据版本（task #25）
- **评测**：`scripts/full_benchmark.py` 同时跑 4 metric × 3 规模，对照 `docs/benchmark_report.md` 决定上线配置

---

## 六、源码溯源

本模块距离度量对齐上游参考仓库 `github_ref/hora/src/core/metrics.rs::Metric`：

- `Metric::Euclidean` ↔ `_euclidean` / `_euclidean_matrix`
- `Metric::Manhattan` ↔ `_manhattan` / `_manhattan_matrix`
- `Metric::DotProduct` ↔ `_dot_product` / `_dot_product_matrix`
- `Metric::CosineSimilarity` ↔ `_cosine` / `_cosine_matrix`

上游还包含 `Metric::Angular` 与 `Metric::Unknown`，本项目业务面不纳入。  
数值稳定性保护与「值越小越近」约定与上游一致（Cosine / DotProduct 取负）。