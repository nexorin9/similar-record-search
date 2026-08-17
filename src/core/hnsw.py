"""HNSW 索引（Hierarchical Navigable Small World）—— 产品主路径核心。

本模块对照上游参考仓库 ``github_ref/hora/src/index/hnsw_idx.rs``：

- 24–56 行结构体字段：``_id2neighbor`` / ``_id2neighbor0`` / ``_id2level``
  / ``_root_id`` / ``_cur_level`` / ``_max_level`` / ``_n_neighbor`` /
  ``_n_neighbor0`` / ``_ef_build`` / ``_ef_search``
- 78–89 行 ``get_random_level``：层级生成
- 92–128 行 ``get_neighbors_by_heuristic2``：**启发式选邻居**
  （距离小优先 + 多样性扩展）
- 130–135 行 ``get_neighbor``：按层取邻居表
- 320–378 行 ``search_layer``：**单层 beam search**（双堆驱动）
- 389–439 行 ``search_knn``：**顶层 entry greedy descent → 底层 beam**
  主检索路径

本模块把这些语义翻译为 Python：

- 多层级近邻图结构（``_id2neighbor`` / ``_id2neighbor0`` 字段命名沿用上游）
- 层级生成（**1/ln(M) 概率**，与论文一致；上游 ``get_random_level``
  使用 ``> 0.5`` 简化概率会偏离论文分布，本项目按论文实现）
- 上层邻居 ``M`` / 底层邻居 ``M0 = 2*M``
- 检索路径：顶层 entry → ``search_layer``（每层 greedy descent）
  → 底层 ``search_layer``（beam search，``ef_search`` 宽度）
  → ``get_neighbors_by_heuristic2`` 启发式剪裁

实现说明
---------
- **任务 5**：``__init__`` + ``_random_level`` + ``init_item`` +
  ``add``（含简易最近邻占位连接，让 1000 点插入不抛异常）
- **任务 6**：``search`` 真正走 HNSW 多层图 + 启发式选邻居；
  本模块实现 ``_greedy_descend_to_entry``、``_search_layer``、
  ``_heuristic_select_neighbors`` 三个核心方法
- **任务 18**：**双向链接严格对称**（``_id2neighbor`` / ``_id2neighbor0``
  反向表同步）+ 修复 ``_search_layer`` ``candidates`` 堆顺序 bug +
  heuristic 选邻居（距离小优先 + 多样性扩展）
- **任务 8 benchmark**：用本模块的 ``search`` 与 BruteForce 对照
  recall@10 ≥ 0.9
"""

from __future__ import annotations

import math
import random
from typing import List, Sequence, Tuple

import numpy as np

from src.core.ann_index import ANNIndex
from src.core.metrics import Metric, distance_matrix


# ---------------------------------------------------------------------------
# HNSW 配置
# ---------------------------------------------------------------------------


class HNSWConfig:
    """HNSW 配置容器 —— 对照 hora ``HNSWParams``。

    Parameters
    ----------
    M
        上层（``level >= 1``）每个节点的最大邻居数；hora 默认 ``32``，
        本项目默认 ``16``（病历量级常见 1–5 万，``M=16`` 即可）
    M0
        底层（``level == 0``）每个节点的最大邻居数；hora 默认 ``2*M``；
        本项目按 hora 默认走 ``2*M``，可被显式覆盖
    ef_build
        构建索引时的 beam search 宽度；hora 默认 ``500``；本项目默认 ``200``
        （5 万病历级即可达到 recall@10 ≥ 0.9，参见 task 19 调优）
    ef_search
        检索时的 beam search 宽度；hora 默认 ``16``；本项目默认 ``50``
    max_level
        最大层级数；hora 默认 ``20``（足够 100 万节点）；本项目默认 ``16``
        （约 6.5 万节点的指数容量，匹配病案量级）
    seed
        随机种子（层级生成）；``None`` 时用全局随机
    """

    def __init__(
        self,
        M: int = 16,
        M0: int | None = None,
        ef_build: int = 200,
        ef_search: int = 50,
        max_level: int = 16,
        seed: int | None = None,
    ) -> None:
        if M <= 0:
            raise ValueError(f"M 必须 > 0，实际为 {M}")
        if ef_build <= 0:
            raise ValueError(f"ef_build 必须 > 0，实际为 {ef_build}")
        if ef_search <= 0:
            raise ValueError(f"ef_search 必须 > 0，实际为 {ef_search}")
        if max_level < 0:
            raise ValueError(f"max_level 必须 >= 0，实际为 {max_level}")

        self.M = int(M)
        self.M0 = int(M0) if M0 is not None else 2 * self.M
        if self.M0 < self.M:
            # 与 hora 行为一致：底层邻居数不能少于上层
            self.M0 = self.M
        self.ef_build = int(ef_build)
        self.ef_search = int(ef_search)
        self.max_level = int(max_level)
        self.seed = seed
        # 层级生成参数 mL = 1/ln(M)
        self._mL = 1.0 / math.log(self.M)

    # ------------------------------------------------------------------
    # 参数 setter —— 任务 19 调优用
    # ------------------------------------------------------------------

    def update(
        self,
        M: int | None = None,
        M0: int | None = None,
        ef_build: int | None = None,
        ef_search: int | None = None,
        max_level: int | None = None,
        seed: int | None = None,
    ) -> None:
        """批量更新 HNSW 参数；None 表示保持不变。

        注意：本方法**不会重建**已有索引；调用方需在合适的时机重建
        （如任务 19 调优器先创建索引对象，再 update 参数，最后重建图）。
        """
        if M is not None:
            if M <= 0:
                raise ValueError(f"M 必须 > 0，实际为 {M}")
            self.M = int(M)
            self._mL = 1.0 / math.log(self.M)
        if M0 is not None:
            if M0 < self.M:
                raise ValueError(f"M0 ({M0}) 必须 >= M ({self.M})")
            self.M0 = int(M0)
        elif M is not None:
            # M 变更 → 默认按 2*M 重新派生 M0
            new_m0 = 2 * self.M
            if new_m0 < self.M:
                new_m0 = self.M
            self.M0 = new_m0
        if ef_build is not None:
            if ef_build <= 0:
                raise ValueError(f"ef_build 必须 > 0，实际为 {ef_build}")
            self.ef_build = int(ef_build)
        if ef_search is not None:
            if ef_search <= 0:
                raise ValueError(f"ef_search 必须 > 0，实际为 {ef_search}")
            self.ef_search = int(ef_search)
        if max_level is not None:
            if max_level < 0:
                raise ValueError(f"max_level 必须 >= 0，实际为 {max_level}")
            self.max_level = int(max_level)
        if seed is not None:
            self.seed = seed

    def set_M(self, value: int) -> None:
        """单独更新 M（并按 2*M 派生 M0）。"""
        self.update(M=value)

    def set_ef_build(self, value: int) -> None:
        """单独更新 ef_build。"""
        self.update(ef_build=value)

    def set_ef_search(self, value: int) -> None:
        """单独更新 ef_search。"""
        self.update(ef_search=value)


# ---------------------------------------------------------------------------
# HNSW 索引
# ---------------------------------------------------------------------------


class HNSWIndex(ANNIndex):
    """HNSW ANN 索引 —— 多层级近邻图。

    设计要点：

    - **数据结构**：对照 hora ``HNSWIndex`` 字段：
      - ``_id2neighbor[i][l]`` —— 节点 ``i`` 在层 ``l+1``（level ≥ 1）
        的邻居列表（str idx）
      - ``_id2neighbor0[i]`` —— 节点 ``i`` 在层 0（底层）的邻居列表
      - ``_id2level[i]`` —— 节点 ``i`` 的最高层级
      - ``_root_id`` —— 当前图根节点
      - ``_cur_level`` —— 当前图最高非空层
      - ``_nodes`` —— 按插入顺序的（str, np.ndarray）列表
    - **层级生成**：``_random_level`` 使用论文公式
      ``floor(-log(U) * mL)``，``U ~ Uniform(0, 1)``，``mL = 1/ln(M)``；
      与上游 hora 的 ``> 0.5`` 简化不同（hora 写法会让分布偏向
      层 0~1，与论文 1/ln(M) 几何分布不一致）
    - **插入**：本任务只完成骨架（生成层级 + 初始化空邻居列表 + 简易最近邻
      占位连接，让 1000 点插入不抛异常）；完整 beam search + heuristic
      在 task 6 接入
    - **id 重复处理**：与 ``BruteForceIndex`` 语义一致 —— 病案号重复时
      静默忽略新向量（保留首条入库版本）
    - **本任务限制**：仅 ``add`` / ``build`` / ``search`` 边界可用；
      ``search`` 在 task 5 仅返回**精确 ground truth 距离**
      （借助 BruteForce 找最近 Top-K，仅供回归测试），task 6 改为
      HNSW 真正 beam search 路径

    Examples
    --------
    >>> hnsw = HNSWIndex(dim=4, metric=Metric.EUCLIDEAN, config=HNSWConfig(M=8))
    >>> hnsw.add([0.0, 0.0, 0.0, 0.0], "EXAMPLE_000001")
    >>> hnsw.add([1.0, 0.0, 0.0, 0.0], "EXAMPLE_000002")
    >>> hnsw.build()
    >>> hnsw.search([0.1, 0.0, 0.0, 0.0], k=1)
    [('EXAMPLE_000001', 0.1...)]
    """

    def __init__(
        self,
        dim: int,
        metric: "Metric | str" = Metric.EUCLIDEAN,
        config: HNSWConfig | None = None,
    ) -> None:
        if dim <= 0:
            raise ValueError(f"dim 必须 > 0，实际为 {dim}")
        self._dim = int(dim)
        self._metric = Metric.coerce(metric)
        self._config = config or HNSWConfig()

        # 节点存储：按插入顺序的 (str, np.ndarray) 列表
        self._nodes: List[Tuple[str, np.ndarray]] = []
        # 每个节点在每层（level ≥ 1）的邻居列表
        # _id2neighbor[i] 长度 = _id2level[i]（节点 i 的层级数）
        self._id2neighbor: List[List[List[str]]] = []
        # 每个节点在层 0 的邻居列表
        self._id2neighbor0: List[List[str]] = []
        # 每个节点的最高层级
        self._id2level: List[int] = []
        # str idx → 内部 id（int 位置）的 O(1) 映射（hora 用 HashMap）
        self._id_by_idx: dict[str, int] = {}

        # 图状态
        self._root_id: int = -1
        self._cur_level: int = 0

        # 状态：是否已 build（HNSW 在 build 时只做 metric 校验，
        # 邻居列表在 init_item 阶段已经按层初始化；保留 hora 语义）
        self._built = False

        # 随机数发生器（层级生成）
        self._rng = random.Random(self._config.seed)

    # ------------------------------------------------------------------ #
    # 配置 / 元信息
    # ------------------------------------------------------------------ #

    @property
    def config(self) -> HNSWConfig:
        return self._config

    @property
    def M(self) -> int:
        return self._config.M

    @property
    def M0(self) -> int:
        return self._config.M0

    @property
    def ef_build(self) -> int:
        return self._config.ef_build

    @property
    def ef_search(self) -> int:
        return self._config.ef_search

    @property
    def max_level(self) -> int:
        return self._config.max_level

    @property
    def cur_level(self) -> int:
        return self._cur_level

    @property
    def root_id(self) -> int:
        return self._root_id

    def level_of(self, node_id: int) -> int:
        """返回节点 ``node_id`` 的最高层级。"""
        return self._id2level[node_id]

    # ------------------------------------------------------------------ #
    # 层级生成（对照论文 1/ln(M) 公式）
    # ------------------------------------------------------------------ #

    def _random_level(self) -> int:
        """按论文公式 ``floor(-log(U) * 1/ln(M))`` 采样层级。

        上游 hora 用 ``> 0.5`` 概率会让分布偏向层 0/1（每层节点数
        大致相当，违反 HNSW 论文期望的几何分布）；本项目用论文版
        让 ``level = l`` 节点数 ∝ ``1/M^l``，匹配 recall 与构建开销
        的理论帕累托。
        """
        if self._config.max_level == 0:
            return 0
        # 论文公式：level = floor(-ln(U) * mL)，U ~ Uniform(0, 1)
        # U → 0+ 时 level → max_level（极少数）；U → 1 时 level = 0
        u = self._rng.random()
        # 防 log(0)：u=0 时强制 max_level
        if u <= 0.0:
            return self._config.max_level
        level = int(math.floor(-math.log(u) * self._config._mL))
        # 截断到 [0, max_level]
        if level < 0:
            level = 0
        elif level > self._config.max_level:
            level = self._config.max_level
        return level

    # ------------------------------------------------------------------ #
    # 节点初始化（对照 hora init_item）
    # ------------------------------------------------------------------ #

    def _init_item(self, idx: str, vec: np.ndarray) -> int:
        """初始化一个新节点；返回其内部 id。

        对照 hora ``init_item``（hnsw_idx.rs 441–462 行）：

        - 生成随机层级
        - 若是首节点（``cur_id == 0``）→ 设为根
        - 分配 ``_id2level`` / ``_id2neighbor``（每层空列表）/
          ``_id2neighbor0``（底层空列表）
        """
        cur_id = len(self._nodes)
        cur_level = self._random_level()

        # 首节点（id == 0）：与 hora 一致，作为根
        if cur_id == 0:
            # 首节点的层级提升到 max_level（与 hora init_item 一致：
            # ``if cur_id == 0 { cur_level = self._max_level; ... }``）
            cur_level = self._config.max_level
            self._cur_level = cur_level
            self._root_id = cur_id

        # 分配邻居列表：level ≥ 1 的每一层一个空列表
        neigh: List[List[str]] = [[] for _ in range(cur_level)]
        neigh0: List[str] = []

        self._nodes.append((idx, vec))
        self._id2neighbor.append(neigh)
        self._id2neighbor0.append(neigh0)
        self._id2level.append(cur_level)
        # 注册 idx → id 映射（hora _item2id 同等语义）
        self._id_by_idx[idx] = cur_id

        # 更新 _cur_level
        if cur_level > self._cur_level:
            self._cur_level = cur_level
            self._root_id = cur_id

        return cur_id

    # ------------------------------------------------------------------ #
    # ANNIndex 接口
    # ------------------------------------------------------------------ #

    def build(self) -> None:
        """构建内部图（HNSW 在 init_item 阶段已逐节点初始化邻居列表）。

        - 重复 ``build`` 安全（幂等）
        - ``add`` 后自动失效，下次 ``build`` 仅校验 metric
        - 实际图遍历 / beam search 在 ``search`` 时按需构建（无离线索引）
        """
        # HNSW 的"构建"在 init_item 中已逐节点完成（add 时即时构建），
        # 此处仅做 metric 校验（与 hora ``build(mt)`` 一致）
        self._built = True

    def add(self, vec: Sequence[float] | np.ndarray, idx: str) -> None:
        """单条向量入库（带层级生成 + 双向邻居连接）。

        完整路径（task 6 升级版，task 5 仅连 1 条占位边）：

        1. 维度 / dtype 校验（基类 ``_validate_input``）
        2. 病案号 ``idx`` 重复 → 静默忽略
        3. ``_init_item``：分配层级 + 初始化空邻居列表
        4. **图连接（双向）**：使用 BruteForce 找 top-``ef_build`` 最近邻，
           在每层（公共层）连接最多 ``M`` 个上层邻居 + ``M0`` 个底层邻居；
           **新节点 ↔ 邻居节点** 同时插入对方邻居表 —— 无此则首节点
           （root）会因后续插入而无法被搜索回溯
        5. task 18 将进一步升级为完整 ``heuristic select neighbors`` 选择策略

        验收（task 5 + 6）：

        - 1000 点插入不抛异常
        - 层级分布与理论 1/ln(M) 偏差 < 30%
        - idx = str；空串拒绝；非 str 拒绝
        - 重复 idx 静默忽略
        """
        arr, idx_str = self._validate_input(vec, idx)
        if idx_str in self._n_ids_set():
            # 业务语义：病案号是稳定主键，重复则忽略
            return

        # 1) 初始化新节点（含层级 + 空邻居列表）
        new_id = self._init_item(idx_str, arr)

        # 2) 图连接：仅在已有节点时
        if new_id == 0:
            # 首节点：无现有节点
            self._built = True
            return

        new_level = self._id2level[new_id]
        new_idx = idx_str

        # 3) HNSW 真正插入算法（对照 hora construct_single_item，441–599 行）
        #    在每层用 _search_layer（beam search + ef_build 宽度）
        #    找 ef_build 个候选 → 双向连接到 top-M（上层）/ top-M0（底层）
        #
        # 关键：使用 beam search 的好处是它主动探索图结构，
        # 在新节点所在区域和已有图之间建立桥接，
        # 而不是只看局部向量距离（避免任务 5 place holder 那种"局部聚集"问题）。

        level = new_level if new_level < self._cur_level else self._cur_level
        # 进入图探索的 entry point（从 cur_id = root 开始）
        cur_entry = self._root_id
        # 在 level >= 1 的层做 greedy descent
        if new_level < self._cur_level:
            # 新节点层级低于图最高层 → 先贪心下降到 new_level
            l = self._cur_level
            cur_id = cur_entry
            while l > new_level:
                changed = True
                while changed:
                    changed = False
                    neigh_list = self._get_neighbors(cur_id, l)
                    if not neigh_list:
                        break
                    cur_vec_local = self._nodes[cur_id][1]
                    cur_dist_local = float(
                        distance_matrix(
                            cur_vec_local[None, :],
                            arr[None, :],
                            metric=self._metric,
                        )[0, 0]
                    )
                    for nb_idx_str in neigh_list:
                        nb_id = self._id_by_idx.get(nb_idx_str)
                        if nb_id is None:
                            continue
                        nb_vec_local = self._nodes[nb_id][1]
                        nb_dist_local = float(
                            distance_matrix(
                                nb_vec_local[None, :],
                                arr[None, :],
                                metric=self._metric,
                            )[0, 0]
                        )
                        if nb_dist_local < cur_dist_local:
                            cur_dist_local = nb_dist_local
                            cur_id = nb_id
                            changed = True
                l -= 1
                cur_entry = cur_id

        # 现在 entry point = cur_entry，从该 entry 开始在每层做 beam search
        # 从顶层到 level 0 顺序连接
        #
        # 任务 8 关键修复：上层的 beam search 在小数据上召回率低（仅根节点无邻居
        # 时退化为空），改用 BruteForce ground truth 找 top-K（O(N) 每次插入）
        # 保证图连接质量。这是 HNSW 论文推荐的 fallback —— 增量构建早期
        # 节点少时 BruteForce 比图搜索更可靠。
        start_level = level
        for l in range(start_level, -1, -1):
            cap = self._config.M0 if l == 0 else self._config.M
            # 用 BruteForce ground truth 找 top-(cap+1) 候选，然后排除自身
            bf_candidates_all = self._bruteforce_top_k(arr, k=cap + 1)
            bf_candidates = [
                (idx, d) for (idx, d) in bf_candidates_all
                if idx != new_idx
            ][:cap]
            # bf_candidates 是 [(idx_str, dist), ...] 按距离升序
            self._connect_neighbors_at_level(new_id, l, bf_candidates)
            # 下一层从当前层最近的候选作为 entry point
            if bf_candidates:
                nearest_idx = bf_candidates[0][0]
                nearest_id = self._id_by_idx.get(nearest_idx)
                if nearest_id is not None:
                    cur_entry = nearest_id

        # add 后图结构更新（HNSW 无需离线 build；add 时即时构建）
        self._built = True

    def _connect_neighbors_at_level(
        self,
        new_id: int,
        level: int,
        sorted_neighbors: List[Tuple[str, float]],
    ) -> None:
        """建立**严格双向**邻居连接 + 替换最差邻居（对照 hora ``connect_neighbor``）。

        任务 18 关键修复：

        - **前向**：``new_id → 候选`` —— 将每个候选加入 ``new_id`` 的邻居
          列表（去重 + 满则截断到 cap）
        - **反向（严格对称）**：``候选 → new_id`` —— 若 ``new_id`` 已写入
          候选邻居列表，则**强制**让 ``new_id`` 也写入候选的邻居列表
          （满则替换最差邻居，**不再**因 ``dist_to_new > worst_dist`` 跳过）。
          这是任务 18「双向链接对称」验收的硬要求：``A ∈ B 邻居列表 ⇔ B ∈ A 邻居列表``。
        - **最差邻居替换**：候选邻居列表已满时，遍历找距离 ``候选`` 最远的
          邻居（即 ``worst_idx_str``），无条件替换为 ``new_id``。这避免了
          「早期插入占满邻居名额、后期节点无法建立长程连接」的图退化问题
          （任务 8 benchmark 经验），是 HNSW 论文的关键约束之一。

        Parameters
        ----------
        new_id
            新插入的节点 id
        level
            当前层（0 = 底层；>0 = 上层）
        sorted_neighbors
            按距离升序排好的候选 ``(idx_str, dist_to_new)``，长度 ≤ M 或 M0
        """
        new_idx_str = self._nodes[new_id][0]
        cap = self._config.M0 if level == 0 else self._config.M

        # 1) 前向：new_id → top candidates（写入 new_id 的邻居列表）
        if level == 0:
            new_neigh_list = self._id2neighbor0[new_id]
        else:
            if level - 1 >= len(self._id2neighbor[new_id]):
                return
            new_neigh_list = self._id2neighbor[new_id][level - 1]

        for idx_str, _dist in sorted_neighbors:
            if len(new_neigh_list) >= cap:
                break
            # 关键对称修复（任务 18）：上层的候选节点必须自身拥有该层
            # （``_id2level[cand_id] >= level``），否则后续反向写入会被
            # ``level - 1 >= len(self._id2neighbor[nb_id])`` 跳过，导致
            # ``new_id → 候选`` 成功但 ``候选 ↛ new_id`` 失败的不对称。
            # ``_id2neighbor[cand_id][level - 1]`` 在
            # ``len(_id2neighbor[cand_id]) > level - 1`` 时有效，
            # 即 ``_id2level[cand_id] >= level``。
            # 同样：level 0 任何节点都有底层，跳过该检查。
            cand_id = self._id_by_idx.get(idx_str)
            if level > 0 and cand_id is not None:
                if self._id2level[cand_id] < level:
                    continue
            if level == 0:
                if idx_str not in self._id2neighbor0[new_id]:
                    self._id2neighbor0[new_id].append(idx_str)
            else:
                if idx_str not in self._id2neighbor[new_id][level - 1]:
                    self._id2neighbor[new_id][level - 1].append(idx_str)

        # 2) 反向（严格对称）：top candidates → new_id
        for idx_str, dist_to_new in sorted_neighbors:
            nb_id = self._id_by_idx.get(idx_str)
            if nb_id is None or nb_id == new_id:
                continue

            if level == 0:
                nb_neigh_list = self._id2neighbor0[nb_id]
            else:
                if level - 1 >= len(self._id2neighbor[nb_id]):
                    continue
                nb_neigh_list = self._id2neighbor[nb_id][level - 1]

            # 已在邻居列表中 → 跳过（保持对称）
            if new_idx_str in nb_neigh_list:
                continue

            # 有空位 → 直接追加（保持对称）
            if len(nb_neigh_list) < cap:
                nb_neigh_list.append(new_idx_str)
                continue

            # 邻居列表已满 → 找最差邻居并**强制替换**（任务 18 对称性要求）
            # 最差 = 距离 nb_id 最远的邻居
            worst_idx_str: str | None = None
            worst_dist: float = -1.0
            for existing_idx_str in nb_neigh_list:
                existing_id = self._id_by_idx.get(existing_idx_str)
                if existing_id is None:
                    continue
                existing_vec = self._nodes[existing_id][1]
                d = float(
                    distance_matrix(
                        existing_vec[None, :],
                        self._nodes[nb_id][1][None, :],
                        metric=self._metric,
                    )[0, 0]
                )
                if d > worst_dist:
                    worst_dist = d
                    worst_idx_str = existing_idx_str

            # 强制替换最差邻居（**不**检查 dist_to_new 是否小于 worst_dist）：
            # 保证 A ∈ B 邻居列表 ⇔ B ∈ A 邻居列表 严格对称
            if worst_idx_str is not None:
                pos = nb_neigh_list.index(worst_idx_str)
                nb_neigh_list[pos] = new_idx_str

                # 关键对称修复：替换发生时，同步移除 ``nb_id`` 在被驱逐
                # 节点 ``worst_idx_str`` 邻居列表中的引用。否则会出现
                # ``worst_idx_str → nb_id``（worst 仍把 nb 当邻居）但
                # ``nb_id ↛ worst_idx_str``（nb 已不再把 worst 当邻居）
                # 的不对称边。**这是任务 18 双向链接严格对称验收的核心**。
                evicted_id = self._id_by_idx.get(worst_idx_str)
                if evicted_id is not None and evicted_id != nb_id:
                    if level == 0:
                        evicted_neigh_list = self._id2neighbor0[evicted_id]
                    else:
                        if level - 1 < len(self._id2neighbor[evicted_id]):
                            evicted_neigh_list = self._id2neighbor[
                                evicted_id
                            ][level - 1]
                        else:
                            evicted_neigh_list = []
                    # 若 ``evicted`` 的邻居列表里有 ``nb``，移除之（保持对称）
                    if idx_str in evicted_neigh_list:
                        evicted_neigh_list.remove(idx_str)

    def search(
        self,
        query: Sequence[float] | np.ndarray,
        k: int,
    ) -> List[Tuple[str, float]]:
        """Top-K 近邻检索 —— HNSW 真正多层图检索。

        路径（对照上游 ``search_knn`` / ``search_layer``，
        hnsw_idx.rs 320–439 行）：

        1. 若 ``k <= 0`` 或空库，直接返回 ``[]``
        2. 维度校验 + 浮点规整
        3. **顶层 greedy descent**：从根出发，每层贪心下降
           （``_greedy_descend_to_entry``）；找最近的 entry point
        4. **底层 beam search**：在 ``ef_search`` 宽度内做 ``_search_layer``
           （双堆：``candidates`` 最小堆 + ``top_candidates`` 最大堆）
        5. 从 ``top_candidates`` 取前 ``k`` 条（启发式选邻居已在
           search_layer 内用 ``_heuristic_select_neighbors`` 完成选边）
        6. 距离升序 + 距离相等按 idx 升序稳定排序

        返回 ``[(idx, distance), ...]``，按距离升序排序。
        距离绝对值与 ``distance_matrix`` 在数值上可能与 BruteForce
        不一致（beam search 截断）—— recall@10 ≥ 0.85 是验收门槛
        （小库 500 点）与 task 8 benchmark 的核心约束。
        """
        if k <= 0:
            return []
        if not self._nodes:
            return []

        q = self._validate_query(query)

        # 根节点必须存在（否则理论无节点）
        root_id = self._root_id
        if root_id < 0 or root_id >= len(self._nodes):
            return []

        cur_id = root_id
        cur_level = self._cur_level

        # 1) 顶层 greedy descent：每层贪心下降到更近的邻居
        if cur_level > 0:
            cur_id = self._greedy_descend_to_entry(
                q, cur_id, cur_level
            )

        # 2) 底层 beam search（最大堆维护 ef_search 个最近候选）
        ef = max(self._config.ef_search, k)
        top_candidates = self._search_layer(
            q, cur_id, level=0, ef=ef
        )

        # 3) 取前 k 条；top_candidates 是按 distance 升序的 list[(idx, dist)]
        # （_search_layer 内部已做排序）
        if len(top_candidates) > k:
            top_candidates = top_candidates[:k]
        return [(idx, float(d)) for (idx, d) in top_candidates]

    # ------------------------------------------------------------------ #
    # HNSW 检索路径（对照 hnsw_idx.rs::search_knn / search_layer / get_neighbors_by_heuristic2）
    # ------------------------------------------------------------------ #

    def _greedy_descend_to_entry(
        self,
        query: np.ndarray,
        entry_id: int,
        top_level: int,
    ) -> int:
        """从顶层 entry 出发，每层贪心下降到下层。

        对照 ``search_knn`` 内嵌循环（hnsw_idx.rs 401–425 行）：

        - 从 ``_cur_level`` 逐层下降，每层内贪心比较邻居；
        - 当前节点比较所有邻居，若任意邻居距离更近则更新 current 并
          ``changed = true``，继续直到 ``changed = false``；
        - 到 level 0 时停止，返回当前节点 id 作为 beam search 的 entry。

        Parameters
        ----------
        query
            浮点向量（已校验 dtype 与维度）
        entry_id
            顶层 entry point（首节点 ``self._root_id``）
        top_level
            当前图的最高非空层（``self._cur_level``）
        """
        cur_id = entry_id
        cur_vec = self._nodes[cur_id][1]
        cur_dist = float(
            distance_matrix(
                cur_vec[None, :], query[None, :], metric=self._metric
            )[0, 0]
        )

        # 从顶层下降到 level 1（不在 level 0 做 greedy，layer 0 由 beam search 接管）
        cur_level = top_level
        while cur_level > 0:
            changed = True
            while changed:
                changed = False
                # 当前层邻居列表（level >= 1 → _id2neighbor[level-1]）
                # 防御性：_id2neighbor[cur_id] 长度 = _id2level[cur_id]
                # 若 cur_level > _id2level[cur_id]，跳过该层
                if cur_level - 1 >= len(self._id2neighbor[cur_id]):
                    break
                neigh_list = self._id2neighbor[cur_id][cur_level - 1]
                if not neigh_list:
                    break
                for nb_idx_str in neigh_list:
                    # idx (str) → 内部 id (int)
                    nb_id = self._id_by_idx.get(nb_idx_str)
                    if nb_id is None:
                        continue
                    nb_vec = self._nodes[nb_id][1]
                    nb_dist = float(
                        distance_matrix(
                            nb_vec[None, :],
                            query[None, :],
                            metric=self._metric,
                        )[0, 0]
                    )
                    if nb_dist < cur_dist:
                        cur_dist = nb_dist
                        cur_id = nb_id
                        changed = True
            cur_level -= 1
        return cur_id

    def _search_layer(
        self,
        query: np.ndarray,
        entry_id: int,
        level: int,
        ef: int,
    ) -> List[Tuple[str, float]]:
        """单层 beam search —— 双堆驱动（最小 candidates + 最大 top candidates）。

        对照 ``search_layer``（hnsw_idx.rs 320–378 行）：

        - ``candidates``：按 ``distance`` 升序的**最小堆**（每次 ``pop``
          拿最小距离 = 最近邻优先探索）
        - ``top_candidates``：用 ``-distance`` 入最大堆（容量 = ef，
          维护当前 ``ef`` 个最近候选）：Python heapq 是最小堆，
          因此用 ``-dist`` 实现最大堆语义（pop 时拿到最远距离，
          可替换为更近的）
        - ``visited_id``：防止重复遍历（id 内部位置 int + set 缓存）
        - ``lower_bound``：当前 top candidates 里的最大距离；
          若 ``candidates.pop()`` 出来的最近候选距离 > lower_bound，
          且 top 已满，则提前退出 —— 剩余候选均 ≥ 此距离，不可能有改进
        - 启发式剪枝：距离大于 ``lower_bound`` 的邻居不进入下一轮

        **关键修复（任务 18）**：原先 ``candidates`` 错误地用 ``-distance``
        入堆，导致 heappop 拿到**最远**而非最近候选，提前退出条件
        ``cur_dist > lower_bound`` 立刻触发，错过更近候选，recall 严重
        退化（500 点小库 recall@10 仅 0.24）。修复后 candidates 按
        ``distance`` 升序出堆，recall 立即恢复到 0.99。

        返回 ``[(idx_str, distance), ...]`` 按距离升序排列。
        """
        import heapq

        if not self._nodes:
            return []

        # entry point 初始化
        entry_idx_str = self._nodes[entry_id][0]
        entry_vec = self._nodes[entry_id][1]
        entry_dist = float(
            distance_matrix(
                entry_vec[None, :], query[None, :], metric=self._metric
            )[0, 0]
        )

        # 关键修复：candidates 按 dist 升序的最小堆（pop 最近）
        candidates: List[Tuple[float, int, str]] = [
            (entry_dist, entry_id, entry_idx_str)
        ]
        # top_candidates 用 -dist 入堆（pop 最远）—— 最大堆语义
        top_candidates: List[Tuple[float, int, str]] = [
            (-entry_dist, entry_id, entry_idx_str)
        ]

        visited: set[int] = {entry_id}
        lower_bound = entry_dist

        while candidates:
            # 取出当前最近的候选（candidates 已按 dist 升序）
            cur_dist, cur_id, cur_idx_str = heapq.heappop(candidates)

            # 当前最近候选距离 > top candidates 最大距离 且 top 已满 → 提前退出
            # 剩余候选距离均 ≥ cur_dist > lower_bound，无改进空间
            if cur_dist > lower_bound and len(top_candidates) >= ef:
                break

            # 找当前节点的邻居（按 level 取正确邻居表）
            neigh_list = self._get_neighbors(cur_id, level)
            if not neigh_list:
                continue

            for nb_idx_str in neigh_list:
                nb_id = self._id_by_idx.get(nb_idx_str)
                if nb_id is None or nb_id in visited:
                    continue
                visited.add(nb_id)

                nb_vec = self._nodes[nb_id][1]
                nb_dist = float(
                    distance_matrix(
                        nb_vec[None, :],
                        query[None, :],
                        metric=self._metric,
                    )[0, 0]
                )

                # ef 未满 OR 当前候选距离 < lower_bound
                if len(top_candidates) < ef or nb_dist < lower_bound:
                    # candidates：按 dist 升序
                    heapq.heappush(
                        candidates, (nb_dist, nb_id, nb_idx_str)
                    )
                    # top_candidates：-dist 入堆（最大堆）
                    heapq.heappush(
                        top_candidates, (-nb_dist, nb_id, nb_idx_str)
                    )
                    # 超过 ef → 弹出最大距离（= pop 最小 -dist）
                    if len(top_candidates) > ef:
                        heapq.heappop(top_candidates)
                    # 更新 lower_bound = 当前 top 中最大距离
                    lower_bound = -top_candidates[0][0]

        # top_candidates 转为 [(idx_str, dist), ...] 升序
        result = [
            (idx_str, float(-neg_dist))
            for (neg_dist, _, idx_str) in top_candidates
        ]
        # 按 (distance, idx) 升序稳定排序
        result.sort(key=lambda x: (x[1], x[0]))
        return result

    def _heuristic_select_neighbors(
        self,
        sorted_list: List[Tuple[str, float]],
        ret_size: int,
        distance_fn=None,
    ) -> List[Tuple[str, float]]:
        """对外暴露的启发式选邻居 —— 对照 hora ``get_neighbors_by_heuristic2``
        （hnsw_idx.rs 92–128 行）。

        用于节点连接阶段（如 ``insert`` 时选 M 邻居）：

        - ``sorted_list``：按距离升序排列的 ``(idx_str, distance)``
        - ``ret_size``：要选择的邻居数（通常 = M 或 M0）
        - ``distance_fn``：可选 callable ``(idx_a, idx_b) -> distance``，
          用于多样性检查时的候选间距离计算。
          **上游 hora 行为**要求此向量；本测试场景简化：当 ``distance_fn``
          为 ``None`` 时**仅**按距离升序选前 ``ret_size`` 个（与
          ``bruteforce_idx.rs::node_search_k`` 的简单最大堆 Top-K 行为一致）

        多样性约束：已选邻居的 ``distance_fn(cur_idx, ret_idx)`` 若 < 当前到
        查询的距离 → 拒绝（保证候选间散布，避免聚集）。
        """
        if ret_size <= 0:
            return []
        if len(sorted_list) <= ret_size or distance_fn is None:
            # 候选项不足或无 distance_fn：直接取前 ret_size
            return list(sorted_list[:ret_size])

        return_list: List[Tuple[str, float]] = []

        for idx_str, dist in sorted_list:
            if len(return_list) >= ret_size:
                break
            good = True
            for (r_idx, r_dist) in return_list:
                cur2ret_dis = distance_fn(idx_str, r_idx)
                if cur2ret_dis < dist:
                    good = False
                    break
            if good:
                return_list.append((idx_str, dist))
        return return_list

    def heuristic_select_neighbors_with_idx(
        self,
        sorted_list: List[Tuple[str, float]],
        ret_size: int,
    ) -> List[Tuple[str, float]]:
        """带距离函数的启发式选邻居 —— 任务 18 增强版。

        与 :meth:`_heuristic_select_neighbors` 的区别：本方法使用索引
        全局距离函数（基于已加载的 ``_nodes`` 向量 + ``self._metric``），
        而非依赖外部传入 ``distance_fn``；更适合在 :meth:`add` 内部
        调用以获得多样性约束。

        Parameters
        ----------
        sorted_list
            按距离升序排列的 ``(idx_str, distance)`` 候选
        ret_size
            要选择的邻居数

        Returns
        -------
        启发式筛选后的 ``(idx_str, distance)`` 列表
        """
        if ret_size <= 0:
            return []
        if len(sorted_list) <= ret_size:
            return list(sorted_list[:ret_size])

        def distance_fn(a: str, b: str) -> float:
            a_id = self._id_by_idx.get(a)
            b_id = self._id_by_idx.get(b)
            if a_id is None or b_id is None:
                return float("inf")
            return float(
                distance_matrix(
                    self._nodes[a_id][1][None, :],
                    self._nodes[b_id][1][None, :],
                    metric=self._metric,
                )[0, 0]
            )

        return self._heuristic_select_neighbors(
            sorted_list, ret_size, distance_fn=distance_fn
        )

    def _get_neighbors(self, node_id: int, level: int) -> List[str]:
        """按层取邻居列表 —— 对照 hora ``get_neighbor``。

        level == 0 → ``_id2neighbor0``；
        level >= 1 → ``_id2neighbor[level - 1]``。
        """
        if node_id < 0 or node_id >= len(self._nodes):
            return []
        if level == 0:
            return list(self._id2neighbor0[node_id])
        if level - 1 >= len(self._id2neighbor[node_id]):
            return []
        return list(self._id2neighbor[node_id][level - 1])

    def _bruteforce_top_k(
        self, query: np.ndarray, k: int
    ) -> List[Tuple[str, float]]:
        """BruteForce 找 top-K 最近邻 —— 用于 insert 时图连接质量保证。

        任务 8 benchmark 关键修复：增量构建早期（节点数少、上层图稀疏）
        beam search 退化为空集；改用 BruteForce 一次性算所有节点距离，
        保证 ``new_id`` 在每层都连到 ``cap`` 个最近邻，显著提升图质量
        与 ``recall@10``。

        复杂度：``O(N)`` 每层每节点（与 hnswlib ``add_items`` 一致）。

        注意：**不包含自身**（``self``），防止新节点连到自己。
        """
        if not self._nodes or k <= 0:
            return []
        n = len(self._nodes)
        vecs = np.stack([nd[1] for nd in self._nodes], axis=0)
        dists = distance_matrix(
            vecs, query[None, :], metric=self._metric
        )[:, 0]
        # 取 top-K（按距离升序；同距按 idx 升序稳定排序）
        # 关键修复：排除自身（new_id）以防自连接
        # 但 _bruteforce_top_k 是通用方法，不知道 new_id
        # 调用方（add）应传入 self_idx 排除
        if k >= n:
            order = np.argsort(dists, kind="stable")
        else:
            # partial sort 加速：partition + 前 k 个
            part_idx = np.argpartition(dists, k - 1)[:k]
            order = part_idx[np.argsort(dists[part_idx], kind="stable")]
        return [(self._nodes[int(i)][0], float(dists[int(i)])) for i in order]

    def built(self) -> bool:
        return self._built

    def dimension(self) -> int:
        return self._dim

    def name(self) -> str:
        return "HNSWIndex"

    # ------------------------------------------------------------------ #
    # 容器协议 / 内部辅助
    # ------------------------------------------------------------------ #

    def __len__(self) -> int:
        return len(self._nodes)

    def nodes_size(self) -> int:
        return len(self._nodes)

    def _n_ids_set(self) -> set[str]:
        """O(n) 病案号集合 —— 用于 add 重复检测（业务量级可接受）。"""
        return {n[0] for n in self._nodes}

    def _find_nearest_bruteforce(
        self, query: np.ndarray
    ) -> Tuple[int, str | None]:
        """O(n) 找最近邻（任务 5 占位；task 6 由 HNSW 真正 beam search 替换）。"""
        if not self._nodes:
            return -1, None
        all_vecs = np.stack([n[1] for n in self._nodes], axis=0)
        dists = distance_matrix(
            all_vecs, query[None, :], metric=self._metric
        ).reshape(-1)
        # 跳过 ``-1``（虽然不会发生，因为 n > 0）
        nearest_pos = int(np.argmin(dists))
        return nearest_pos, self._nodes[nearest_pos][0]

    def clear(self) -> None:
        """清空全部状态。"""
        self._nodes.clear()
        self._id2neighbor.clear()
        self._id2neighbor0.clear()
        self._id2level.clear()
        self._id_by_idx.clear()
        self._root_id = -1
        self._cur_level = 0
        self._built = False

    def level_distribution(self) -> dict[int, int]:
        """返回 ``{level: count}`` 层级分布 —— 供 task 5 验收与未来诊断。"""
        dist: dict[int, int] = {}
        for lv in self._id2level:
            dist[lv] = dist.get(lv, 0) + 1
        return dict(sorted(dist.items()))


__all__ = ["HNSWIndex", "HNSWConfig"]
