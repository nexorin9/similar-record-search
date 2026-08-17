"""索引构建器 —— 病历字典 → ANN 索引（含持久化）。

本模块负责把 :class:`src.ingest.reader.read_records` 输出的病历 dict 列表
转成可检索的 ANN 索引，并序列化到 ``data/index/<库名>.bin`` 与
``data/index/<库名>_norm.json``，供 FastAPI lifespan 冷启动时加载。

主路径
------
1. ``reader.read_records(path)`` 读 CSV/Parquet
2. :class:`RecordEncoder.aggregate_by_patient` 同人多住院聚合
3. :meth:`RecordEncoder.encode_records` 批量编码（输出 51+8 维）
4. :meth:`RecordEncoder.split_feature_mask` 拆出特征段
5. :meth:`StandardScaler.fit_transform` z-score 标准化
6. :meth:`RecordEncoder.recombine` 拼回（feature + mask）
7. 创建 :class:`BruteForceIndex` / :class:`HNSWIndex` → :meth:`madd` →
   :meth:`build`
8. :func:`save_index` + :meth:`StandardScaler.save` 落盘

为什么 mask 不参与标准化
------------------------
mask 是 0/1 离散位，z-score 会把它压成浮点 0/1；通过 :meth:`recombine`
可以保证 transform 后 mask 段直通、不受训练集均值 / 方差污染。

closure_dimensions 落点（与 spec.md 对齐）
----------------------------------------
- **权威数据源 / 实体绑定**：病案号 → idx；同人多住院聚合
- **状态生命周期**：离线建库 + 落盘 → 在线只读检索；索引 mtime 暴露
- **幂等 / 失败恢复**：损坏文件由 :class:`src.ingest.refresh.IndexRefresher`
  检测并自动重建（详见 refresh 模块）
- **正式对接层**：HIS 抽取契约 → CSV/Parquet → 索引
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np

from src.core.ann_index import ANNIndex
from src.core.bruteforce import BruteForceIndex
from src.core.hnsw import HNSWConfig, HNSWIndex
from src.core.metrics import Metric
from src.core.persistence import save_index
from src.features.encoder import DEFAULT_LAB_MEANS, RecordEncoder
from src.features.normalize import StandardScaler
from src.ingest.metadata import MetadataStore
from src.ingest.reader import read_records
from src.ingest.validator import (
    SchemaValidationError,
    SchemaValidator,
    ValidationReport,
)


logger = logging.getLogger("similar_record_search.ingest.builder")


# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------


@dataclass
class BuilderConfig:
    """索引构建配置。

    Attributes
    ----------
    metric
        距离度量（默认 :data:`Metric.EUCLIDEAN`）
    index_type
        索引算法，``"bruteforce"`` / ``"hnsw"`` 二选一（默认 ``"hnsw"``）
    hnsw_config
        HNSW 参数（仅 ``index_type == "hnsw"`` 时使用；默认 None → 标准默认）
    encoder_lab_means
        训练前缺失值兜底均值（默认 ``None`` → 使用 encoder 默认值）
    strict_validate
        严格模式：值域越界（age > 120 等）视为 ERROR 阻断建库
        （默认 ``False`` → 仅 WARNING）
    validate
        是否在校验失败时阻断（默认 ``True``）；设为 ``False`` 时仅记录
        WARNING 但不抛错，便于已清洗数据跳过校验
    """

    metric: Metric = Metric.EUCLIDEAN
    index_type: str = "hnsw"
    hnsw_config: HNSWConfig | None = None
    encoder_lab_means: dict[str, float] | None = None
    strict_validate: bool = False
    validate: bool = True


# ---------------------------------------------------------------------------
# 构建产物（持有索引 + scaler + 元信息）
# ---------------------------------------------------------------------------


@dataclass
class BuiltIndex:
    """构建产物 —— 持有索引实例 + scaler + 元信息，便于后续持久化与加载。

    Attributes
    ----------
    index
        已 build 的 :class:`ANNIndex`
    scaler
        已 fit 的 :class:`StandardScaler`（只对特征段）
    encoder
        构建时使用的 encoder（与 :attr:`dim_feature` 维度契约匹配）
    feature_dim
        特征段维度（不含 mask）
    mask_dim
        mask 维度
    name
        库名（与文件名 ``data/index/<name>.bin`` 对应）
    n_records_input
        reader 读到的原始病历条数
    n_patients_aggregated
        聚合后唯一病案号条数（= 索引库大小）
    """

    index: ANNIndex
    scaler: StandardScaler
    encoder: RecordEncoder
    feature_dim: int
    mask_dim: int
    name: str
    n_records_input: int
    n_patients_aggregated: int
    index_path: Path = field(default_factory=lambda: Path())
    scaler_path: Path = field(default_factory=lambda: Path())


# ---------------------------------------------------------------------------
# 路径工具
# ---------------------------------------------------------------------------


def index_paths(name: str, base_dir: str | Path) -> tuple[Path, Path]:
    """库名 → ``(index.bin 路径, scaler JSON 路径)``。"""
    base = Path(base_dir)
    base.mkdir(parents=True, exist_ok=True)
    return (
        base / f"{name}.bin",
        base / f"{name}_norm.json",
    )


# ---------------------------------------------------------------------------
# IndexBuilder
# ---------------------------------------------------------------------------


class IndexBuilder:
    """索引构建器。

    Parameters
    ----------
    name
        库名（决定落盘文件名）
    base_dir
        索引 / scaler 落盘目录（默认 ``"data/index"``）
    config
        构建配置（metric / index_type / HNSW 参数 / encoder 均值覆盖）

    Notes
    -----
    - 不持有内部状态，:meth:`build` 可被多次调用以构建不同库
    - 实例可复用（同一 encoder / 同一 base_dir）
    """

    def __init__(
        self,
        name: str,
        base_dir: str | Path = "data/index",
        config: BuilderConfig | None = None,
    ) -> None:
        if not name or not isinstance(name, str):
            raise ValueError(f"name 必须是非空 str，实际为 {name!r}")
        if not name.replace("_", "").isalnum():
            raise ValueError(
                f"name 只能包含字母 / 数字 / 下划线：{name!r}"
            )
        self.name = name
        self.base_dir = Path(base_dir)
        self.config = config or BuilderConfig()
        self.encoder = RecordEncoder(
            lab_means=(
                dict(self.config.encoder_lab_means)
                if self.config.encoder_lab_means is not None
                else dict(DEFAULT_LAB_MEANS)
            )
        )
        self.validator = SchemaValidator(strict=self.config.strict_validate)

    # ------------------------------------------------------------------
    # 主路径：records → BuiltIndex
    # ------------------------------------------------------------------

    def build(
        self,
        source: str | Path | Iterable[dict],
    ) -> BuiltIndex:
        """从源数据构建索引并落盘。

        Parameters
        ----------
        source
            - CSV/Parquet 文件路径（str / Path）：调用 :func:`read_records`
            - 病历 dict 可迭代对象：直接使用

        Returns
        -------
        BuiltIndex

        Raises
        ------
        FileNotFoundError
            CSV/Parquet 路径不存在
        ValueError
            字段映射失败 / 必填字段缺失 / 索引类型未知
        """
        if isinstance(source, (str, Path)):
            records = read_records(source)
        else:
            records = list(source)

        return self._build_from_records(records)

    def _build_from_records(self, records: list[dict]) -> BuiltIndex:
        # 0) 提前校验 index_type（避免空数据掩盖配置错误）
        if self.config.index_type not in ("bruteforce", "hnsw"):
            raise ValueError(
                f"未知 index_type：{self.config.index_type!r}"
                "（可选 'bruteforce' / 'hnsw'）"
            )

        # 0.5) HIS 抽取契约校验（fail-fast）
        if self.config.validate:
            report: ValidationReport = self.validator.validate_records(records)
            if report.has_errors:
                raise SchemaValidationError(report)

        # 1) 同人多住院聚合
        aggregated = RecordEncoder.aggregate_by_patient(records)
        n_input = len(records)
        n_agg = len(aggregated)

        # 2) 批量编码
        idx_list, mat = self.encoder.encode_records(aggregated)
        if not idx_list:
            raise ValueError(
                f"reader 输出 0 条有效病历（原始 {n_input} 条全部被聚合丢弃）。"
                "请检查 patient_id / discharge_date 字段是否合规"
            )

        # 3) 拆出特征段（StandardScaler 只对特征段 fit）
        feat = mat[:, : self.encoder.feature_dim]
        mask = mat[:, self.encoder.feature_dim :]

        # 4) fit + transform
        scaler = StandardScaler(feature_names=None)
        feat_z = scaler.fit_transform(feat)

        # 5) 拼回（mask 直通）
        vec_z = self.encoder.recombine(feat_z, mask)

        # 6) 选 metric + 创建索引
        mt = Metric.coerce(self.config.metric)
        if self.config.index_type == "bruteforce":
            index: ANNIndex = BruteForceIndex(dim=vec_z.shape[1], metric=mt)
        elif self.config.index_type == "hnsw":
            index = HNSWIndex(
                dim=vec_z.shape[1],
                metric=mt,
                config=self.config.hnsw_config or HNSWConfig(),
            )
        else:
            raise ValueError(
                f"未知 index_type：{self.config.index_type!r}"
                "（可选 'bruteforce' / 'hnsw'）"
            )

        # 7) madd + build
        index.madd(vec_z, idx_list)
        index.build()

        # 8) 落盘
        idx_path, scaler_path = index_paths(self.name, self.base_dir)
        save_index(index, idx_path)
        scaler.save(scaler_path)

        # 8.5) sidecar metadata —— patient_id → 临床字段（用于 CSV 导出）
        # 用聚合前 records 写（覆盖更全）；同人多住院时取最新出院时间
        try:
            MetadataStore(name=self.name, base_dir=self.base_dir).save(records)
        except Exception as exc:  # metadata 失败不阻断 build（索引仍是主交付物）
            logger.warning("metadata sidecar save failed: %s", exc)

        return BuiltIndex(
            index=index,
            scaler=scaler,
            encoder=self.encoder,
            feature_dim=self.encoder.feature_dim,
            mask_dim=self.encoder.mask_dim,
            name=self.name,
            n_records_input=n_input,
            n_patients_aggregated=n_agg,
            index_path=idx_path,
            scaler_path=scaler_path,
        )


__all__ = [
    "BuilderConfig",
    "BuiltIndex",
    "IndexBuilder",
    "index_paths",
]