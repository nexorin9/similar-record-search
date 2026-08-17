"""FastAPI Pydantic schemas —— 请求 / 响应契约。

所有 schema 与 ``spec.md`` / ``docs/his_extract_contract.md`` 的字段约定
保持一致；type / range / required 约束由 Pydantic 强制。

错误约定
--------
- ``SearchRequest`` 缺字段 → ``422 Unprocessable Entity``（Pydantic 校验）
- ``SearchRequest`` 维度与索引不匹配 → ``400 Bad Request``（API 层校验）
- 索引未加载 → ``503 Service Unavailable``
- 索引内部异常 → ``500 Internal Server Error``
"""

from __future__ import annotations

from datetime import date, datetime
from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


# ---------------------------------------------------------------------------
# 共享子模型
# ---------------------------------------------------------------------------


class LabsModel(BaseModel):
    """检验字典（8 项已知字段 + 其它未知字段会被忽略）。"""

    model_config = ConfigDict(extra="ignore")

    lab_wbc: Optional[float] = None
    lab_hgb: Optional[float] = None
    lab_glu: Optional[float] = None
    lab_crea: Optional[float] = None
    lab_plt: Optional[float] = None
    lab_rbc: Optional[float] = None
    lab_lymph_pct: Optional[float] = None
    lab_neut_pct: Optional[float] = None


# ---------------------------------------------------------------------------
# SearchRequest
# ---------------------------------------------------------------------------


class SearchRequest(BaseModel):
    """POST /search 请求体。

    Attributes
    ----------
    patient_id
        当前患者病案号（可选；用于审计链路追踪）
    primary_diagnosis
        主要诊断 ICD-10 编码（如 ``"I10"``），必填
    other_diagnoses
        其他诊断，``;`` / ``,`` / 空格分隔的多值字符串，可选
    age
        年龄 0–120（必填）
    gender
        ``"M"`` / ``"F"``（必填，大小写不敏感）
    discharge_date
        出院时间 ``YYYY-MM-DD``（必填；用于同人多住院聚合的「最新出院」语义）
    labs
        检验字典（可选；缺失项由训练集均值填充并打 mask 位）
    medications
        ATC 编码列表（最多 5 个，可选）
    k
        Top-K 大小（默认 10，上限 100）
    include_distances
        是否返回距离（默认 ``True``）
    """

    model_config = ConfigDict(extra="ignore")

    patient_id: Optional[str] = Field(
        default=None, description="当前患者病案号（用于审计追溯，不参与检索）"
    )
    primary_diagnosis: str = Field(..., min_length=1, description="主要诊断 ICD-10 编码")
    other_diagnoses: str = Field(default="", description="其他诊断 ; 分隔字符串")
    age: int = Field(..., ge=0, le=120, description="年龄 0-120")
    gender: str = Field(..., description="性别 M/F")
    discharge_date: str = Field(..., description="出院时间 YYYY-MM-DD")
    labs: Optional[LabsModel] = Field(default=None, description="检验字典")
    medications: List[str] = Field(default_factory=list, description="ATC 列表")
    k: int = Field(default=10, ge=1, le=100, description="Top-K 大小")
    include_distances: bool = Field(default=True, description="是否返回距离")

    @field_validator("gender")
    @classmethod
    def _norm_gender(cls, v: str) -> str:
        s = str(v).strip().upper()
        if s not in ("M", "F"):
            raise ValueError(f"gender 必须是 M 或 F，实际为 {v!r}")
        return s

    @field_validator("discharge_date")
    @classmethod
    def _check_date(cls, v: str) -> str:
        s = str(v).strip()
        if not s:
            raise ValueError("discharge_date 不能为空")
        # 简单解析校验
        for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%Y.%m.%d"):
            try:
                datetime.strptime(s, fmt)
                return s
            except ValueError:
                continue
        raise ValueError(f"discharge_date 无法解析为日期：{v!r}")

    def to_record_dict(self) -> dict:
        """转回 encoder 接受的病历 dict 形态。"""
        labs_dict = self.labs.model_dump(exclude_none=True) if self.labs else {}
        return {
            "patient_id": self.patient_id or "",
            "discharge_date": self.discharge_date,
            "primary_diagnosis": self.primary_diagnosis,
            "other_diagnoses": self.other_diagnoses,
            "age": self.age,
            "gender": self.gender,
            "labs": labs_dict,
            "medications": list(self.medications),
        }


# ---------------------------------------------------------------------------
# SearchResponse
# ---------------------------------------------------------------------------


class HitItem(BaseModel):
    """单条命中结果。

    Attributes
    ----------
    rank
        排名（1-based）
    patient_id
        命中病案号
    distance
        距离值（越小越近）
    similarity_pct
        相似度百分比 = ``(1 - distance / max_distance) * 100``，保留 2 位小数
    """

    rank: int
    patient_id: str
    distance: float
    similarity_pct: float


class SearchResponse(BaseModel):
    """POST /search 响应体。"""

    query_patient_id: Optional[str] = Field(
        default=None, description="当前查询患者病案号（如有）"
    )
    query_id: Optional[str] = Field(
        default=None,
        description=(
            "本次检索 query_id（UUID4 hex）；客户端可在 1 小时内用 "
            "GET /search/{query_id}/export?format=csv 导出 CSV"
        ),
    )
    k: int = Field(..., description="Top-K 大小")
    n_results: int = Field(..., description="实际返回条数")
    hits: List[HitItem] = Field(default_factory=list, description="命中结果列表")
    index_name: str = Field(..., description="命中索引库名")
    index_dim: int = Field(..., description="索引维度")
    index_n_items: int = Field(..., description="索引库内条目数")
    metric: str = Field(..., description="距离度量")
    elapsed_ms: float = Field(..., description="检索耗时 ms")


# ---------------------------------------------------------------------------
# RebuildRequest
# ---------------------------------------------------------------------------


class RebuildRequest(BaseModel):
    """POST /index/rebuild 请求体。

    Attributes
    ----------
    name
        库名（决定 ``data/index/<name>.bin``）；默认 ``"default"``
    source
        重建源（CSV / Parquet 路径；默认 ``"data/sample_records.csv"``）
    metric
        距离度量（默认 ``"Euclidean"``）
    index_type
        索引算法，``"bruteforce"`` / ``"hnsw"``（默认 ``"hnsw"``）
    """

    name: str = Field(default="default", min_length=1, max_length=64)
    source: str = Field(default="data/sample_records.csv")
    metric: str = Field(default="Euclidean")
    index_type: str = Field(default="hnsw", pattern="^(bruteforce|hnsw)$")


class RebuildResponse(BaseModel):
    """POST /index/rebuild 响应体。"""

    name: str
    source: str
    metric: str
    index_type: str
    n_records_input: int
    n_patients: int
    index_path: str
    scaler_path: str
    elapsed_ms: float
    rebuilt: bool = Field(default=True, description="是否触发了重建（false = 复用现有文件）")


# ---------------------------------------------------------------------------
# HealthResponse
# ---------------------------------------------------------------------------


class HealthResponse(BaseModel):
    """GET /healthz 响应体。"""

    status: str = Field(..., description="ok / degraded / unavailable")
    index_loaded: bool
    index_name: Optional[str] = None
    index_n_items: Optional[int] = None
    index_dim: Optional[int] = None
    index_metric: Optional[str] = None
    index_mtime: Optional[float] = Field(
        default=None, description="索引文件 mtime（epoch 秒）"
    )


# ---------------------------------------------------------------------------
# MetricsResponse（简单 JSON 计数器）
# ---------------------------------------------------------------------------


class MetricsResponse(BaseModel):
    """GET /metrics 响应体（轻量 JSON 计数器）。"""

    search_total: int
    search_errors_total: int
    index_rebuild_total: int
    index_load_total: int
    index_unavailable_total: int


__all__ = [
    "LabsModel",
    "SearchRequest",
    "SearchResponse",
    "HitItem",
    "RebuildRequest",
    "RebuildResponse",
    "HealthResponse",
    "MetricsResponse",
]