"""病历编码器 —— 原始病历 dict → (idx, 数值向量)。

本模块是相似病历检索系统的**特征工程**核心。把 HIS/EMR/病案库导出的
原始病历字典（住院号、出院时间、主要诊断、其他诊断、年龄、性别、
检验、用药）转成与 :class:`FeatureSchema` 严格对齐的数值向量，便于
后续 :class:`StandardScaler` 标准化与 ANN 索引构建。

设计要点
--------

- **idx 固定为病案号（str）**：与项目内 :class:`ANNIndex` ``T = str`` 一致
- **多住院聚合** ``aggregate_by_patient``：同一病案号多次住院只产
  1 个特征向量（取最新出院时间）—— 与 ``spec.md`` 「权威数据源 / 实体绑定」一致
- **缺失值策略**：检验字段缺失 → 训练集均值填充 + mask 位 = 1；
  性别缺失 → 全 0；ICD/ATC 编码缺失或未知 → 全 0
- **mask 位置**：拼接在 51 维特征向量尾部，固定 8 维（对应 8 项检验）；
  缺失 = 1，存在 = 0，便于下游把缺失作为可解释信号参与距离计算
- **总维度** = ``schema.total_dim + len(LAB_FIELDS)`` = 51 + 8 = 59

输入字段约定
------------

``encode_record`` 接受的 record dict 字段：

- ``patient_id``（必填，str）—— 病案号 / 住院号
- ``discharge_date``（必填，``"YYYY-MM-DD"`` / ``date`` / ``datetime``）—— 出院时间
- ``primary_diagnosis``（必填，str）—— 主要诊断 ICD-10 编码（如 ``"I10"``）
- ``other_diagnoses``（可选，str）—— 其他诊断，多值用 ``;`` 分隔（如 ``"I20;J18"``）
- ``age``（必填，int 0–120）—— 年龄
- ``gender``（必填，``"M"`` / ``"F"``，大小写不敏感）—— 性别
- ``labs``（可选，dict）—— 检验字典 ``{字段名: 数值}``，字段名同 ``LAB_FIELDS``
- ``medications``（可选，list[str]）—— 用药 ATC 编码列表（最多 5 个）

注：ICD-10 章节级 one-hot 与 ATC 一级类目 multi-hot 在本模块以函数
内辅助函数实现；task 22 将抽出 ``codebook.py`` 独立模块并接入
本 encoder（详见 ``.codebook.ICD10Codebook`` / ``.codebook.ATCCodebook``）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any, Iterable, Sequence

import numpy as np

from .codebook import (
    ATCCodebook,
    DEFAULT_ATC_CODEBOOK,
    DEFAULT_ICD10_CODEBOOK,
    ICD10Codebook,
)
from .schema import (
    ALL_FIELDS,
    ATC_CATEGORY_FIELDS,
    DIM_MIN,
    GENDER_FIELDS,
    ICD10_CHAPTER_FIELDS,
    LAB_DIM,
    LAB_FIELDS,
    TOTAL_DIM,
    DEFAULT_SCHEMA,
    FeatureSchema,
    SchemaFieldError,
)

# ---------------------------------------------------------------------------
# 异常类
# ---------------------------------------------------------------------------


class EncoderError(ValueError):
    """病历编码失败的统一异常（缺字段 / 类型错误 / 解析失败等）。"""


class DischargeDateParseError(EncoderError):
    """出院时间解析失败（既不是 ``YYYY-MM-DD`` 字符串也不是 date 对象）。"""


# ---------------------------------------------------------------------------
# ICD-10 / ATC 章节/类目映射（task 22 codebook 抽出前的内联实现）
# ---------------------------------------------------------------------------

#: 合法 ICD-10 主诊章节（A-Z 共 26 字母；U 章节保留为应急码占位）
_ICD10_CHAPTER_LETTERS: frozenset[str] = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

#: 合法 ATC 一级类目（A/B/C/D/E + G/H/J/L/M/N/P/R/V，共 14 类）
#: 注：ATC 实际不包含 I / O / W / X / Y（与项目 ``ATC_CATEGORY_FIELDS`` 一致）
_ATC_CATEGORY_LETTERS: frozenset[str] = frozenset(
    {"A", "B", "C", "D", "E", "G", "H", "J", "L", "M", "N", "P", "R", "V"}
)

#: 检验字段默认均值（缺失值兜底，真实训练后由 ``StandardScaler`` 覆盖）
#: 数值参考典型中国成人正常参考范围
DEFAULT_LAB_MEANS: dict[str, float] = {
    "lab_wbc": 6.5,        # 白细胞 ×10⁹/L
    "lab_hgb": 135.0,      # 血红蛋白 g/L
    "lab_glu": 5.5,        # 血糖 mmol/L
    "lab_crea": 75.0,      # 肌酐 μmol/L
    "lab_plt": 220.0,      # 血小板 ×10⁹/L
    "lab_rbc": 4.5,        # 红细胞 ×10¹²/L
    "lab_lymph_pct": 28.0, # 淋巴细胞百分比 %
    "lab_neut_pct": 60.0,  # 中性粒细胞百分比 %
}

#: ``encode_record`` 接受的 **必填** 原始输入字段名（顺序固定）。
#: 与 :data:`src.features.schema.ALL_FIELDS`（schema 展开后的字段名）
#: 不同 —— 前者是用户提供的原始 dict 键，后者是展开后的 one-hot 字段。
#: :func:`src.features.preprocess.preprocess_query` 用此列表在编码前
#: 做必填校验，缺字段时抛 :class:`DimensionMismatchError` 携带字段名列表。
REQUIRED_RAW_FIELDS: tuple[str, ...] = (
    "patient_id",
    "discharge_date",
    "primary_diagnosis",
    "age",
    "gender",
)


def _icd10_chapter(code: Any) -> str:
    """提取 ICD-10 章节字母（A-Z）。

    Parameters
    ----------
    code
        ICD-10 编码字符串（首位字母代表章节）

    Returns
    -------
    str
        大写字母（A-Z），若无法解析返回 ``""``
    """
    if not isinstance(code, str):
        return ""
    s = code.strip().upper()
    if not s:
        return ""
    first = s[0]
    if first in _ICD10_CHAPTER_LETTERS:
        return first
    return ""


def _atc_category(atc: Any) -> str:
    """提取 ATC 一级类目字母（A/B/C/D/E/G/H/J/L/M/N/P/R/V）。

    Parameters
    ----------
    atc
        ATC 编码字符串

    Returns
    -------
    str
        大写字母，若无法解析或不在 14 类白名单返回 ``""``
    """
    if not isinstance(atc, str):
        return ""
    s = atc.strip().upper()
    if not s:
        return ""
    first = s[0]
    if first in _ATC_CATEGORY_LETTERS:
        return first
    return ""


# ---------------------------------------------------------------------------
# 出院时间解析
# ---------------------------------------------------------------------------

_DATE_FORMATS: tuple[str, ...] = ("%Y-%m-%d", "%Y/%m/%d", "%Y.%m.%d")


def _parse_discharge_date(value: Any) -> date:
    """解析出院时间字段。

    接受 ``date`` / ``datetime`` / 字符串（``YYYY-MM-DD`` 等常见格式）。
    """
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        s = value.strip()
        if not s:
            raise DischargeDateParseError("出院时间字符串为空")
        for fmt in _DATE_FORMATS:
            try:
                return datetime.strptime(s, fmt).date()
            except ValueError:
                continue
        raise DischargeDateParseError(
            f"出院时间无法解析为日期：{value!r}（支持 {list(_DATE_FORMATS)}）"
        )
    raise DischargeDateParseError(
        f"出院时间类型不支持：{type(value).__name__}（期望 str / date / datetime）"
    )


# ---------------------------------------------------------------------------
# 多值字段解析（其他诊断 ``;`` 分隔、用药 list）
# ---------------------------------------------------------------------------


def _split_icd10_codes(raw: Any) -> list[str]:
    """解析其他诊断字段。

    支持：
    - ``None`` → ``[]``
    - ``str``（如 ``"I20;J18"``）→ 按 ``;`` / ``,`` / 空格切分 + 去除空白
    - ``list`` / ``tuple`` → 直接遍历
    - ``set`` → 转 list 后遍历（顺序不稳定，仅做去重时使用）
    """
    if raw is None:
        return []
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return []
        # 多种分隔符：分号 / 逗号 / 空白
        tokens: list[str] = []
        for sep in (";", ",", " "):
            s = s.replace(sep, ";")  # 统一替换成分号
        for tok in s.split(";"):
            tok = tok.strip()
            if tok:
                tokens.append(tok)
        return tokens
    if isinstance(raw, (list, tuple, set, frozenset)):
        return [str(x).strip() for x in raw if str(x).strip()]
    raise EncoderError(
        f"其他诊断字段类型不支持：{type(raw).__name__}（期望 str / list / None）"
    )


def _coerce_labs(raw: Any) -> dict[str, float]:
    """把 ``labs`` 字段规整为 ``{字段名: 数值}`` 字典。

    接受：
    - ``None`` → ``{}``
    - ``dict`` → 拷贝并过滤未知字段
    - 其它 → 抛 :class:`EncoderError`
    """
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise EncoderError(
            f"检验字段类型不支持：{type(raw).__name__}（期望 dict）"
        )
    out: dict[str, float] = {}
    for key, value in raw.items():
        if key not in LAB_FIELDS:
            # 未知字段直接忽略（不阻断编码，便于扩展）
            continue
        if value is None:
            continue
        try:
            out[key] = float(value)
        except (TypeError, ValueError) as exc:
            raise EncoderError(
                f"检验字段 {key!r} 数值无法转 float：{value!r}（{exc}）"
            ) from exc
    return out


def _coerce_medications(raw: Any) -> list[str]:
    """把 ``medications`` 字段规整为 ATC 编码列表（最多 5 个，按顺序保留）。"""
    if raw is None:
        return []
    if isinstance(raw, str):
        # 单条字符串也按列表处理
        s = raw.strip()
        return [s] if s else []
    if isinstance(raw, (list, tuple)):
        out: list[str] = []
        for item in raw:
            s = str(item).strip()
            if s:
                out.append(s)
        return out[:5]
    raise EncoderError(
        f"用药字段类型不支持：{type(raw).__name__}（期望 list / str / None）"
    )


# ---------------------------------------------------------------------------
# RecordEncoder
# ---------------------------------------------------------------------------


@dataclass
class RecordEncoder:
    """病历字典 → 数值向量编码器。

    Attributes
    ----------
    schema
        特征 schema（默认 :data:`DEFAULT_SCHEMA`，51 维）
    lab_means
        检验字段均值（缺失值兜底；默认 :data:`DEFAULT_LAB_MEANS`）。
        训练后由 :class:`StandardScaler` 学习到的均值可覆盖此字段
    drop_unknown_icd
        是否丢弃未知 ICD-10 章节（默认 ``True`` —— unknown 不进 one-hot）
    icd10_codebook
        ICD-10 章节级 one-hot codebook（默认 :data:`DEFAULT_ICD10_CODEBOOK`）。
        通过 :meth:`ICD10Codebook.encode_many` 把主诊 + 其他诊断章节
        按位 OR 到 26 维 one-hot 段。
    atc_codebook
        ATC 一级类目 multi-hot codebook（默认 :data:`DEFAULT_ATC_CODEBOOK`）。
        通过 :meth:`ATCCodebook.encode_many` 把前 ``max_meds`` 个用药
        的类目按位 OR 到 14 维 multi-hot 段。

    Notes
    -----
    输出向量维度 = ``schema.total_dim + len(LAB_FIELDS)`` = 51 + 8 = 59：

    - 前 51 维 = 特征值（age / gender / icd10 / lab / atc）
    - 后 8 维 = lab mask（缺失 = 1，存在 = 0）

    性别缺失 / 未知 → 性别段全 0；ICD 章节未知 → one-hot 全 0；
    ATC 类目未知 / 越界 → multi-hot 全 0（不阻断编码）。
    """

    schema: FeatureSchema = field(default_factory=lambda: DEFAULT_SCHEMA)
    lab_means: dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_LAB_MEANS)
    )
    drop_unknown_icd: bool = True
    icd10_codebook: ICD10Codebook = field(
        default_factory=lambda: DEFAULT_ICD10_CODEBOOK
    )
    atc_codebook: ATCCodebook = field(
        default_factory=lambda: DEFAULT_ATC_CODEBOOK
    )

    @property
    def feature_dim(self) -> int:
        """特征维度（不含 mask 位）。"""
        return self.schema.total_dim

    @property
    def mask_dim(self) -> int:
        """mask 维度（= len(LAB_FIELDS)）。"""
        return LAB_DIM

    @property
    def vec_dim(self) -> int:
        """输出向量总维度（feature + mask）。"""
        return self.feature_dim + self.mask_dim

    # ------------------------------------------------------------------
    # 单条记录
    # ------------------------------------------------------------------

    def encode_record(self, record: dict) -> tuple[str, np.ndarray]:
        """把单条病历 dict 编码为 ``(idx, vec)``。

        Parameters
        ----------
        record
            病历字典（字段约定见模块文档字符串）

        Returns
        -------
        (idx, vec)
            - ``idx`` = 病案号（str）
            - ``vec`` = 1D ``np.ndarray[float32]``，长度 = ``self.vec_dim``；
              前 ``self.feature_dim`` 个元素是特征值，后 ``self.mask_dim``
              个元素是 lab mask（缺失 = 1）

        Raises
        ------
        EncoderError
            病案号缺失 / 类型错误 / 字段解析失败
        SchemaFieldError
            关键字段缺失（继承 ``KeyError``）
        """
        # ---- 1) 病案号 / 索引主键 ----
        if "patient_id" not in record:
            raise SchemaFieldError(
                "病历缺少 patient_id 字段",
                field="patient_id",
                missing=["patient_id"],
            )
        raw_idx = record["patient_id"]
        if not isinstance(raw_idx, str):
            raise EncoderError(
                f"patient_id 必须是 str，实际为 {type(raw_idx).__name__}"
            )
        idx = raw_idx.strip()
        if not idx:
            raise EncoderError("patient_id 不能为空字符串")

        # ---- 2) 拼装 51 维特征向量（初始全 0） ----
        feat = np.zeros(self.feature_dim, dtype=np.float64)

        # age（1 维，0 维索引）
        if "age" not in record:
            raise SchemaFieldError(
                "病历缺少 age 字段",
                field="age",
                missing=["age"],
            )
        try:
            age = int(record["age"])
        except (TypeError, ValueError) as exc:
            raise EncoderError(
                f"age 无法转 int：{record['age']!r}（{exc}）"
            ) from exc
        if not (0 <= age <= 120):
            raise EncoderError(f"age 越界 [0, 120]：{age}")
        feat[0] = float(age)

        # gender（2 维，1-2 维索引）
        if "gender" not in record:
            raise SchemaFieldError(
                "病历缺少 gender 字段",
                field="gender",
                missing=["gender"],
            )
        gender = str(record["gender"]).strip().upper()
        if gender == "M":
            feat[1] = 1.0  # gender_M
        elif gender == "F":
            feat[2] = 1.0  # gender_F
        elif gender == "" or gender is None:
            pass  # 缺失 → 全 0
        else:
            raise EncoderError(f"gender 仅支持 M / F，实际为 {gender!r}")

        # ICD-10（26 维 one-hot，3-28 维索引；用 codebook 取并集）
        primary = record.get("primary_diagnosis", "")
        other = record.get("other_diagnoses", "")
        icd_codes: list[str] = []
        if primary:
            icd_codes.append(str(primary))
        icd_codes.extend(_split_icd10_codes(other))
        # 用 codebook 算章节 one-hot（多值按位 OR → 取并集）
        icd_hot = self.icd10_codebook.encode_many(icd_codes)
        if not self.drop_unknown_icd:
            # 严格模式：若任一编码解析失败 → 抛错
            for code in icd_codes:
                if self.icd10_codebook.chapter_index(code) is None:
                    raise EncoderError(f"ICD-10 章节无法解析：{code!r}")
        feat[3 : 3 + len(ICD10_CHAPTER_FIELDS)] = icd_hot

        # lab（8 维，29-36 维索引；缺失填均值 + 写 mask）
        labs = _coerce_labs(record.get("labs"))
        lab_mask = np.zeros(LAB_DIM, dtype=np.float32)
        for i, name in enumerate(LAB_FIELDS):
            offset = 3 + len(ICD10_CHAPTER_FIELDS) + i  # 29..36
            if name in labs:
                feat[offset] = float(labs[name])
                lab_mask[i] = 0.0  # 存在 → mask = 0
            else:
                feat[offset] = float(self.lab_means.get(name, 0.0))
                lab_mask[i] = 1.0  # 缺失 → mask = 1

        # ATC（14 维 multi-hot，37-50 维索引；用 codebook 截取前 max_meds）
        medications = _coerce_medications(record.get("medications"))
        atc_hot = self.atc_codebook.encode_many(medications)
        atc_start = 3 + len(ICD10_CHAPTER_FIELDS) + len(LAB_FIELDS)
        feat[atc_start : atc_start + len(ATC_CATEGORY_FIELDS)] = atc_hot

        # ---- 3) 拼接 59 维向量（51 特征 + 8 mask） ----
        vec = np.concatenate([feat.astype(np.float32), lab_mask])
        return idx, np.ascontiguousarray(vec, dtype=np.float32)

    # ------------------------------------------------------------------
    # 批量编码
    # ------------------------------------------------------------------

    def encode_records(
        self, records: Iterable[dict]
    ) -> tuple[list[str], np.ndarray]:
        """批量编码。

        Parameters
        ----------
        records
            病历字典可迭代对象

        Returns
        -------
        (idx_list, mat)
            - ``idx_list`` = 病案号列表（顺序与输入一致）
            - ``mat`` = ``(n, vec_dim)`` 矩阵，dtype ``float32``
        """
        idx_list: list[str] = []
        vec_list: list[np.ndarray] = []
        for rec in records:
            idx, vec = self.encode_record(rec)
            idx_list.append(idx)
            vec_list.append(vec)
        if not vec_list:
            return [], np.zeros((0, self.vec_dim), dtype=np.float32)
        mat = np.stack(vec_list, axis=0).astype(np.float32, copy=False)
        return idx_list, np.ascontiguousarray(mat)

    # ------------------------------------------------------------------
    # 多住院聚合
    # ------------------------------------------------------------------

    @staticmethod
    def aggregate_by_patient(
        records: Sequence[dict],
    ) -> list[dict]:
        """按 ``patient_id`` 分组，每组保留**最新出院时间**那条。

        Parameters
        ----------
        records
            病历字典列表

        Returns
        -------
        list[dict]
            每个唯一 ``patient_id`` 一条记录，**完整字段保留**原始 dict 内容
            （便于编码后保留出院时间、检验 dict 等上下文）

        Notes
        -----
        - 同一 ``patient_id`` 多次住院 → 取 ``discharge_date`` 最大那条
        - 出院时间解析失败的记录会被忽略（避免污染聚合）
        - 排序稳定：原始顺序作为 tie-break（Python ``max`` 在相等时返回先遇到那个）
        """
        if not records:
            return []

        # 解析并按 (patient_id, discharge_date) 分组
        groups: dict[str, list[tuple[date, int, dict]]] = {}
        skipped = 0
        for order, rec in enumerate(records):
            if "patient_id" not in rec:
                skipped += 1
                continue
            pid = str(rec["patient_id"]).strip()
            if not pid:
                skipped += 1
                continue
            if "discharge_date" not in rec:
                skipped += 1
                continue
            try:
                d = _parse_discharge_date(rec["discharge_date"])
            except DischargeDateParseError:
                skipped += 1
                continue
            groups.setdefault(pid, []).append((d, order, rec))

        result: list[dict] = []
        for pid, items in groups.items():
            # 取最新出院时间（tie 时取原顺序最小）
            best = max(items, key=lambda t: (t[0], -t[1]))
            result.append(best[2])
        return result

    # ------------------------------------------------------------------
    # 内部工具
    # ------------------------------------------------------------------

    def split_feature_mask(
        self, vec: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """把 ``(feature + mask)`` 向量拆回两段。

        供 :class:`StandardScaler` 只对特征段做 transform，mask 段直通。
        """
        if vec.shape[-1] != self.vec_dim:
            raise EncoderError(
                f"向量最后一维应为 {self.vec_dim}，实际为 {vec.shape[-1]}"
            )
        feat = vec[..., : self.feature_dim]
        mask = vec[..., self.feature_dim :]
        return feat, mask

    def recombine(
        self, feat: np.ndarray, mask: np.ndarray | None = None
    ) -> np.ndarray:
        """把特征段 + mask 段重新拼成 ``vec_dim`` 维向量。"""
        feat = np.asarray(feat, dtype=np.float32)
        if mask is None:
            mask = np.zeros(self.mask_dim, dtype=np.float32)
        else:
            mask = np.asarray(mask, dtype=np.float32)
        if mask.shape[-1] != self.mask_dim:
            raise EncoderError(
                f"mask 段最后一维应为 {self.mask_dim}，实际为 {mask.shape[-1]}"
            )
        if feat.shape[-1] != self.feature_dim:
            raise EncoderError(
                f"特征段最后一维应为 {self.feature_dim}，实际为 {feat.shape[-1]}"
            )
        return np.concatenate([feat, mask], axis=-1).astype(np.float32, copy=False)


# ---------------------------------------------------------------------------
# 便捷函数
# ---------------------------------------------------------------------------


def encode_record(
    record: dict,
    *,
    lab_means: dict[str, float] | None = None,
    schema: FeatureSchema | None = None,
) -> tuple[str, np.ndarray]:
    """便捷函数：用默认 encoder 编码一条病历。

    Examples
    --------
    >>> idx, vec = encode_record({
    ...     "patient_id": "EXAMPLE_000001",
    ...     "discharge_date": "2024-03-15",
    ...     "primary_diagnosis": "I10",
    ...     "age": 65, "gender": "M",
    ... })
    >>> vec.shape
    (59,)
    """
    enc = RecordEncoder(
        schema=schema or DEFAULT_SCHEMA,
        lab_means=lab_means or dict(DEFAULT_LAB_MEANS),
    )
    return enc.encode_record(record)


__all__ = [
    "DEFAULT_LAB_MEANS",
    "EncoderError",
    "DischargeDateParseError",
    "RecordEncoder",
    "REQUIRED_RAW_FIELDS",
    "_atc_category",
    "_coerce_labs",
    "_coerce_medications",
    "_icd10_chapter",
    "_parse_discharge_date",
    "_split_icd10_codes",
    "encode_record",
]
