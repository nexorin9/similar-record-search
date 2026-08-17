"""病历特征 schema —— 把病历字典映射到固定顺序的数值向量。

本模块定义院内病历相似度检索项目使用的特征字段、维度与取值约定。
字段顺序**全局唯一**（病案号 / 查询向量 / 索引内部一致），便于
encoder、scaler、index、API 各层统一调用：

    [age(1) | gender(2) | icd10_chapter(26) | lab(8) | atc(14)] → 51 维

维度区间校验
-------------
固定字段拼接后总维度落在 **``[50, 80]``** 区间。开发期便于快速发现
encoder / codebook 漂移；上线期防止新加字段时把维度意外拉到不可控。

字段定义
---------
- **年龄** ``age``：``int`` 0–120，归一化前为原始岁数
- **性别** ``gender``：``one-hot`` 二维 ``[is_M, is_F]``
- **ICD-10 主诊** ``primary_icd10_chapter``：``one-hot`` 26 维
  （A–Z 字母章节；U 章节保留作为新冠等应急码占位）
- **其他诊断** ``other_icd10_chapters``：按 ``;`` 分隔多值，章节级合并
- **检验数值** ``labs``：8 项，单位已归一为 ``float``
  （白细胞 / 血红蛋白 / 血糖 / 肌酐 / 血小板 / 红细胞 /
  淋巴细胞百分比 / 中性粒细胞百分比）
- **用药 ATC** ``atc_categories``：ATC 一级类目首字母 + 2 位数字，
  multi-hot 14 维（前 5 类常用：A 消化道 / B 血液 / C 心血管 /
  D 皮肤 / E 内分泌 …）

不在 schema 中的字段（如体温、血压、身高体重）暂不纳入相似度检索——
任务目标优先覆盖 **诊断-用药-检验-人口学** 主轴，扩展留给后续迭代。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple

# ---------------------------------------------------------------------------
# 常量：字段与维度（顺序固定，禁止修改顺序）
# ---------------------------------------------------------------------------

#: 年龄字段（单维，原值输入）
AGE_FIELD: Tuple[str, ...] = ("age",)

#: 性别 one-hot（顺序：M, F；缺失 → 全 0）
GENDER_FIELDS: Tuple[str, ...] = ("gender_M", "gender_F")

#: ICD-10 章节 one-hot（A–Z 共 26 维；U 章节为新冠等应急码占位）
ICD10_CHAPTER_FIELDS: Tuple[str, ...] = tuple(
    f"icd10_{ch}" for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
)

#: 检验数值（顺序固定；缺失 → 训练集均值填充并打 mask 位）
LAB_FIELDS: Tuple[str, ...] = (
    "lab_wbc",       # 白细胞 (×10⁹/L)
    "lab_hgb",       # 血红蛋白 (g/L)
    "lab_glu",       # 血糖 (mmol/L)
    "lab_crea",      # 肌酐 (μmol/L)
    "lab_plt",       # 血小板 (×10⁹/L)
    "lab_rbc",       # 红细胞 (×10¹²/L)
    "lab_lymph_pct", # 淋巴细胞百分比 (%)
    "lab_neut_pct",  # 中性粒细胞百分比 (%)
)

#: ATC 一级类目 multi-hot（14 维；A–Z 字母中无 I/O/W/X/Y 14 个）
#:（ATC 真实一级类目：A 消化道 / B 血液 / C 心血管 / D 皮肤 / E 内分泌 /
#: G 泌尿生殖 / H 内分泌激素 / J 抗感染 / L 抗肿瘤 / M 肌肉骨骼 /
#: N 神经系统 / P 抗寄生虫 / R 呼吸 / V 其他）
ATC_CATEGORY_FIELDS: Tuple[str, ...] = (
    "atc_A", "atc_B", "atc_C", "atc_D", "atc_E",
    "atc_G", "atc_H", "atc_J", "atc_L", "atc_M",
    "atc_N", "atc_P", "atc_R", "atc_V",
)

#: 全字段拼接（**顺序唯一**，所有层都按此顺序展开）
ALL_FIELDS: Tuple[str, ...] = (
    *AGE_FIELD,
    *GENDER_FIELDS,
    *ICD10_CHAPTER_FIELDS,
    *LAB_FIELDS,
    *ATC_CATEGORY_FIELDS,
)

#: 维度区间（**总维度合法区间**）
DIM_MIN: int = 50
DIM_MAX: int = 80

#: 各段维度（供外部校验 / 调试 / 文档使用）
AGE_DIM: int = len(AGE_FIELD)
GENDER_DIM: int = len(GENDER_FIELDS)
ICD10_DIM: int = len(ICD10_CHAPTER_FIELDS)
LAB_DIM: int = len(LAB_FIELDS)
ATC_DIM: int = len(ATC_CATEGORY_FIELDS)
TOTAL_DIM: int = AGE_DIM + GENDER_DIM + ICD10_DIM + LAB_DIM + ATC_DIM


# ---------------------------------------------------------------------------
# 异常
# ---------------------------------------------------------------------------


class SchemaFieldError(KeyError):
    """字段缺失或字段名不在 schema 时的统一异常。

    继承自 :class:`KeyError`（缺失字段在 Python 中通常映射为 KeyError），
    同时携带 ``field`` / ``missing`` 等结构化属性，便于 API 层把它
    序列化为 400 响应 + 缺失字段清单。

    Attributes
    ----------
    field
        触发异常的字段名（若是字段缺失时为缺失字段名；若是其它错误为 None）
    missing
        批量缺失字段列表（用于 ``encode_record`` 的全字段校验）
    """

    def __init__(
        self,
        message: str,
        *,
        field: str | None = None,
        missing: list[str] | None = None,
    ) -> None:
        super().__init__(message)
        self.field = field
        self.missing = missing or []

    def __str__(self) -> str:  # KeyError 的 repr 不太友好，重写为 message
        return self.args[0] if self.args else ""


class DimensionRangeError(ValueError):
    """特征总维度不在 ``[DIM_MIN, DIM_MAX]`` 区间时抛错。

    主要场景：codebook 改版后总维度偏移、ICD 章节扩容导致维度突破
    上限、删字段导致维度跌破下限。所有层（encoder / builder / API）
    都依赖稳定的总维度；维度漂移会导致历史索引全部失效。
    """

    def __init__(self, actual: int, min_dim: int = DIM_MIN, max_dim: int = DIM_MAX) -> None:
        self.actual = actual
        self.min_dim = min_dim
        self.max_dim = max_dim
        super().__init__(
            f"特征总维度 {actual} 越界：合法区间 [{min_dim}, {max_dim}]。"
            f"如确认扩容/缩容，请同步更新 codebook 与历史索引。"
        )


# ---------------------------------------------------------------------------
# FeatureSchema 数据类
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FeatureSchema:
    """特征 schema 实例。

    Attributes
    ----------
    age_dim
        年龄字段维度（默认 1）
    gender_dim
        性别字段维度（默认 2）
    icd10_dim
        ICD-10 章节字段维度（默认 26）
    lab_dim
        检验字段维度（默认 8）
    atc_dim
        ATC 用药字段维度（默认 14）

    Notes
    -----
    字段名 / 字段顺序由模块级常量 ``ALL_FIELDS`` 统一管理，
    :class:`FeatureSchema` 仅承担维度声明与总维度校验，避免
    schema 元信息在多个文件里各自定义导致漂移。
    """

    age_dim: int = AGE_DIM
    gender_dim: int = GENDER_DIM
    icd10_dim: int = ICD10_DIM
    lab_dim: int = LAB_DIM
    atc_dim: int = ATC_DIM

    def __post_init__(self) -> None:
        # 段维度必须 ≥ 0
        for name, dim in (
            ("age_dim", self.age_dim),
            ("gender_dim", self.gender_dim),
            ("icd10_dim", self.icd10_dim),
            ("lab_dim", self.lab_dim),
            ("atc_dim", self.atc_dim),
        ):
            if dim < 0:
                raise ValueError(f"{name} 不能为负：{dim}")
        # 总维度区间校验
        if not (DIM_MIN <= self.total_dim <= DIM_MAX):
            raise DimensionRangeError(self.total_dim)

    @property
    def total_dim(self) -> int:
        """总维度（各段维度之和）。"""
        return (
            self.age_dim
            + self.gender_dim
            + self.icd10_dim
            + self.lab_dim
            + self.atc_dim
        )

    @property
    def field_names(self) -> Tuple[str, ...]:
        """字段名（顺序与 ``ALL_FIELDS`` 一致）。"""
        return ALL_FIELDS

    @property
    def slices(self) -> dict[str, slice]:
        """返回每段在总向量中的起止 slice。

        Returns
        -------
        dict[str, slice]
            键为段名（``"age"`` / ``"gender"`` / ``"icd10"`` /
            ``"lab"`` / ``"atc"``），值为 :class:`slice`。
        """
        a_end = self.age_dim
        g_end = a_end + self.gender_dim
        i_end = g_end + self.icd10_dim
        l_end = i_end + self.lab_dim
        return {
            "age": slice(0, a_end),
            "gender": slice(a_end, g_end),
            "icd10": slice(g_end, i_end),
            "lab": slice(i_end, l_end),
            "atc": slice(l_end, self.total_dim),
        }

    def assert_field_order(self, vec: "object") -> None:
        """断言输入向量维度与 schema 一致。

        Parameters
        ----------
        vec
            任意带 ``shape`` 属性的向量（numpy 数组等）

        Raises
        ------
        DimensionRangeError
            向量维度与 schema ``total_dim`` 不匹配
        """
        shape = getattr(vec, "shape", None)
        if shape is None or len(shape) < 1:
            raise DimensionRangeError(0)
        actual = int(shape[-1])
        if actual != self.total_dim:
            raise DimensionRangeError(actual)


# ---------------------------------------------------------------------------
# 默认 schema（项目主路径统一引用）
# ---------------------------------------------------------------------------

#: 默认 schema（51 维：1 + 2 + 26 + 8 + 14）
DEFAULT_SCHEMA: FeatureSchema = FeatureSchema()


def validate_field_dict(record: dict) -> None:
    """校验病历 dict 是否含 schema 期望的所有字段（**只校验字段存在性**）。

    Parameters
    ----------
    record
        病历字典（key = 字段名）

    Raises
    ------
    SchemaFieldError
        缺失字段时抛出，``missing`` 属性携带缺失字段列表
    """
    missing = [f for f in ALL_FIELDS if f not in record]
    if missing:
        raise SchemaFieldError(
            f"病历缺失 {len(missing)} 个字段：{missing[:5]}{'...' if len(missing) > 5 else ''}",
            missing=missing,
        )


__all__ = [
    "AGE_FIELD",
    "GENDER_FIELDS",
    "ICD10_CHAPTER_FIELDS",
    "LAB_FIELDS",
    "ATC_CATEGORY_FIELDS",
    "ALL_FIELDS",
    "DIM_MIN",
    "DIM_MAX",
    "AGE_DIM",
    "GENDER_DIM",
    "ICD10_DIM",
    "LAB_DIM",
    "ATC_DIM",
    "TOTAL_DIM",
    "SchemaFieldError",
    "DimensionRangeError",
    "FeatureSchema",
    "DEFAULT_SCHEMA",
    "validate_field_dict",
]