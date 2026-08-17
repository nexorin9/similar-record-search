"""ICD-10 章节级 + ATC 一级类目编码 codebook（one-hot / multi-hot）。

本模块封装「诊断与用药编码字符串 → 章节 / 类目索引」的可复用映射。
:class:`RecordEncoder` 在编码主诊 / 其他诊断 / 用药时，调用本模块的
:func:`chapter_index` / :func:`category_index` 拿到 0-based 索引，再
按位 OR 到 one-hot / multi-hot 向量。

设计要点
--------

- **ICD-10 章节级 one-hot**：A-Z 共 26 字母（A00 - Z99 范围），未知编码
  （首字符非 A-Z / 空字符串 / 非字符串）→ 返回 ``None``，调用方在
  one-hot 中保持全 0（**不抛错**）。
- **ATC 一级类目 multi-hot**：14 个白名单 letter（A/B/C/D/E/G/H/J/L/M/N/P/R/V），
  余下字母 I/O/W/X/Y 在 ATC 标准中不存在，统一算作未知并静默跳过。
- **维度稳定**：``ICD10Codebook.dim == 26`` / ``ATCCodebook.dim == 14``
  **不随输入数据变化**（不接受运行时追加字母）。
- **不可变**：codebook 实例可被多线程共享，无内部状态（``frozen=True``）。
- **多值合并**：多个编码对应同一段时按位 OR（取并集），不累加。
- **ATC 截取**：仅取前 ``max_meds`` 个用药（默认 5），与规格中
  「用药 ATC（前 5 个）」字段约定一致。

参考事实
--------

本模块是源仓库 ``hora`` 的**新建模块**（不在 ``src/core/`` 任何 Rust 文件
中）。源仓库 ``Node``（``github_ref/hora/src/core/node.rs``）的
``T: IdxType`` 通用至 ``String / usize / i16 / ...``，医院侧把 ``T`` 锁
为 ``str``（病案号）；但 ICD-10 / ATC 这一类**业务侧语义编码**源仓库无
对应实现，由本项目独立设计，模块名 ``codebook`` 与 `spec.md` ## 开源对照
「新建：特征 schema、向量构造器…」衔接。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

# ---------------------------------------------------------------------------
# 默认白名单（模块级常量；codebook 实例化时也作为默认参数）
# ---------------------------------------------------------------------------

#: ICD-10 章节字母顺序（A-Z，26 维；U 章节保留为应急码占位）
DEFAULT_ICD10_CHAPTER_LETTERS: str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

#: ATC 一级类目白名单（14 个；ATC 标准不含 I/O/W/X/Y）
DEFAULT_ATC_CATEGORIES: tuple[str, ...] = (
    "A", "B", "C", "D", "E", "G", "H", "J", "L", "M", "N", "P", "R", "V",
)

#: ATC 编码时最多取的用药数量（与 ``spec.md`` 数据格式与字段要求对齐）
DEFAULT_ATC_MAX_MEDS: int = 5


# ---------------------------------------------------------------------------
# ICD10Codebook
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ICD10Codebook:
    """ICD-10 章节级 one-hot 编码器。

    Attributes
    ----------
    letters
        章节字母字符串（默认 A-Z），顺序与 one-hot 索引一一对应。
        维度 = ``len(letters)``，**不随输入数据变化**。

    Examples
    --------
    >>> cb = ICD10Codebook()
    >>> cb.dim
    26
    >>> cb.chapter_index("I10")
    8
    >>> cb.chapter_index("Z99.0")
    25
    >>> cb.chapter_index("@bad")
    >>> cb.encode_one("I10")[8]
    1
    >>> cb.encode_many(["I10", "E11", "I20"])[8]  # I 章节取并集
    1
    """

    letters: str = DEFAULT_ICD10_CHAPTER_LETTERS

    def __post_init__(self) -> None:
        # 防御：letters 必须是 A-Z 字母字符串（不变性）
        if not isinstance(self.letters, str):
            raise TypeError(
                f"letters 必须是 str，实际为 {type(self.letters).__name__}"
            )
        if not self.letters:
            raise ValueError("letters 不能为空")
        for i, ch in enumerate(self.letters):
            if not ("A" <= ch <= "Z"):
                raise ValueError(
                    f"letters[{i}] = {ch!r} 不是大写字母（A-Z）"
                )
        # 维度区间：与 schema 一致（>= 1，且去重后不萎缩）
        if len(self.letters) != len(set(self.letters)):
            raise ValueError(f"letters 含重复字符：{self.letters!r}")

    @property
    def dim(self) -> int:
        """one-hot 维度（= ``len(letters)``，稳定不随数据变化）。"""
        return len(self.letters)

    def chapter_index(self, code: object) -> int | None:
        """返回 ICD-10 章节字母对应的 one-hot 索引（``0..dim-1``）。

        Parameters
        ----------
        code
            ICD-10 编码字符串（首位字母代表章节）。任何非字符串 / 空字符串
            / 首字母不在 ``letters`` 的输入 → 返回 ``None``。

        Returns
        -------
        int | None
            ``0``-based 索引；未知编码 → ``None``
        """
        if not isinstance(code, str):
            return None
        s = code.strip().upper()
        if not s:
            return None
        first = s[0]
        idx = self.letters.find(first)
        return idx if idx >= 0 else None

    def encode_one(self, code: object) -> list[int]:
        """把单个 ICD-10 编码转为 ``dim`` 维 one-hot 列表。

        未知编码 → 全 0（**不抛错**）。
        """
        vec = [0] * self.dim
        idx = self.chapter_index(code)
        if idx is not None:
            vec[idx] = 1
        return vec

    def encode_many(self, codes: Iterable[object]) -> list[int]:
        """把多个 ICD-10 编码的章节按位 OR 起来（取并集）。

        Parameters
        ----------
        codes
            编码可迭代对象（主诊、其他诊断等多个值）

        Returns
        -------
        list[int]
            ``dim`` 维 0/1 列表，重复章节不累加（仍为 1）
        """
        vec = [0] * self.dim
        for code in codes:
            idx = self.chapter_index(code)
            if idx is not None:
                vec[idx] = 1
        return vec


# ---------------------------------------------------------------------------
# ATCCodebook
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ATCCodebook:
    """ATC 一级类目 multi-hot 编码器。

    Attributes
    ----------
    categories
        合法类目字母元组（按顺序 = multi-hot 索引顺序），默认 14 个。
    max_meds
        编码时最多取的用药数量（默认 5），与 ``spec.md`` 用药字段对齐。

    Notes
    -----
    - 维度 = ``len(categories)``，**不随输入数据变化**；
    - 未知编码（首字母不在 ``categories``）→ 静默跳过，**不抛错**；
    - 同一类目多个用药 → 按位 OR（不累加）。

    Examples
    --------
    >>> cb = ATCCodebook()
    >>> cb.dim
    14
    >>> cb.category_index("A10BA02")
    0
    >>> cb.category_index("W01")  # 不在白名单
    >>> cb.encode_many(["A10BA02", "C09AA02"])[0]
    1
    >>> cb.encode_many(["A10BA02", "C09AA02"])[2]
    1
    """

    categories: tuple[str, ...] = DEFAULT_ATC_CATEGORIES
    max_meds: int = DEFAULT_ATC_MAX_MEDS

    def __post_init__(self) -> None:
        if not isinstance(self.categories, tuple):
            raise TypeError(
                "categories 必须是 tuple，不允许 list（保持 frozen 不变性）"
            )
        for i, c in enumerate(self.categories):
            if not isinstance(c, str) or len(c) != 1 or not ("A" <= c <= "Z"):
                raise ValueError(
                    f"categories[{i}] = {c!r} 必须是单字母 A-Z"
                )
        if len(self.categories) != len(set(self.categories)):
            raise ValueError(f"categories 含重复字母：{self.categories!r}")
        if not isinstance(self.max_meds, int) or self.max_meds < 1:
            raise ValueError(f"max_meds 必须是正整数，实际为 {self.max_meds!r}")

    @property
    def dim(self) -> int:
        """multi-hot 维度（= ``len(categories)``，稳定不随数据变化）。"""
        return len(self.categories)

    def category_index(self, code: object) -> int | None:
        """返回 ATC 一级类目字母对应的 multi-hot 索引。

        Parameters
        ----------
        code
            ATC 编码字符串（首字母代表一级类目）。任何非字符串 / 空字符串
            / 首字母不在 ``categories`` 的输入 → 返回 ``None``。

        Returns
        -------
        int | None
            ``0``-based 索引；未知 / 非法类目 → ``None``
        """
        if not isinstance(code, str):
            return None
        s = code.strip().upper()
        if not s:
            return None
        first = s[0]
        if first not in self.categories:
            return None
        return self.categories.index(first)

    def encode_many(self, codes: Sequence[object]) -> list[int]:
        """对用药列表做 multi-hot。

        - 截取前 ``max_meds`` 个编码（默认 5）；
        - 多值按位 OR（取并集），同一类目多次出现仍为 1；
        - 未知编码 / 非法类目静默跳过。
        """
        vec = [0] * self.dim
        for code in codes[: self.max_meds]:
            idx = self.category_index(code)
            if idx is not None:
                vec[idx] = 1
        return vec


# ---------------------------------------------------------------------------
# 默认实例（供 RecordEncoder 复用）
# ---------------------------------------------------------------------------

#: 默认 ICD10Codebook 实例（A-Z 26 维）
DEFAULT_ICD10_CODEBOOK: ICD10Codebook = ICD10Codebook()

#: 默认 ATCCodebook 实例（14 类目，max_meds=5）
DEFAULT_ATC_CODEBOOK: ATCCodebook = ATCCodebook()


__all__ = [
    "DEFAULT_ICD10_CHAPTER_LETTERS",
    "DEFAULT_ATC_CATEGORIES",
    "DEFAULT_ATC_MAX_MEDS",
    "ICD10Codebook",
    "ATCCodebook",
    "DEFAULT_ICD10_CODEBOOK",
    "DEFAULT_ATC_CODEBOOK",
]
