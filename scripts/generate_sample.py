"""脱敏样例生成器 —— 2000 条符合院内分布的病历。

生成字段（与 :class:`src.features.encoder.RecordEncoder` 输入契约对齐）
-----------------------------------------------------------------------

- ``patient_id`` —— ``EXAMPLE_<NNNNNN>`` 占位（**非**真实住院号格式）
- ``discharge_date`` —— 2023-01-01 至 2025-12-31 之间随机
- ``primary_diagnosis`` —— 按中国三甲医院 ICD-10 章节分布抽样
- ``other_diagnoses`` —— 0–5 条随机（与主诊章节错开）
- ``age`` —— 18–95 整数
- ``gender`` —— M / F 50:50
- ``labs`` —— 8 项常见检验，正态采样（白细胞 / 血红蛋白 / 血糖 / 肌酐 /
  血小板 / 红细胞 / 淋巴细胞百分比 / 中性粒细胞百分比）
- ``medications`` —— 0–5 个 ATC 编码，按科室分布抽样

隐私保护
--------
**严格不写入**：真实身份证号、真实姓名、真实联系方式、真实住院号、
真实检验批号、真实设备序列号。所有标识位都是占位符（如
``EXAMPLE_000001``）。脚本可重复运行（基于固定随机种子），生成的
数据可直接进入开发 / 评测流水线。

用法
----

.. code-block:: bash

    python -m scripts.generate_sample \\
        --out similar-record-search/data/sample_records.csv \\
        --n 2000 \\
        --seed 20260817

或者作为模块导入 ``generate(out_path, n, seed)``。
"""

from __future__ import annotations

import argparse
import csv
import random
import string
import sys
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Iterable

# 允许 ``python scripts/generate_sample.py`` 直接运行（无 -m 也能 import）
_PROJ_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJ_ROOT))


# ---------------------------------------------------------------------------
# 分布权重（典型中国三甲医院 ICD-10 主诊章节分布）
# ---------------------------------------------------------------------------

#: ICD-10 章节 → (chapter_letter, 权重)。权重总和不必为 1，按相对值采样。
#: I/J/K 高频，C/D 中等其它按稀有抽样。
PRIMARY_ICD10_WEIGHTS: dict[str, float] = {
    "I": 18.0,  # 循环系统（高血压、冠心病、心衰）
    "J": 16.0,  # 呼吸系统（肺炎、慢阻肺、哮喘）
    "K": 14.0,  # 消化系统（胃炎、消化性溃疡、胆囊疾病）
    "C": 8.0,   # 肿瘤（恶性肿瘤）
    "E": 8.0,   # 内分泌营养代谢（糖尿病、甲状腺）
    "N": 7.0,   # 泌尿生殖（肾炎、肾衰、结石）
    "F": 5.0,   # 精神行为（焦虑、抑郁）
    "M": 5.0,   # 肌肉骨骼（关节炎、椎间盘疾病）
    "D": 4.0,   # 血液造血（贫血）
    "G": 4.0,   # 神经系统（脑卒中、帕金森）
    "H": 3.0,   # 眼耳（白内障、中耳炎）
    "S": 3.0,   # 损伤中毒（骨折、外伤）
    "R": 2.0,   # 症状体征（胸痛、腹痛待查）
    "Z": 1.5,   # 影响健康状态（随访、康复）
    "A": 0.5,   # 传染病（肺结核等）
    "B": 0.4,   # 传染病（病毒性肝炎）
    "L": 0.4,   # 皮肤（皮炎、湿疹）
    "O": 0.2,   # 妊娠分娩
    "P": 0.1,   # 围产期
    "Q": 0.1,   # 先天畸形
    "T": 0.1,   # 损伤中毒外部
    "U": 0.1,   # 应急码（COVID-19 等占位）
    "V": 0.05,  # 外部原因（交通事故）
    "W": 0.05,  # 外部原因（跌倒）
    "X": 0.05,  # 外部原因（自伤）
    "Y": 0.05,  # 外部原因
}


def _weighted_sample_letters(
    rng: random.Random,
    weights: dict[str, float],
    exclude: set[str] | None = None,
) -> str:
    """按权重随机抽一个字母；``exclude`` 用于避开主诊章节。"""
    items = [(k, v) for k, v in weights.items() if not exclude or k not in exclude]
    if not items:
        return "Z"
    letters = [k for k, _ in items]
    ws = [w for _, w in items]
    return rng.choices(letters, weights=ws, k=1)[0]


# ---------------------------------------------------------------------------
# 章节内具体 ICD-10 编码（每个章节挑几条常见码）
# ---------------------------------------------------------------------------

ICD10_BY_CHAPTER: dict[str, list[str]] = {
    "I": ["I10", "I20.0", "I21.0", "I25.1", "I48.0", "I50.0", "I63.4", "I67.9"],
    "J": ["J18.9", "J44.0", "J45.9", "J20.9", "J06.9", "J96.0", "J22"],
    "K": ["K29.5", "K21.9", "K80.2", "K81.0", "K92.8", "K59.0"],
    "C": ["C34.9", "C50.9", "C16.9", "C18.9", "C61", "C22.0"],
    "D": ["D50.9", "D64.9", "D12.6"],
    "E": ["E11.9", "E10.9", "E78.5", "E03.9", "E66.9"],
    "F": ["F32.9", "F41.1", "F20.9", "F10.2"],
    "G": ["G45.9", "G20", "G40.9", "G35"],
    "H": ["H25.9", "H66.9", "H52.4"],
    "M": ["M17.9", "M54.5", "M81.0", "M79.3"],
    "N": ["N18.9", "N20.1", "N39.0", "N17.9"],
    "L": ["L20.9", "L30.9", "L40.9"],
    "S": ["S72.0", "S52.5", "S42.2"],
    "R": ["R07.4", "R10.4", "R51", "R42"],
    "Z": ["Z51.1", "Z09.4", "Z00.0"],
    "A": ["A15.0", "A09.9"],
    "B": ["B18.1", "B34.9"],
    "O": ["O80", "O82.0"],
    "P": ["P07.3", "P22.0"],
    "Q": ["Q21.0", "Q35.1"],
    "T": ["T78.4", "T81.4"],
    "U": ["U07.1", "U09.9"],
    "V": ["V89.2"],
    "W": ["W19"],
    "X": ["X78"],
    "Y": ["Y92.9"],
}


# ---------------------------------------------------------------------------
# ATC 用药分布（按主诊章节抽样，模拟科室用药习惯）
# ---------------------------------------------------------------------------

#: ATC 编码（按章节抽样），均为真实世界常用代码
ATC_BY_CHAPTER: dict[str, list[str]] = {
    "I": ["C09AA02", "C07AB02", "C03CA01", "C01DA14", "B01AC06"],  # 心血管
    "J": ["J01CA04", "R03AC02", "R05CB01", "J01FA09"],  # 呼吸 / 抗感染
    "K": ["A02BC01", "A03FA01", "A09AA02"],  # 消化
    "C": ["L01BC02", "L01XA03", "A04AA02"],  # 抗肿瘤 + 止吐
    "E": ["A10BA02", "A10AB04", "H03AA01"],  # 降糖 + 甲状腺
    "N": ["C03CA01", "B05BB01", "J01MA12"],  # 肾科
    "F": ["N05AH03", "N06AB04"],  # 精神
    "G": ["N03AX14", "N04BA02"],  # 神经
    "M": ["M01AB05", "M01AE01"],  # 骨科
    "H": ["S01ED01", "S02DA01"],
    "S": ["M01AB05", "B05BB01"],  # 损伤
    "Z": [],  # 随访无用药
}


# ---------------------------------------------------------------------------
# 检验数值范围（典型中国成人参考范围，缺失值占位）
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _LabRange:
    mean: float
    std: float
    lo: float
    hi: float


LAB_RANGES: dict[str, _LabRange] = {
    "lab_wbc": _LabRange(mean=6.5, std=1.5, lo=3.5, hi=12.0),
    "lab_hgb": _LabRange(mean=135.0, std=15.0, lo=110.0, hi=170.0),
    "lab_glu": _LabRange(mean=5.5, std=1.2, lo=3.9, hi=8.0),
    "lab_crea": _LabRange(mean=80.0, std=20.0, lo=50.0, hi=140.0),
    "lab_plt": _LabRange(mean=220.0, std=50.0, lo=120.0, hi=400.0),
    "lab_rbc": _LabRange(mean=4.5, std=0.6, lo=3.5, hi=6.0),
    "lab_lymph_pct": _LabRange(mean=28.0, std=8.0, lo=15.0, hi=45.0),
    "lab_neut_pct": _LabRange(mean=60.0, std=10.0, lo=40.0, hi=80.0),
}

#: 缺失率：模拟部分病历的检验字段不全（约 8%）
LAB_MISSING_RATE: float = 0.08


# ---------------------------------------------------------------------------
# 病历生成
# ---------------------------------------------------------------------------


def _sample_icd(rng: random.Random, chapter: str) -> str:
    """从某章节内具体编码中抽样。"""
    codes = ICD10_BY_CHAPTER.get(chapter)
    if not codes:
        return f"{chapter}.9"
    return rng.choice(codes)


def _sample_lab(rng: random.Random, name: str) -> float:
    """从指定检验字段的分布中抽样，clip 到合理范围。"""
    r = LAB_RANGES[name]
    val = rng.gauss(r.mean, r.std)
    if val < r.lo:
        val = r.lo
    elif val > r.hi:
        val = r.hi
    return round(float(val), 2)


def _make_patient_id(seq: int) -> str:
    """占位病案号 —— 严格匹配 ``^EXAMPLE_\\d{6}$``。"""
    return f"EXAMPLE_{seq:06d}"


def _gen_one_record(rng: random.Random, seq: int) -> dict:
    """生成一条病历 dict。"""
    primary_chapter = _weighted_sample_letters(rng, PRIMARY_ICD10_WEIGHTS)
    primary = _sample_icd(rng, primary_chapter)

    # other_diagnoses: 0–5 条，从剩余章节抽样（不与主诊章节重叠概率 70%）
    other_codes: list[str] = []
    n_other = rng.choices([0, 1, 2, 3, 4, 5], weights=[10, 25, 30, 20, 10, 5], k=1)[0]
    used = {primary}
    for _ in range(n_other):
        ch = _weighted_sample_letters(
            rng,
            PRIMARY_ICD10_WEIGHTS,
            exclude=set() if rng.random() < 0.3 else {primary_chapter},
        )
        code = _sample_icd(rng, ch)
        if code in used:
            continue
        used.add(code)
        other_codes.append(code)
    other_str = ";".join(other_codes)

    # discharge_date: 2023-01-01 至 2025-12-31
    start = date(2023, 1, 1)
    end = date(2025, 12, 31)
    span = (end - start).days
    d = start + timedelta(days=rng.randint(0, span))
    discharge_date = d.isoformat()

    age = int(rng.randint(18, 95))
    gender = "M" if rng.random() < 0.5 else "F"

    # labs: 每项独立按概率缺失
    labs: dict[str, float] = {}
    for name in LAB_RANGES:
        if rng.random() < LAB_MISSING_RATE:
            continue
        labs[name] = _sample_lab(rng, name)

    # medications: 按主诊章节抽样 0–5 个
    pool = ATC_BY_CHAPTER.get(primary_chapter, [])
    if pool and rng.random() > 0.15:  # 85% 有用药
        n_meds = min(len(pool), rng.randint(1, 4))
        meds = rng.sample(pool, k=n_meds)
    else:
        meds = []

    return {
        "patient_id": _make_patient_id(seq),
        "discharge_date": discharge_date,
        "primary_diagnosis": primary,
        "other_diagnoses": other_str,
        "age": age,
        "gender": gender,
        "labs": labs,
        "medications": meds,
    }


# ---------------------------------------------------------------------------
# CSV 输出（lab/meds/other 序列化为字符串）
# ---------------------------------------------------------------------------


_CSV_FIELDNAMES = (
    "patient_id",
    "discharge_date",
    "primary_diagnosis",
    "other_diagnoses",
    "age",
    "gender",
    "labs_json",
    "medications_json",
)


def _serialize(record: dict) -> dict:
    """把 dict 转为 CSV 行（labs/meds 用 JSON 字符串）。"""
    import json

    return {
        "patient_id": record["patient_id"],
        "discharge_date": record["discharge_date"],
        "primary_diagnosis": record["primary_diagnosis"],
        "other_diagnoses": record["other_diagnoses"],
        "age": record["age"],
        "gender": record["gender"],
        "labs_json": json.dumps(record["labs"], ensure_ascii=False),
        "medications_json": json.dumps(record["medications"], ensure_ascii=False),
    }


def generate(out_path: Path, n: int, seed: int) -> int:
    """生成 ``n`` 条样例，写到 ``out_path``，返回实际行数。"""
    rng = random.Random(seed)
    rows = [_serialize(_gen_one_record(rng, seq=i + 1)) for i in range(n)]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=_CSV_FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="生成脱敏样例病历（CSV）",
    )
    default_out = _PROJ_ROOT / "data" / "sample_records.csv"
    parser.add_argument(
        "--out",
        type=Path,
        default=default_out,
        help=f"输出 CSV 路径（默认：{default_out}）",
    )
    parser.add_argument("--n", type=int, default=2000, help="病历条数（默认 2000）")
    parser.add_argument("--seed", type=int, default=20260817, help="随机种子（默认 20260817）")
    args = parser.parse_args(list(argv) if argv is not None else None)

    n = generate(args.out, args.n, args.seed)
    print(f"[generate_sample] wrote {n} rows to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())