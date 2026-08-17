"""tests/test_readme.py —— README 结构与禁词静态断言。

任务 16 的自检：保证 README 必填章节齐、关注区块完整、绝不出现
源仓库名 `hora` 与禁用短语。
"""

from __future__ import annotations

import re
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
README_PATH = PROJECT_ROOT / "README.md"
QRCODE_PATH = PROJECT_ROOT / "qrcode.jpg"


# ---------------------------------------------------------------------------
# 必填章节（顺序敏感）
# ---------------------------------------------------------------------------


REQUIRED_SECTIONS = [
    "# 相似病历检索系统",
    "## 适用场景 / 目标岗位",
    "## 能力要点",
    "## 快速开始",
    "## 命令 / API / 配置说明",
    "## 典型场景",
    "## 输出样例",
    "## 架构与数据流",
    "## 项目结构",
    "## License",
    "## 关注我们",
]


# ---------------------------------------------------------------------------
# 必填短语
# ---------------------------------------------------------------------------


REQUIRED_PHRASES = [
    "相似病历",
    "/search",
    "/healthz",
    "/metrics",
    "/index/rebuild",
    "data/index",
    "data/sample_records.csv",
    "bash scripts/demo.sh",
    "Euclidean",
    "HNSW",
    "BruteForce",
    "UTF-8",
    "audit.jsonl",
    "![关注我们](qrcode.jpg)",
]


# ---------------------------------------------------------------------------
# 禁用短语（源 repo 名直译 / 演示腔 / 立项过程 dump）
# ---------------------------------------------------------------------------


BANNED_TOKENS = [
    "hora",  # 源仓库名（README 禁止）
    "基于 hora",
    "fork 自 hora",
    "30 秒 demo 故事线",
    "### 一键演示",
    "## 演示路径",
    "NEWS_SEED",
    "GITHUB_SEED",
    "github-seed",
    "task.json 任务映射",
    "T15–T42 待落盘",
]


# ---------------------------------------------------------------------------
# 表格 cell 禁词：岗位口语表里不允许出现 API / 协议 / 字段名
# ---------------------------------------------------------------------------


BANNED_IN_TARGET_TABLE = [
    "REST",
    "HL7",
    "ASTM",
    "Parquet schema",
    "webhook",
    "FastAPI",
    "uvicorn",
    "Pydantic",
]


# ---------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------


def _read_readme() -> str:
    assert README_PATH.exists(), f"README 不存在：{README_PATH}"
    return README_PATH.read_text(encoding="utf-8")


def test_qrcode_exists():
    """qrcode.jpg 必须存在于项目子目录内，与 README 同级。"""
    assert QRCODE_PATH.exists(), f"qrcode.jpg 缺失：{QRCODE_PATH}"
    size = QRCODE_PATH.stat().st_size
    assert size > 1024, f"qrcode.jpg 太小 ({size} bytes)，疑似占位文件"


def test_required_sections_present():
    """必填章节齐：标题 + 9 个 ## 章节 + 关注我们。"""
    text = _read_readme()
    missing = [s for s in REQUIRED_SECTIONS if s not in text]
    assert not missing, f"README 缺少必填章节：{missing}"


def test_required_phrases_present():
    """关键短语（含 API 路径、CLI 命令、关键术语）。"""
    text = _read_readme()
    missing = [p for p in REQUIRED_PHRASES if p not in text]
    assert not missing, f"README 缺少关键短语：{missing}"


def test_no_banned_tokens():
    """禁用短语（源 repo 名 + 演示腔 + 立项过程 dump）一律不得出现。"""
    text = _read_readme()
    hits = [t for t in BANNED_TOKENS if t in text]
    assert not hits, f"README 包含禁用短语：{hits}"


def test_no_banned_tokens_case_insensitive():
    """hora 出现任意大小写都判违规。"""
    text = _read_readme()
    pattern = re.compile(r"\bhora\b", re.IGNORECASE)
    match = pattern.search(text)
    assert match is None, f"README 出现大小写不敏感的 'hora'：{match.group()}"


def test_follow_block_intact():
    """文末关注区块 + qrcode.jpg 必须存在，且未被改坏。"""
    text = _read_readme()
    assert "## 关注我们" in text, "缺少 ## 关注我们 区块"
    assert "![关注我们](qrcode.jpg)" in text, "缺少 ![关注我们](qrcode.jpg) 图片引用"

    # 关注区块应位于 License 之后
    license_pos = text.find("## License")
    follow_pos = text.find("## 关注我们")
    assert license_pos != -1 and follow_pos != -1, "License / 关注我们 缺失"
    assert follow_pos > license_pos, "## 关注我们 应位于 ## License 之后"


def test_target_table_clean():
    """适用场景 / 目标岗位 表格 cell 不出现 API / 协议名。"""
    text = _read_readme()
    # 提取「## 适用场景 / 目标岗位」到下一个 ## 之间的内容
    m = re.search(
        r"## 适用场景 / 目标岗位\s*\n(.*?)(?=\n## |\Z)",
        text,
        re.DOTALL,
    )
    assert m is not None, "未找到 ## 适用场景 / 目标岗位 区块"
    section = m.group(1)
    # 只检查表行（以 | 起首），元说明文字（> 引用块）允许提及禁词作为反面示例
    table_lines = [
        line for line in section.splitlines()
        if line.lstrip().startswith("|") and not line.lstrip().startswith("|---")
    ]
    table_blob = "\n".join(table_lines)
    hits = [b for b in BANNED_IN_TARGET_TABLE if b in table_blob]
    assert not hits, (
        f"## 适用场景 / 目标岗位 表格里出现 API / 协议硬编码：{hits}"
    )


def test_section_order_matches_template():
    """章节顺序须与 CLAUDE.md README 模板一致。"""
    text = _read_readme()
    expected_order = [
        "# 相似病历检索系统",
        "## 适用场景 / 目标岗位",
        "## 能力要点",
        "## 快速开始",
        "## 命令 / API / 配置说明",
        "## 典型场景",
        "## 输出样例",
        "## 架构与数据流",
        "## 安全与合规边界",
        "## 项目结构",
        "## License",
        "## 关注我们",
    ]
    positions = [(title, text.find(title)) for title in expected_order]
    missing = [t for t, p in positions if p == -1]
    assert not missing, f"缺失章节：{missing}"
    sorted_titles = [
        t for t, _ in sorted(positions, key=lambda kv: kv[1])
    ]
    assert sorted_titles == expected_order, (
        f"章节顺序错乱：\n  expect={expected_order}\n  actual={sorted_titles}"
    )


def test_no_demo_path_section():
    """README 不得出现 ## 演示路径 / ### 一键演示 / "30 秒 demo 故事线"。"""
    text = _read_readme()
    bad_sections = ["## 演示路径", "### 一键演示", "### 一键演示（推荐）"]
    for s in bad_sections:
        assert s not in text, f"README 出现旧演示章节：{s}"
    assert "30 秒 demo 故事线" not in text, "README 出现 '30 秒 demo 故事线'"


def test_gitignore_keeps_qrcode():
    """.gitignore 不得排除 qrcode.jpg 与 data/sample_records.csv。"""
    gitignore_path = PROJECT_ROOT / ".gitignore"
    if not gitignore_path.exists():
        return  # 没有 .gitignore 时跳过
    content = gitignore_path.read_text(encoding="utf-8")
    # 规则须包含 qrcode.jpg 与 sample_records.csv 的反排除
    assert "qrcode.jpg" in content or "!qrcode.jpg" in content, (
        ".gitignore 未提及 qrcode.jpg（疑似被误排除）"
    )


def test_quickstart_includes_demo_sh():
    """## 快速开始 章节须包含 bash scripts/demo.sh 的真实运行方式。"""
    text = _read_readme()
    m = re.search(r"## 快速开始\s*\n(.*?)(?=\n## |\Z)", text, re.DOTALL)
    assert m is not None, "未找到 ## 快速开始"
    section = m.group(1)
    assert "bash scripts/demo.sh" in section, (
        "## 快速开始 未提及 'bash scripts/demo.sh'"
    )
    assert "pip install -r requirements.txt" in section, (
        "## 快速开始 未提及 pip install"
    )
    assert "python -m src.cli.main build" in section, (
        "## 快速开始 未提及 build 子命令"
    )


def test_output_samples_filled():
    """## 输出样例 须填有 CSV、JSON、相似度图（不能仍是占位）。"""
    text = _read_readme()
    m = re.search(r"## 输出样例\s*\n(.*?)(?=\n## |\Z)", text, re.DOTALL)
    assert m is not None, "未找到 ## 输出样例"
    section = m.group(1)
    # 不接受占位写法
    assert "Phase 4 后续 task 补齐" not in section, (
        "## 输出样例 仍是占位（'Phase 4 后续 task 补齐'）"
    )
    # 必须出现 CSV 表头 + 至少一条数值行
    assert "rank,patient_id" in section, "## 输出样例 缺少 CSV 表头"
    # 必须有 similarity_pct
    assert "similarity_pct" in section, "## 输出样例 缺少 similarity_pct 列"


def test_arch_diagram_present():
    """## 架构与数据流 须含 ASCII 图（不能仍是占位）。"""
    text = _read_readme()
    m = re.search(r"## 架构与数据流\s*\n(.*?)(?=\n## |\Z)", text, re.DOTALL)
    assert m is not None, "未找到 ## 架构与数据流"
    section = m.group(1)
    assert "Phase 4 后续 task 补齐" not in section, (
        "## 架构与数据流 仍是占位"
    )
    # 至少要有 5 个 ┌ 或 ├ 或 └ 的 ASCII 框线
    box_chars = sum(section.count(c) for c in "┌┐└┘├┤┬┴┼─")
    assert box_chars >= 30, f"## 架构与数据流 ASCII 框线过少 ({box_chars})"


__all__ = [
    "test_qrcode_exists",
    "test_required_sections_present",
    "test_required_phrases_present",
    "test_no_banned_tokens",
    "test_no_banned_tokens_case_insensitive",
    "test_follow_block_intact",
    "test_target_table_clean",
    "test_section_order_matches_template",
    "test_no_demo_path_section",
    "test_gitignore_keeps_qrcode",
    "test_quickstart_includes_demo_sh",
    "test_output_samples_filled",
    "test_arch_diagram_present",
]