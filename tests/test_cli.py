"""CLI 入口测试 —— 4 个子命令的 --help + 端到端冒烟。

测试覆盖
--------

- ``search`` / ``build`` / ``eval`` / ``serve`` 各自 ``--help`` 能打印
- ``search --patient-id`` 端到端：复用现有默认索引库
- ``search --query-file`` 端到端 + CSV 导出（BOM 校验）
- ``build --source`` 在隔离目录落盘新库 → ``search`` 可读
- 错误路径：缺失索引 / 缺失 source / 未知 metric / 缺必备参数

不测试 ``serve`` / ``eval`` 启动实际子进程（依赖 uvicorn / 长耗时）；
仅断言 --help + argparse 装配。
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_CSV = PROJECT_ROOT / "data" / "sample_records.csv"


def _run_cli(*args: str, cwd: Path | None = None) -> subprocess.CompletedProcess:
    """用 ``python -m src.cli.main`` 调用 CLI。"""
    cmd = [sys.executable, "-m", "src.cli.main", *args]
    return subprocess.run(
        cmd,
        cwd=str(cwd or PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )


# ---------------------------------------------------------------------------
# --help 冒烟（4 个子命令）
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "subcmd",
    ["search", "build", "eval", "serve"],
)
def test_subcommand_help(subcmd: str) -> None:
    """4 个子命令 ``--help`` 能正常打印。"""
    proc = _run_cli(subcmd, "--help")
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}"
    assert "usage:" in proc.stdout
    assert subcmd in proc.stdout


def test_top_level_help_lists_subcommands() -> None:
    """顶层 ``--help`` 列出 4 个子命令。"""
    proc = _run_cli("--help")
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}"
    for sub in ("search", "build", "eval", "serve"):
        assert sub in proc.stdout


# ---------------------------------------------------------------------------
# search 端到端（用现有 default 索引）
# ---------------------------------------------------------------------------


def test_search_patient_id_end_to_end() -> None:
    """``search --patient-id`` 端到端：返回 Top-K + 自匹配被排除。"""
    proc = _run_cli("search", "--patient-id", "EXAMPLE_000001", "--k", "5")
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}"
    assert "rank" in proc.stdout
    assert "patient_id" in proc.stdout
    assert "EXAMPLE_000001" not in proc.stdout.split("query_patient_id")[0] \
        or "excluded self" in proc.stdout
    # 排除自身：结果列表不应包含自身
    for line in proc.stdout.splitlines():
        line = line.strip()
        if line.startswith(tuple(f"{r:>4d}" for r in range(1, 6))):
            parts = line.split()
            # parts: rank, patient_id, distance, similarity%
            pid = parts[1]
            assert pid != "EXAMPLE_000001", (
                f"self match should be excluded but got {pid}"
            )


def test_search_query_file_with_csv_export(tmp_path: Path) -> None:
    """``search --query-file`` + ``--out-csv`` 端到端，CSV 含 BOM。"""
    query = {
        "primary_diagnosis": "I10",
        "other_diagnoses": "",
        "age": 65,
        "gender": "M",
        "discharge_date": "2024-03-15",
        "labs": {},
        "medications": [],
    }
    query_file = tmp_path / "query.json"
    query_file.write_text(json.dumps(query), encoding="utf-8")
    out_csv = tmp_path / "hits.csv"

    proc = _run_cli(
        "search",
        "--query-file",
        str(query_file),
        "--k",
        "3",
        "--out-csv",
        str(out_csv),
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}"
    assert "query from file" in proc.stdout

    # CSV 检查
    assert out_csv.exists()
    raw = out_csv.read_bytes()
    # UTF-8 BOM
    assert raw.startswith(b"\xef\xbb\xbf"), "CSV 必须以 UTF-8 BOM 开头"
    text = raw.decode("utf-8-sig")
    lines = text.strip().splitlines()
    assert lines[0] == "rank,patient_id,distance,similarity_pct"
    assert len(lines) == 1 + 3  # header + 3 hits


# ---------------------------------------------------------------------------
# build 端到端（隔离目录落盘新库 → 验证可被 search 读）
# ---------------------------------------------------------------------------


@pytest.fixture
def isolated_index_dir(tmp_path: Path) -> Path:
    """隔离的索引目录：每个 test 一个 fresh 目录。"""
    d = tmp_path / "idx"
    d.mkdir(parents=True, exist_ok=True)
    return d


def test_build_then_search_in_isolated_dir(
    isolated_index_dir: Path,
    tmp_path: Path,
) -> None:
    """``build --source`` 落盘 → ``search`` 在新索引上跑通。"""
    # ---- 1) build ----
    proc = _run_cli(
        "build",
        "--source",
        str(SAMPLE_CSV),
        "--name",
        "isolated",
        "--index-dir",
        str(isolated_index_dir),
        "--metric",
        "Euclidean",
        "--index-type",
        "bruteforce",
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}"
    summary = json.loads(proc.stdout)
    assert summary["name"] == "isolated"
    assert summary["metric"] == "Euclidean"
    assert summary["index_type"] == "bruteforce"
    assert summary["n_records_input"] >= 1000
    assert summary["n_patients_aggregated"] >= 1000

    # ---- 2) search 在新库上跑通 ----
    proc = _run_cli(
        "search",
        "--patient-id",
        "EXAMPLE_000001",
        "--name",
        "isolated",
        "--index-dir",
        str(isolated_index_dir),
        "--k",
        "3",
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}"
    assert "rank" in proc.stdout


# ---------------------------------------------------------------------------
# build 错误路径
# ---------------------------------------------------------------------------


def test_build_missing_source_returns_usage(isolated_index_dir: Path) -> None:
    """``build --source <不存在>`` 退出码 2（USAGE）。"""
    proc = _run_cli(
        "build",
        "--source",
        "/nonexistent/file.csv",
        "--name",
        "x",
        "--index-dir",
        str(isolated_index_dir),
    )
    assert proc.returncode == 2
    assert "source 文件不存在" in proc.stderr


def test_build_invalid_metric_returns_usage(isolated_index_dir: Path) -> None:
    """``build --metric`` 仅支持 choices；越界被 argparse 拒绝（exit 2）。"""
    proc = _run_cli(
        "build",
        "--source",
        str(SAMPLE_CSV),
        "--name",
        "x",
        "--index-dir",
        str(isolated_index_dir),
        "--metric",
        "BOGUS",
    )
    # argparse 拒绝 → 退出码 2
    assert proc.returncode == 2
    # error in stderr (argparse writes there)
    assert "BOGUS" in proc.stderr or "invalid choice" in proc.stderr


# ---------------------------------------------------------------------------
# search 错误路径
# ---------------------------------------------------------------------------


def test_search_missing_index_returns_index_missing(tmp_path: Path) -> None:
    """``search`` 在空索引目录上退出码 3（INDEX_MISSING）。"""
    proc = _run_cli(
        "search",
        "--patient-id",
        "EXAMPLE_000001",
        "--name",
        "nope",
        "--index-dir",
        str(tmp_path / "empty_idx"),
    )
    assert proc.returncode == 3
    assert "索引" in proc.stderr


def test_search_missing_query_file_returns_usage(tmp_path: Path) -> None:
    """``search --query-file <不存在>`` 退出码 2。"""
    proc = _run_cli(
        "search",
        "--query-file",
        str(tmp_path / "no.json"),
        "--k",
        "3",
    )
    assert proc.returncode == 2
    assert "查询文件不存在" in proc.stderr


def test_search_patient_id_and_query_file_mutually_exclusive() -> None:
    """``--patient-id`` 与 ``--query-file`` 互斥（argparse 内置组）。"""
    proc = _run_cli(
        "search",
        "--patient-id",
        "EXAMPLE_000001",
        "--query-file",
        "/tmp/x.json",
    )
    assert proc.returncode == 2
    # argparse 内置互斥组：error 提示 "not allowed with argument"
    assert "not allowed with argument" in proc.stderr


def test_search_missing_patient_id_or_query_file() -> None:
    """``search`` 缺必备参数 → argparse 拒绝。"""
    proc = _run_cli("search", "--k", "5")
    assert proc.returncode == 2
    # argparse writes to stderr
    assert "required" in proc.stderr


# ---------------------------------------------------------------------------
# 静态断言：CLI 不写 HIS
# ---------------------------------------------------------------------------


def test_cli_no_his_write_keywords() -> None:
    """CLI 源码中**没有**任何 HIS 写回关键字（静态断言）。"""
    cli_path = PROJECT_ROOT / "src" / "cli" / "main.py"
    src = cli_path.read_text(encoding="utf-8")
    forbidden = (
        "his_insert",
        "his_update",
        "his_write",
        "emr_update",
        "emr_insert",
        "patient_write",
        "order_create",
        "update_his",
        "write_back",
    )
    for kw in forbidden:
        assert kw not in src, f"CLI 源码不应含 HIS 写回关键字 {kw!r}"


# ---------------------------------------------------------------------------
# 不启动 uvicorn 的 eval 子命令
# ---------------------------------------------------------------------------


def test_eval_subprocess_invokes_benchmark(monkeypatch: pytest.MonkeyPatch) -> None:
    """``eval`` 子命令把参数透传给 ``scripts/benchmark.py``。

    真实跑 benchmark 耗时较长；这里用 monkeypatch 替换 ``subprocess.run``
    来验证 CLI 把 ``scripts/benchmark.py`` 与透传参数正确组装。
    直接调用 ``_cmd_eval`` 跳过 REMAINDER argparse 复杂性。
    """
    import argparse

    import src.cli.main as cli_main

    called: dict[str, list[str]] = {}

    def fake_run(cmd, *args, **kwargs):
        called["cmd"] = list(cmd)
        from subprocess import CompletedProcess

        return CompletedProcess(cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(cli_main.subprocess, "run", fake_run)

    # 直接调用 _cmd_eval，绕开 argparse 对 REMAINDER + subparsers 的处理差异
    fake_args = argparse.Namespace(
        eval_args=["--n-points", "100", "--dim", "8"],
    )
    rc = cli_main._cmd_eval(fake_args)
    assert rc == 0
    cmd = called["cmd"]
    # 第 0 段 = python 解释器；第 1 段 = scripts/benchmark.py
    assert cmd[0] == sys.executable
    assert cmd[1].endswith("scripts/benchmark.py")
    # 透传参数
    assert "--n-points" in cmd
    assert "100" in cmd
    assert "--dim" in cmd
    assert "8" in cmd