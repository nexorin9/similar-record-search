"""Command-line interface: search / build / eval / serve / export / versions.入口
----

```
python -m src.cli.main search  --patient-id EXAMPLE_000001
python -m src.cli.main search  --query-file query.json --k 5
python -m src.cli.main build   --source data/sample_records.csv
python -m src.cli.main eval    [--n-points 5000 --dim 64]
python -m src.cli.main serve   --host 0.0.0.0 --port 8000
```

设计原则
--------

- **共享 src/api / src/ingest**：本 CLI 复用 :class:`IndexBuilder` /
  :class:`IndexRefresher` 与 :mod:`scripts.benchmark`；不重复实现核心逻辑。
- **明确不写回 HIS**：所有子命令只读 ``data/index/``、``data/sample_records.csv``，
  不调用任何 HIS / EMR / 病案库接口。
- **退出码**：0 = 成功；1 = 通用错误；2 = 输入错误；3 = 索引缺失/损坏；
  4 = 子进程失败（eval / serve）。
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

# 保证 ``python -m src.cli.main`` 也能找到 ``src.*`` 模块
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.ann_index import ANNIndex, DimensionMismatchError  # noqa: E402
from src.core.metrics import Metric  # noqa: E402
from src.features.encoder import (  # noqa: E402
    DEFAULT_LAB_MEANS,
    EncoderError,
    RecordEncoder,
    SchemaFieldError,
)
from src.features.normalize import StandardScaler  # noqa: E402
from src.ingest.builder import BuilderConfig, IndexBuilder  # noqa: E402
from src.ingest.refresh import (  # noqa: E402
    IndexRefresher,
    RefreshFailedError,
)
from src.ingest.registry import IndexNotLoadedError, IndexRegistry  # noqa: E402
from src.audit.log import AuditLogger, default_log_path  # noqa: E402
from src.observability.tracing import TraceContext, get_request_id  # noqa: E402


logger = logging.getLogger("similar_record_search.cli")


# ---------------------------------------------------------------------------
# 退出码
# ---------------------------------------------------------------------------


EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2
EXIT_INDEX_MISSING = 3
EXIT_SUBPROCESS = 4


# ---------------------------------------------------------------------------
# 共用工具
# ---------------------------------------------------------------------------


def _format_hit_row(rank: int, pid: str, dist: float, sim_pct: float) -> str:
    """格式化一行命中结果（终端友好）。"""
    return f"{rank:>4d}  {pid:<24s}  {dist:>10.4f}  {sim_pct:>7.2f}%"


def _hits_to_csv_rows(
    hits: list[tuple[str, float]],
    sim_pct: list[float],
) -> list[dict[str, Any]]:
    """把命中结果转成 CSV 行 dict 列表。"""
    rows: list[dict[str, Any]] = []
    for rank, (pid, dist) in enumerate(hits, start=1):
        sim = sim_pct[rank - 1]
        rows.append(
            {
                "rank": rank,
                "patient_id": pid,
                "distance": f"{float(dist):.6f}",
                "similarity_pct": f"{float(sim):.2f}",
            }
        )
    return rows


def _write_csv(rows: list[dict[str, Any]], out_path: Path) -> None:
    """写 UTF-8 with BOM 兼容 Excel 直接打开。"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8-sig", newline="") as f:
        if not rows:
            f.write("rank,patient_id,distance,similarity_pct\n")
            return
        fieldnames = list(rows[0].keys())
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _similarity_pct(distances: Sequence[float]) -> list[float]:
    """``(1 - d / max_d) * 100``，保留 2 位小数。"""
    if not distances:
        return []
    max_d = max(distances) or 1.0
    return [
        round((1.0 - float(d) / float(max_d)) * 100.0, 2)
        for d in distances
    ]


def _user_agent(subcmd: str) -> str:
    """CLI 场景的 user_agent 标记：``cli/<subcmd>``。"""
    return f"cli/{subcmd}"


def _query_summary(patient_id: str | None, vec_dim: int) -> str:
    """CLI 检索的查询摘要（不含 PHI）。"""
    pid = patient_id or "__QUERY__"
    return f"pid={pid} vec_dim={vec_dim}"


def _audit_or_warn(audit: AuditLogger, **kwargs: object) -> None:
    """审计写入失败仅 warn，不影响 CLI 退出码。"""
    try:
        audit.write(**kwargs)  # type: ignore[arg-type]
    except Exception as exc:  # pragma: no cover - 写入失败仅 warn
        # CLI 写日志容易触发 console 异常吞没；用 stderr 简单提示
        print(f"[warn] audit write failed: {exc}", file=sys.stderr)


# ---------------------------------------------------------------------------
# search 子命令
# ---------------------------------------------------------------------------


@dataclass
class _SearchQuery:
    """CLI search 子命令的输入（已经过解析 / 校验）。"""

    name: str
    base_dir: Path
    query_vec: np.ndarray  # shape (vec_dim,) float32
    exclude_idx: str | None  # 用 patient_id 时排除自身
    k: int


def _load_index(name: str, base_dir: Path) -> tuple[ANNIndex, StandardScaler]:
    """加载已存在的索引文件。失败抛 ``RefreshFailedError``。"""
    refresher = IndexRefresher(
        name=name,
        base_dir=base_dir,
    )
    if not refresher.exists():
        raise FileNotFoundError(
            f"索引 {name!r} 不存在（{base_dir}/{name}.bin 与 {name}_norm.json 缺失）。"
            "请先运行: similar-record-search build --source <csv>"
        )
    healthy, err = refresher.check_health()
    if not healthy:
        raise RefreshFailedError(
            f"索引 {name!r} 健康检查失败：{err}"
        )
    return refresher.load()


def _build_query_vec_from_features(
    raw: dict,
    encoder: RecordEncoder,
    scaler: StandardScaler,
) -> np.ndarray:
    """把 ``--query-file`` JSON 转成与索引库同维度的标准化向量。"""
    if "patient_id" not in raw or not str(raw["patient_id"]).strip():
        raw = dict(raw)
        raw["patient_id"] = "__QUERY__"
    if "discharge_date" not in raw:
        raw = dict(raw)
        raw["discharge_date"] = "1970-01-01"
    try:
        _, vec = encoder.encode_record(raw)
    except (EncoderError, SchemaFieldError) as exc:
        raise ValueError(f"查询记录编码失败：{exc}") from exc
    feat, mask = encoder.split_feature_mask(vec)
    feat_z = scaler.transform(feat)
    return encoder.recombine(feat_z, mask)


def _build_query_vec_from_patient_id(
    patient_id: str,
    source: Path,
    encoder: RecordEncoder,
    scaler: StandardScaler,
) -> np.ndarray:
    """从 source CSV 中找一条病历并编码 + 标准化。

    与索引类型无关：HNSW / BruteForce 都通过 source 重新走 encoder →
    scaler.transform 路径，避免依赖索引内部向量存储结构。
    """
    from src.ingest.reader import read_records  # 延迟导入（顶层 import 会触发 reader 的链路）

    if not source.exists():
        raise FileNotFoundError(f"source 文件不存在：{source}")
    records = read_records(source)
    matched: list[dict] = []
    for rec in records:
        pid = str(rec.get("patient_id", "")).strip()
        if pid == patient_id:
            matched.append(rec)
    if not matched:
        raise KeyError(
            f"patient_id {patient_id!r} 不在 source {source} 内"
        )
    # 同人多住院：取最新出院时间那条
    aggregated = RecordEncoder.aggregate_by_patient(matched)
    rec = aggregated[0]
    _, vec = encoder.encode_record(rec)
    feat, mask = encoder.split_feature_mask(vec)
    feat_z = scaler.transform(feat)
    return encoder.recombine(feat_z, mask)


def _cmd_search(args: argparse.Namespace) -> int:
    """``search`` 子命令：病案号 / 特征 JSON → Top-K 命中。"""
    # request_id：--request-id 显式传入则用；否则自动生成；整段 CLI 调用共享
    rid = TraceContext.resolve(getattr(args, "request_id", None))
    with TraceContext.scope(rid):
        return _cmd_search_inner(args)


def _cmd_search_inner(args: argparse.Namespace) -> int:
    """``search`` 子命令：病案号 / 特征 JSON → Top-K 命中（由 :func:`_cmd_search` 包装 scope）。"""
    audit = AuditLogger(path=default_log_path())
    base_dir = Path(args.index_dir)
    name = args.name
    rid = get_request_id() or ""

    # ---- 1) 加载索引 ----
    try:
        index, scaler = _load_index(name, base_dir)
    except (RefreshFailedError, FileNotFoundError) as exc:
        print(f"[error] {exc}", file=sys.stderr)
        _audit_or_warn(
            audit,
            event_type="search_error",
            endpoint="cli/search",
            user_agent=_user_agent("search"),
            error_type="IndexMissingError",
            error_message=str(exc),
            request_id=rid,
        )
        return EXIT_INDEX_MISSING

    encoder = RecordEncoder(lab_means=dict(DEFAULT_LAB_MEANS))

    # ---- 2) 准备查询向量 ----
    exclude_self: str | None = None
    if args.patient_id and args.query_file:
        print("[error] --patient-id 与 --query-file 互斥", file=sys.stderr)
        return EXIT_USAGE

    try:
        if args.patient_id:
            source = Path(args.source)
            query_vec = _build_query_vec_from_patient_id(
                args.patient_id, source, encoder, scaler
            )
            exclude_self = args.patient_id
        else:
            query_file = Path(args.query_file)
            if not query_file.exists():
                print(f"[error] 查询文件不存在：{query_file}", file=sys.stderr)
                return EXIT_USAGE
            raw = json.loads(query_file.read_text(encoding="utf-8"))
            query_vec = _build_query_vec_from_features(raw, encoder, scaler)
    except (ValueError, KeyError, FileNotFoundError, json.JSONDecodeError) as exc:
        print(f"[error] {exc}", file=sys.stderr)
        _audit_or_warn(
            audit,
            event_type="search_error",
            endpoint="cli/search",
            user_agent=_user_agent("search"),
            error_type="QueryEncodingError",
            error_message=str(exc),
            request_id=rid,
        )
        return EXIT_USAGE

    # ---- 3) 检索（k + 1 以排除自身） ----
    started = time.perf_counter()
    k_fetch = args.k + 1 if exclude_self else args.k
    try:
        results = index.search(query_vec, k_fetch)
    except DimensionMismatchError as exc:
        print(
            f"[error] 查询向量维度与索引不匹配：expected={exc.expected} actual={exc.actual}",
            file=sys.stderr,
        )
        _audit_or_warn(
            audit,
            event_type="search_error",
            endpoint="cli/search",
            user_agent=_user_agent("search"),
            error_type="DimensionMismatchError",
            error_message=str(exc),
            request_id=rid,
        )
        return EXIT_USAGE
    elapsed_ms = (time.perf_counter() - started) * 1000.0

    # 排除自身
    if exclude_self:
        results = [(pid, d) for pid, d in results if pid != exclude_self]
        results = results[: args.k]

    # ---- 4) 审计（仅追加，不改业务返回） ----
    _audit_or_warn(
        audit,
        event_type="search",
        endpoint="cli/search",
        user_agent=_user_agent("search"),
        query_summary=_query_summary(exclude_self, int(query_vec.shape[0])),
        query_dim=int(query_vec.shape[0]),
        topk_ids=[pid for pid, _ in results],
        returned_distances=[float(d) for _, d in results],
        k=args.k,
        index_name=name,
        elapsed_ms=elapsed_ms,
        request_id=rid,
    )

    distances = [d for _, d in results]
    sim_pct = _similarity_pct(distances)

    # ---- 5) 输出 ----
    print(
        f"# similar-record-search search  name={name} k={args.k} "
        f"metric={index.metric.value} n_items={int(index.nodes_size())}"
    )
    print(f"# request_id={rid}")
    if exclude_self:
        print(f"# query_patient_id={exclude_self} (excluded self from results)")
    else:
        print(f"# query from file: {args.query_file}")
    print(f"{'rank':>4s}  {'patient_id':<24s}  {'distance':>10s}  {'similarity':>8s}")
    for rank, ((pid, dist), sim) in enumerate(zip(results, sim_pct), start=1):
        print(_format_hit_row(rank, pid, dist, sim))

    if args.out_csv:
        rows = _hits_to_csv_rows(list(results), sim_pct)
        _write_csv(rows, Path(args.out_csv))
        print(f"# wrote CSV: {args.out_csv} ({len(rows)} rows)")

    return EXIT_OK


# ---------------------------------------------------------------------------
# build 子命令
# ---------------------------------------------------------------------------


def _cmd_build(args: argparse.Namespace) -> int:
    """``build`` 子命令：CSV / Parquet → 索引库。"""
    rid = TraceContext.resolve(getattr(args, "request_id", None))
    with TraceContext.scope(rid):
        return _cmd_build_inner(args)


def _cmd_build_inner(args: argparse.Namespace) -> int:
    """``build`` 子命令实现（由 :func:`_cmd_build` 包装 scope）。"""
    audit = AuditLogger(path=default_log_path())
    rid = get_request_id() or ""
    source = Path(args.source)
    if not source.exists():
        print(f"[error] source 文件不存在：{source}", file=sys.stderr)
        return EXIT_USAGE

    try:
        metric = Metric.coerce(args.metric)
    except ValueError as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return EXIT_USAGE

    if args.index_type not in ("bruteforce", "hnsw"):
        print(
            f"[error] --index-type 必须是 bruteforce 或 hnsw：{args.index_type!r}",
            file=sys.stderr,
        )
        return EXIT_USAGE

    config = BuilderConfig(metric=metric, index_type=args.index_type)
    builder = IndexBuilder(name=args.name, base_dir=args.index_dir, config=config)

    started = time.perf_counter()
    try:
        built = builder.build(source)
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"[error] 建库失败：{exc}", file=sys.stderr)
        return EXIT_ERROR
    elapsed_ms = (time.perf_counter() - started) * 1000.0

    # ---- 审计：index_rebuild 事件 ----
    _audit_or_warn(
        audit,
        event_type="index_rebuild",
        endpoint="cli/build",
        user_agent=_user_agent("build"),
        index_name=built.name,
        metric=metric.value,
        index_type=args.index_type,
        n_items=int(built.n_patients_aggregated),
        elapsed_ms=elapsed_ms,
        request_id=rid,
    )

    summary = {
        "name": built.name,
        "source": str(source),
        "metric": metric.value,
        "index_type": args.index_type,
        "n_records_input": built.n_records_input,
        "n_patients_aggregated": built.n_patients_aggregated,
        "index_path": str(built.index_path),
        "scaler_path": str(built.scaler_path),
        "feature_dim": built.feature_dim,
        "mask_dim": built.mask_dim,
        "request_id": rid,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return EXIT_OK


# ---------------------------------------------------------------------------
# versions 子命令（多版本索引管理）
# ---------------------------------------------------------------------------


def _cmd_versions_list(args: argparse.Namespace) -> int:
    """``versions list`` —— 列出所有索引版本。"""
    registry = IndexRegistry(base_dir=args.index_dir)
    active = registry.active_version()
    versions = registry.list_versions()
    if not versions:
        print("# (no versions registered)")
        return EXIT_OK
    print(f"# active_version={active}")
    print(f"# total_versions={len(versions)}")
    for v in versions:
        marker = "*" if v.name == active else " "
        print(
            f"{marker} {v.name:<24s}  n_items={v.n_items:>6d}  "
            f"metric={v.metric:<10s}  type={v.index_type:<10s}  "
            f"window={v.time_window!r:<14s}  dept={v.department!r}"
        )
    return EXIT_OK


def _cmd_versions_activate(args: argparse.Namespace) -> int:
    """``versions activate <name>`` —— 切换激活版本。"""
    registry = IndexRegistry(base_dir=args.index_dir)
    try:
        version = registry.activate(args.name)
    except KeyError as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return EXIT_USAGE
    except FileNotFoundError as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return EXIT_INDEX_MISSING
    print(
        json.dumps(
            {
                "activated": version.name,
                "n_items": version.n_items,
                "metric": version.metric,
                "index_type": version.index_type,
                "mtime": version.mtime,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return EXIT_OK


def _cmd_versions_build(args: argparse.Namespace) -> int:
    """``versions build <name> --source <csv>`` —— 构建新版本。"""
    rid = TraceContext.resolve(getattr(args, "request_id", None))
    with TraceContext.scope(rid):
        return _cmd_versions_build_inner(args)


def _cmd_versions_build_inner(args: argparse.Namespace) -> int:
    """``versions build`` 实现（由 :func:`_cmd_versions_build` 包装 scope）。"""
    audit = AuditLogger(path=default_log_path())
    rid = get_request_id() or ""
    source = Path(args.source)
    if not source.exists():
        print(f"[error] source 文件不存在：{source}", file=sys.stderr)
        return EXIT_USAGE

    try:
        metric = Metric.coerce(args.metric)
    except ValueError as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return EXIT_USAGE

    if args.index_type not in ("bruteforce", "hnsw"):
        print(
            f"[error] --index-type 必须是 bruteforce 或 hnsw：{args.index_type!r}",
            file=sys.stderr,
        )
        return EXIT_USAGE

    config = BuilderConfig(metric=metric, index_type=args.index_type)
    registry = IndexRegistry(base_dir=args.index_dir, config=config)

    started = time.perf_counter()
    try:
        version = registry.build(
            name=args.name,
            source=source,
            time_window=args.time_window,
            department=args.department,
            config=config,
        )
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"[error] 建库失败：{exc}", file=sys.stderr)
        return EXIT_ERROR
    elapsed_ms = (time.perf_counter() - started) * 1000.0

    _audit_or_warn(
        audit,
        event_type="version_build",
        endpoint="cli/versions/build",
        user_agent=_user_agent("versions_build"),
        version_name=version.name,
        n_items=version.n_items,
        metric=metric.value,
        index_type=args.index_type,
        elapsed_ms=elapsed_ms,
        request_id=rid,
    )

    print(
        json.dumps(
            {
                "name": version.name,
                "source": str(source),
                "metric": metric.value,
                "index_type": args.index_type,
                "n_items": version.n_items,
                "time_window": version.time_window,
                "department": version.department,
                "active_version": registry.active_version(),
                "elapsed_ms": elapsed_ms,
                "request_id": rid,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return EXIT_OK


def _cmd_versions_delete(args: argparse.Namespace) -> int:
    """``versions delete <name>`` —— 删除版本。"""
    audit = AuditLogger(path=default_log_path())
    registry = IndexRegistry(base_dir=args.index_dir)
    deleted = registry.delete(args.name)
    if not deleted:
        print(f"[error] 版本 {args.name!r} 不存在", file=sys.stderr)
        return EXIT_USAGE
    _audit_or_warn(
        audit,
        event_type="version_delete",
        endpoint="cli/versions/delete",
        user_agent=_user_agent("versions_delete"),
        version_name=args.name,
        active_version=registry.active_version(),
    )
    print(
        json.dumps(
            {
                "deleted": args.name,
                "active_version": registry.active_version(),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return EXIT_OK


# ---------------------------------------------------------------------------
# eval 子命令（外包 scripts/benchmark.py）
# ---------------------------------------------------------------------------


def _cmd_eval(args: argparse.Namespace) -> int:
    """``eval`` 子命令：调用 :mod:`scripts.benchmark` 输出 recall / latency 报告。"""
    # 计算 scripts/benchmark.py 绝对路径
    scripts_dir = Path(__file__).resolve().parent.parent.parent / "scripts"
    benchmark_path = scripts_dir / "benchmark.py"
    if not benchmark_path.exists():
        print(f"[error] benchmark 脚本不存在：{benchmark_path}", file=sys.stderr)
        return EXIT_SUBPROCESS

    cmd = [sys.executable, str(benchmark_path)]
    # 透传剩余参数（仅在 args.eval_args 中存放）
    if args.eval_args:
        cmd.extend(args.eval_args)

    print(f"# invoking: {' '.join(cmd)}")
    proc = subprocess.run(cmd, check=False)
    return proc.returncode if proc.returncode is not None else EXIT_SUBPROCESS


# ---------------------------------------------------------------------------
# serve 子命令（启动 uvicorn）
# ---------------------------------------------------------------------------


def _cmd_serve(args: argparse.Namespace) -> int:
    """``serve`` 子命令：启动 FastAPI 服务（uvicorn）。"""
    host = args.host
    port = args.port
    cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "src.api.app:app",
        "--host",
        host,
        "--port",
        str(port),
    ]
    if args.reload:
        cmd.append("--reload")
    print(f"# invoking: {' '.join(cmd)}")
    proc = subprocess.run(cmd, check=False)
    return proc.returncode if proc.returncode is not None else EXIT_SUBPROCESS


# ---------------------------------------------------------------------------
# export 子命令 —— 从本地 query cache 导出 CSV
# ---------------------------------------------------------------------------


def _cmd_export(args: argparse.Namespace) -> int:
    """``export`` 子命令：从 query cache 读指定 query_id 命中行并写出 CSV。

    与 REST ``GET /search/{query_id}/export?format=csv`` 复用同一份
    :class:`QueryCache`；不调用任何网络端点，便于离线脚本 / 排错使用。
    """
    rid = TraceContext.resolve(getattr(args, "request_id", None))
    with TraceContext.scope(rid):
        return _cmd_export_inner(args)


def _cmd_export_inner(args: argparse.Namespace) -> int:
    """``export`` 子命令实现（由 :func:`_cmd_export` 包装 scope）。"""
    # 延迟 import：避免 search 子命令被 export 的依赖拖慢
    from src.api.query_cache import (
        QueryCache,
        QueryCacheError,
        QueryCacheMissError,
    )

    rid = get_request_id() or ""
    cache_dir = args.cache_dir
    cache = QueryCache(base_dir=cache_dir)
    try:
        cq = cache.get(args.query_id)
    except QueryCacheMissError as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return EXIT_INDEX_MISSING
    except QueryCacheError as exc:
        print(f"[error] query cache 读取失败：{exc}", file=sys.stderr)
        return EXIT_ERROR

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # UTF-8 BOM（utf-8-sig）→ Excel 直接打开不乱码
    with out_path.open("w", encoding="utf-8-sig", newline="") as f:
        # 复用 routes_export.CSV_HEADER 单一真源
        from src.api.routes_export import CSV_HEADER

        writer = csv.DictWriter(f, fieldnames=CSV_HEADER, lineterminator="\n")
        writer.writeheader()
        for h in cq.hits:
            writer.writerow(
                {
                    "rank": h.rank,
                    "patient_id": h.patient_id,
                    "primary_diagnosis": h.primary_diagnosis,
                    "other_diagnoses": h.other_diagnoses,
                    "age": h.age,
                    "gender": h.gender,
                    "discharge_date": h.discharge_date,
                    "distance": f"{h.distance:.6f}",
                    "similarity_pct": f"{h.similarity_pct:.2f}",
                }
            )

    # 终端简报
    audit = AuditLogger(path=default_log_path())
    _audit_or_warn(
        audit,
        event_type="export_csv",
        endpoint="cli/export",
        user_agent=_user_agent("export"),
        query_id=args.query_id,
        index_name=cq.index_name,
        n_results=len(cq.hits),
        out_path=str(out_path),
        request_id=rid,
    )

    print(
        json.dumps(
            {
                "query_id": args.query_id,
                "index_name": cq.index_name,
                "metric": cq.metric,
                "n_results": len(cq.hits),
                "out_path": str(out_path),
                "request_id": rid,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return EXIT_OK


# ---------------------------------------------------------------------------
# argparse 装配
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """构造顶层 argparse。"""
    parser = argparse.ArgumentParser(
        prog="similar-record-search",
        description=(
            "相似病历检索系统 CLI —— 面向医生工作站 / 科研队列的 ANN 检索。"
            "不写回 HIS。"
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # ---- search ----
    p_search = sub.add_parser(
        "search",
        help="加载索引并检索 Top-K 相似病历",
    )
    p_search.add_argument(
        "--name", default="default", help="索引库名（默认 default）"
    )
    p_search.add_argument(
        "--index-dir", default="data/index", help="索引目录（默认 data/index）"
    )
    src_grp = p_search.add_mutually_exclusive_group(required=True)
    src_grp.add_argument(
        "--patient-id",
        help="索引内已有病案号（用作查询；自匹配会自动排除）",
    )
    src_grp.add_argument(
        "--query-file",
        help="特征 JSON 文件（与 SearchRequest 字段一致）",
    )
    p_search.add_argument(
        "--source",
        default="data/sample_records.csv",
        help="当 --patient-id 时使用的源数据（CSV/Parquet，默认 data/sample_records.csv）",
    )
    p_search.add_argument(
        "--k", type=int, default=10, help="Top-K 大小（默认 10）"
    )
    p_search.add_argument(
        "--out-csv",
        help="命中结果写出到 CSV（UTF-8 BOM 兼容 Excel）",
    )
    p_search.add_argument(
        "--request-id",
        default=None,
        help="端到端追踪 ID（缺省自动生成 UUID4）",
    )
    p_search.set_defaults(func=_cmd_search)

    # ---- build ----
    p_build = sub.add_parser(
        "build",
        help="从 CSV/Parquet 重建索引库并落盘",
    )
    p_build.add_argument(
        "--source", required=True, help="CSV 或 Parquet 文件路径"
    )
    p_build.add_argument(
        "--name", default="default", help="索引库名（默认 default）"
    )
    p_build.add_argument(
        "--index-dir", default="data/index", help="索引目录（默认 data/index）"
    )
    p_build.add_argument(
        "--metric",
        default="Euclidean",
        choices=["Euclidean", "Cosine", "Manhattan", "DotProduct"],
        help="距离度量（默认 Euclidean）",
    )
    p_build.add_argument(
        "--index-type",
        default="hnsw",
        choices=["bruteforce", "hnsw"],
        help="索引类型（默认 hnsw）",
    )
    p_build.add_argument(
        "--request-id",
        default=None,
        help="端到端追踪 ID（缺省自动生成 UUID4）",
    )
    p_build.set_defaults(func=_cmd_build)

    # ---- versions ----
    p_versions = sub.add_parser(
        "versions",
        help="多版本索引管理（list / activate / build / delete）",
    )
    vsub = p_versions.add_subparsers(dest="versions_command", required=True)

    # versions list
    p_vlist = vsub.add_parser("list", help="列出所有版本")
    p_vlist.add_argument("--index-dir", default="data/index", help="索引目录")
    p_vlist.set_defaults(func=_cmd_versions_list)

    # versions activate <name>
    p_vactivate = vsub.add_parser(
        "activate", help="切换激活版本", description="切换激活版本"
    )
    p_vactivate.add_argument("name", help="版本名")
    p_vactivate.add_argument("--index-dir", default="data/index", help="索引目录")
    p_vactivate.set_defaults(func=_cmd_versions_activate)

    # versions build <name>
    p_vbuild = vsub.add_parser(
        "build", help="构建新版本", description="构建新版本索引"
    )
    p_vbuild.add_argument("name", help="新版本名")
    p_vbuild.add_argument(
        "--source", required=True, help="CSV 或 Parquet 文件路径"
    )
    p_vbuild.add_argument(
        "--index-dir", default="data/index", help="索引目录"
    )
    p_vbuild.add_argument(
        "--metric",
        default="Euclidean",
        choices=["Euclidean", "Cosine", "Manhattan", "DotProduct"],
        help="距离度量（默认 Euclidean）",
    )
    p_vbuild.add_argument(
        "--index-type",
        default="hnsw",
        choices=["bruteforce", "hnsw"],
        help="索引类型（默认 hnsw）",
    )
    p_vbuild.add_argument(
        "--time-window", default="", help="时间窗口标签（如 2024Q1）"
    )
    p_vbuild.add_argument(
        "--department", default="", help="科室标签（如 cardiology）"
    )
    p_vbuild.add_argument(
        "--request-id",
        default=None,
        help="端到端追踪 ID（缺省自动生成 UUID4）",
    )
    p_vbuild.set_defaults(func=_cmd_versions_build)

    # versions delete <name>
    p_vdelete = vsub.add_parser(
        "delete", help="删除版本", description="删除指定版本"
    )
    p_vdelete.add_argument("name", help="版本名")
    p_vdelete.add_argument("--index-dir", default="data/index", help="索引目录")
    p_vdelete.set_defaults(func=_cmd_versions_delete)

    # ---- eval ----
    p_eval = sub.add_parser(
        "eval",
        help="跑 benchmark（外包 scripts/benchmark.py）",
    )
    p_eval.add_argument(
        "eval_args",
        nargs=argparse.REMAINDER,
        help="透传给 benchmark.py 的参数（如 --n-points 5000）",
    )
    p_eval.set_defaults(func=_cmd_eval)

    # ---- serve ----
    p_serve = sub.add_parser(
        "serve",
        help="启动 FastAPI 服务（uvicorn）",
    )
    p_serve.add_argument("--host", default="0.0.0.0", help="监听地址（默认 0.0.0.0）")
    p_serve.add_argument("--port", type=int, default=8000, help="监听端口（默认 8000）")
    p_serve.add_argument("--reload", action="store_true", help="开发模式自动重载")
    p_serve.set_defaults(func=_cmd_serve)

    # ---- export ----
    p_export = sub.add_parser(
        "export",
        help="从 query cache 导出指定 query_id 的命中行为 CSV",
    )
    p_export.add_argument(
        "--query-id", required=True, help="POST /search 返回的 query_id"
    )
    p_export.add_argument(
        "--out",
        "--out-csv",
        dest="out",
        required=True,
        help="CSV 输出路径（UTF-8 BOM，兼容 Excel）",
    )
    p_export.add_argument(
        "--cache-dir",
        default="data/query_cache",
        help="query cache 目录（默认 data/query_cache）",
    )
    p_export.add_argument(
        "--request-id",
        default=None,
        help="端到端追踪 ID（缺省自动生成 UUID4）",
    )
    p_export.set_defaults(func=_cmd_export)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI 入口。"""
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    return int(args.func(args))


__all__ = [
    "main",
    "build_parser",
    "EXIT_OK",
    "EXIT_ERROR",
    "EXIT_USAGE",
    "EXIT_INDEX_MISSING",
    "EXIT_SUBPROCESS",
]


if __name__ == "__main__":
    sys.exit(main())