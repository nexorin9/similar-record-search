"""docker-compose.yml / Dockerfile / .dockerignore 结构化校验。

不强求 docker daemon 在线 —— 通过 ``yaml.safe_load`` + 字符串扫描解析
``docker-compose.yml``、``Dockerfile``、``.dockerignore``，断言：

- docker-compose 含目标服务 / 端口映射 / 卷挂载 / 健康检查
- Dockerfile 暴露 8000 / CMD 指向 uvicorn / 非 root / 多阶段构建
- .dockerignore 排除 .git / tests / __pycache__ / logs / .env
- 整体可由编排层（CI）静态校验（无需 docker CLI）
"""

from __future__ import annotations

import os
import re
import unittest
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
COMPOSE_PATH = PROJECT_ROOT / "docker-compose.yml"
DOCKERFILE_PATH = PROJECT_ROOT / "Dockerfile"
DOCKERIGNORE_PATH = PROJECT_ROOT / ".dockerignore"


def _read(path: Path) -> str:
    """惰性读文件 —— 单测时只读取存在的产物。"""
    assert path.exists(), f"missing file: {path}"
    return path.read_text(encoding="utf-8")


def _parse_compose() -> dict:
    """解析 docker-compose.yml；非空且是 dict。"""
    raw = _read(COMPOSE_PATH)
    parsed = yaml.safe_load(raw)
    assert isinstance(parsed, dict), "compose must be a mapping at top level"
    return parsed


class TestDockerCompose(unittest.TestCase):
    """Compose / Dockerfile / .dockerignore 的结构性校验。"""

    # ---- docker-compose.yml -----------------------------------------------------

    def test_compose_services_exist(self) -> None:
        compose = _parse_compose()
        self.assertIn("services", compose, "compose 必须包含 services 节")
        services = compose["services"]
        self.assertIsInstance(services, dict)
        # 至少含一个 similar-record-search 服务
        names = list(services.keys())
        self.assertTrue(
            any("similar-record-search" in n for n in names),
            f"compose 必须包含 similar-record-search 服务；当前: {names}",
        )

    def test_compose_service_port_mapping(self) -> None:
        compose = _parse_compose()
        services = compose["services"]
        srs = services.get("similar-record-search")
        self.assertIsNotNone(srs, "缺少 similar-record-search 服务")
        ports = srs.get("ports")
        self.assertIsInstance(ports, list)
        # 必须含 8000:8000 映射（字符串或整数均可）
        joined = " ".join(str(p) for p in ports)
        self.assertIn("8000", joined, f"缺少 8000 端口映射；当前 ports={ports}")

    def test_compose_service_volume_mounts(self) -> None:
        compose = _parse_compose()
        services = compose["services"]
        srs = services["similar-record-search"]
        volumes = srs.get("volumes")
        self.assertIsInstance(volumes, list)
        joined = " ".join(str(v) for v in volumes)
        # data/ 与 logs/ 持久化卷挂载
        self.assertIn("./data", joined, "缺少 ./data 卷挂载")
        self.assertIn("./logs", joined, "缺少 ./logs 卷挂载")

    def test_compose_service_healthcheck(self) -> None:
        compose = _parse_compose()
        services = compose["services"]
        srs = services["similar-record-search"]
        hc = srs.get("healthcheck")
        self.assertIsInstance(hc, dict, "缺少 healthcheck 字段")
        # test 必须含 /healthz 路径
        test = hc.get("test")
        joined = " ".join(str(x) for x in test) if isinstance(test, list) else str(test)
        self.assertIn("/healthz", joined, "healthcheck 必须命中 /healthz")

    def test_compose_service_image_and_build(self) -> None:
        compose = _parse_compose()
        srs = compose["services"]["similar-record-search"]
        # 必须有 image 或 build（或两者）
        self.assertTrue(
            srs.get("image") or srs.get("build"),
            "服务必须声明 image 或 build",
        )
        # image / container_name 不出现敏感凭据占位符
        for k in ("image", "container_name"):
            v = str(srs.get(k, ""))
            self.assertNotIn("${", v, f"{k} 出现未填变量占位符")

    def test_compose_environment_contains_srs_vars(self) -> None:
        compose = _parse_compose()
        env = compose["services"]["similar-record-search"].get("environment", {})
        keys = set(env.keys()) if isinstance(env, dict) else set()
        # 至少声明 SRS_INDEX_DIR（部署时显式覆盖默认）
        self.assertIn("SRS_INDEX_DIR", keys, "environment 必须含 SRS_INDEX_DIR")

    # ---- Dockerfile --------------------------------------------------------------

    def test_dockerfile_exposes_8000(self) -> None:
        df = _read(DOCKERFILE_PATH)
        # EXPOSE 行（不区分大小写）
        self.assertRegex(
            df, r"(?im)^\s*EXPOSE\s+8000\b",
            "Dockerfile 必须 EXPOSE 8000",
        )

    def test_dockerfile_cmd_uvicorn(self) -> None:
        df = _read(DOCKERFILE_PATH)
        # CMD 指向 uvicorn 启动 src.api.app:app
        self.assertRegex(
            df, r"(?im)^\s*CMD\s+\[?[^\n]*uvicorn",
            "Dockerfile CMD 必须调用 uvicorn",
        )
        self.assertIn("src.api.app:app", df, "CMD 必须指向 src.api.app:app")

    def test_dockerfile_multi_stage(self) -> None:
        df = _read(DOCKERFILE_PATH)
        # 多阶段：FROM ... AS builder / runtime
        self.assertRegex(df, r"(?im)^\s*FROM\s+\S+\s+AS\s+builder\b")
        self.assertRegex(df, r"(?im)^\s*FROM\s+\S+\s+AS\s+runtime\b")

    def test_dockerfile_non_root_user(self) -> None:
        df = _read(DOCKERFILE_PATH)
        # USER srs（非 root）—— 字段名不区分大小写
        self.assertRegex(
            df,
            r"(?im)^\s*USER\s+\S+",
            "Dockerfile 必须 USER <non-root>",
        )
        # 不允许 USER root
        for line in df.splitlines():
            stripped = line.strip()
            if re.match(r"(?i)^USER\s+\S+", stripped):
                self.assertNotRegex(
                    stripped, r"(?i)^USER\s+root\b", "禁止 USER root"
                )

    def test_dockerfile_healthcheck(self) -> None:
        df = _read(DOCKERFILE_PATH)
        # HEALTHCHECK 指令 + curl /healthz
        self.assertRegex(df, r"(?im)^\s*HEALTHCHECK\b")
        self.assertIn("/healthz", df, "Dockerfile HEALTHCHECK 必须命中 /healthz")

    def test_dockerfile_pins_python_version(self) -> None:
        df = _read(DOCKERFILE_PATH)
        # 至少一处 FROM python:3.11-slim
        self.assertRegex(
            df,
            r"(?im)^\s*FROM\s+python:3\.11-slim",
            "Dockerfile 基础镜像必须固定 python:3.11-slim",
        )

    # ---- .dockerignore ------------------------------------------------------------

    def test_dockerignore_excludes_runtime_artifacts(self) -> None:
        di = _read(DOCKERIGNORE_PATH)
        excluded = {
            ".git": ".git",
            "tests": "tests",
            "__pycache__": "__pycache__",
            "logs": "logs",
            ".env": ".env",
            "data_index": "data/index",
        }
        for label, pattern in excluded.items():
            self.assertIn(
                pattern,
                di,
                f".dockerignore 必须排除 {label}（pattern={pattern}）",
            )

    def test_dockerignore_excludes_score_json(self) -> None:
        di = _read(DOCKERIGNORE_PATH)
        # score.json 不进入镜像（round 元数据）
        self.assertIn("score.json", di, ".dockerignore 必须排除 score.json")

    def test_dockerignore_keeps_essentials(self) -> None:
        # 镜像必须仍能携带：requirements.txt / Dockerfile / docker-compose.yml /
        # src / README.md / LICENSE / docs / scripts / data（仅顶层，data/index 被排除）
        di = _read(DOCKERIGNORE_PATH)
        # 仅检查"作为一行 pattern"是否出现；忽略注释行
        active_lines = [
            line.strip()
            for line in di.splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        for forbidden in ("requirements.txt", "README.md", "src"):
            self.assertNotIn(
                forbidden,
                active_lines,
                f".dockerignore 误排除 {forbidden}",
            )


class TestDockerArtifactsConsistency(unittest.TestCase):
    """跨文件一致性。"""

    def test_dockerfile_and_compose_reference_same_port(self) -> None:
        compose = _parse_compose()
        srs = compose["services"]["similar-record-search"]
        ports = srs.get("ports", [])
        joined = " ".join(str(p) for p in ports)
        self.assertIn("8000:8000", joined, "compose 必须含 8000:8000 端口映射")
        df = _read(DOCKERFILE_PATH)
        self.assertIn("8000", df, "Dockerfile 与 compose 端口不一致")

    def test_dockerignore_present(self) -> None:
        self.assertTrue(DOCKERIGNORE_PATH.exists(), ".dockerignore 必须存在")


if __name__ == "__main__":
    unittest.main()