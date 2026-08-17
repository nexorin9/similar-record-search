# syntax=docker/dockerfile:1.7
# ---------------------------------------------------------------------------
# 多阶段构建：先编译无关紧要的"准备阶段"，再组装运行时镜像
# 目标：相似病历检索系统（医生工作站 / 科研队列 ANN 检索）
# 安全：非 root 用户运行；生产环境暴露 8000 端口
# ---------------------------------------------------------------------------

# ---- builder stage：仅用于准备 wheel / 校验依赖 ----
FROM python:3.11-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /build

# 仅安装构建工具；运行时镜像不再需要 gcc / python-dev
RUN apt-get update \
 && apt-get install --no-install-recommends -y build-essential \
 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /build/requirements.txt
RUN pip wheel --no-cache-dir --wheel-dir /wheels -r /build/requirements.txt


# ---- runtime stage：最小化 Python 运行时镜像 ----
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    SRS_INDEX_DIR=data/index \
    SRS_QUERY_CACHE_DIR=data/query_cache \
    SRS_STATIC_DIR=src/web \
    SRS_METRIC=Euclidean \
    SRS_INDEX_TYPE=hnsw

# 创建非 root 用户 + 工作目录
RUN groupadd --system --gid 1001 srs \
 && useradd --system --uid 1001 --gid srs --create-home --shell /bin/bash srs

WORKDIR /app

# 仅安装运行时系统依赖（curl 用于容器健康检查 / 调试）
RUN apt-get update \
 && apt-get install --no-install-recommends -y curl \
 && rm -rf /var/lib/apt/lists/*

# 从 builder 阶段拷贝预编译的 wheel 并安装（无 gcc / 极小层）
COPY --from=builder /wheels /wheels
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --no-index --find-links=/wheels -r /app/requirements.txt \
 && rm -rf /wheels

# 拷贝应用源码（.dockerignore 已排除 .git / tests / __pycache__ / logs / .env）
COPY --chown=srs:srs . /app

# 数据 / 索引目录需可写（运行时产生 query_cache、audit 日志）
RUN mkdir -p /app/data/index /app/data/query_cache /app/logs \
 && chown -R srs:srs /app/data /app/logs

USER srs

EXPOSE 8000

# 健康检查：命中 /healthz，5s 起始间隔，3 次失败标 unhealthy
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD curl -fsS http://127.0.0.1:8000/healthz || exit 1

CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers"]