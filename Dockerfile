FROM python:3.12-slim

WORKDIR /app

# 安装 uv 用于快速、可复现地安装锁定依赖
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

COPY pyproject.toml uv.lock README.md ./
COPY src ./src

RUN uv sync --frozen --no-dev

# 使用非 root 用户运行，降低容器安全风险
RUN useradd --create-home appuser
USER appuser

ENV GATEWAY_HOST=0.0.0.0
ENV GATEWAY_PORT=8000

EXPOSE 8000

CMD ["uv", "run", "--no-dev", "python", "-m", "llm_gateway"]
