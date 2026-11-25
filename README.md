# LLM Gateway

一个兼容 OpenAI 接口的大模型网关。业务方只需要把 `base_url` 指向网关，就能统一接入多家模型，
并获得限流、缓存、智能路由和可观测性等能力。

## 路线图

- [x] **M1 骨架**：OpenAI 兼容接口、SSE 流式转发、统一错误格式、请求 ID
- [ ] **M2 多模型接入**：多上游适配、超时重试、失败自动切换
- [ ] **M3 访问控制**：API Key 鉴权、Redis 令牌桶限流、Token 配额
- [ ] **M4 缓存**：精确缓存 + 语义缓存
- [ ] **M5 智能路由**：按请求难度选择模型
- [ ] **M6 可观测性**：Prometheus + Grafana、链路追踪、成本看板
- [ ] **M7 压测**：Locust 压测与性能报告

## 快速开始

```powershell
# 1. 安装依赖（uv 会自动使用 .python-version 中指定的 Python 3.12.7）
uv sync

# 2. 配置：复制 .env.example 为 .env，填入硅基流动的 API Key
copy .env.example .env

# 3. 启动网关
uv run python -m llm_gateway

# 4. 另开一个终端，用 openai SDK 调用网关
uv run python scripts/demo_client.py
```

启动后访问 http://127.0.0.1:8000/docs 可以查看自动生成的接口文档。

## 开发

```powershell
uv run pytest        # 运行测试
uv run ruff check .  # 代码检查
uv run ruff format . # 代码格式化
```

## 项目结构

```
src/llm_gateway/
├── main.py         # 应用工厂：组装中间件、异常处理、路由
├── config.py       # 配置（从环境变量 / .env 读取）
├── schemas.py      # 请求数据结构（兼容 OpenAI 格式）
├── upstream.py     # 上游客户端：转发请求、翻译上游错误
├── errors.py       # 统一错误类型（OpenAI 错误格式）
└── routes/chat.py  # /v1/chat/completions、/v1/models
tests/              # 用 MockTransport 模拟上游的接口测试
scripts/            # 演示脚本
```
