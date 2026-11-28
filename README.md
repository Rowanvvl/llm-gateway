# LLM Gateway

一个兼容 OpenAI 接口的大模型网关。业务方只需要把 `base_url` 指向网关，就能统一接入多家模型，
并获得故障自动切换、熔断、限流、缓存、智能路由和可观测性等能力。

## 路线图

- [x] **M1 骨架**：OpenAI 兼容接口、SSE 流式转发、统一错误格式、请求 ID
- [x] **M2 多模型接入**：多上游配置（`models.yaml`）、指数退避重试、故障自动切换（Fallback）、三态熔断器、上游健康观测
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

# 3.（可选）启用多上游路由与故障切换：复制 models.example.yaml 为 models.yaml
copy models.example.yaml models.yaml

# 4. 启动网关
uv run python -m llm_gateway

# 5. 另开一个终端，用 openai SDK 调用网关
uv run python scripts/demo_client.py
```

启动后可以访问：
- 接口文档：http://127.0.0.1:8000/docs
- 上游熔断器状态：http://127.0.0.1:8000/health/upstreams

## 开发

```powershell
uv run pytest        # 运行测试
uv run ruff check .  # 代码检查
uv run ruff format . # 代码格式化
```

## 项目结构

```
src/llm_gateway/
├── main.py             # 应用工厂：组装中间件、异常处理、路由、健康检查
├── config.py           # 环境变量 + models.yaml 多上游配置加载
├── schemas.py          # 请求数据结构（兼容 OpenAI 格式）
├── upstream.py         # 单上游客户端：连接池、错误语义映射
├── retry.py            # 指数退避 + 随机抖动（Jitter）重试
├── circuit_breaker.py  # 三态熔断器（CLOSED / OPEN / HALF_OPEN）
├── router.py           # 多上游路由器：模型映射、重试、Fallback 与熔断协同
├── errors.py           # 统一错误类型（OpenAI 错误格式 + 重试/切换标记）
└── routes/chat.py      # /v1/chat/completions、/v1/models
tests/                  # 零网络接口测试 + 熔断器与路由状态机测试
scripts/                # 演示脚本
```
