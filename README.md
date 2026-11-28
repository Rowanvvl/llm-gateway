# LLM Gateway

一个兼容 OpenAI 接口的大模型网关。业务方只需要把 `base_url` 指向网关，就能统一接入多家模型，
并获得故障自动切换、熔断、限流、缓存、智能路由和可观测性等能力。

## 路线图

- [x] **M1 骨架**：OpenAI 兼容接口、SSE 流式转发、统一错误格式、请求 ID
- [x] **M2 多模型接入**：多上游配置（`models.yaml`）、指数退避重试、故障自动切换（Fallback）、三态熔断器、上游健康观测
- [x] **M3 访问控制**：虚拟 API Key 鉴权、模型白名单、Redis Lua 令牌桶限流（支持内存无缝降级）、Token 配额与 `/v1/me/usage`
- [x] **M4 缓存**：L1 精确缓存（LRU + TTL）+ L2 语义缓存（余弦相似度、可插拔 Embedding、流式缓存回填与 `/health/cache`）
- [x] **M5 智能路由**：`model="auto"` 按复杂度动态分流（simple / medium / complex）、请求头覆盖与 `/health/routing`
- [x] **M6 可观测性**：Prometheus 黄金指标（`/metrics`）、TTFT/延迟直方图、Token 成本账单（`/health/cost`）与 Grafana 看板编排
- [ ] **M7 压测**：Locust 压测与性能报告

## 快速开始

```powershell
# 1. 安装依赖（uv 会自动使用 .python-version 中指定的 Python 3.12.7）
uv sync

# 2. 配置：复制 .env.example 为 .env，填入硅基流动的 API Key
copy .env.example .env

# 3.（可选）启用多上游路由与故障切换：复制 models.example.yaml 为 models.yaml
copy models.example.yaml models.yaml

# 4.（可选）启用 M3 API Key 鉴权、限流与配额
copy keys.example.yaml keys.yaml
# 在 .env 中设置：
#   GATEWAY_AUTH_ENABLED=true
#   GATEWAY_REDIS_URL=redis://127.0.0.1:6379/0  （不填则自动使用单机内存限流器）
# 若使用 Redis，先启动：docker compose up -d redis

# 5. 启动网关
uv run python -m llm_gateway

# 6. 另开一个终端，用 openai SDK 调用网关
uv run python scripts/demo_client.py
```

启动后可以访问：
- 接口文档：http://127.0.0.1:8000/docs
- 上游熔断器状态：http://127.0.0.1:8000/health/upstreams
- 当前 Key 配额查询：`GET /v1/me/usage`（带 `Authorization: Bearer <key>`）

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
├── config.py           # 环境变量 + models.yaml + keys.yaml 配置加载
├── auth.py             # M3：虚拟 API Key 鉴权与模型白名单校验
├── rate_limit.py       # M3：Redis Lua 原子令牌桶限流 + Token 配额（含内存版）
├── schemas.py          # 请求数据结构（兼容 OpenAI 格式）
├── upstream.py         # 单上游客户端：连接池、错误语义映射
├── retry.py            # M2：指数退避 + 随机抖动（Jitter）重试
├── circuit_breaker.py  # M2：三态熔断器（CLOSED / OPEN / HALF_OPEN）
├── router.py           # M2：多上游路由器：模型映射、重试、Fallback 与熔断协同
├── errors.py           # 统一错误类型（OpenAI 错误格式 + 响应头 + 重试/切换标记）
└── routes/chat.py      # /v1/chat/completions、/v1/models、/v1/me/usage
tests/                  # 零网络接口测试 + 熔断器、路由、鉴权限流状态机测试
scripts/                # 演示脚本
```
