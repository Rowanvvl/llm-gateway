# LLM Gateway

一个兼容 OpenAI 接口的高可用大模型网关（Python + FastAPI + Redis + Prometheus）。
业务方只需要把 `base_url` 指向网关，即可统一接入多家模型服务商，获得**故障自动切换、三态熔断、多租户鉴权与令牌桶限流、两级精确/语义缓存、复杂度智能路由与全链路成本可观测性**。

---

## 系统架构

```mermaid
flowchart LR
    Client["业务应用 / OpenAI SDK"] --> Main["1. 前台层\nmain.py / schemas.py / chat.py"]
    Main --> Smart["M5 智能路由\nsmart_router.py (model=auto)"]
    Smart --> Gate["M3 访问控制层\nauth.py + rate_limit.py (Redis Lua)"]
    Gate --> Cache["M4 两级缓存\ncache.py (L1 Exact + L2 Semantic)"]
    Cache -->|命中直出| Client
    Cache -->|未命中| Router["M2 容灾调度大脑\nrouter.py + retry.py + circuit_breaker.py"]
    Router --> Up1["上游 A: 硅基流动"]
    Router --> Up2["上游 B: DeepSeek / OpenAI"]
    Router --> Up3["上游 C: 本地 Ollama / 自研推理引擎"]
    Main -.->|指标暴露| Obs["M6 可观测性\n/metrics + /health/cost → Prometheus/Grafana"]
```

---

## 里程碑与核心特性

- [x] **M1 骨架**：兼容 OpenAI `/v1/chat/completions` 与 `/v1/models`、零缓冲 SSE 流式转发、连接池复用、`X-Request-ID` 链路标识、统一 OpenAI 错误格式
- [x] **M2 多模型容灾**：`models.yaml` 多上游映射、错误语义三分法（400/401/429/5xx 差异化处理）、指数退避 + Jitter 重试、流式开流前无缝 Fallback、三态熔断器（`CLOSED / OPEN / HALF_OPEN`）
- [x] **M3 访问控制**：虚拟 API Key 常量时间鉴权（SHA-256 脱敏）、租户模型白名单、**Redis Lua 原子令牌桶限流**（含 Fail-Open 容错与单机内存降级）、Token 配额记账与 `/v1/me/usage`
- [x] **M4 两级缓存**：L1 精确缓存（SHA-256 + LRU + TTL）+ L2 语义缓存（按模型隔离、余弦相似度、支持 `BAAI/bge-m3` 等 Embedding API）、流式请求自动回填与 SSE 缓存直出
- [x] **M5 智能路由**：`model="auto"` 按长度、代码/推理特征、多轮深度、工具调用等维度实时打分，自动分流至 `simple / medium / complex` 模型，并联动租户权限白名单
- [x] **M6 可观测性**：独立注册表 Prometheus 黄金指标（`/metrics`：QPS、P95/P99、TTFT、并发数、缓存与路由分布）、按输入/输出单价核算的 `/health/cost` 成本账单、Docker Compose 一键编排 Prometheus + Grafana 看板
- [x] **M7 性能压测**：内置零成本 Mock 上游、一键自动化并发基准测试脚本与 Locust 压测脚本

---

## 实测性能基准（M7）

在单机 Windows（单进程 Uvicorn，Python 3.12.7）下运行 `uv run python benchmarks/run_benchmark.py` 的真实压测数据：

| 场景 | 请求数 | 并发 | 成功率 | QPS | Avg(ms) | P50(ms) | P95(ms) | P99(ms) | 备注 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| A. 纯转发基线（非流式/无缓存） | 300 | 30 | 100.0% | **374.7** | 77.9 | 74.0 | 104.9 | 126.6 | 网关纯转发吞吐 |
| B. 高并发 SSE 流式转发 | 150 | 25 | 100.0% | **255.7** | 94.2 | 89.6 | 132.2 | 155.2 | 长连接零泄漏 |
| C1. 上游 150ms 延迟（关闭缓存） | 100 | 20 | 100.0% | 103.3 | 186.0 | 184.3 | 212.7 | 213.3 | 基准对照 |
| C2. 上游 150ms 延迟（开启缓存） | 100 | 20 | 100.0% | **137.7** | **123.6** | 162.4 | 250.5 | 257.9 | **命中率 47.6%，延迟降 33.5%，节省 7,500 tokens** |

> 真实硅基流动 API（`Qwen/Qwen2.5-7B-Instruct` + `BAAI/bge-m3`）语义缓存实测：
> 首次请求 `MISS` 耗时 **2547ms** → 同义改写提问 `HIT-SEMANTIC`（相似度 **0.9940**）降至 **573ms（4.4× 提速）** → 精确重复提问 `HIT-EXACT` 降至 **22ms（115× 提速）**。

---

## 快速开始

```powershell
# 1. 安装依赖（固定 Python 3.12.7）
uv sync

# 2. 配置上游 API Key（.env 已加入 .gitignore）
copy .env.example .env

# 3.（可选）启用多上游容灾与虚拟 Key 鉴权
copy models.example.yaml models.yaml
copy keys.example.yaml keys.yaml

# 4.（可选）一键启动 Redis + Prometheus + Grafana
docker compose up -d

# 5. 启动网关
uv run python -m llm_gateway

# 6. 另开一个终端运行演示或自动化压测
uv run python scripts/demo_client.py
uv run python benchmarks/run_benchmark.py
```

### 常用观测与管理端点

| 端点 | 用途 |
| :--- | :--- |
| `GET /ui` | 内置可视化管理控制台（零前端构建，直接调用 `/admin/*`） |
| `GET /docs` | Swagger 交互式接口文档（含数据面 `/v1/*` 与控制面 `/admin/*`） |
| `GET /admin/overview` | 管理员总览（需请求头 `X-Admin-Token`，支持动态管渠道/Key/路由/清缓存/看审计日志） |
| `GET /health/upstreams` | 各上游连接地址与熔断器状态（`closed / open / half_open`） |
| `GET /health/cache` | 缓存命中率、L1/L2 命中次数与节省的 Token |
| `GET /health/routing` | 智能路由各档位分流次数与占比 |
| `GET /health/cost` | 累计输入/输出 Token 与按模型核算的成本账单 |
| `GET /v1/me/usage` | 查询当前虚拟 API Key 的 RPM 上限与剩余 Token 配额 |
| `GET /metrics` | Prometheus 标准指标采集端点 |

---

## 开发与测试

```powershell
uv run pytest        # 运行 40 个零网络单元测试（约 1 秒）
uv run ruff check .  # 代码静态检查
uv run ruff format . # 代码格式化
```

## 项目结构

```text
llm-gateway/
├── src/llm_gateway/
│   ├── main.py             # 应用工厂、中间件、全局异常处理、健康与指标端点
│   ├── config.py           # 环境变量 + models.yaml + keys.yaml 配置加载
│   ├── schemas.py          # OpenAI 兼容请求校验与参数原样透传
│   ├── errors.py           # 统一 OpenAI 错误格式与重试/切换语义标记
│   ├── upstream.py         # 单上游客户端（连接池 + 错误翻译）
│   ├── retry.py            # 指数退避 + 随机抖动重试
│   ├── circuit_breaker.py  # 三态熔断器（CLOSED / OPEN / HALF_OPEN）
│   ├── router.py           # 多上游路由与故障自动切换（Fallback）
│   ├── auth.py             # 虚拟 API Key 鉴权与模型白名单
│   ├── rate_limit.py       # Redis Lua 原子令牌桶限流 + Token 配额（含内存版）
│   ├── cache.py            # L1 精确缓存（LRU+TTL）+ L2 语义缓存
│   ├── smart_router.py     # 多维度复杂度智能路由器（model="auto"）
│   ├── observability.py    # Prometheus 黄金指标与 Token 成本核算
│   └── routes/chat.py      # /v1/chat/completions、/v1/models、/v1/me/usage
├── tests/                  # 40 个零网络接口与状态机单元测试
├── benchmarks/             # Mock 上游、自动化压测脚本与 Locust 脚本
├── monitoring/             # Prometheus 采集配置与 Grafana 预置看板
├── docker-compose.yml      # Redis + Prometheus + Grafana 一键编排
└── scripts/demo_client.py  # OpenAI SDK 调用示例
```
