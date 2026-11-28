"""可观测性：Prometheus 黄金指标与 Token 成本核算引擎（M6）。

设计要点：
1. 每个 GatewayMetrics 实例使用独立的 CollectorRegistry，避免多实例测试时全局注册表冲突；
2. 覆盖 LLM 网关核心黄金指标：QPS、状态码、总延迟、首字延迟（TTFT）、并发数、缓存命中、
   智能路由分流比例、Prompt/Completion Token 数与实时成本；
3. 同时提供 /health/cost JSON 成本账单，不启动 Grafana 也能直接查看费用明细。
"""

from dataclasses import dataclass
from typing import Any

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

# 常见模型参考单价（美元 / 百万 Token，仅作成本估算；未命中时使用默认单价）
DEFAULT_MODEL_PRICING: dict[str, tuple[float, float]] = {
    # (input_per_1m_usd, output_per_1m_usd)
    "Qwen/Qwen2.5-7B-Instruct": (0.05, 0.10),
    "THUDM/glm-4-9b-chat": (0.05, 0.10),
    "deepseek-ai/DeepSeek-V3": (0.27, 1.10),
    "deepseek-ai/DeepSeek-R1": (0.55, 2.19),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
}
FALLBACK_PRICING: tuple[float, float] = (0.10, 0.20)


@dataclass
class _ModelCostBucket:
    requests: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0


class GatewayMetrics:
    """统一管理 Prometheus 指标注册表与内存成本账单。"""

    def __init__(
        self,
        *,
        pricing: dict[str, tuple[float, float]] | None = None,
    ) -> None:
        self.registry = CollectorRegistry()
        self._pricing = {**DEFAULT_MODEL_PRICING, **(pricing or {})}
        self._cost_by_model: dict[str, _ModelCostBucket] = {}
        self._total_requests = 0
        self._total_prompt_tokens = 0
        self._total_completion_tokens = 0
        self._total_cost_usd = 0.0

        self.requests_total = Counter(
            "llm_gateway_requests_total",
            "LLM 网关处理的聊天请求总数",
            ["provider", "model", "status_code", "cache_status", "fallback"],
            registry=self.registry,
        )
        self.request_duration = Histogram(
            "llm_gateway_request_duration_seconds",
            "LLM 网关请求总耗时（秒）",
            ["provider", "model", "stream"],
            buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0),
            registry=self.registry,
        )
        self.ttft_seconds = Histogram(
            "llm_gateway_ttft_seconds",
            "流式请求首字延迟 TTFT（秒）",
            ["provider", "model"],
            buckets=(0.02, 0.05, 0.1, 0.2, 0.4, 0.8, 1.5, 3.0, 6.0, 15.0),
            registry=self.registry,
        )
        self.tokens_total = Counter(
            "llm_gateway_tokens_total",
            "累计消耗的 Token 总数",
            ["provider", "model", "token_type"],
            registry=self.registry,
        )
        self.cost_usd_total = Counter(
            "llm_gateway_cost_usd_total",
            "累计估算的模型调用成本（美元）",
            ["provider", "model"],
            registry=self.registry,
        )
        self.cache_events_total = Counter(
            "llm_gateway_cache_events_total",
            "缓存查询结果计数",
            ["status"],
            registry=self.registry,
        )
        self.route_decisions_total = Counter(
            "llm_gateway_route_decisions_total",
            "智能路由各档位分流计数",
            ["tier"],
            registry=self.registry,
        )
        self.in_flight = Gauge(
            "llm_gateway_in_flight_requests",
            "当前正在处理的并发请求数（含流式长连接）",
            registry=self.registry,
        )

    def estimate_cost(self, model: str, prompt_tokens: int, completion_tokens: int) -> float:
        in_price, out_price = self._pricing.get(model, FALLBACK_PRICING)
        return (prompt_tokens * in_price + completion_tokens * out_price) / 1_000_000.0

    def record_cache_event(self, status: str) -> None:
        if status and status != "DISABLED":
            self.cache_events_total.labels(status=status).inc()

    def record_route_tier(self, tier: str | None) -> None:
        if tier:
            self.route_decisions_total.labels(tier=tier).inc()

    def record_completion(
        self,
        *,
        provider: str,
        model: str,
        status_code: int,
        cache_status: str,
        fallback: bool,
        stream: bool,
        duration_seconds: float,
        ttft_seconds: float | None = None,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
    ) -> None:
        self.requests_total.labels(
            provider=provider,
            model=model,
            status_code=str(status_code),
            cache_status=cache_status,
            fallback="true" if fallback else "false",
        ).inc()

        self.request_duration.labels(
            provider=provider,
            model=model,
            stream="true" if stream else "false",
        ).observe(max(0.0, duration_seconds))

        if ttft_seconds is not None and ttft_seconds >= 0:
            self.ttft_seconds.labels(provider=provider, model=model).observe(ttft_seconds)

        # 缓存命中不产生上游模型费用
        is_cache_hit = provider == "cache"
        self._total_requests += 1
        bucket = self._cost_by_model.setdefault(model, _ModelCostBucket())
        bucket.requests += 1

        if not is_cache_hit and (prompt_tokens > 0 or completion_tokens > 0):
            if prompt_tokens > 0:
                self.tokens_total.labels(provider=provider, model=model, token_type="prompt").inc(
                    prompt_tokens
                )
            if completion_tokens > 0:
                self.tokens_total.labels(
                    provider=provider, model=model, token_type="completion"
                ).inc(completion_tokens)

            cost = self.estimate_cost(model, prompt_tokens, completion_tokens)
            if cost > 0:
                self.cost_usd_total.labels(provider=provider, model=model).inc(cost)

            self._total_prompt_tokens += prompt_tokens
            self._total_completion_tokens += completion_tokens
            self._total_cost_usd += cost

            bucket.prompt_tokens += prompt_tokens
            bucket.completion_tokens += completion_tokens
            bucket.cost_usd += cost

    def cost_summary(self) -> dict[str, Any]:
        """返回实时 Token 与成本汇总账单（用于 /health/cost）。"""
        return {
            "total_requests": self._total_requests,
            "total_prompt_tokens": self._total_prompt_tokens,
            "total_completion_tokens": self._total_completion_tokens,
            "total_tokens": self._total_prompt_tokens + self._total_completion_tokens,
            "total_cost_usd": round(self._total_cost_usd, 6),
            "by_model": {
                model: {
                    "requests": b.requests,
                    "prompt_tokens": b.prompt_tokens,
                    "completion_tokens": b.completion_tokens,
                    "cost_usd": round(b.cost_usd, 6),
                }
                for model, b in self._cost_by_model.items()
            },
        }

    def render_prometheus(self) -> tuple[bytes, str]:
        return generate_latest(self.registry), CONTENT_TYPE_LATEST
