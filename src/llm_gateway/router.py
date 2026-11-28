"""多上游路由器：模型映射、重试、故障自动切换（Fallback）与熔断器协同。

一次请求的调度流程：
1. 根据请求的 model 查找候选目标列表（主目标 → 备用目标 1 → 备用目标 2 ...）；
2. 依次尝试每个目标：
   a. 询问该 provider 的熔断器：若处于 OPEN 态，直接跳过（零等待切下一个）；
   b. 将 payload 中的 model 替换为该目标对应的上游真实模型名；
   c. 按 RetryPolicy 执行带指数退避的重试；
   d. 成功：通知熔断器 record_success()，返回结果和命中元信息；
   e. 失败：若属于上游故障则 record_failure()；不可 Fallback（如 400）则直接抛出，
      否则记录原因并切到下一个候选目标；
3. 如果所有候选目标都不可用，抛出汇总错误。
"""

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, TypeVar

import httpx

from llm_gateway.circuit_breaker import CircuitBreaker
from llm_gateway.config import ModelTarget, RoutingConfig, Settings
from llm_gateway.errors import GatewayError
from llm_gateway.retry import RetryPolicy, execute_with_retry
from llm_gateway.upstream import ProviderClient

logger = logging.getLogger("llm_gateway.router")

T = TypeVar("T")


@dataclass(frozen=True)
class DispatchResult:
    """一次路由调度的成功结果与观测元信息。"""

    value: Any
    provider: str
    model: str
    fallback_used: bool
    attempts: int


class ModelRouter:
    def __init__(
        self,
        routing: RoutingConfig,
        settings: Settings,
        *,
        transports: dict[str, httpx.AsyncBaseTransport] | None = None,
        default_transport: httpx.AsyncBaseTransport | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._routing = routing
        self._settings = settings
        self._transports = transports or {}
        self._default_transport = default_transport
        self._clock = clock
        self._retry_policy = RetryPolicy(
            max_retries=settings.max_retries,
            base_delay=settings.retry_base_delay,
            max_delay=settings.retry_max_delay,
        )
        self._sleep = sleep

        self._clients: dict[str, ProviderClient] = {}
        self._breakers: dict[str, CircuitBreaker] = {}
        for name, cfg in routing.providers.items():
            transport = self._transports.get(name, default_transport)
            self._clients[name] = ProviderClient(cfg, transport=transport)
            self._breakers[name] = CircuitBreaker(
                name,
                failure_threshold=settings.cb_failure_threshold,
                recovery_timeout=settings.cb_recovery_timeout,
                half_open_max_calls=settings.cb_half_open_max_calls,
                clock=clock,
            )

    def resolve_targets(self, requested_model: str) -> list[ModelTarget]:
        """将客户端请求的逻辑模型名解析为有序的候选上游列表。"""
        if requested_model in self._routing.models:
            return list(self._routing.models[requested_model])

        if self._routing.default_provider and self._routing.default_provider in self._clients:
            return [ModelTarget(provider=self._routing.default_provider, model=requested_model)]

        raise GatewayError(
            400,
            f"未找到模型 '{requested_model}' 对应的上游配置",
            "invalid_request_error",
        )

    async def chat_completion(self, payload: dict) -> DispatchResult:
        """非流式请求调度（支持重试 + Fallback + 熔断）。"""
        return await self._dispatch(
            payload,
            invoke=lambda client, body: client.chat_completion(body),
        )

    async def open_chat_stream(self, payload: dict) -> DispatchResult:
        """流式请求调度：开流前支持重试 + Fallback + 熔断；一旦开流（200 发出）后不再切换。"""
        return await self._dispatch(
            payload,
            invoke=lambda client, body: client.open_chat_stream(body),
        )

    async def _dispatch(
        self,
        payload: dict,
        *,
        invoke: Callable[[ProviderClient, dict], Awaitable[T]],
    ) -> DispatchResult:
        requested_model = str(payload["model"])
        targets = self.resolve_targets(requested_model)

        last_error: GatewayError | None = None
        skipped_by_cb: list[str] = []
        total_attempts = 0

        for idx, target in enumerate(targets):
            client = self._clients[target.provider]
            breaker = self._breakers[target.provider]

            if not breaker.allow_request():
                skipped_by_cb.append(target.provider)
                logger.warning(
                    "跳过已熔断上游 provider=%s model=%s",
                    target.provider,
                    target.model,
                )
                continue

            # 构造发给该上游的请求体（把逻辑模型名替换成该上游实际的模型名）
            target_payload = {**payload, "model": target.model}
            label = f"{target.provider}/{target.model}"

            try:
                value, attempts = await execute_with_retry(
                    lambda c=client, b=target_payload: invoke(c, b),
                    self._retry_policy,
                    label=label,
                    sleep=self._sleep,
                )
                total_attempts += attempts
                breaker.record_success()
                if idx > 0 or skipped_by_cb:
                    logger.info(
                        "故障切换成功 requested=%s -> provider=%s model=%s total_attempts=%d",
                        requested_model,
                        target.provider,
                        target.model,
                        total_attempts,
                    )
                return DispatchResult(
                    value=value,
                    provider=target.provider,
                    model=target.model,
                    fallback_used=(idx > 0),
                    attempts=total_attempts,
                )
            except GatewayError as exc:
                total_attempts += 1
                if exc.counts_for_circuit_breaker:
                    breaker.record_failure()
                if not exc.fallbackable:
                    raise
                last_error = exc
                logger.warning(
                    "上游调用失败，尝试切换下一个候选 target=%s 原因=%s",
                    label,
                    exc.error_type,
                )

        if last_error is not None:
            raise last_error

        raise GatewayError(
            503,
            f"模型 '{requested_model}' 的所有候选上游均处于熔断状态：{', '.join(skipped_by_cb)}",
            "service_unavailable",
        )

    async def list_models(self) -> dict:
        """如果配置了逻辑模型映射，返回已配置的模型列表；否则代理默认上游的 /v1/models。"""
        if self._routing.models:
            return {
                "object": "list",
                "data": [
                    {
                        "id": alias,
                        "object": "model",
                        "owned_by": "llm-gateway",
                        "targets": [{"provider": t.provider, "model": t.model} for t in targets],
                    }
                    for alias, targets in self._routing.models.items()
                ],
            }

        default_name = self._routing.default_provider
        if not default_name or default_name not in self._clients:
            return {"object": "list", "data": []}
        return await self._clients[default_name].list_models()

    def upstream_health(self) -> dict[str, dict]:
        """返回每个上游的连接地址与熔断器状态快照。"""
        return {
            name: {
                "base_url": client.base_url,
                "circuit_breaker": self._breakers[name].snapshot(),
            }
            for name, client in self._clients.items()
        }

    async def upsert_provider(self, cfg: Any) -> None:
        """热更新或新增一个上游客户端（无需重启网关）。"""
        old = self._clients.get(cfg.name)
        transport = self._transports.get(cfg.name, self._default_transport)
        self._clients[cfg.name] = ProviderClient(cfg, transport=transport)
        self._routing.providers[cfg.name] = cfg
        if cfg.name not in self._breakers:
            self._breakers[cfg.name] = CircuitBreaker(
                cfg.name,
                failure_threshold=self._settings.cb_failure_threshold,
                recovery_timeout=self._settings.cb_recovery_timeout,
                half_open_max_calls=self._settings.cb_half_open_max_calls,
                clock=self._clock,
            )
        if not self._routing.default_provider:
            self._routing.default_provider = cfg.name
        if old is not None:
            await old.aclose()

    async def remove_provider(self, name: str) -> bool:
        """热下线一个上游客户端。"""
        client = self._clients.pop(name, None)
        self._breakers.pop(name, None)
        self._routing.providers.pop(name, None)
        if self._routing.default_provider == name:
            self._routing.default_provider = next(iter(self._clients), None)
        if client is not None:
            await client.aclose()
            return True
        return False

    def reset_breaker(self, name: str) -> bool:
        """手动复位指定上游的熔断器。"""
        breaker = self._breakers.get(name)
        if breaker is None:
            return False
        breaker.record_success()
        return True

    def set_model_route(self, alias: str, targets: list[ModelTarget]) -> None:
        self._routing.models[alias] = list(targets)

    def delete_model_route(self, alias: str) -> bool:
        return self._routing.models.pop(alias, None) is not None

    def list_model_routes(self) -> dict[str, list[dict[str, str]]]:
        return {
            alias: [{"provider": t.provider, "model": t.model} for t in targets]
            for alias, targets in self._routing.models.items()
        }

    async def aclose(self) -> None:
        await asyncio.gather(*(client.aclose() for client in self._clients.values()))
