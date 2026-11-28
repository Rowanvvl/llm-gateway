"""OpenAI 兼容接口：/v1/chat/completions、/v1/models 与 /v1/me/usage。"""

import json
import logging
import math
import time
import uuid
from collections.abc import AsyncIterator
from typing import Annotated, Any

import httpx
from fastapi import APIRouter, Depends, Header, Request
from fastapi.responses import JSONResponse, StreamingResponse

from llm_gateway.auth import ClientIdentity, KeyAuthenticator
from llm_gateway.cache import CacheLookupResult, ResponseCache
from llm_gateway.errors import GatewayError, openai_error_body
from llm_gateway.observability import GatewayMetrics
from llm_gateway.rate_limit import (
    RateLimitDecision,
    RateLimiter,
    TokenQuotaStatus,
    rate_limit_headers,
)
from llm_gateway.router import DispatchResult, ModelRouter
from llm_gateway.schemas import ChatCompletionRequest
from llm_gateway.smart_router import RouteDecision, SmartRouter, route_headers
from llm_gateway.storage import GatewayStore

logger = logging.getLogger("llm_gateway.chat")

router = APIRouter(prefix="/v1")


def get_router(request: Request) -> ModelRouter:
    return request.app.state.router


def get_authenticator(request: Request) -> KeyAuthenticator:
    return request.app.state.authenticator


def get_rate_limiter(request: Request) -> RateLimiter:
    return request.app.state.rate_limiter


def get_cache(request: Request) -> ResponseCache:
    return request.app.state.cache


def get_smart_router(request: Request) -> SmartRouter:
    return request.app.state.smart_router


def get_metrics(request: Request) -> GatewayMetrics:
    return request.app.state.metrics


def get_store(request: Request) -> GatewayStore:
    return request.app.state.store


Router = Annotated[ModelRouter, Depends(get_router)]
Authenticator = Annotated[KeyAuthenticator, Depends(get_authenticator)]
Limiter = Annotated[RateLimiter, Depends(get_rate_limiter)]
Cache = Annotated[ResponseCache, Depends(get_cache)]
Smart = Annotated[SmartRouter, Depends(get_smart_router)]
Metrics = Annotated[GatewayMetrics, Depends(get_metrics)]
Store = Annotated[GatewayStore, Depends(get_store)]


def get_current_client(
    authenticator: Authenticator,
    authorization: Annotated[str | None, Header()] = None,
) -> ClientIdentity | None:
    return authenticator.authenticate(authorization)


CurrentClient = Annotated[ClientIdentity | None, Depends(get_current_client)]


def _cache_headers(lookup: CacheLookupResult) -> dict[str, str]:
    if lookup.status == "DISABLED":
        return {}
    headers = {"X-Gateway-Cache": lookup.status}
    if lookup.similarity is not None:
        headers["X-Gateway-Cache-Similarity"] = f"{lookup.similarity:.4f}"
    return headers


def _dispatch_headers(
    result: DispatchResult,
    decision: RateLimitDecision | None = None,
    quota: TokenQuotaStatus | None = None,
    cache_lookup: CacheLookupResult | None = None,
    route_decision: RouteDecision | None = None,
) -> dict[str, str]:
    """把实际命中的上游、是否降级、限流、缓存与智能路由状态写进响应头。"""
    return {
        "X-Gateway-Provider": result.provider,
        "X-Gateway-Model": result.model,
        "X-Gateway-Fallback": "true" if result.fallback_used else "false",
        **rate_limit_headers(decision, quota),
        **(_cache_headers(cache_lookup) if cache_lookup else {}),
        **route_headers(route_decision),
    }


def _should_bypass_cache_from_headers(request: Request) -> bool:
    cache_control = request.headers.get("cache-control", "").lower()
    gw_cache = request.headers.get("x-gateway-cache", "").lower()
    return "no-cache" in cache_control or gw_cache == "bypass"


async def _enforce_limits(
    client: ClientIdentity | None,
    rate_limiter: RateLimiter,
) -> tuple[RateLimitDecision | None, TokenQuotaStatus | None]:
    """对已鉴权租户执行两道闸门：Token 配额检查 + 令牌桶 RPM 限流。"""
    if client is None:
        return None, None

    quota = await rate_limiter.check_token_quota(client.key_id, client.token_quota)
    if quota.exceeded:
        raise GatewayError(
            429,
            f"当前 API Key（{client.name}）的 Token 配额已用尽（{quota.used}/{quota.limit}）",
            "insufficient_quota",
            headers=rate_limit_headers(None, quota),
        )

    decision = await rate_limiter.consume_request(client.key_id, client.rpm_limit)
    if not decision.allowed:
        retry_after = max(1, math.ceil(decision.reset_after_seconds))
        raise GatewayError(
            429,
            f"请求过于频繁（限制 {client.rpm_limit} 次/分钟），请 {retry_after} 秒后重试",
            "rate_limit_error",
            headers={
                "Retry-After": str(retry_after),
                **rate_limit_headers(decision, quota),
            },
        )
    return decision, quota


@router.post("/chat/completions")
async def chat_completions(
    body: ChatCompletionRequest,
    request: Request,
    model_router: Router,
    authenticator: Authenticator,
    rate_limiter: Limiter,
    cache: Cache,
    smart_router: Smart,
    metrics: Metrics,
    store: Store,
    client: CurrentClient,
):
    started = time.perf_counter()
    metrics.in_flight.inc()
    in_flight_handed_off = False
    effective_model = body.model
    cache_status = "DISABLED"

    try:
        # exclude_unset=True：只转发客户端真正传了的字段，不额外添加默认值
        payload = body.model_dump(exclude_unset=True)

        # 1. M5 智能路由：当客户端请求 model="auto" 时，按复杂度动态决定目标模型
        route_decision: RouteDecision | None = None
        if smart_router.should_route(body.model):
            override_tier = request.headers.get("x-gateway-route-tier")
            route_decision = smart_router.route(payload, override_tier=override_tier)
            effective_model = route_decision.selected_model
            payload = {**payload, "model": effective_model}
            metrics.record_route_tier(route_decision.tier.value)

        # 2. M3 访问控制：按最终将调用的模型查权限，再查配额与限流
        authenticator.check_model_access(client, effective_model)
        decision, quota = await _enforce_limits(client, rate_limiter)

        bypass_header = _should_bypass_cache_from_headers(request)

        # 3. M4 两级缓存查找（L1 精确 → L2 语义）
        lookup = await cache.lookup(payload, bypass_header=bypass_header)
        cache_status = lookup.status
        metrics.record_cache_event(lookup.status)

        if lookup.hit and lookup.response is not None:
            hit_headers = {
                "X-Gateway-Provider": "cache",
                "X-Gateway-Model": effective_model,
                "X-Gateway-Fallback": "false",
                **rate_limit_headers(decision, quota),
                **_cache_headers(lookup),
                **route_headers(route_decision),
            }
            elapsed = time.perf_counter() - started
            metrics.record_completion(
                provider="cache",
                model=effective_model,
                status_code=200,
                cache_status=lookup.status,
                fallback=False,
                stream=body.stream,
                duration_seconds=elapsed,
                ttft_seconds=elapsed if body.stream else None,
            )
            store.record_log(
                request_id=request.state.request_id,
                key_id=client.key_id if client else "",
                key_name=client.name if client else "anonymous",
                provider="cache",
                model=effective_model,
                stream=body.stream,
                status_code=200,
                cache_status=lookup.status,
                route_tier=route_decision.tier.value if route_decision else "",
                fallback_used=False,
                latency_ms=elapsed * 1000,
                prompt_tokens=0,
                completion_tokens=0,
                cost_usd=0.0,
            )
            if not body.stream:
                return JSONResponse(lookup.response, headers=hit_headers)
            return StreamingResponse(
                _cached_sse_stream(lookup.response),
                media_type="text/event-stream",
                headers={
                    **hit_headers,
                    "Cache-Control": "no-cache",
                    "X-Accel-Buffering": "no",
                },
            )

        # 4. 缓存未命中 → 走 M2 路由器请求上游
        if not body.stream:
            result = await model_router.chat_completion(payload)
            await cache.store(payload, result.value, bypass_header=bypass_header)
            prompt_toks, comp_toks, total_toks = _extract_usage_tokens(result.value)
            if client is not None:
                quota = await rate_limiter.record_tokens(
                    client.key_id, total_toks, client.token_quota
                )
            elapsed = time.perf_counter() - started
            metrics.record_completion(
                provider=result.provider,
                model=result.model,
                status_code=200,
                cache_status=lookup.status,
                fallback=result.fallback_used,
                stream=False,
                duration_seconds=elapsed,
                prompt_tokens=prompt_toks,
                completion_tokens=comp_toks,
            )
            store.record_log(
                request_id=request.state.request_id,
                key_id=client.key_id if client else "",
                key_name=client.name if client else "anonymous",
                provider=result.provider,
                model=result.model,
                stream=False,
                status_code=200,
                cache_status=lookup.status,
                route_tier=route_decision.tier.value if route_decision else "",
                fallback_used=result.fallback_used,
                latency_ms=elapsed * 1000,
                prompt_tokens=prompt_toks,
                completion_tokens=comp_toks,
                cost_usd=metrics.estimate_cost(result.model, prompt_toks, comp_toks),
            )
            return JSONResponse(
                result.value,
                headers=_dispatch_headers(result, decision, quota, lookup, route_decision),
            )

        # 按配置决定是否请上游在最后一个 SSE 包中附带真实 usage
        stream_payload = payload
        if request.app.state.settings.inject_stream_usage and "stream_options" not in payload:
            stream_payload = {**payload, "stream_options": {"include_usage": True}}

        result = await model_router.open_chat_stream(stream_payload)
        headers = {
            **_dispatch_headers(result, decision, quota, lookup, route_decision),
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        }
        # in_flight 计数交接给 _relay_sse，在流真正结束时减一
        in_flight_handed_off = True
        return StreamingResponse(
            _relay_sse(
                result.value,
                started=started,
                provider=result.provider,
                model=result.model,
                fallback=result.fallback_used,
                cache_status=lookup.status,
                request_id=request.state.request_id,
                metrics=metrics,
                store=store,
                route_tier=route_decision.tier.value if route_decision else "",
                client=client,
                rate_limiter=rate_limiter,
                cache=cache,
                cache_payload=payload,
                bypass_header=bypass_header,
            ),
            media_type="text/event-stream",
            headers=headers,
        )
    except GatewayError as exc:
        metrics.record_completion(
            provider="gateway",
            model=effective_model,
            status_code=exc.status_code,
            cache_status=cache_status,
            fallback=False,
            stream=body.stream,
            duration_seconds=time.perf_counter() - started,
        )
        raise
    finally:
        if not in_flight_handed_off:
            metrics.in_flight.dec()


@router.get("/models")
async def list_models(model_router: Router, client: CurrentClient):
    _ = client
    return await model_router.list_models()


@router.get("/me/usage")
async def my_usage(client: CurrentClient, rate_limiter: Limiter):
    """查询当前虚拟 API Key 的限流配置与剩余 Token 配额。"""
    if client is None:
        return {"auth_enabled": False, "message": "当前网关未开启 API Key 鉴权"}
    quota = await rate_limiter.check_token_quota(client.key_id, client.token_quota)
    return {
        "auth_enabled": True,
        "key_id": client.key_id,
        "name": client.name,
        "rpm_limit": client.rpm_limit,
        "allowed_models": sorted(client.allowed_models),
        "token_quota": {
            "limit": quota.limit,
            "used": quota.used,
            "remaining": quota.remaining,
        },
    }


async def _cached_sse_stream(cached_response: dict[str, Any]) -> AsyncIterator[bytes]:
    """把缓存的完整回答包装成标准 OpenAI SSE 帧流，让流式客户端也能零延迟命中缓存。"""
    resp_id = cached_response.get("id") or f"chatcmpl-cache-{uuid.uuid4().hex[:12]}"
    model = cached_response.get("model", "")
    choices = cached_response.get("choices") or []
    content = ""
    if choices and isinstance(choices[0], dict):
        msg = choices[0].get("message")
        if isinstance(msg, dict) and isinstance(msg.get("content"), str):
            content = msg["content"]

    first_chunk = {
        "id": resp_id,
        "object": "chat.completion.chunk",
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": {"role": "assistant", "content": content},
                "finish_reason": None,
            }
        ],
    }
    end_chunk = {
        "id": resp_id,
        "object": "chat.completion.chunk",
        "model": model,
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
    }
    yield f"data: {json.dumps(first_chunk, ensure_ascii=False)}\n\n".encode()
    yield f"data: {json.dumps(end_chunk, ensure_ascii=False)}\n\n".encode()
    yield b"data: [DONE]\n\n"


def _extract_usage_tokens(data: object) -> tuple[int, int, int]:
    """从响应字典中提取 (prompt_tokens, completion_tokens, total_tokens)。"""
    if not isinstance(data, dict):
        return 0, 0, 0
    usage = data.get("usage")
    if not isinstance(usage, dict):
        return 0, 0, 0
    prompt = usage.get("prompt_tokens")
    completion = usage.get("completion_tokens")
    total = usage.get("total_tokens")
    p = prompt if isinstance(prompt, int) and prompt > 0 else 0
    c = completion if isinstance(completion, int) and completion > 0 else 0
    t = total if isinstance(total, int) and total > 0 else (p + c)
    if t > 0 and p == 0 and c == 0:
        c = t
    return p, c, t


def _sniff_sse_chunk(chunk: bytes) -> tuple[tuple[int, int, int] | None, str]:
    """轻量解析 SSE 块：提取上游上报的 usage（若有）和本块新增的文本内容。"""
    exact_usage: tuple[int, int, int] | None = None
    delta_parts: list[str] = []
    text = chunk.decode("utf-8", errors="ignore")
    for line in text.splitlines():
        if not line.startswith("data:"):
            continue
        raw = line[5:].strip()
        if not raw or raw == "[DONE]":
            continue
        try:
            obj = json.loads(raw)
        except ValueError:
            continue
        p, c, t = _extract_usage_tokens(obj)
        if t > 0:
            exact_usage = (p, c, t)
        choices = obj.get("choices") if isinstance(obj, dict) else None
        if isinstance(choices, list) and choices:
            delta = choices[0].get("delta") if isinstance(choices[0], dict) else None
            if isinstance(delta, dict) and isinstance(delta.get("content"), str):
                delta_parts.append(delta["content"])
    return exact_usage, "".join(delta_parts)


async def _relay_sse(
    resp: httpx.Response,
    *,
    started: float,
    provider: str,
    model: str,
    fallback: bool,
    cache_status: str,
    request_id: str,
    metrics: GatewayMetrics,
    store: GatewayStore,
    route_tier: str = "",
    client: ClientIdentity | None = None,
    rate_limiter: RateLimiter | None = None,
    cache: ResponseCache | None = None,
    cache_payload: dict[str, Any] | None = None,
    bypass_header: bool = False,
) -> AsyncIterator[bytes]:
    """把上游的 SSE 数据流原样转发给客户端：收到一块就立刻发一块，不在网关里攒着。"""
    first_chunk_at: float | None = None
    reported_usage: tuple[int, int, int] | None = None
    collected_parts: list[str] = []
    stream_ok = True
    try:
        async for chunk in resp.aiter_bytes():
            if first_chunk_at is None:
                first_chunk_at = time.perf_counter()
            usage, delta_text = _sniff_sse_chunk(chunk)
            if usage is not None:
                reported_usage = usage
            if delta_text:
                collected_parts.append(delta_text)
            yield chunk
    except httpx.HTTPError as exc:
        stream_ok = False
        logger.warning("上游数据流中断（provider=%s request_id=%s）：%r", provider, request_id, exc)
        error = openai_error_body(f"上游数据流中断：{type(exc).__name__}", "upstream_error")
        yield f"data: {json.dumps(error, ensure_ascii=False)}\n\n".encode()
    finally:
        await resp.aclose()
        metrics.in_flight.dec()

        full_text = "".join(collected_parts)
        if reported_usage is not None:
            p_toks, c_toks, total_toks = reported_usage
        else:
            p_toks = 0
            c_toks = max(1, len(full_text) // 2) if full_text else 0
            total_toks = c_toks

        if client is not None and rate_limiter is not None:
            await rate_limiter.record_tokens(client.key_id, total_toks, client.token_quota)

        if (
            stream_ok
            and cache is not None
            and cache.enabled
            and cache_payload is not None
            and full_text
        ):
            synthetic_resp: dict[str, Any] = {
                "id": f"chatcmpl-{request_id}",
                "object": "chat.completion",
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": full_text},
                        "finish_reason": "stop",
                    }
                ],
            }
            if total_toks > 0:
                synthetic_resp["usage"] = {
                    "prompt_tokens": p_toks,
                    "completion_tokens": c_toks,
                    "total_tokens": total_toks,
                }
            await cache.store(cache_payload, synthetic_resp, bypass_header=bypass_header)

        total_sec = time.perf_counter() - started
        ttft_sec = (first_chunk_at - started) if first_chunk_at is not None else None
        metrics.record_completion(
            provider=provider,
            model=model,
            status_code=200 if stream_ok else 502,
            cache_status=cache_status,
            fallback=fallback,
            stream=True,
            duration_seconds=total_sec,
            ttft_seconds=ttft_sec,
            prompt_tokens=p_toks,
            completion_tokens=c_toks,
        )
        store.record_log(
            request_id=request_id,
            key_id=client.key_id if client else "",
            key_name=client.name if client else "anonymous",
            provider=provider,
            model=model,
            stream=True,
            status_code=200 if stream_ok else 502,
            cache_status=cache_status,
            route_tier=route_tier,
            fallback_used=fallback,
            latency_ms=total_sec * 1000,
            prompt_tokens=p_toks,
            completion_tokens=c_toks,
            cost_usd=metrics.estimate_cost(model, p_toks, c_toks),
        )
        logger.info(
            "流式请求结束 provider=%s model=%s 首包延迟=%.0fms 总耗时=%.0fms request_id=%s",
            provider,
            model,
            (ttft_sec * 1000) if ttft_sec is not None else -1,
            total_sec * 1000,
            request_id,
        )
