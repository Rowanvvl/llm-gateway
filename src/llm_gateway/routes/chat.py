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
from llm_gateway.rate_limit import (
    RateLimitDecision,
    RateLimiter,
    TokenQuotaStatus,
    rate_limit_headers,
)
from llm_gateway.router import DispatchResult, ModelRouter
from llm_gateway.schemas import ChatCompletionRequest
from llm_gateway.smart_router import RouteDecision, SmartRouter, route_headers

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


Router = Annotated[ModelRouter, Depends(get_router)]
Authenticator = Annotated[KeyAuthenticator, Depends(get_authenticator)]
Limiter = Annotated[RateLimiter, Depends(get_rate_limiter)]
Cache = Annotated[ResponseCache, Depends(get_cache)]
Smart = Annotated[SmartRouter, Depends(get_smart_router)]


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
    client: CurrentClient,
):
    started = time.perf_counter()

    # exclude_unset=True：只转发客户端真正传了的字段，不额外添加默认值
    payload = body.model_dump(exclude_unset=True)

    # 1. M5 智能路由：当客户端请求 model="auto" 时，按复杂度动态决定目标模型
    route_decision: RouteDecision | None = None
    effective_model = body.model
    if smart_router.should_route(body.model):
        override_tier = request.headers.get("x-gateway-route-tier")
        route_decision = smart_router.route(payload, override_tier=override_tier)
        effective_model = route_decision.selected_model
        payload = {**payload, "model": effective_model}

    # 2. M3 访问控制：按最终将调用的模型查权限，再查配额与限流（防止借 auto 越权调昂贵模型）
    authenticator.check_model_access(client, effective_model)
    decision, quota = await _enforce_limits(client, rate_limiter)

    bypass_header = _should_bypass_cache_from_headers(request)

    # 3. M4 两级缓存查找（L1 精确 → L2 语义）
    lookup = await cache.lookup(payload, bypass_header=bypass_header)
    if lookup.hit and lookup.response is not None:
        hit_headers = {
            "X-Gateway-Provider": "cache",
            "X-Gateway-Model": effective_model,
            "X-Gateway-Fallback": "false",
            **rate_limit_headers(decision, quota),
            **_cache_headers(lookup),
            **route_headers(route_decision),
        }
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
        if client is not None:
            tokens = _extract_total_tokens(result.value)
            quota = await rate_limiter.record_tokens(client.key_id, tokens, client.token_quota)
        return JSONResponse(
            result.value,
            headers=_dispatch_headers(result, decision, quota, lookup, route_decision),
        )

    # 开启计费时，尝试请上游在最后一个 SSE 包中附带真实 usage
    stream_payload = payload
    if client is not None and "stream_options" not in payload:
        stream_payload = {**payload, "stream_options": {"include_usage": True}}

    result = await model_router.open_chat_stream(stream_payload)
    headers = {
        **_dispatch_headers(result, decision, quota, lookup, route_decision),
        "Cache-Control": "no-cache",
        # 告诉 Nginx 等反向代理不要缓冲，否则用户会看到文字“一坨一坨”地蹦出来
        "X-Accel-Buffering": "no",
    }
    return StreamingResponse(
        _relay_sse(
            result.value,
            started=started,
            provider=result.provider,
            model=result.model,
            request_id=request.state.request_id,
            client=client,
            rate_limiter=rate_limiter,
            cache=cache,
            cache_payload=payload,
            bypass_header=bypass_header,
        ),
        media_type="text/event-stream",
        headers=headers,
    )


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


def _extract_total_tokens(data: object) -> int:
    if not isinstance(data, dict):
        return 0
    usage = data.get("usage")
    if not isinstance(usage, dict):
        return 0
    total = usage.get("total_tokens")
    if isinstance(total, int) and total >= 0:
        return total
    prompt = usage.get("prompt_tokens", 0)
    completion = usage.get("completion_tokens", 0)
    if isinstance(prompt, int) and isinstance(completion, int):
        return max(0, prompt + completion)
    return 0


def _sniff_sse_chunk(chunk: bytes) -> tuple[int | None, str]:
    """轻量解析 SSE 块：提取上游上报的 usage（若有）和本块新增的文本内容。"""
    exact_tokens: int | None = None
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
        tokens = _extract_total_tokens(obj)
        if tokens > 0:
            exact_tokens = tokens
        choices = obj.get("choices") if isinstance(obj, dict) else None
        if isinstance(choices, list) and choices:
            delta = choices[0].get("delta") if isinstance(choices[0], dict) else None
            if isinstance(delta, dict) and isinstance(delta.get("content"), str):
                delta_parts.append(delta["content"])
    return exact_tokens, "".join(delta_parts)


async def _relay_sse(
    resp: httpx.Response,
    *,
    started: float,
    provider: str,
    model: str,
    request_id: str,
    client: ClientIdentity | None = None,
    rate_limiter: RateLimiter | None = None,
    cache: ResponseCache | None = None,
    cache_payload: dict[str, Any] | None = None,
    bypass_header: bool = False,
) -> AsyncIterator[bytes]:
    """把上游的 SSE 数据流原样转发给客户端：收到一块就立刻发一块，不在网关里攒着。"""
    first_chunk_at: float | None = None
    reported_tokens: int | None = None
    collected_parts: list[str] = []
    stream_ok = True
    need_sniff = (client is not None) or (cache is not None and cache.enabled)
    try:
        async for chunk in resp.aiter_bytes():
            if first_chunk_at is None:
                first_chunk_at = time.perf_counter()
            if need_sniff:
                exact, delta_text = _sniff_sse_chunk(chunk)
                if exact is not None:
                    reported_tokens = exact
                if delta_text:
                    collected_parts.append(delta_text)
            yield chunk
    except httpx.HTTPError as exc:
        stream_ok = False
        # 流已经开始了，状态码 200 早就发出去了，此时不能再 Fallback，只能在流里补一条错误事件
        logger.warning("上游数据流中断（provider=%s request_id=%s）：%r", provider, request_id, exc)
        error = openai_error_body(f"上游数据流中断：{type(exc).__name__}", "upstream_error")
        yield f"data: {json.dumps(error, ensure_ascii=False)}\n\n".encode()
    finally:
        # 无论正常结束、上游出错，还是客户端中途断开，都要关闭上游连接，否则连接会泄漏
        await resp.aclose()
        full_text = "".join(collected_parts)
        if client is not None and rate_limiter is not None:
            tokens = reported_tokens if reported_tokens is not None else max(1, len(full_text) // 2)
            await rate_limiter.record_tokens(client.key_id, tokens, client.token_quota)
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
            if reported_tokens is not None:
                synthetic_resp["usage"] = {"total_tokens": reported_tokens}
            await cache.store(cache_payload, synthetic_resp, bypass_header=bypass_header)
        total_ms = (time.perf_counter() - started) * 1000
        first_ms = (first_chunk_at - started) * 1000 if first_chunk_at else -1
        logger.info(
            "流式请求结束 provider=%s model=%s 首包延迟=%.0fms 总耗时=%.0fms request_id=%s",
            provider,
            model,
            first_ms,
            total_ms,
            request_id,
        )
