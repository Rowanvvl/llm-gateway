"""OpenAI 兼容接口：/v1/chat/completions、/v1/models 与 /v1/me/usage。"""

import json
import logging
import math
import time
from collections.abc import AsyncIterator
from typing import Annotated

import httpx
from fastapi import APIRouter, Depends, Header, Request
from fastapi.responses import JSONResponse, StreamingResponse

from llm_gateway.auth import ClientIdentity, KeyAuthenticator
from llm_gateway.errors import GatewayError, openai_error_body
from llm_gateway.rate_limit import (
    RateLimitDecision,
    RateLimiter,
    TokenQuotaStatus,
    rate_limit_headers,
)
from llm_gateway.router import DispatchResult, ModelRouter
from llm_gateway.schemas import ChatCompletionRequest

logger = logging.getLogger("llm_gateway.chat")

router = APIRouter(prefix="/v1")


def get_router(request: Request) -> ModelRouter:
    return request.app.state.router


def get_authenticator(request: Request) -> KeyAuthenticator:
    return request.app.state.authenticator


def get_rate_limiter(request: Request) -> RateLimiter:
    return request.app.state.rate_limiter


Router = Annotated[ModelRouter, Depends(get_router)]
Authenticator = Annotated[KeyAuthenticator, Depends(get_authenticator)]
Limiter = Annotated[RateLimiter, Depends(get_rate_limiter)]


def get_current_client(
    authenticator: Authenticator,
    authorization: Annotated[str | None, Header()] = None,
) -> ClientIdentity | None:
    return authenticator.authenticate(authorization)


CurrentClient = Annotated[ClientIdentity | None, Depends(get_current_client)]


def _dispatch_headers(
    result: DispatchResult,
    decision: RateLimitDecision | None = None,
    quota: TokenQuotaStatus | None = None,
) -> dict[str, str]:
    """把实际命中的上游、是否降级以及限流/配额状态写进响应头。"""
    return {
        "X-Gateway-Provider": result.provider,
        "X-Gateway-Model": result.model,
        "X-Gateway-Fallback": "true" if result.fallback_used else "false",
        **rate_limit_headers(decision, quota),
    }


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
    client: CurrentClient,
):
    started = time.perf_counter()

    # M3 访问控制：先查模型权限，再查配额与限流
    authenticator.check_model_access(client, body.model)
    decision, quota = await _enforce_limits(client, rate_limiter)

    # exclude_unset=True：只转发客户端真正传了的字段，不额外添加默认值
    payload = body.model_dump(exclude_unset=True)

    if not body.stream:
        result = await model_router.chat_completion(payload)
        if client is not None:
            tokens = _extract_total_tokens(result.value)
            quota = await rate_limiter.record_tokens(client.key_id, tokens, client.token_quota)
        return JSONResponse(result.value, headers=_dispatch_headers(result, decision, quota))

    # 开启计费时，尝试请上游在最后一个 SSE 包中附带真实 usage
    stream_payload = payload
    if client is not None and "stream_options" not in payload:
        stream_payload = {**payload, "stream_options": {"include_usage": True}}

    result = await model_router.open_chat_stream(stream_payload)
    headers = {
        **_dispatch_headers(result, decision, quota),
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


def _sniff_sse_usage(chunk: bytes) -> tuple[int | None, int]:
    """轻量解析 SSE 块：若包含上游返回的 usage 则返回精确值，同时累计输出字符数做兜底估算。"""
    exact_tokens: int | None = None
    delta_chars = 0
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
                delta_chars += len(delta["content"])
    return exact_tokens, delta_chars


async def _relay_sse(
    resp: httpx.Response,
    *,
    started: float,
    provider: str,
    model: str,
    request_id: str,
    client: ClientIdentity | None = None,
    rate_limiter: RateLimiter | None = None,
) -> AsyncIterator[bytes]:
    """把上游的 SSE 数据流原样转发给客户端：收到一块就立刻发一块，不在网关里攒着。"""
    first_chunk_at: float | None = None
    reported_tokens: int | None = None
    output_chars = 0
    try:
        async for chunk in resp.aiter_bytes():
            if first_chunk_at is None:
                first_chunk_at = time.perf_counter()
            if client is not None:
                exact, chars = _sniff_sse_usage(chunk)
                if exact is not None:
                    reported_tokens = exact
                output_chars += chars
            yield chunk
    except httpx.HTTPError as exc:
        # 流已经开始了，状态码 200 早就发出去了，此时不能再 Fallback，只能在流里补一条错误事件
        logger.warning("上游数据流中断（provider=%s request_id=%s）：%r", provider, request_id, exc)
        error = openai_error_body(f"上游数据流中断：{type(exc).__name__}", "upstream_error")
        yield f"data: {json.dumps(error, ensure_ascii=False)}\n\n".encode()
    finally:
        # 无论正常结束、上游出错，还是客户端中途断开，都要关闭上游连接，否则连接会泄漏
        await resp.aclose()
        if client is not None and rate_limiter is not None:
            # 优先使用上游上报的真实 usage，若上游未上报则按输出字符数做保底估算
            tokens = reported_tokens if reported_tokens is not None else max(1, output_chars // 2)
            await rate_limiter.record_tokens(client.key_id, tokens, client.token_quota)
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
