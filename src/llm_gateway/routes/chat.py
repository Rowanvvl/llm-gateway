"""OpenAI 兼容接口：/v1/chat/completions 和 /v1/models。"""

import json
import logging
import time
from collections.abc import AsyncIterator
from typing import Annotated

import httpx
from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse, StreamingResponse

from llm_gateway.errors import openai_error_body
from llm_gateway.router import DispatchResult, ModelRouter
from llm_gateway.schemas import ChatCompletionRequest

logger = logging.getLogger("llm_gateway.chat")

router = APIRouter(prefix="/v1")


def get_router(request: Request) -> ModelRouter:
    return request.app.state.router


# 依赖注入：路由函数声明“我需要一个 ModelRouter”，FastAPI 自动调用 get_router 提供。
Router = Annotated[ModelRouter, Depends(get_router)]


def _dispatch_headers(result: DispatchResult) -> dict[str, str]:
    """把实际命中的上游与是否触发降级写进响应头，方便调用方观测和排查。"""
    return {
        "X-Gateway-Provider": result.provider,
        "X-Gateway-Model": result.model,
        "X-Gateway-Fallback": "true" if result.fallback_used else "false",
    }


@router.post("/chat/completions")
async def chat_completions(body: ChatCompletionRequest, request: Request, model_router: Router):
    started = time.perf_counter()
    # exclude_unset=True：只转发客户端真正传了的字段，不额外添加默认值
    payload = body.model_dump(exclude_unset=True)

    if not body.stream:
        result = await model_router.chat_completion(payload)
        return JSONResponse(result.value, headers=_dispatch_headers(result))

    result = await model_router.open_chat_stream(payload)
    headers = {
        **_dispatch_headers(result),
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
        ),
        media_type="text/event-stream",
        headers=headers,
    )


@router.get("/models")
async def list_models(model_router: Router):
    return await model_router.list_models()


async def _relay_sse(
    resp: httpx.Response,
    *,
    started: float,
    provider: str,
    model: str,
    request_id: str,
) -> AsyncIterator[bytes]:
    """把上游的 SSE 数据流原样转发给客户端：收到一块就立刻发一块，不在网关里攒着。"""
    first_chunk_at: float | None = None
    try:
        async for chunk in resp.aiter_bytes():
            if first_chunk_at is None:
                first_chunk_at = time.perf_counter()
            yield chunk
    except httpx.HTTPError as exc:
        # 流已经开始了，状态码 200 早就发出去了，此时不能再 Fallback，只能在流里补一条错误事件
        logger.warning("上游数据流中断（provider=%s request_id=%s）：%r", provider, request_id, exc)
        error = openai_error_body(f"上游数据流中断：{type(exc).__name__}", "upstream_error")
        yield f"data: {json.dumps(error, ensure_ascii=False)}\n\n".encode()
    finally:
        # 无论正常结束、上游出错，还是客户端中途断开，都要关闭上游连接，否则连接会泄漏
        await resp.aclose()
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
