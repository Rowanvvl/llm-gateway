"""极速本地 Mock 上游服务（用于 M7 网关自身性能与缓存降本压测）。

为什么压测网关要配合本地 Mock 上游？
1. 避免触发外部厂商 429 限流或烧掉真实 API 费用；
2. 把外部网络波动剔除后，才能精确测出网关自身的纯转发开销（QPS、P99 额外延迟）
   以及开启缓存后的延迟下降和成本节省比例。

用法：uv run python benchmarks/mock_upstream.py --port 9001 --delay-ms 0
"""

import argparse
import asyncio
import json

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse


def build_mock_upstream(delay_ms: float = 0.0) -> FastAPI:
    app = FastAPI(title="Mock LLM Upstream")
    delay_sec = max(0.0, delay_ms / 1000.0)

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        body = await request.json()
        model = body.get("model", "mock-model")
        if delay_sec > 0:
            await asyncio.sleep(delay_sec)

        if body.get("stream"):

            async def gen():
                chunks = [
                    {
                        "choices": [
                            {"index": 0, "delta": {"role": "assistant", "content": "Hello "}}
                        ]
                    },
                    {"choices": [{"index": 0, "delta": {"content": "from mock upstream!"}}]},
                    {
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
                    },
                ]
                for item in chunks:
                    yield f"data: {json.dumps(item)}\n\n".encode()
                yield b"data: [DONE]\n\n"

            return StreamingResponse(gen(), media_type="text/event-stream")

        return JSONResponse(
            {
                "id": "chatcmpl-mock",
                "object": "chat.completion",
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Hello from mock upstream!"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
            }
        )

    return app


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9001)
    parser.add_argument("--delay-ms", type=float, default=0.0)
    args = parser.parse_args()
    uvicorn.run(
        build_mock_upstream(args.delay_ms),
        host=args.host,
        port=args.port,
        log_level="warning",
    )


if __name__ == "__main__":
    main()
