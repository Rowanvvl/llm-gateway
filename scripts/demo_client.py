"""用官方 openai SDK 调用网关，验证兼容 OpenAI 接口、流式转发与智能路由。

使用方法：
1. 先启动网关：uv run python -m llm_gateway
2. 另开一个终端运行：uv run python scripts/demo_client.py

可选环境变量：
- DEMO_BASE_URL：默认 http://127.0.0.1:8000/v1
- DEMO_API_KEY：开启 M3 鉴权后填入 keys.yaml 中的虚拟 Key，默认 sk-gw-dev-admin
- DEMO_MODEL：指定模型，默认使用 auto（体验 M5 智能路由）
"""

import os
import time

from openai import OpenAI

BASE_URL = os.getenv("DEMO_BASE_URL", "http://127.0.0.1:8000/v1")
API_KEY = os.getenv("DEMO_API_KEY", "sk-gw-dev-admin")
MODEL = os.getenv("DEMO_MODEL", "auto")

client = OpenAI(base_url=BASE_URL, api_key=API_KEY)


def demo_non_stream() -> None:
    print(f"=== 非流式请求（模型：{MODEL}）===")
    started = time.perf_counter()
    raw = client.chat.completions.with_raw_response.create(
        model=MODEL,
        messages=[{"role": "user", "content": "用一句话介绍你自己"}],
    )
    resp = raw.parse()
    print(resp.choices[0].message.content)
    print(
        f"[耗时 {time.perf_counter() - started:.2f}s | "
        f"provider={raw.headers.get('x-gateway-provider')} | "
        f"model={raw.headers.get('x-gateway-model')} | "
        f"tier={raw.headers.get('x-gateway-route-tier')} | "
        f"cache={raw.headers.get('x-gateway-cache')}]\n"
    )


def demo_stream() -> None:
    print(f"=== 流式请求（模型：{MODEL}）===")
    started = time.perf_counter()
    first_token_at = None
    stream = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": "用三句话解释什么是 LLM 网关"}],
        stream=True,
    )
    for chunk in stream:
        if not chunk.choices:
            continue
        text = chunk.choices[0].delta.content
        if text:
            if first_token_at is None:
                first_token_at = time.perf_counter()
            print(text, end="", flush=True)
    total = time.perf_counter() - started
    ttft = (first_token_at - started) if first_token_at else float("nan")
    print(f"\n[首字延迟 TTFT {ttft:.2f}s，总耗时 {total:.2f}s]")


if __name__ == "__main__":
    demo_non_stream()
    demo_stream()
