"""用官方 openai SDK 调用网关，验证网关和 OpenAI 接口兼容。

使用方法：
1. 先启动网关：uv run python -m llm_gateway
2. 另开一个终端运行：uv run python scripts/demo_client.py
   可以用环境变量 DEMO_MODEL 指定模型，默认用硅基流动上的免费模型。
"""

import os
import time

from openai import OpenAI

MODEL = os.getenv("DEMO_MODEL", "Qwen/Qwen2.5-7B-Instruct")

# 只需要把 base_url 指向网关，其余用法和调用 OpenAI 官方接口完全一样。
# M3 之前网关还不校验客户端的 Key，这里随便填一个即可。
client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="placeholder")


def demo_non_stream() -> None:
    print(f"=== 非流式请求（模型：{MODEL}）===")
    started = time.perf_counter()
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": "用一句话介绍你自己"}],
    )
    print(resp.choices[0].message.content)
    print(f"[耗时 {time.perf_counter() - started:.2f}s，用量 {resp.usage}]\n")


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
