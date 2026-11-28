"""一键自动化压测脚本：测试网关纯转发性能、缓存降本提速效果与流式并发稳定性。

运行方式：
    uv run python benchmarks/run_benchmark.py
"""

import asyncio
import math
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable


@dataclass
class BenchResult:
    name: str
    total_requests: int
    concurrency: int
    succeeded: int
    failed: int
    duration_sec: float
    qps: float
    avg_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    extra: str = ""


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, math.ceil(len(sorted_vals) * pct) - 1))
    return sorted_vals[idx]


async def _wait_ready(url: str, timeout: float = 15.0) -> None:
    deadline = time.perf_counter() + timeout
    async with httpx.AsyncClient() as client:
        while time.perf_counter() < deadline:
            try:
                resp = await client.get(url, timeout=1.0)
                if resp.status_code < 500:
                    return
            except httpx.HTTPError:
                pass
            await asyncio.sleep(0.2)
    raise RuntimeError(f"服务启动超时：{url}")


async def _run_load(
    *,
    name: str,
    gateway_url: str,
    payloads: list[dict],
    concurrency: int,
    stream: bool = False,
) -> BenchResult:
    sem = asyncio.Semaphore(concurrency)
    latencies_ms: list[float] = []
    succeeded = 0
    failed = 0

    limits = httpx.Limits(max_connections=concurrency + 10, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(base_url=gateway_url, limits=limits, timeout=30.0) as client:
        # 预热 5 个请求，消除冷启动抖动
        for _ in range(min(5, len(payloads))):
            await client.post("/v1/chat/completions", json={**payloads[0], "stream": False})

        async def worker(body: dict) -> None:
            nonlocal succeeded, failed
            async with sem:
                t0 = time.perf_counter()
                try:
                    if stream:
                        async with client.stream("POST", "/v1/chat/completions", json=body) as r:
                            if r.status_code == 200:
                                async for _ in r.aiter_bytes():
                                    pass
                                succeeded += 1
                            else:
                                failed += 1
                    else:
                        r = await client.post("/v1/chat/completions", json=body)
                        if r.status_code == 200:
                            succeeded += 1
                        else:
                            failed += 1
                except httpx.HTTPError:
                    failed += 1
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        started = time.perf_counter()
        await asyncio.gather(*(worker(p) for p in payloads))
        duration = time.perf_counter() - started

    latencies_ms.sort()
    avg_ms = sum(latencies_ms) / len(latencies_ms) if latencies_ms else 0.0
    return BenchResult(
        name=name,
        total_requests=len(payloads),
        concurrency=concurrency,
        succeeded=succeeded,
        failed=failed,
        duration_sec=duration,
        qps=len(payloads) / duration if duration > 0 else 0.0,
        avg_ms=avg_ms,
        p50_ms=_percentile(latencies_ms, 0.50),
        p95_ms=_percentile(latencies_ms, 0.95),
        p99_ms=_percentile(latencies_ms, 0.99),
    )


def _start_process(args: list[str], env: dict[str, str]) -> subprocess.Popen:
    return subprocess.Popen(
        args,
        cwd=str(PROJECT_ROOT),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


async def run_all() -> None:
    results: list[BenchResult] = []
    mock_port = 9101
    gw_port = 9102
    base_env = {
        **os.environ,
        "GATEWAY_HOST": "127.0.0.1",
        "GATEWAY_PORT": str(gw_port),
        "GATEWAY_UPSTREAM_BASE_URL": f"http://127.0.0.1:{mock_port}/v1",
        "GATEWAY_UPSTREAM_API_KEY": "sk-bench",
        "GATEWAY_MODELS_CONFIG_PATH": str(PROJECT_ROOT / "__nonexistent_bench__.yaml"),
        "GATEWAY_AUTH_ENABLED": "false",
        "GATEWAY_LOG_LEVEL": "WARNING",
    }

    # --- 场景 A：纯网关转发吞吐与延迟开销（Mock 0ms 延迟，缓存关闭） ---
    mock_proc = _start_process(
        [PYTHON, "benchmarks/mock_upstream.py", "--port", str(mock_port), "--delay-ms", "0"],
        base_env,
    )
    gw_proc = _start_process(
        [PYTHON, "-m", "llm_gateway"],
        {**base_env, "GATEWAY_CACHE_ENABLED": "false"},
    )
    try:
        await _wait_ready(f"http://127.0.0.1:{gw_port}/health")
        payloads_a = [
            {"model": "bench-model", "messages": [{"role": "user", "content": f"q-{i}"}]}
            for i in range(300)
        ]
        results.append(
            await _run_load(
                name="A. 纯转发基线（非流式/无缓存）",
                gateway_url=f"http://127.0.0.1:{gw_port}",
                payloads=payloads_a,
                concurrency=30,
            )
        )

        # --- 场景 C：高并发 SSE 流式转发 ---
        payloads_c = [
            {
                "model": "bench-model",
                "messages": [{"role": "user", "content": f"stream-{i}"}],
                "stream": True,
            }
            for i in range(150)
        ]
        results.append(
            await _run_load(
                name="B. 高并发 SSE 流式转发",
                gateway_url=f"http://127.0.0.1:{gw_port}",
                payloads=payloads_c,
                concurrency=25,
                stream=True,
            )
        )
    finally:
        gw_proc.terminate()
        mock_proc.terminate()
        gw_proc.wait(timeout=5)
        mock_proc.wait(timeout=5)

    # --- 场景 B：模拟真实上游 150ms 延迟 + 60% 重复热点问题，对比无缓存 vs 开启 M4 缓存 ---
    mock_proc2 = _start_process(
        [PYTHON, "benchmarks/mock_upstream.py", "--port", str(mock_port), "--delay-ms", "150"],
        base_env,
    )
    # 100 条请求中 60% 落在 10 个热点问题里，40% 是独立长尾问题
    hot_questions = [f"热门常见业务问题编号 {i}" for i in range(10)]
    payloads_b = [
        {
            "model": "bench-model",
            "messages": [
                {
                    "role": "user",
                    "content": hot_questions[i % 10] if i % 10 < 6 else f"独立长尾问题-{i}",
                }
            ],
        }
        for i in range(100)
    ]

    try:
        # B1: 关闭缓存
        gw_nocache = _start_process(
            [PYTHON, "-m", "llm_gateway"],
            {**base_env, "GATEWAY_CACHE_ENABLED": "false"},
        )
        try:
            await _wait_ready(f"http://127.0.0.1:{gw_port}/health")
            res_nocache = await _run_load(
                name="C1. 上游150ms延迟（关闭缓存）",
                gateway_url=f"http://127.0.0.1:{gw_port}",
                payloads=payloads_b,
                concurrency=20,
            )
            results.append(res_nocache)
        finally:
            gw_nocache.terminate()
            gw_nocache.wait(timeout=5)

        # B2: 开启 M4 两级缓存
        gw_cache = _start_process(
            [PYTHON, "-m", "llm_gateway"],
            {
                **base_env,
                "GATEWAY_CACHE_ENABLED": "true",
                "GATEWAY_CACHE_SEMANTIC_ENABLED": "true",
            },
        )
        try:
            await _wait_ready(f"http://127.0.0.1:{gw_port}/health")
            res_cache = await _run_load(
                name="C2. 上游150ms延迟（开启缓存）",
                gateway_url=f"http://127.0.0.1:{gw_port}",
                payloads=payloads_b,
                concurrency=20,
            )
            async with httpx.AsyncClient() as c:
                stats = (await c.get(f"http://127.0.0.1:{gw_port}/health/cache")).json()["cache"]
            res_cache.extra = (
                f"命中率 {stats['hit_rate'] * 100:.1f}%, 节省 {stats['saved_tokens']} tokens"
            )
            results.append(res_cache)
        finally:
            gw_cache.terminate()
            gw_cache.wait(timeout=5)
    finally:
        mock_proc2.terminate()
        mock_proc2.wait(timeout=5)

    # 输出 Markdown 汇总表
    print(
        "\n| 场景 | 请求数 | 并发 | 成功率 | QPS | Avg(ms) | P50(ms) | P95(ms) | P99(ms) | 备注 |"
    )
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |")
    for r in results:
        ok_rate = f"{r.succeeded / r.total_requests * 100:.1f}%"
        print(
            f"| {r.name} | {r.total_requests} | {r.concurrency} | {ok_rate} | "
            f"{r.qps:.1f} | {r.avg_ms:.1f} | {r.p50_ms:.1f} | {r.p95_ms:.1f} | "
            f"{r.p99_ms:.1f} | {r.extra} |"
        )


if __name__ == "__main__":
    asyncio.run(run_all())
