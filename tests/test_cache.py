"""M4 两级缓存测试：L1 精确缓存、L2 语义缓存、模型隔离、TTL/LRU、绕过与流式缓存。"""

import httpx
from fastapi.testclient import TestClient
from pydantic import SecretStr

from llm_gateway.cache import Embedder
from llm_gateway.config import ProviderConfig, RoutingConfig, Settings
from llm_gateway.main import create_app


class FakeClock:
    def __init__(self, now: float = 0.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class FixedEmbedder(Embedder):
    """确定性假向量化器：用来精确验证 L2 语义缓存的余弦相似度阈值行为。"""

    def __init__(self, mapping: dict[str, list[float]]) -> None:
        self._mapping = mapping

    async def embed(self, text: str) -> list[float]:
        for key, vec in self._mapping.items():
            if key in text:
                return vec
        return [0.0, 0.0, 1.0]


def _completion(text: str, total_tokens: int = 80) -> dict:
    return {
        "id": "chatcmpl-cache-test",
        "object": "chat.completion",
        "model": "qwen-7b",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
        "usage": {"total_tokens": total_tokens},
    }


def _make_client(
    handler,
    *,
    clock: FakeClock | None = None,
    embedder: Embedder | None = None,
    similarity_threshold: float = 0.90,
    ttl_seconds: float = 3600.0,
    max_entries: int = 100,
    max_temperature: float = 0.7,
) -> TestClient:
    settings = Settings(
        upstream_api_key=SecretStr("sk-upstream"),
        upstream_base_url="https://upstream.test/v1",
        max_retries=0,
        cache_enabled=True,
        cache_semantic_enabled=True,
        cache_similarity_threshold=similarity_threshold,
        cache_ttl_seconds=ttl_seconds,
        cache_max_entries=max_entries,
        cache_max_temperature=max_temperature,
        _env_file=None,
    )
    routing = RoutingConfig(
        providers={
            "default": ProviderConfig(
                name="default",
                base_url="https://upstream.test/v1",
                api_key=SecretStr("sk-upstream"),
            )
        },
        models={},
        default_provider="default",
    )
    app = create_app(
        settings=settings,
        routing=routing,
        embedder=embedder,
        transport=httpx.MockTransport(handler),
        clock=clock or FakeClock(),
    )
    return TestClient(app)


def test_l1_exact_cache_hit_and_stats():
    calls = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=_completion("LLM 网关是统一代理", total_tokens=100))

    body = {"model": "qwen-7b", "messages": [{"role": "user", "content": "什么是 LLM 网关"}]}
    with _make_client(handler) as client:
        r1 = client.post("/v1/chat/completions", json=body)
        r2 = client.post("/v1/chat/completions", json=body)
        stats = client.get("/health/cache").json()["cache"]

    assert calls == 1  # 第二次完全没有打到上游
    assert r1.headers["x-gateway-cache"] == "MISS"
    assert r2.headers["x-gateway-cache"] == "HIT-EXACT"
    assert r2.headers["x-gateway-provider"] == "cache"
    assert r2.json() == r1.json()
    assert stats["exact_hits"] == 1
    assert stats["misses"] == 1
    assert stats["hit_rate"] == 0.5
    assert stats["saved_tokens"] == 100


def test_l2_semantic_cache_hit_and_model_isolation():
    calls = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=_completion(f"回答#{calls}"))

    # 两个相似问法的余弦相似度为 0.995 > 0.90；不相关问法相似度为 0.0
    embedder = FixedEmbedder(
        {
            "什么是熔断器": [1.0, 0.0, 0.0],
            "解释一下熔断机制": [0.995, 0.1, 0.0],
            "今天天气如何": [0.0, 1.0, 0.0],
        }
    )

    with _make_client(handler, embedder=embedder, similarity_threshold=0.90) as client:
        r1 = client.post(
            "/v1/chat/completions",
            json={"model": "qwen-7b", "messages": [{"role": "user", "content": "什么是熔断器"}]},
        )
        # 换一种说法 → L2 语义缓存命中
        r2 = client.post(
            "/v1/chat/completions",
            json={
                "model": "qwen-7b",
                "messages": [{"role": "user", "content": "解释一下熔断机制"}],
            },
        )
        # 相同意思但换了模型 → 模型隔离，不能串缓存
        r3 = client.post(
            "/v1/chat/completions",
            json={
                "model": "deepseek-v3",
                "messages": [{"role": "user", "content": "什么是熔断器"}],
            },
        )
        # 不相关问题 → 未命中
        r4 = client.post(
            "/v1/chat/completions",
            json={"model": "qwen-7b", "messages": [{"role": "user", "content": "今天天气如何"}]},
        )

    assert calls == 3
    assert r1.headers["x-gateway-cache"] == "MISS"
    assert r2.headers["x-gateway-cache"] == "HIT-SEMANTIC"
    assert float(r2.headers["x-gateway-cache-similarity"]) >= 0.99
    assert r2.json()["choices"][0]["message"]["content"] == "回答#1"
    assert r3.headers["x-gateway-cache"] == "MISS"
    assert r4.headers["x-gateway-cache"] == "MISS"


def test_ttl_expiration_and_lru_eviction():
    clock = FakeClock()
    calls = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=_completion(f"v{calls}"))

    embedder = FixedEmbedder({"q1": [1.0, 0.0, 0.0], "q2": [0.0, 1.0, 0.0], "q3": [0.0, 0.0, 1.0]})

    # 容量上限 2，TTL 60 秒
    with _make_client(
        handler, clock=clock, embedder=embedder, ttl_seconds=60.0, max_entries=2
    ) as c:
        q1 = {"model": "m", "messages": [{"role": "user", "content": "q1"}]}
        q2 = {"model": "m", "messages": [{"role": "user", "content": "q2"}]}
        q3 = {"model": "m", "messages": [{"role": "user", "content": "q3"}]}

        c.post("/v1/chat/completions", json=q1)  # 缓存: [q1]
        c.post("/v1/chat/completions", json=q2)  # 缓存: [q1, q2]
        c.post("/v1/chat/completions", json=q1)  # 命中 q1，刷新顺序 → [q2, q1]
        c.post("/v1/chat/completions", json=q3)  # 写入 q3，LRU 淘汰最久未用的 q2 → [q1, q3]

        # q1 还在缓存中，q2 已被淘汰
        assert c.post("/v1/chat/completions", json=q1).headers["x-gateway-cache"] == "HIT-EXACT"
        assert c.post("/v1/chat/completions", json=q2).headers["x-gateway-cache"] == "MISS"

        # 推进 61 秒后全部过期
        clock.advance(61.0)
        assert c.post("/v1/chat/completions", json=q2).headers["x-gateway-cache"] == "MISS"


def test_bypass_on_high_temperature_or_no_cache_header():
    calls = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=_completion(f"r{calls}"))

    base = {"model": "qwen-7b", "messages": [{"role": "user", "content": "写首诗"}]}
    with _make_client(handler, max_temperature=0.7) as client:
        # temperature=1.2 超过阈值 → BYPASS
        r1 = client.post("/v1/chat/completions", json={**base, "temperature": 1.2})
        r2 = client.post("/v1/chat/completions", json={**base, "temperature": 1.2})
        assert r1.headers["x-gateway-cache"] == "BYPASS"
        assert r2.headers["x-gateway-cache"] == "BYPASS"

        # 正常写入缓存后，用 Cache-Control: no-cache 强制绕过
        client.post("/v1/chat/completions", json=base)
        r4 = client.post(
            "/v1/chat/completions",
            json=base,
            headers={"Cache-Control": "no-cache"},
        )
        assert r4.headers["x-gateway-cache"] == "BYPASS"
        assert calls == 4


def test_stream_populates_cache_and_serves_cached_sse():
    calls = 0
    sse = (
        b'data: {"choices":[{"delta":{"content":"\xe4\xbd\xa0"}}]}\n\n'
        b'data: {"choices":[{"delta":{"content":"\xe5\xa5\xbd"}}]}\n\n'
        b"data: [DONE]\n\n"
    )

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse)

    body = {
        "model": "qwen-7b",
        "messages": [{"role": "user", "content": "打个招呼"}],
        "stream": True,
    }
    with _make_client(handler) as client:
        # 第 1 次流式请求：MISS，流结束后自动把“你好”回填进缓存
        with client.stream("POST", "/v1/chat/completions", json=body) as r1:
            assert r1.headers["x-gateway-cache"] == "MISS"
            _ = b"".join(r1.iter_bytes())

        # 第 2 次相同流式请求：直接命中缓存并吐出标准 SSE 流，上游不再调用
        with client.stream("POST", "/v1/chat/completions", json=body) as r2:
            assert r2.status_code == 200
            assert r2.headers["x-gateway-cache"] == "HIT-EXACT"
            assert r2.headers["content-type"].startswith("text/event-stream")
            payload = b"".join(r2.iter_bytes()).decode("utf-8")

    assert calls == 1
    assert "你好" in payload
    assert "data: [DONE]" in payload
