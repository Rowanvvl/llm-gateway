"""M3 访问控制测试：API Key 鉴权、模型白名单、令牌桶限流（RPM）与 Token 配额。"""

import httpx
from fastapi.testclient import TestClient
from pydantic import SecretStr

from llm_gateway.config import ClientKeyConfig, ProviderConfig, RoutingConfig, Settings
from llm_gateway.main import create_app


class FakeClock:
    def __init__(self, now: float = 0.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


CHAT_BODY = {
    "model": "qwen-7b",
    "messages": [{"role": "user", "content": "hi"}],
}


def _completion_with_usage(total_tokens: int) -> dict:
    return {
        "id": "chatcmpl-m3",
        "object": "chat.completion",
        "model": "qwen-7b",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "hello"},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": total_tokens // 2,
            "completion_tokens": total_tokens - total_tokens // 2,
            "total_tokens": total_tokens,
        },
    }


def _make_client(
    *,
    keys: list[ClientKeyConfig],
    handler=None,
    clock: FakeClock | None = None,
    quota_window_seconds: int = 86_400,
) -> TestClient:
    settings = Settings(
        upstream_api_key=SecretStr("sk-upstream"),
        upstream_base_url="https://upstream.test/v1",
        max_retries=0,
        auth_enabled=True,
        quota_window_seconds=quota_window_seconds,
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
    default_handler = handler or (lambda req: httpx.Response(200, json=_completion_with_usage(50)))
    app = create_app(
        settings=settings,
        routing=routing,
        client_keys=keys,
        transport=httpx.MockTransport(default_handler),
        clock=clock or FakeClock(),
    )
    return TestClient(app)


def test_missing_or_invalid_api_key_returns_401():
    keys = [ClientKeyConfig(key=SecretStr("sk-valid"), name="dev")]
    with _make_client(keys=keys) as client:
        # 缺 Authorization 头
        r1 = client.post("/v1/chat/completions", json=CHAT_BODY)
        assert r1.status_code == 401
        assert r1.json()["error"]["type"] == "authentication_error"

        # 错 Key
        r2 = client.post(
            "/v1/chat/completions",
            json=CHAT_BODY,
            headers={"Authorization": "Bearer sk-wrong"},
        )
        assert r2.status_code == 401

        # 正确 Key 通过
        r3 = client.post(
            "/v1/chat/completions",
            json=CHAT_BODY,
            headers={"Authorization": "Bearer sk-valid"},
        )
        assert r3.status_code == 200


def test_model_allowlist_blocks_unauthorized_model_with_403():
    keys = [
        ClientKeyConfig(
            key=SecretStr("sk-limited"),
            name="guest",
            allowed_models=["qwen-7b"],
        )
    ]
    with _make_client(keys=keys) as client:
        # 允许的模型正常通过
        r1 = client.post(
            "/v1/chat/completions",
            json=CHAT_BODY,
            headers={"Authorization": "Bearer sk-limited"},
        )
        assert r1.status_code == 200

        # 不在白名单的模型被 403 拒绝
        r2 = client.post(
            "/v1/chat/completions",
            json={**CHAT_BODY, "model": "expensive-flagship"},
            headers={"Authorization": "Bearer sk-limited"},
        )
        assert r2.status_code == 403
        assert r2.json()["error"]["type"] == "permission_error"


def test_token_bucket_rate_limit_and_refill():
    clock = FakeClock()
    keys = [ClientKeyConfig(key=SecretStr("sk-rpm2"), name="guest", rpm_limit=2)]
    headers = {"Authorization": "Bearer sk-rpm2"}

    with _make_client(keys=keys, clock=clock) as client:
        # 桶容量 2，前两次立即通过
        r1 = client.post("/v1/chat/completions", json=CHAT_BODY, headers=headers)
        r2 = client.post("/v1/chat/completions", json=CHAT_BODY, headers=headers)
        assert r1.status_code == 200
        assert r1.headers["x-ratelimit-limit-requests"] == "2"
        assert r1.headers["x-ratelimit-remaining-requests"] == "1"
        assert r2.status_code == 200
        assert r2.headers["x-ratelimit-remaining-requests"] == "0"

        # 第 3 次桶空了 → 触发 429 + Retry-After
        r3 = client.post("/v1/chat/completions", json=CHAT_BODY, headers=headers)
        assert r3.status_code == 429
        assert r3.json()["error"]["type"] == "rate_limit_error"
        assert int(r3.headers["retry-after"]) >= 1

        # 速率 2 次/分钟 = 每 30 秒补 1 个令牌；推进 30 秒后应重新放行
        clock.advance(30.0)
        r4 = client.post("/v1/chat/completions", json=CHAT_BODY, headers=headers)
        assert r4.status_code == 200


def test_token_quota_enforcement_and_usage_endpoint():
    clock = FakeClock()
    keys = [
        ClientKeyConfig(
            key=SecretStr("sk-quota"),
            name="tester",
            rpm_limit=60,
            token_quota=100,
        )
    ]
    headers = {"Authorization": "Bearer sk-quota"}

    # 每次上游消耗 60 Token；第 1 次剩余 40，第 2 次累计 120（超额），第 3 次进门即被 429 拦住
    with _make_client(
        keys=keys,
        handler=lambda req: httpx.Response(200, json=_completion_with_usage(60)),
        clock=clock,
        quota_window_seconds=3600,
    ) as client:
        r1 = client.post("/v1/chat/completions", json=CHAT_BODY, headers=headers)
        assert r1.status_code == 200
        assert r1.headers["x-ratelimit-remaining-tokens"] == "40"

        r2 = client.post("/v1/chat/completions", json=CHAT_BODY, headers=headers)
        assert r2.status_code == 200
        assert r2.headers["x-ratelimit-remaining-tokens"] == "0"

        # 查询 /v1/me/usage 能看到已用 120、剩余 0
        usage = client.get("/v1/me/usage", headers=headers).json()
        assert usage["token_quota"]["used"] == 120
        assert usage["token_quota"]["remaining"] == 0

        # 第 3 次请求在进门时即被配额拦截
        r3 = client.post("/v1/chat/completions", json=CHAT_BODY, headers=headers)
        assert r3.status_code == 429
        assert r3.json()["error"]["type"] == "insufficient_quota"

        # 过了一个配额窗口（3600s）后自动清零恢复
        clock.advance(3600.0)
        r4 = client.post("/v1/chat/completions", json=CHAT_BODY, headers=headers)
        assert r4.status_code == 200


def test_stream_records_reported_usage_tokens():
    usage_chunk = (
        b'data: {"choices":[],"usage":'
        b'{"prompt_tokens":10,"completion_tokens":25,"total_tokens":35}}\n\n'
    )
    sse = (
        b'data: {"choices":[{"delta":{"content":"hello"}}]}\n\n' + usage_chunk + b"data: [DONE]\n\n"
    )
    keys = [
        ClientKeyConfig(key=SecretStr("sk-stream"), name="streamer", rpm_limit=60, token_quota=100)
    ]
    headers = {"Authorization": "Bearer sk-stream"}

    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse)

    with _make_client(keys=keys, handler=handler) as client:
        with client.stream(
            "POST",
            "/v1/chat/completions",
            json={**CHAT_BODY, "stream": True},
            headers=headers,
        ) as resp:
            assert resp.status_code == 200
            _ = b"".join(resp.iter_bytes())

        usage = client.get("/v1/me/usage", headers=headers).json()
        assert usage["token_quota"]["used"] == 35
        assert usage["token_quota"]["remaining"] == 65


def test_redis_rate_limiter_lua_and_fail_open():
    """验证 RedisRateLimiter 正常调用 Lua 脚本与 Redis 断连时的 Fail-Open 降级放行。"""
    import asyncio

    from redis.exceptions import ConnectionError as RedisConnectionError

    from llm_gateway.rate_limit import RedisRateLimiter

    limiter = RedisRateLimiter("redis://127.0.0.1:6379/0", quota_window_seconds=3600)

    async def fake_bucket_ok(*, keys, args):
        assert keys == ["llm_gw:rl:k1"]
        return [1, 9, "0"]

    async def fake_bucket_denied(*, keys, args):
        return [0, 0, "12.5"]

    async def fake_bucket_error(*, keys, args):
        raise RedisConnectionError("redis down")

    async def fake_quota_add(*, keys, args):
        assert keys == ["llm_gw:quota:k1"]
        assert args == [42, 3600]
        return 42

    async def run_checks() -> None:
        limiter._bucket_script = fake_bucket_ok
        d1 = await limiter.consume_request("k1", rpm_limit=10)
        assert d1.allowed is True
        assert d1.remaining == 9

        limiter._bucket_script = fake_bucket_denied
        d2 = await limiter.consume_request("k1", rpm_limit=10)
        assert d2.allowed is False
        assert d2.reset_after_seconds == 12.5

        # Redis 故障时必须 Fail-Open 放行，不能拖垮网关
        limiter._bucket_script = fake_bucket_error
        d3 = await limiter.consume_request("k1", rpm_limit=10)
        assert d3.allowed is True

        limiter._quota_script = fake_quota_add
        q = await limiter.record_tokens("k1", tokens=42, token_quota=100)
        assert q.used == 42
        assert q.remaining == 58

    asyncio.run(run_checks())
