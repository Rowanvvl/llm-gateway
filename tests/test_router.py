"""M2 多上游路由、重试、故障切换（Fallback）与熔断器协同测试。"""

import json

import httpx
from fastapi.testclient import TestClient
from pydantic import SecretStr

from llm_gateway.config import ModelTarget, ProviderConfig, RoutingConfig, Settings
from llm_gateway.main import create_app


class FakeClock:
    def __init__(self, now: float = 0.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


CHAT_BODY = {
    "model": "smart-chat",
    "messages": [{"role": "user", "content": "你好"}],
}


def _ok_completion(model: str, text: str) -> dict:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
    }


def _make_routing() -> RoutingConfig:
    return RoutingConfig(
        providers={
            "primary": ProviderConfig(
                name="primary",
                base_url="https://primary.test/v1",
                api_key=SecretStr("sk-primary"),
            ),
            "backup": ProviderConfig(
                name="backup",
                base_url="https://backup.test/v1",
                api_key=SecretStr("sk-backup"),
            ),
        },
        models={
            "smart-chat": [
                ModelTarget(provider="primary", model="primary-model-v1"),
                ModelTarget(provider="backup", model="backup-model-v1"),
            ]
        },
        default_provider="primary",
    )


def _make_client(
    primary_handler,
    backup_handler,
    *,
    max_retries: int = 1,
    cb_failure_threshold: int = 2,
    cb_recovery_timeout: float = 30.0,
    clock: FakeClock | None = None,
    sleep_delays: list[float] | None = None,
) -> TestClient:
    settings = Settings(
        upstream_api_key=SecretStr("sk-unused"),
        max_retries=max_retries,
        retry_base_delay=0.5,
        retry_max_delay=4.0,
        cb_failure_threshold=cb_failure_threshold,
        cb_recovery_timeout=cb_recovery_timeout,
        _env_file=None,
    )

    async def fake_sleep(delay: float) -> None:
        if sleep_delays is not None:
            sleep_delays.append(delay)

    app = create_app(
        settings=settings,
        routing=_make_routing(),
        transports={
            "primary": httpx.MockTransport(primary_handler),
            "backup": httpx.MockTransport(backup_handler),
        },
        clock=clock or FakeClock(),
        sleep=fake_sleep,
    )
    return TestClient(app)


def test_routes_logical_model_and_rewrites_upstream_model_name():
    captured: dict = {}

    def primary(req: httpx.Request) -> httpx.Response:
        captured["model"] = json.loads(req.content)["model"]
        captured["auth"] = req.headers["authorization"]
        return httpx.Response(200, json=_ok_completion("primary-model-v1", "来自主上游"))

    def backup(req: httpx.Request) -> httpx.Response:
        raise AssertionError("主上游成功时不应调用备用上游")

    with _make_client(primary, backup) as client:
        resp = client.post("/v1/chat/completions", json=CHAT_BODY)

    assert resp.status_code == 200
    assert captured["model"] == "primary-model-v1"
    assert captured["auth"] == "Bearer sk-primary"
    assert resp.headers["x-gateway-provider"] == "primary"
    assert resp.headers["x-gateway-model"] == "primary-model-v1"
    assert resp.headers["x-gateway-fallback"] == "false"


def test_retries_transient_503_with_backoff_then_succeeds():
    calls = 0
    delays: list[float] = []

    def primary(req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls < 3:
            return httpx.Response(503, text="temporarily overloaded")
        return httpx.Response(200, json=_ok_completion("primary-model-v1", "重试成功"))

    def backup(req: httpx.Request) -> httpx.Response:
        raise AssertionError("重试成功后不应切到备用上游")

    with _make_client(primary, backup, max_retries=2, sleep_delays=delays) as client:
        resp = client.post("/v1/chat/completions", json=CHAT_BODY)

    assert resp.status_code == 200
    assert calls == 3
    assert len(delays) == 2
    assert delays[1] > delays[0]  # 指数退避：第二次等待更长
    assert resp.headers["x-gateway-fallback"] == "false"


def test_fallback_to_backup_when_primary_fails():
    primary_calls = 0
    backup_calls = 0

    def primary(req: httpx.Request) -> httpx.Response:
        nonlocal primary_calls
        primary_calls += 1
        return httpx.Response(503, text="down")

    def backup(req: httpx.Request) -> httpx.Response:
        nonlocal backup_calls
        backup_calls += 1
        assert json.loads(req.content)["model"] == "backup-model-v1"
        return httpx.Response(200, json=_ok_completion("backup-model-v1", "备用兜底"))

    with _make_client(primary, backup, max_retries=1) as client:
        resp = client.post("/v1/chat/completions", json=CHAT_BODY)

    assert resp.status_code == 200
    assert primary_calls == 2  # 初次 + 1 次重试
    assert backup_calls == 1
    assert resp.headers["x-gateway-provider"] == "backup"
    assert resp.headers["x-gateway-model"] == "backup-model-v1"
    assert resp.headers["x-gateway-fallback"] == "true"


def test_stream_fallback_before_headers_sent():
    """流式请求在开流前遇到主上游 429，能够无缝切换到备用上游继续输出 SSE。"""
    sse = b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n\n'

    def primary(req: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": {"message": "rate limited"}})

    def backup(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse)

    with _make_client(primary, backup, max_retries=0) as client:
        with client.stream(
            "POST", "/v1/chat/completions", json={**CHAT_BODY, "stream": True}
        ) as resp:
            body = b"".join(resp.iter_bytes())
            provider = resp.headers["x-gateway-provider"]
            fallback = resp.headers["x-gateway-fallback"]

    assert resp.status_code == 200
    assert body == sse
    assert provider == "backup"
    assert fallback == "true"


def test_400_client_error_does_not_retry_or_fallback():
    primary_calls = 0

    def primary(req: httpx.Request) -> httpx.Response:
        nonlocal primary_calls
        primary_calls += 1
        return httpx.Response(400, json={"error": {"message": "context length exceeded"}})

    def backup(req: httpx.Request) -> httpx.Response:
        raise AssertionError("客户端 400 参数错误不应触发 Fallback")

    with _make_client(primary, backup, max_retries=2) as client:
        resp = client.post("/v1/chat/completions", json=CHAT_BODY)

    assert resp.status_code == 400
    assert primary_calls == 1


def test_401_auth_error_skips_retry_but_falls_back():
    primary_calls = 0

    def primary(req: httpx.Request) -> httpx.Response:
        nonlocal primary_calls
        primary_calls += 1
        return httpx.Response(401, json={"message": "invalid api key"})

    def backup(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_ok_completion("backup-model-v1", "ok"))

    with _make_client(primary, backup, max_retries=2) as client:
        resp = client.post("/v1/chat/completions", json=CHAT_BODY)

    assert resp.status_code == 200
    assert primary_calls == 1  # 401 不浪费重试，直接切备用
    assert resp.headers["x-gateway-provider"] == "backup"
    assert resp.headers["x-gateway-fallback"] == "true"


def test_circuit_breaker_skips_open_primary_and_recovers_after_timeout():
    clock = FakeClock()
    primary_calls = 0
    primary_should_fail = True

    def primary(req: httpx.Request) -> httpx.Response:
        nonlocal primary_calls
        primary_calls += 1
        if primary_should_fail:
            return httpx.Response(503, text="down")
        return httpx.Response(200, json=_ok_completion("primary-model-v1", "主上游已恢复"))

    def backup(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_ok_completion("backup-model-v1", "备用"))

    with _make_client(
        primary,
        backup,
        max_retries=0,
        cb_failure_threshold=2,
        cb_recovery_timeout=30.0,
        clock=clock,
    ) as client:
        # 连续失败 2 次 → 主上游触发熔断 OPEN
        assert (
            client.post("/v1/chat/completions", json=CHAT_BODY).headers["x-gateway-provider"]
            == "backup"
        )
        assert (
            client.post("/v1/chat/completions", json=CHAT_BODY).headers["x-gateway-provider"]
            == "backup"
        )
        assert primary_calls == 2

        # 检查观测接口：primary 处于 open 状态
        health = client.get("/health/upstreams").json()["upstreams"]
        assert health["primary"]["circuit_breaker"]["state"] == "open"
        assert health["backup"]["circuit_breaker"]["state"] == "closed"

        # 第 3 次请求：直接跳过已熔断的 primary（primary_calls 仍为 2）
        resp3 = client.post("/v1/chat/completions", json=CHAT_BODY)
        assert resp3.status_code == 200
        assert resp3.headers["x-gateway-provider"] == "backup"
        assert primary_calls == 2

        # 冷却 30 秒后主上游恢复，第 4 次请求探测成功 → 自动切回 primary
        primary_should_fail = False
        clock.advance(30.0)
        resp4 = client.post("/v1/chat/completions", json=CHAT_BODY)
        assert resp4.status_code == 200
        assert resp4.headers["x-gateway-provider"] == "primary"
        assert resp4.headers["x-gateway-fallback"] == "false"
        assert primary_calls == 3


def test_all_providers_circuit_open_returns_503():
    clock = FakeClock()

    def always_fail(req: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="down")

    with _make_client(
        always_fail,
        always_fail,
        max_retries=0,
        cb_failure_threshold=1,
        cb_recovery_timeout=30.0,
        clock=clock,
    ) as client:
        # 第 1 次把主备都打熔断
        assert client.post("/v1/chat/completions", json=CHAT_BODY).status_code == 502
        # 第 2 次全部被熔断拦截 → 503
        resp = client.post("/v1/chat/completions", json=CHAT_BODY)
        assert resp.status_code == 503
        assert resp.json()["error"]["type"] == "service_unavailable"


def test_list_models_returns_configured_aliases():
    with _make_client(lambda r: httpx.Response(500), lambda r: httpx.Response(500)) as client:
        resp = client.get("/v1/models")

    assert resp.status_code == 200
    ids = [m["id"] for m in resp.json()["data"]]
    assert ids == ["smart-chat"]
