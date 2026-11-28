"""网关接口测试。

用 httpx.MockTransport 模拟上游模型服务：测试不访问网络、不花钱，而且结果稳定。
"""

import json

import httpx
from fastapi.testclient import TestClient
from pydantic import SecretStr

from llm_gateway.config import ProviderConfig, RoutingConfig, Settings
from llm_gateway.main import create_app

UPSTREAM_KEY = "sk-upstream-test"
UPSTREAM_URL = "https://upstream.test/v1"

CHAT_BODY = {
    "model": "test-model",
    "messages": [{"role": "user", "content": "你好"}],
    "temperature": 0.3,
}

COMPLETION = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "model": "test-model",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "你好！"},
            "finish_reason": "stop",
        }
    ],
}

SSE_CHUNKS = [
    b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n',
    b'data: {"choices":[{"delta":{"content":"\xe4\xbd\xa0"}}]}\n\n',
    b'data: {"choices":[{"delta":{"content":"\xe5\xa5\xbd"}}]}\n\n',
    b"data: [DONE]\n\n",
]


def make_client(handler) -> TestClient:
    settings = Settings(
        upstream_api_key=UPSTREAM_KEY,
        upstream_base_url=UPSTREAM_URL,
        max_retries=0,  # M1 单上游基础测试不需要重试等待
        _env_file=None,  # 测试不读取本地的 .env
    )
    routing = RoutingConfig(
        providers={
            "default": ProviderConfig(
                name="default",
                base_url=UPSTREAM_URL,
                api_key=SecretStr(UPSTREAM_KEY),
            )
        },
        models={},
        default_provider="default",
    )
    app = create_app(settings=settings, routing=routing, transport=httpx.MockTransport(handler))
    return TestClient(app)


def test_health():
    with make_client(lambda req: httpx.Response(500)) as client:
        resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_non_stream_forwards_request_and_replaces_auth():
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("authorization")
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json=COMPLETION)

    with make_client(handler) as client:
        resp = client.post(
            "/v1/chat/completions",
            json=CHAT_BODY,
            headers={"Authorization": "Bearer client-key"},
        )

    assert resp.status_code == 200
    assert resp.json() == COMPLETION
    assert resp.headers["x-request-id"]
    assert captured["url"] == f"{UPSTREAM_URL}/chat/completions"
    # 上游收到的是网关自己的 Key，而不是客户端的 Key
    assert captured["auth"] == f"Bearer {UPSTREAM_KEY}"
    # 网关不认识的字段（temperature）也要原样转发
    assert captured["body"] == CHAT_BODY


def test_stream_relays_sse_unchanged():
    def handler(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content)["stream"] is True
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=b"".join(SSE_CHUNKS),
        )

    with make_client(handler) as client:
        with client.stream(
            "POST", "/v1/chat/completions", json={**CHAT_BODY, "stream": True}
        ) as resp:
            body = b"".join(resp.iter_bytes())
            content_type = resp.headers["content-type"]

    assert resp.status_code == 200
    assert content_type.startswith("text/event-stream")
    assert body == b"".join(SSE_CHUNKS)


def test_stream_upstream_error_returns_proper_status():
    """开流之前上游就报错（比如限流），应该返回正确的状态码，而不是 200。"""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": {"message": "too many requests"}})

    with make_client(handler) as client:
        resp = client.post("/v1/chat/completions", json={**CHAT_BODY, "stream": True})

    assert resp.status_code == 429
    assert resp.json()["error"]["type"] == "rate_limit_error"


def test_upstream_client_error_is_passed_through():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"code": 20012, "message": "Model does not exist."})

    with make_client(handler) as client:
        resp = client.post("/v1/chat/completions", json=CHAT_BODY)

    assert resp.status_code == 400
    assert resp.json()["error"]["message"] == "Model does not exist."


def test_upstream_auth_error_becomes_502():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"message": "Invalid token"})

    with make_client(handler) as client:
        resp = client.post("/v1/chat/completions", json=CHAT_BODY)

    assert resp.status_code == 502
    assert resp.json()["error"]["type"] == "upstream_auth_error"


def test_upstream_5xx_becomes_502():
    with make_client(lambda req: httpx.Response(503, text="Service Unavailable")) as client:
        resp = client.post("/v1/chat/completions", json=CHAT_BODY)

    assert resp.status_code == 502
    assert "503" in resp.json()["error"]["message"]


def test_upstream_timeout_becomes_504():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    with make_client(handler) as client:
        resp = client.post("/v1/chat/completions", json=CHAT_BODY)

    assert resp.status_code == 504
    assert resp.json()["error"]["type"] == "upstream_timeout"


def test_upstream_connect_error_becomes_502():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    with make_client(handler) as client:
        resp = client.post("/v1/chat/completions", json=CHAT_BODY)

    assert resp.status_code == 502
    assert resp.json()["error"]["type"] == "upstream_unavailable"


def test_invalid_request_is_rejected_without_calling_upstream():
    called = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200, json=COMPLETION)

    with make_client(handler) as client:
        resp = client.post("/v1/chat/completions", json={"model": "test-model", "messages": []})

    assert resp.status_code == 400
    assert resp.json()["error"]["type"] == "invalid_request_error"
    assert called is False


def test_list_models_proxies_upstream():
    models = {"object": "list", "data": [{"id": "test-model", "object": "model"}]}

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == f"{UPSTREAM_URL}/models"
        return httpx.Response(200, json=models)

    with make_client(handler) as client:
        resp = client.get("/v1/models")

    assert resp.status_code == 200
    assert resp.json() == models
