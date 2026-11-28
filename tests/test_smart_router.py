"""M5 智能路由测试：按复杂度自动分流到便宜/中档/旗舰模型、请求头覆盖、权限联动与统计。"""

import json

import httpx
from fastapi.testclient import TestClient
from pydantic import SecretStr

from llm_gateway.config import ClientKeyConfig, ProviderConfig, RoutingConfig, Settings
from llm_gateway.main import create_app


def _make_client(
    handler,
    *,
    auth_enabled: bool = False,
    client_keys: list[ClientKeyConfig] | None = None,
    cache_enabled: bool = False,
) -> TestClient:
    settings = Settings(
        upstream_api_key=SecretStr("sk-upstream"),
        upstream_base_url="https://upstream.test/v1",
        max_retries=0,
        auth_enabled=auth_enabled,
        cache_enabled=cache_enabled,
        smart_route_alias="auto",
        smart_route_simple_model="cheap-small-model",
        smart_route_medium_model="balanced-mid-model",
        smart_route_complex_model="flagship-pro-model",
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
        client_keys=client_keys or [],
        transport=httpx.MockTransport(handler),
    )
    return TestClient(app)


def _echo_model_handler(req: httpx.Request) -> httpx.Response:
    body = json.loads(req.content)
    model = body["model"]
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-m5",
            "object": "chat.completion",
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": f"handled by {model}"},
                    "finish_reason": "stop",
                }
            ],
        },
    )


def test_routes_simple_medium_complex_queries_and_tracks_stats():
    with _make_client(_echo_model_handler) as client:
        # 1. 简单问候 → simple（便宜小模型）
        r_simple = client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [{"role": "user", "content": "你好"}]},
        )
        assert r_simple.status_code == 200
        assert r_simple.headers["x-gateway-route-tier"] == "simple"
        assert r_simple.headers["x-gateway-model"] == "cheap-small-model"

        # 2. 中等长度 + 代码需求（得分 ~0.47）→ medium
        r_medium = client.post(
            "/v1/chat/completions",
            json={
                "model": "auto",
                "messages": [
                    {
                        "role": "user",
                        "content": "请帮我 refactor 下面这段函数，顺便讲一下思路。" + "说明" * 70,
                    }
                ],
            },
        )
        assert r_medium.status_code == 200
        assert r_medium.headers["x-gateway-route-tier"] == "medium"
        assert r_medium.headers["x-gateway-model"] == "balanced-mid-model"

        # 3. 代码 + 数学证明 + tools → complex（旗舰模型）
        r_complex = client.post(
            "/v1/chat/completions",
            json={
                "model": "auto",
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "请从数学上证明该并发算法无死锁，"
                            "并给出系统架构设计与代码实现：\n```python\npass\n```"
                        ),
                    }
                ],
                "tools": [{"type": "function", "function": {"name": "run_sql"}}],
            },
        )
        assert r_complex.status_code == 200
        assert r_complex.headers["x-gateway-route-tier"] == "complex"
        assert r_complex.headers["x-gateway-model"] == "flagship-pro-model"
        assert "tool_calling" in r_complex.headers["x-gateway-route-reason"]

        # 4. 统计接口 /health/routing
        stats = client.get("/health/routing").json()["routing"]
        assert stats["total_routed"] == 3
        assert stats["counts"] == {"simple": 1, "medium": 1, "complex": 1}


def test_explicit_model_bypasses_smart_router():
    with _make_client(_echo_model_handler) as client:
        resp = client.post(
            "/v1/chat/completions",
            json={"model": "manual-model", "messages": [{"role": "user", "content": "你好"}]},
        )
    assert resp.status_code == 200
    assert resp.headers["x-gateway-model"] == "manual-model"
    assert "x-gateway-route-tier" not in resp.headers


def test_header_override_forces_specific_tier():
    with _make_client(_echo_model_handler) as client:
        resp = client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
            headers={"X-Gateway-Route-Tier": "complex"},
        )
    assert resp.status_code == 200
    assert resp.headers["x-gateway-route-tier"] == "complex"
    assert resp.headers["x-gateway-model"] == "flagship-pro-model"
    assert resp.headers["x-gateway-route-reason"] == "header_override"


def test_smart_route_enforces_tenant_model_allowlist():
    """访客 Key 只允许访问便宜模型时，不能借 model='auto' 绕过权限去调用旗舰模型。"""
    keys = [
        ClientKeyConfig(
            key=SecretStr("sk-guest"),
            name="guest",
            allowed_models=["cheap-small-model"],
        )
    ]
    headers = {"Authorization": "Bearer sk-guest"}
    with _make_client(_echo_model_handler, auth_enabled=True, client_keys=keys) as client:
        # 简单请求路由到 cheap-small-model → 放行
        r_ok = client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [{"role": "user", "content": "你好"}]},
            headers=headers,
        )
        assert r_ok.status_code == 200

        # 复杂请求路由到 flagship-pro-model → 被 403 拦住
        r_denied = client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
            headers={**headers, "X-Gateway-Route-Tier": "complex"},
        )
        assert r_denied.status_code == 403
        assert r_denied.json()["error"]["type"] == "permission_error"
