"""控制面管理接口（/admin/*）与零重启热更新测试。"""

import json

import httpx
from fastapi.testclient import TestClient
from pydantic import SecretStr

from llm_gateway.config import ProviderConfig, RoutingConfig, Settings
from llm_gateway.main import create_app

ADMIN_HEADERS = {"X-Admin-Token": "test-admin-secret"}


def _make_client(transports: dict[str, httpx.AsyncBaseTransport], *, auth_enabled: bool = True):
    settings = Settings(
        upstream_api_key=SecretStr("sk-default"),
        upstream_base_url="https://default.test/v1",
        admin_token=SecretStr("test-admin-secret"),
        auth_enabled=auth_enabled,
        cache_enabled=True,
        max_retries=0,
        _env_file=None,
    )
    routing = RoutingConfig(
        providers={
            "default": ProviderConfig(
                name="default",
                base_url="https://default.test/v1",
                api_key=SecretStr("sk-default"),
            )
        },
        models={},
        default_provider="default",
    )
    app = create_app(settings=settings, routing=routing, transports=transports)
    return TestClient(app)


def _ok_handler(tag: str):
    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        return httpx.Response(
            200,
            json={
                "id": f"chatcmpl-{tag}",
                "object": "chat.completion",
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": f"from {tag}"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
            },
        )

    return handler


def test_admin_endpoints_require_valid_admin_token():
    with _make_client({"default": httpx.MockTransport(_ok_handler("default"))}) as client:
        assert client.get("/admin/overview").status_code == 401
        assert client.get("/admin/overview", headers={"X-Admin-Token": "wrong"}).status_code == 401
        assert client.get("/admin/overview", headers=ADMIN_HEADERS).status_code == 200
        assert client.get("/ui").status_code == 200


def test_hot_reload_keys_providers_routes_and_audit_logs():
    transports = {
        "default": httpx.MockTransport(_ok_handler("default")),
        "ollama": httpx.MockTransport(_ok_handler("ollama")),
    }
    with _make_client(transports, auth_enabled=True) as client:
        # 1. 通过控制面动态签发新虚拟 Key → 无需重启立刻生效
        created = client.post(
            "/admin/keys",
            headers=ADMIN_HEADERS,
            json={"name": "研发部", "rpm_limit": 30, "token_quota": 5000},
        ).json()
        new_key = created["api_key"]
        key_id = created["key_id"]

        # 2. 动态新增上游 ollama 并绑定逻辑模型 local-chat → 无需重启立刻可路由
        assert (
            client.post(
                "/admin/providers",
                headers=ADMIN_HEADERS,
                json={"name": "ollama", "base_url": "http://127.0.0.1:11434/v1", "api_key": "x"},
            ).status_code
            == 200
        )
        assert (
            client.put(
                "/admin/models/local-chat",
                headers=ADMIN_HEADERS,
                json={"targets": [{"provider": "ollama", "model": "qwen2.5:7b"}]},
            ).status_code
            == 200
        )

        # 3. 拿着刚签发的 Key 调刚配置的逻辑模型 → 命中 ollama
        r = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {new_key}"},
            json={"model": "local-chat", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r.status_code == 200
        assert r.headers["x-gateway-provider"] == "ollama"
        assert r.json()["choices"][0]["message"]["content"] == "from ollama"

        # 4. 审计日志与按租户账单已落入 SQLite
        logs = client.get("/admin/logs?limit=10", headers=ADMIN_HEADERS).json()["logs"]
        assert len(logs) == 1
        assert logs[0]["key_name"] == "研发部"
        assert logs[0]["provider"] == "ollama"

        cost = client.get("/admin/analytics/cost", headers=ADMIN_HEADERS).json()
        assert cost["by_tenant"][0]["key_name"] == "研发部"

        # 5. 清空缓存接口 & 在线调整智能路由接口
        cleared = client.post("/admin/cache/clear", headers=ADMIN_HEADERS).json()
        assert cleared["cleared_entries"] == 1
        rt = client.put(
            "/admin/routing",
            headers=ADMIN_HEADERS,
            json={"simple_model": "local-chat"},
        ).json()
        assert rt["routing"]["tier_models"]["simple"] == "local-chat"

        # 6. 动态禁用 Key → 下一秒立刻返回 401
        assert (
            client.patch(
                f"/admin/keys/{key_id}",
                headers=ADMIN_HEADERS,
                json={"enabled": False},
            ).status_code
            == 200
        )
        r_blocked = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {new_key}"},
            json={"model": "local-chat", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r_blocked.status_code == 401
