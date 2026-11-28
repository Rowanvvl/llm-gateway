"""M6 可观测性测试：Prometheus /metrics 暴露、TTFT、Token 计数与 /health/cost 成本核算。"""

import httpx
from fastapi.testclient import TestClient
from pydantic import SecretStr

from llm_gateway.config import ProviderConfig, RoutingConfig, Settings
from llm_gateway.main import create_app


def _make_client(handler, *, cache_enabled: bool = False) -> TestClient:
    settings = Settings(
        upstream_api_key=SecretStr("sk-upstream"),
        upstream_base_url="https://upstream.test/v1",
        max_retries=0,
        cache_enabled=cache_enabled,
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
    app = create_app(settings=settings, routing=routing, transport=httpx.MockTransport(handler))
    return TestClient(app)


def test_metrics_and_cost_tracking_for_non_stream_and_cache_hit():
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-m6",
                "object": "chat.completion",
                "model": "gpt-4o",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 1000, "completion_tokens": 500, "total_tokens": 1500},
            },
        )

    body = {"model": "gpt-4o", "messages": [{"role": "user", "content": "hello"}]}
    with _make_client(handler, cache_enabled=True) as client:
        assert client.post("/v1/chat/completions", json=body).status_code == 200
        # 第二次命中缓存，不应重复累加成本
        assert (
            client.post("/v1/chat/completions", json=body).headers["x-gateway-cache"] == "HIT-EXACT"
        )

        cost = client.get("/health/cost").json()["cost"]
        # gpt-4o: 输入 2.50/1M, 输出 10.00/1M → 1000*2.5/1e6 + 500*10/1e6 = 0.0075 USD
        assert cost["total_requests"] == 2
        assert cost["total_prompt_tokens"] == 1000
        assert cost["total_completion_tokens"] == 500
        assert cost["total_cost_usd"] == 0.0075

        metrics_resp = client.get("/metrics")
        assert metrics_resp.status_code == 200
        text = metrics_resp.text
        assert "llm_gateway_requests_total" in text
        assert "llm_gateway_tokens_total" in text
        assert "llm_gateway_cost_usd_total" in text
        assert "llm_gateway_cache_events_total" in text
        assert "llm_gateway_in_flight_requests 0.0" in text


def test_stream_records_ttft_and_releases_in_flight_gauge():
    usage_line = (
        b'data: {"choices":[],"usage":'
        b'{"prompt_tokens":20,"completion_tokens":10,"total_tokens":30}}\n\n'
    )
    sse = b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n' + usage_line + b"data: [DONE]\n\n"

    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse)

    body = {
        "model": "Qwen/Qwen2.5-7B-Instruct",
        "messages": [{"role": "user", "content": "hi"}],
        "stream": True,
    }
    with _make_client(handler) as client:
        with client.stream("POST", "/v1/chat/completions", json=body) as resp:
            assert resp.status_code == 200
            _ = b"".join(resp.iter_bytes())

        text = client.get("/metrics").text
        assert "llm_gateway_ttft_seconds_count" in text
        assert "llm_gateway_in_flight_requests 0.0" in text
        cost = client.get("/health/cost").json()["cost"]
        assert cost["total_tokens"] == 30
