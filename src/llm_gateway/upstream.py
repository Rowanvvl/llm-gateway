"""单个上游模型服务商客户端。

每个 provider 独占一个 httpx.AsyncClient 连接池，负责：
1. 发送非流式 / 流式 / 模型列表请求，并注入该 provider 自己的 API Key；
2. 将网络异常与非 200 响应翻译为带语义标记（可重试/可切换/计入熔断）的 GatewayError。
"""

import json

import httpx

from llm_gateway.config import ProviderConfig
from llm_gateway.errors import GatewayError


class ProviderClient:
    def __init__(
        self,
        config: ProviderConfig,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.name = config.name
        self.base_url = config.base_url
        api_key = config.api_key.get_secret_value()
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = httpx.AsyncClient(
            base_url=config.base_url,
            # 网关用自己的 Key 访问上游；客户端发来的 Authorization 不会被转发
            headers=headers,
            # 连接超时短（上游挂了要尽快发现），读取超时长（生成长文本本来就慢）
            timeout=httpx.Timeout(config.read_timeout, connect=config.connect_timeout),
            # 连接池：复用 TCP/TLS 连接，避免每个请求都重新握手
            limits=httpx.Limits(max_connections=200, max_keepalive_connections=50),
            # transport 只在测试时传入（MockTransport），用来模拟上游
            transport=transport,
        )

    async def chat_completion(self, payload: dict) -> dict:
        """非流式请求：等上游完整生成后一次性返回。"""
        try:
            resp = await self._client.post("chat/completions", json=payload)
        except httpx.HTTPError as exc:
            raise _map_transport_error(exc, self.name) from exc
        if resp.status_code != 200:
            raise _map_upstream_error(resp.status_code, resp.content, self.name)
        return resp.json()

    async def open_chat_stream(self, payload: dict) -> httpx.Response:
        """流式请求：先拿到响应头，确认上游返回 200 后，再把响应体交给调用方逐块读取。

        为什么要先检查状态码？
        1. 一旦开始给客户端发送流式数据，HTTP 状态码（200）就已发出，之后出错无法再改状态码；
        2. 在开流前发现上游 429/5xx/超时，路由器还能无缝 Fallback 切换到备用上游！
        """
        request = self._client.build_request("POST", "chat/completions", json=payload)
        try:
            resp = await self._client.send(request, stream=True)
        except httpx.HTTPError as exc:
            raise _map_transport_error(exc, self.name) from exc
        if resp.status_code != 200:
            body = await resp.aread()
            await resp.aclose()
            raise _map_upstream_error(resp.status_code, body, self.name)
        return resp

    async def list_models(self) -> dict:
        try:
            resp = await self._client.get("models")
        except httpx.HTTPError as exc:
            raise _map_transport_error(exc, self.name) from exc
        if resp.status_code != 200:
            raise _map_upstream_error(resp.status_code, resp.content, self.name)
        return resp.json()

    async def aclose(self) -> None:
        await self._client.aclose()


def _map_transport_error(exc: httpx.HTTPError, provider: str) -> GatewayError:
    """网络层错误（连不上、超时）→ 可重试、可切换、计入熔断。"""
    if isinstance(exc, httpx.TimeoutException):
        return GatewayError(
            504,
            f"上游服务({provider})超时：{type(exc).__name__}",
            "upstream_timeout",
            retryable=True,
            fallbackable=True,
            counts_for_circuit_breaker=True,
        )
    return GatewayError(
        502,
        f"无法连接上游服务({provider})：{type(exc).__name__}",
        "upstream_unavailable",
        retryable=True,
        fallbackable=True,
        counts_for_circuit_breaker=True,
    )


def _map_upstream_error(status: int, body: bytes, provider: str) -> GatewayError:
    """上游返回非 200 状态码 → 翻译为网关错误并标注重试/切换策略。"""
    message = _extract_message(body)
    if status in (401, 403):
        # 网关配置的上游 Key 失效：重试同上游没用，但可以切换备用上游，且计入该上游熔断
        return GatewayError(
            502,
            f"上游({provider})鉴权失败（{status}），请检查网关配置的 API Key",
            "upstream_auth_error",
            retryable=False,
            fallbackable=True,
            counts_for_circuit_breaker=True,
        )
    if status == 429:
        return GatewayError(
            429,
            message,
            "rate_limit_error",
            retryable=True,
            fallbackable=True,
            counts_for_circuit_breaker=True,
        )
    if 400 <= status < 500:
        # 客户端自身参数错误（如模型名不合法、超长上下文）：不重试、不切换、不连累熔断器
        return GatewayError(
            status,
            message,
            "invalid_request_error",
            retryable=False,
            fallbackable=False,
            counts_for_circuit_breaker=False,
        )
    return GatewayError(
        502,
        f"上游({provider})服务异常（{status}）：{message}",
        "upstream_error",
        retryable=True,
        fallbackable=True,
        counts_for_circuit_breaker=True,
    )


def _extract_message(body: bytes) -> str:
    """尽量从上游的错误响应里提取可读的错误信息（不同厂商的格式不完全一样）。"""
    try:
        data = json.loads(body)
    except (ValueError, UnicodeDecodeError):
        text = body.decode("utf-8", errors="replace").strip()
        return text[:500] or "上游未返回错误信息"
    if isinstance(data, dict):
        error = data.get("error")
        if isinstance(error, dict) and error.get("message"):
            return str(error["message"])  # OpenAI 格式
        if isinstance(error, str):
            return error
        if data.get("message"):
            return str(data["message"])  # 硅基流动等厂商的格式
    return str(data)[:500]
