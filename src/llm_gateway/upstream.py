"""上游客户端：负责把请求转发给真正的模型服务，并把上游错误翻译成网关错误。"""

import json

import httpx

from llm_gateway.config import Settings
from llm_gateway.errors import GatewayError


class UpstreamClient:
    def __init__(
        self,
        settings: Settings,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        api_key = settings.upstream_api_key.get_secret_value()
        self._client = httpx.AsyncClient(
            base_url=settings.upstream_base_url,
            # 网关用自己的 Key 访问上游；客户端发来的 Authorization 不会被转发
            headers={"Authorization": f"Bearer {api_key}"},
            # 连接超时短（上游挂了要尽快发现），读取超时长（生成长文本本来就慢）
            timeout=httpx.Timeout(settings.read_timeout, connect=settings.connect_timeout),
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
            raise _map_transport_error(exc) from exc
        if resp.status_code != 200:
            raise _map_upstream_error(resp.status_code, resp.content)
        return resp.json()

    async def open_chat_stream(self, payload: dict) -> httpx.Response:
        """流式请求：先拿到响应头，确认上游返回 200 后，再把响应体交给调用方逐块读取。

        为什么要先检查状态码？因为一旦网关开始给客户端发送流式数据，
        HTTP 状态码（200）就已经发出去了，之后再出错只能在流里塞一条错误消息。
        所以要尽量在“开流”之前把能发现的错误都发现，返回正确的状态码。
        """
        request = self._client.build_request("POST", "chat/completions", json=payload)
        try:
            resp = await self._client.send(request, stream=True)
        except httpx.HTTPError as exc:
            raise _map_transport_error(exc) from exc
        if resp.status_code != 200:
            body = await resp.aread()
            await resp.aclose()
            raise _map_upstream_error(resp.status_code, body)
        return resp

    async def list_models(self) -> dict:
        try:
            resp = await self._client.get("models")
        except httpx.HTTPError as exc:
            raise _map_transport_error(exc) from exc
        if resp.status_code != 200:
            raise _map_upstream_error(resp.status_code, resp.content)
        return resp.json()

    async def aclose(self) -> None:
        await self._client.aclose()


def _map_transport_error(exc: httpx.HTTPError) -> GatewayError:
    """网络层错误（连不上、超时）→ 网关错误。"""
    if isinstance(exc, httpx.TimeoutException):
        return GatewayError(504, f"上游服务超时：{type(exc).__name__}", "upstream_timeout")
    return GatewayError(502, f"无法连接上游服务：{type(exc).__name__}", "upstream_unavailable")


def _map_upstream_error(status: int, body: bytes) -> GatewayError:
    """上游返回了非 200 状态码 → 网关错误。

    映射原则：
    - 401/403：说明网关自己的 Key 有问题，不是客户端的错，返回 502，避免误导客户端；
    - 429：上游限流，原样告诉客户端稍后重试；
    - 其他 4xx：多半是客户端参数问题（比如模型名写错），原样透传；
    - 5xx：上游故障，统一返回 502。
    """
    message = _extract_message(body)
    if status in (401, 403):
        return GatewayError(
            502, f"上游鉴权失败（{status}），请检查网关配置的 API Key", "upstream_auth_error"
        )
    if status == 429:
        return GatewayError(429, message, "rate_limit_error")
    if 400 <= status < 500:
        return GatewayError(status, message, "invalid_request_error")
    return GatewayError(502, f"上游服务异常（{status}）：{message}", "upstream_error")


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
