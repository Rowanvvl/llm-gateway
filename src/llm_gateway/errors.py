"""统一的错误类型与错误格式。

网关返回的错误采用 OpenAI 的格式：{"error": {"message": ..., "type": ..., "code": ...}}，
这样 openai SDK 等客户端可以像调用官方接口一样解析错误。

M2 扩展：区分 `retryable`（是否在当前上游重试）和 `fallbackable`（是否切换备用上游）：
- 400 参数错误：retryable=False, fallbackable=False（客户端请求有问题，换上游也没用）
- 401/403 上游鉴权失败：retryable=False, fallbackable=True（当前 Key 坏了，直接切备用上游）
- 429/5xx/超时/连不上：retryable=True, fallbackable=True（临时故障，先重试，不行再切备用）
"""

from typing import Any


def openai_error_body(message: str, error_type: str, code: str | None = None) -> dict[str, Any]:
    return {"error": {"message": message, "type": error_type, "code": code}}


class GatewayError(Exception):
    """网关内部抛出的、需要返回给客户端的错误。"""

    def __init__(
        self,
        status_code: int,
        message: str,
        error_type: str = "gateway_error",
        code: str | None = None,
        *,
        headers: dict[str, str] | None = None,
        retryable: bool = False,
        fallbackable: bool = False,
        counts_for_circuit_breaker: bool = False,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message
        self.error_type = error_type
        self.code = code
        self.headers = headers or {}
        self.retryable = retryable
        self.fallbackable = fallbackable
        self.counts_for_circuit_breaker = counts_for_circuit_breaker

    def to_body(self) -> dict[str, Any]:
        return openai_error_body(self.message, self.error_type, self.code)
