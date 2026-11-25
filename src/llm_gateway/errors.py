"""统一的错误类型与错误格式。

网关返回的错误采用 OpenAI 的格式：{"error": {"message": ..., "type": ..., "code": ...}}，
这样 openai SDK 等客户端可以像调用官方接口一样解析错误。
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
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message
        self.error_type = error_type
        self.code = code

    def to_body(self) -> dict[str, Any]:
        return openai_error_body(self.message, self.error_type, self.code)
