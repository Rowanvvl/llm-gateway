"""API Key 鉴权与租户模型权限校验（M3）。

安全设计要点：
1. 使用 hmac.compare_digest 做常量时间比对，防止时序攻击（Timing Attack）；
2. 对明文 Key 取 SHA-256 摘要前 12 位作为内部 key_id，日志与 Redis 键名中绝不出现明文 Key；
3. 支持按租户配置 allowed_models 白名单，防止低权限 Key 调用昂贵模型。
"""

import hashlib
import hmac
from dataclasses import dataclass

from llm_gateway.config import ClientKeyConfig
from llm_gateway.errors import GatewayError


@dataclass(frozen=True)
class ClientIdentity:
    """鉴权通过后的调用方身份信息（不包含明文 Key）。"""

    key_id: str
    name: str
    rpm_limit: int
    token_quota: int
    allowed_models: frozenset[str]


def _key_id(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()[:12]


class KeyAuthenticator:
    def __init__(self, keys: list[ClientKeyConfig], *, enabled: bool = False) -> None:
        self.enabled = enabled
        self._entries: list[tuple[str, ClientIdentity]] = []
        self.reload_keys(keys)

    def reload_keys(self, keys: list[ClientKeyConfig]) -> None:
        """热更新内存中的虚拟 Key 列表（无需重启网关）。"""
        entries: list[tuple[str, ClientIdentity]] = []
        for cfg in keys:
            if not cfg.enabled:
                continue
            raw = cfg.key.get_secret_value()
            if not raw:
                continue
            identity = ClientIdentity(
                key_id=_key_id(raw),
                name=cfg.name,
                rpm_limit=cfg.rpm_limit,
                token_quota=cfg.token_quota,
                allowed_models=frozenset(cfg.allowed_models),
            )
            entries.append((raw, identity))
        self._entries = entries

    def authenticate(self, authorization: str | None) -> ClientIdentity | None:
        """校验 Authorization: Bearer <key> 请求头。

        未开启鉴权时返回 None（向后兼容 M1/M2）；开启后校验失败抛 401。
        """
        if not self.enabled:
            return None

        token = _extract_bearer_token(authorization)
        if not token:
            raise GatewayError(
                401,
                "缺少有效的 API Key，请在请求头中提供 Authorization: Bearer <key>",
                "authentication_error",
            )

        matched: ClientIdentity | None = None
        for raw, identity in self._entries:
            if hmac.compare_digest(token, raw):
                matched = identity
        if matched is None:
            raise GatewayError(401, "无效的 API Key", "authentication_error")
        return matched

    @staticmethod
    def check_model_access(identity: ClientIdentity | None, model: str) -> None:
        """校验该租户是否有权限访问目标模型。"""
        if identity is None or not identity.allowed_models:
            return
        if model not in identity.allowed_models:
            raise GatewayError(
                403,
                f"当前 API Key（{identity.name}）无权访问模型 '{model}'",
                "permission_error",
            )


def _extract_bearer_token(authorization: str | None) -> str | None:
    if not authorization:
        return None
    parts = authorization.strip().split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None
    return parts[1].strip() or None
