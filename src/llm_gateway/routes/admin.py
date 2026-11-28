"""控制面管理接口（/admin/*）：全接口化管理上游渠道、模型路由、虚拟 Key、缓存、智能路由与审计账单。

所有接口均通过独立的 X-Admin-Token 请求头做管理员鉴权，
所有写操作均写入 SQLite 并实时热更新内存态，无需重启服务。
"""

import hmac
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Header, Query, Request
from pydantic import BaseModel, Field, SecretStr

from llm_gateway.auth import KeyAuthenticator
from llm_gateway.cache import ResponseCache
from llm_gateway.config import ModelTarget, ProviderConfig
from llm_gateway.errors import GatewayError
from llm_gateway.observability import GatewayMetrics
from llm_gateway.router import ModelRouter
from llm_gateway.smart_router import RouteTier, SmartRouter
from llm_gateway.storage import GatewayStore


def require_admin(
    request: Request,
    x_admin_token: Annotated[str | None, Header()] = None,
) -> None:
    expected = request.app.state.settings.admin_token.get_secret_value()
    if not expected:
        raise GatewayError(503, "未配置管理员令牌 GATEWAY_ADMIN_TOKEN", "admin_disabled")
    if not x_admin_token or not hmac.compare_digest(x_admin_token.strip(), expected):
        raise GatewayError(
            401,
            "管理员鉴权失败，请在请求头中提供正确的 X-Admin-Token",
            "admin_auth_error",
        )


router = APIRouter(prefix="/admin", tags=["Admin"], dependencies=[Depends(require_admin)])


def _store(request: Request) -> GatewayStore:
    return request.app.state.store


def _router(request: Request) -> ModelRouter:
    return request.app.state.router


def _auth(request: Request) -> KeyAuthenticator:
    return request.app.state.authenticator


def _cache(request: Request) -> ResponseCache:
    return request.app.state.cache


def _smart(request: Request) -> SmartRouter:
    return request.app.state.smart_router


def _metrics(request: Request) -> GatewayMetrics:
    return request.app.state.metrics


class ProviderUpsertBody(BaseModel):
    name: str = Field(min_length=1, max_length=64)
    base_url: str = Field(min_length=1)
    api_key: str = ""
    connect_timeout: float = Field(default=5.0, gt=0)
    read_timeout: float = Field(default=120.0, gt=0)
    enabled: bool = True


class ModelRouteBody(BaseModel):
    targets: list[ModelTarget] = Field(min_length=1)


class CreateKeyBody(BaseModel):
    name: str = Field(min_length=1, max_length=64)
    rpm_limit: int = Field(default=60, ge=1)
    token_quota: int = Field(default=100_000, ge=1)
    allowed_models: list[str] = Field(default_factory=list)
    custom_key: str | None = None


class UpdateKeyBody(BaseModel):
    name: str | None = None
    rpm_limit: int | None = Field(default=None, ge=1)
    token_quota: int | None = Field(default=None, ge=1)
    allowed_models: list[str] | None = None
    enabled: bool | None = None


class SmartRoutingUpdateBody(BaseModel):
    simple_model: str | None = None
    medium_model: str | None = None
    complex_model: str | None = None
    simple_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    complex_threshold: float | None = Field(default=None, ge=0.0, le=1.0)


@router.get("/overview")
async def admin_overview(request: Request) -> dict[str, Any]:
    """一站式控制台总览接口。"""
    return {
        "auth_enabled": _auth(request).enabled,
        "upstreams": _router(request).upstream_health(),
        "model_routes": _router(request).list_model_routes(),
        "cache": _cache(request).stats(),
        "routing": _smart(request).stats(),
        "cost": _metrics(request).cost_summary(),
        "tenant_cost": _store(request).cost_by_tenant(),
        "keys_count": len(_store(request).list_keys_public()),
    }


# --- 上游渠道管理 ---


@router.get("/providers")
async def list_providers(request: Request) -> dict[str, Any]:
    return {"providers": _router(request).upstream_health()}


@router.post("/providers")
async def upsert_provider(body: ProviderUpsertBody, request: Request) -> dict[str, Any]:
    cfg = ProviderConfig(
        name=body.name,
        base_url=body.base_url,
        api_key=SecretStr(body.api_key),
        connect_timeout=body.connect_timeout,
        read_timeout=body.read_timeout,
        enabled=body.enabled,
    )
    _store(request).upsert_provider(cfg)
    if cfg.enabled:
        await _router(request).upsert_provider(cfg)
    else:
        await _router(request).remove_provider(cfg.name)
    return {"status": "ok", "provider": cfg.name, "upstreams": _router(request).upstream_health()}


@router.delete("/providers/{name}")
async def delete_provider(name: str, request: Request) -> dict[str, Any]:
    removed_db = _store(request).delete_provider(name)
    removed_mem = await _router(request).remove_provider(name)
    if not removed_db and not removed_mem:
        raise GatewayError(404, f"未找到上游 '{name}'", "not_found")
    return {"status": "deleted", "provider": name}


@router.post("/providers/{name}/reset-breaker")
async def reset_breaker(name: str, request: Request) -> dict[str, Any]:
    if not _router(request).reset_breaker(name):
        raise GatewayError(404, f"未找到上游 '{name}'", "not_found")
    return {"status": "reset", "provider": name}


# --- 逻辑模型 Fallback 路由管理 ---


@router.get("/models")
async def list_model_routes(request: Request) -> dict[str, Any]:
    return {"models": _router(request).list_model_routes()}


@router.put("/models/{alias}")
async def upsert_model_route(alias: str, body: ModelRouteBody, request: Request) -> dict[str, Any]:
    _store(request).upsert_model_route(alias, body.targets)
    _router(request).set_model_route(alias, body.targets)
    return {"status": "ok", "alias": alias, "targets": [t.model_dump() for t in body.targets]}


@router.delete("/models/{alias}")
async def delete_model_route(alias: str, request: Request) -> dict[str, Any]:
    removed_db = _store(request).delete_model_route(alias)
    removed_mem = _router(request).delete_model_route(alias)
    if not removed_db and not removed_mem:
        raise GatewayError(404, f"未找到逻辑模型 '{alias}'", "not_found")
    return {"status": "deleted", "alias": alias}


# --- 虚拟 API Key 与租户管理 ---


@router.get("/keys")
async def list_keys(request: Request) -> dict[str, Any]:
    return {"auth_enabled": _auth(request).enabled, "keys": _store(request).list_keys_public()}


@router.post("/keys")
async def create_key(body: CreateKeyBody, request: Request) -> dict[str, Any]:
    created = _store(request).create_key(
        name=body.name,
        rpm_limit=body.rpm_limit,
        token_quota=body.token_quota,
        allowed_models=body.allowed_models,
        custom_key=body.custom_key,
    )
    _auth(request).reload_keys(_store(request).list_keys())
    return created


@router.patch("/keys/{key_id}")
async def update_key(key_id: str, body: UpdateKeyBody, request: Request) -> dict[str, Any]:
    updated = _store(request).update_key(
        key_id,
        name=body.name,
        rpm_limit=body.rpm_limit,
        token_quota=body.token_quota,
        allowed_models=body.allowed_models,
        enabled=body.enabled,
    )
    if not updated:
        raise GatewayError(404, f"未找到 API Key '{key_id}'", "not_found")
    _auth(request).reload_keys(_store(request).list_keys())
    return {"status": "updated", "key_id": key_id}


@router.delete("/keys/{key_id}")
async def delete_key(key_id: str, request: Request) -> dict[str, Any]:
    if not _store(request).delete_key(key_id):
        raise GatewayError(404, f"未找到 API Key '{key_id}'", "not_found")
    _auth(request).reload_keys(_store(request).list_keys())
    return {"status": "deleted", "key_id": key_id}


# --- 缓存与智能路由控制 ---


@router.get("/cache/stats")
async def cache_stats(request: Request) -> dict[str, Any]:
    return {"cache": _cache(request).stats()}


@router.post("/cache/clear")
async def clear_cache(request: Request) -> dict[str, Any]:
    cleared = _cache(request).clear()
    return {"status": "cleared", "cleared_entries": cleared}


@router.get("/routing")
async def get_routing(request: Request) -> dict[str, Any]:
    return {"routing": _smart(request).stats()}


@router.put("/routing")
async def update_routing(body: SmartRoutingUpdateBody, request: Request) -> dict[str, Any]:
    tier_updates: dict[RouteTier, str] = {}
    if body.simple_model:
        tier_updates[RouteTier.SIMPLE] = body.simple_model
    if body.medium_model:
        tier_updates[RouteTier.MEDIUM] = body.medium_model
    if body.complex_model:
        tier_updates[RouteTier.COMPLEX] = body.complex_model
    _smart(request).update_config(
        tier_models=tier_updates or None,
        simple_threshold=body.simple_threshold,
        complex_threshold=body.complex_threshold,
    )
    return {"status": "ok", "routing": _smart(request).stats()}


# --- 审计日志与成本报表 ---


@router.get("/logs")
async def list_logs(
    request: Request,
    limit: Annotated[int, Query(ge=1, le=500)] = 50,
) -> dict[str, Any]:
    return {"logs": _store(request).list_logs(limit=limit)}


@router.get("/analytics/cost")
async def analytics_cost(request: Request) -> dict[str, Any]:
    return {
        "realtime": _metrics(request).cost_summary(),
        "by_tenant": _store(request).cost_by_tenant(),
    }
