"""应用入口：组装 FastAPI 应用。

使用工厂函数 create_app()，而不是在模块里直接创建全局 app 对象，好处是：
1. 测试时可以传入自定义配置、多上游 MockTransport、假时钟、内存限流器和假 sleep；
2. 导入模块时不会因为缺少 .env 配置而直接报错。
"""

import asyncio
import logging
import time
import uuid
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from llm_gateway import __version__
from llm_gateway.auth import KeyAuthenticator
from llm_gateway.config import (
    ClientKeyConfig,
    RoutingConfig,
    Settings,
    get_settings,
    load_client_keys,
    load_routing_config,
)
from llm_gateway.errors import GatewayError, openai_error_body
from llm_gateway.rate_limit import InMemoryRateLimiter, RateLimiter, RedisRateLimiter
from llm_gateway.router import ModelRouter
from llm_gateway.routes import chat

logger = logging.getLogger("llm_gateway")


def create_app(
    settings: Settings | None = None,
    *,
    routing: RoutingConfig | None = None,
    client_keys: list[ClientKeyConfig] | None = None,
    rate_limiter: RateLimiter | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    transports: dict[str, httpx.AsyncBaseTransport] | None = None,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> FastAPI:
    settings = settings or get_settings()
    routing_cfg = routing or load_routing_config(settings)
    keys = client_keys if client_keys is not None else load_client_keys(settings)

    logging.basicConfig(
        level=settings.log_level.upper(),
        format="%(asctime)s %(levelname)s %(name)s | %(message)s",
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.router = ModelRouter(
            routing_cfg,
            settings,
            transports=transports,
            default_transport=transport,
            clock=clock,
            sleep=sleep,
        )
        app.state.authenticator = KeyAuthenticator(keys, enabled=settings.auth_enabled)

        if rate_limiter is not None:
            limiter: RateLimiter = rate_limiter
        elif settings.redis_url:
            limiter = RedisRateLimiter(
                settings.redis_url,
                quota_window_seconds=settings.quota_window_seconds,
            )
        else:
            limiter = InMemoryRateLimiter(
                quota_window_seconds=settings.quota_window_seconds,
                clock=clock,
            )
        app.state.rate_limiter = limiter

        logger.info(
            "网关已启动，上游=%s 逻辑模型=%s 鉴权=%s 限流后端=%s",
            list(routing_cfg.providers.keys()),
            list(routing_cfg.models.keys()),
            settings.auth_enabled,
            type(limiter).__name__,
        )
        yield
        await app.state.router.aclose()
        await app.state.rate_limiter.aclose()

    app = FastAPI(title="LLM Gateway", version=__version__, lifespan=lifespan)

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
        request.state.request_id = request_id
        started = time.perf_counter()
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        logger.info(
            "%s %s -> %d (%.0fms) request_id=%s",
            request.method,
            request.url.path,
            response.status_code,
            (time.perf_counter() - started) * 1000,
            request_id,
        )
        return response

    @app.exception_handler(GatewayError)
    async def handle_gateway_error(request: Request, exc: GatewayError):
        return JSONResponse(
            status_code=exc.status_code,
            content=exc.to_body(),
            headers=exc.headers,
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(request: Request, exc: RequestValidationError):
        details = "; ".join(
            f"{'.'.join(str(p) for p in err['loc'] if p != 'body')}: {err['msg']}"
            for err in exc.errors()
        )
        return JSONResponse(
            status_code=400,
            content=openai_error_body(f"请求参数不合法：{details}", "invalid_request_error"),
        )

    @app.get("/health")
    async def health():
        return {"status": "ok", "version": __version__}

    @app.get("/health/upstreams")
    async def health_upstreams(request: Request):
        return {"upstreams": request.app.state.router.upstream_health()}

    app.include_router(chat.router)
    return app
