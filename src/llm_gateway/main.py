"""应用入口：组装 FastAPI 应用。

使用工厂函数 create_app()，而不是在模块里直接创建全局 app 对象，好处是：
1. 测试时可以传入自定义配置、多上游 MockTransport、假时钟、缓存和内存限流器；
2. 导入模块时不会因为缺少 .env 配置而直接报错。
"""

import asyncio
import logging
import time
import uuid
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, Response

from llm_gateway import __version__
from llm_gateway.auth import KeyAuthenticator
from llm_gateway.cache import (
    Embedder,
    HashNGramEmbedder,
    OpenAICompatibleEmbedder,
    ResponseCache,
)
from llm_gateway.config import (
    ClientKeyConfig,
    RoutingConfig,
    Settings,
    get_settings,
    load_client_keys,
    load_routing_config,
)
from llm_gateway.errors import GatewayError, openai_error_body
from llm_gateway.observability import GatewayMetrics
from llm_gateway.rate_limit import InMemoryRateLimiter, RateLimiter, RedisRateLimiter
from llm_gateway.router import ModelRouter
from llm_gateway.routes import admin, chat
from llm_gateway.smart_router import RouteTier, SmartRouter
from llm_gateway.storage import GatewayStore

UI_INDEX_PATH = Path(__file__).resolve().parent / "ui" / "index.html"

logger = logging.getLogger("llm_gateway")


def _build_cache(
    settings: Settings,
    routing: RoutingConfig,
    *,
    embedder: Embedder | None,
    clock: Callable[[], float],
) -> ResponseCache:
    chosen_embedder = embedder
    if chosen_embedder is None:
        if settings.cache_embedding_model and routing.default_provider in routing.providers:
            provider = routing.providers[routing.default_provider]
            chosen_embedder = OpenAICompatibleEmbedder(
                base_url=provider.base_url,
                api_key=provider.api_key.get_secret_value(),
                model=settings.cache_embedding_model,
            )
        else:
            chosen_embedder = HashNGramEmbedder()

    return ResponseCache(
        enabled=settings.cache_enabled,
        semantic_enabled=settings.cache_semantic_enabled,
        similarity_threshold=settings.cache_similarity_threshold,
        ttl_seconds=settings.cache_ttl_seconds,
        max_entries=settings.cache_max_entries,
        max_temperature=settings.cache_max_temperature,
        embedder=chosen_embedder,
        clock=clock,
    )


def create_app(
    settings: Settings | None = None,
    *,
    routing: RoutingConfig | None = None,
    client_keys: list[ClientKeyConfig] | None = None,
    rate_limiter: RateLimiter | None = None,
    cache: ResponseCache | None = None,
    embedder: Embedder | None = None,
    smart_router: SmartRouter | None = None,
    metrics: GatewayMetrics | None = None,
    store: GatewayStore | None = None,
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
        app.state.settings = settings
        # 测试中注入了内存 routing/transport 时默认用 :memory: SQLite，避免污染磁盘数据库
        is_isolated_test = routing is not None or transport is not None or transports is not None
        gw_store = store or GatewayStore(":memory:" if is_isolated_test else settings.db_path)
        gw_store.seed_from_config(routing_cfg, keys)
        app.state.store = gw_store

        # 非测试模式下，优先从 SQLite 恢复通过 /admin/* 热更新过的配置
        effective_routing = routing_cfg
        effective_keys = keys
        if not is_isolated_test:
            db_providers = {p.name: p for p in gw_store.list_providers() if p.enabled}
            if db_providers:
                effective_routing = RoutingConfig(
                    providers=db_providers,
                    models=gw_store.list_model_routes(),
                    default_provider=(
                        routing_cfg.default_provider
                        if routing_cfg.default_provider in db_providers
                        else next(iter(db_providers), None)
                    ),
                )
            db_keys = gw_store.list_keys()
            if db_keys:
                effective_keys = db_keys

        app.state.router = ModelRouter(
            effective_routing,
            settings,
            transports=transports,
            default_transport=transport,
            clock=clock,
            sleep=sleep,
        )
        app.state.authenticator = KeyAuthenticator(effective_keys, enabled=settings.auth_enabled)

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

        app.state.cache = cache or _build_cache(
            settings,
            routing_cfg,
            embedder=embedder,
            clock=clock,
        )
        app.state.smart_router = smart_router or SmartRouter(
            alias=settings.smart_route_alias,
            tier_models={
                RouteTier.SIMPLE: settings.smart_route_simple_model,
                RouteTier.MEDIUM: settings.smart_route_medium_model,
                RouteTier.COMPLEX: settings.smart_route_complex_model,
            },
            simple_threshold=settings.smart_route_simple_threshold,
            complex_threshold=settings.smart_route_complex_threshold,
        )
        app.state.metrics = metrics or GatewayMetrics()

        logger.info(
            "网关已启动，上游=%s 鉴权=%s 限流=%s 缓存=%s",
            list(routing_cfg.providers.keys()),
            settings.auth_enabled,
            type(limiter).__name__,
            app.state.cache.enabled,
        )
        yield
        await app.state.router.aclose()
        await app.state.rate_limiter.aclose()
        await app.state.cache.aclose()
        app.state.store.close()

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

    @app.get("/health/cache")
    async def health_cache(request: Request):
        return {"cache": request.app.state.cache.stats()}

    @app.get("/health/routing")
    async def health_routing(request: Request):
        return {"routing": request.app.state.smart_router.stats()}

    @app.get("/health/cost")
    async def health_cost(request: Request):
        return {"cost": request.app.state.metrics.cost_summary()}

    @app.get("/metrics")
    async def prometheus_metrics(request: Request):
        body, content_type = request.app.state.metrics.render_prometheus()
        return Response(content=body, media_type=content_type)

    @app.get("/ui", response_class=HTMLResponse, include_in_schema=False)
    async def console_ui():
        return HTMLResponse(UI_INDEX_PATH.read_text(encoding="utf-8"))

    app.include_router(chat.router)
    app.include_router(admin.router)
    return app
