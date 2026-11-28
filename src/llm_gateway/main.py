"""应用入口：组装 FastAPI 应用。

使用工厂函数 create_app()，而不是在模块里直接创建全局 app 对象，好处是：
1. 测试时可以传入自定义配置、多上游 MockTransport、假时钟和假 sleep，不需要真的访问网络或等待；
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
from llm_gateway.config import RoutingConfig, Settings, get_settings, load_routing_config
from llm_gateway.errors import GatewayError, openai_error_body
from llm_gateway.router import ModelRouter
from llm_gateway.routes import chat

logger = logging.getLogger("llm_gateway")


def create_app(
    settings: Settings | None = None,
    *,
    routing: RoutingConfig | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    transports: dict[str, httpx.AsyncBaseTransport] | None = None,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> FastAPI:
    settings = settings or get_settings()
    routing_cfg = routing or load_routing_config(settings)
    logging.basicConfig(
        level=settings.log_level.upper(),
        format="%(asctime)s %(levelname)s %(name)s | %(message)s",
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # 启动时创建多上游路由器，整个应用共用连接池和熔断器状态；关闭时优雅释放所有连接池
        app.state.router = ModelRouter(
            routing_cfg,
            settings,
            transports=transports,
            default_transport=transport,
            clock=clock,
            sleep=sleep,
        )
        logger.info(
            "网关已启动，已加载上游：%s，逻辑模型：%s",
            list(routing_cfg.providers.keys()),
            list(routing_cfg.models.keys()),
        )
        yield
        await app.state.router.aclose()

    app = FastAPI(title="LLM Gateway", version=__version__, lifespan=lifespan)

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        # 给每个请求分配一个 ID，写进日志和响应头，排查问题时可以按 ID 串起整条链路
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
        request.state.request_id = request_id
        started = time.perf_counter()
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        # 注意：对流式请求，这里记录的是“响应头发出”的时间，完整耗时在流结束时另行记录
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
        return JSONResponse(status_code=exc.status_code, content=exc.to_body())

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(request: Request, exc: RequestValidationError):
        # FastAPI 默认返回 422 和它自己的格式，这里改成 OpenAI 风格的 400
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
