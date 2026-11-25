from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from app.cache import ResponseCache
from app.config import Settings
from app.db import Database
from app.gateway import Gateway, GatewayError
from app.providers.groq import GroqProvider
from app.router import RuleBasedRouter
from app.schemas import ChatRequest, ChatResponse


def create_app(settings: Settings | None = None, gateway: Gateway | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    database = Database(settings.database_url)
    database.init()

    app = FastAPI(title="RouteGuard LLM Gateway", version="0.1.0")
    app.state.settings = settings
    app.state.database = database
    app.state.gateway = gateway

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.gateway is None:
            provider = GroqProvider(settings)
            app.state.gateway = Gateway(
                settings=settings,
                provider=provider,
                database=database,
                router=RuleBasedRouter(),
                cache=ResponseCache(
                    ttl_seconds=settings.cache_ttl_seconds,
                    max_entries=settings.cache_max_entries,
                ),
            )
        yield
        if app.state.gateway is not None:
            await app.state.gateway.aclose()
        database.dispose()

    app.router.lifespan_context = lifespan

    @app.get("/health", tags=["ops"])
    async def health(request: Request) -> dict[str, object]:
        return {
            "status": "ok",
            "service": "routeguard",
            "version": app.version,
            "gateway_ready": request.app.state.gateway is not None,
        }

    @app.exception_handler(GatewayError)
    async def handle_gateway_error(request: Request, exc: GatewayError) -> JSONResponse:
        return JSONResponse(
            status_code=502,
            content={"error": str(exc), "request_id": exc.request_id},
        )

    @app.post("/v1/chat", response_model=ChatResponse)
    async def chat(payload: ChatRequest, request: Request) -> ChatResponse:
        active_gateway = request.app.state.gateway
        if active_gateway is None:
            raise HTTPException(status_code=503, detail="Gateway is not initialized")
        return await active_gateway.chat(payload)

    return app


app = create_app()
