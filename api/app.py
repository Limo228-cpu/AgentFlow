"""FastAPI application — mounts the routes module."""
from __future__ import annotations

import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from config import load_config
from api.routes import router as api_router

logger = logging.getLogger("app")


def create_app() -> FastAPI:
    cfg = load_config()

    app = FastAPI(
        title="ML Agent API",
        description="HTTP interface for the Stage 1–5 agent pipeline with mock/replay support.",
        version="1.0.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(api_router, prefix="/api")

    logger.info(
        "API application created",
        extra={"event": "api_app_created", "host": cfg.api.host, "port": cfg.api.port},
    )
    return app


app = create_app()


@app.get("/health", tags=["system"])
def root_health():
    """Root health check — same as /api/health."""
    from api.routes import health
    return health()