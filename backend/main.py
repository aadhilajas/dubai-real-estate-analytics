"""
backend/main.py
----------------
FastAPI application factory.

Responsibilities:
  - Create the FastAPI app with lifespan context manager
  - Configure structured logging
  - Register CORS middleware
  - Mount all routers under /api/v1
  - Register custom exception handlers
  - Warm up the ML model on startup
  - Dispose the database engine on shutdown

Entry point:
    uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations

import logging
import logging.config
import sys
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse

from backend.config import get_settings
from backend.database import create_tables, dispose_engine
from backend.exceptions import register_exception_handlers
from backend.routers import health, predictions, history, analytics


# ─────────────────────────────────────────────────────────────────────────────
# Logging configuration
# ─────────────────────────────────────────────────────────────────────────────


def configure_logging(level: str = "INFO") -> None:
    """
    Configure structured logging for the entire application.

    Uses a consistent format:
        2026-02-28 22:00:00 [INFO    ] backend.routers.predictions — POST /predict …
    """
    logging.config.dictConfig({
        "version": 1,
        "disable_existing_loggers": False,
        "formatters": {
            "standard": {
                "format": "%(asctime)s [%(levelname)-8s] %(name)s — %(message)s",
                "datefmt": "%Y-%m-%d %H:%M:%S",
            }
        },
        "handlers": {
            "console": {
                "class":     "logging.StreamHandler",
                "stream":    "ext://sys.stdout",
                "formatter": "standard",
                "level":     level,
            },
        },
        "root": {
            "handlers": ["console"],
            "level":    level,
        },
        # Silence noisy third-party loggers in production
        "loggers": {
            "uvicorn.access": {"level": "WARNING"},
            "sqlalchemy.engine": {"level": "WARNING"},
        },
    })


log = logging.getLogger("backend.main")


# ─────────────────────────────────────────────────────────────────────────────
# Lifespan context manager (startup / shutdown)
# ─────────────────────────────────────────────────────────────────────────────


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """
    FastAPI lifespan handler.

    Startup:
      1. Create / verify database tables
      2. Warm up the ML model (loads the .pkl into memory)

    Shutdown:
      1. Dispose the async engine connection pool
    """
    settings = get_settings()
    configure_logging(settings.LOG_LEVEL)

    log.info("══════════════════════════════════════════════")
    log.info("  %s  v%s", settings.APP_NAME, settings.APP_VERSION)
    log.info("══════════════════════════════════════════════")

    # ── Startup ──────────────────────────────────────────────────────────────
    log.info("[startup] Creating database tables…")
    try:
        await create_tables()
    except Exception as exc:
        log.error("[startup] Database table creation failed: %s", exc)
        log.warning("[startup] Continuing without DB — endpoints requiring DB will fail.")

    log.info("[startup] Warming up ML model…")
    try:
        from backend.services.ml_service import get_model
        get_model()
        log.info("[startup] ML model loaded successfully.")
    except FileNotFoundError:
        log.warning(
            "[startup] ML model not found — POST /predict will return 503 until "
            "the training pipeline has been run."
        )
    except Exception as exc:
        log.error("[startup] ML model load error: %s", exc)

    log.info("[startup] Ready. Listening on %s:%d", settings.HOST, settings.PORT)

    yield

    # ── Shutdown ──────────────────────────────────────────────────────────────
    log.info("[shutdown] Disposing database engine…")
    await dispose_engine()
    log.info("[shutdown] Shutdown complete.")


# ─────────────────────────────────────────────────────────────────────────────
# Application factory
# ─────────────────────────────────────────────────────────────────────────────


def create_app() -> FastAPI:
    """
    Build and configure the FastAPI application.

    Middleware stack (applied in order, outermost first):
      GZip → CORS

    Routers mounted:
      /api/v1/health        — Health & readiness probes
      /api/v1/predictions   — POST /predict, POST /score
      /api/v1/predictions   — GET /history, GET /history/{id}
      /api/v1/analytics     — GET /analytics
    """
    settings = get_settings()

    app = FastAPI(
        title=settings.APP_NAME,
        version=settings.APP_VERSION,
        description=(
            "Dubai Real Estate Analytics & Investment Scoring API.\n\n"
            "Provides ML-powered property price prediction and a 4-dimension investment "
            "scoring engine (0–100) for Dubai properties."
        ),
        docs_url=f"{settings.API_V1_PREFIX}/docs",
        redoc_url=f"{settings.API_V1_PREFIX}/redoc",
        openapi_url=f"{settings.API_V1_PREFIX}/openapi.json",
        lifespan=lifespan,
        debug=settings.DEBUG,
    )

    # ── Middleware ─────────────────────────────────────────────────────────────
    app.add_middleware(GZipMiddleware, minimum_size=1000)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── Exception handlers ─────────────────────────────────────────────────────
    register_exception_handlers(app)

    # ── Routers ──────────────────────────────────────────────────────────────
    prefix = settings.API_V1_PREFIX
    app.include_router(health.router,      prefix=prefix)
    app.include_router(predictions.router, prefix=prefix)
    app.include_router(history.router,     prefix=prefix)
    app.include_router(analytics.router,   prefix=prefix)

    # ── Root redirect ─────────────────────────────────────────────────────────
    @app.get("/", include_in_schema=False)
    async def root():
        return JSONResponse(
            content={
                "service": settings.APP_NAME,
                "version": settings.APP_VERSION,
                "docs":    f"{prefix}/docs",
                "health":  f"{prefix}/health",
            }
        )

    return app


# ─────────────────────────────────────────────────────────────────────────────
# Module-level app instance (for uvicorn)
# ─────────────────────────────────────────────────────────────────────────────

app = create_app()
