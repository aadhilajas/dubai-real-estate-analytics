"""
backend/routers/health.py
--------------------------
GET /health and GET /health/detailed

These endpoints are used by load balancers, Docker health checks,
and monitoring tools. They must never require database connectivity
to respond — only the minimal /health endpoint checks process liveness.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone

from fastapi import APIRouter

from backend.config import get_settings
from backend.services.ml_service import is_model_loaded, _MODEL_LOADED_AT

router = APIRouter(prefix="/health", tags=["Health"])

_START_TIME = time.time()


@router.get(
    "",
    summary="Liveness probe",
    description="Returns 200 OK immediately — confirms the process is alive.",
)
async def health_check():
    """Minimal liveness probe — no DB, no model required."""
    return {"status": "ok", "timestamp": datetime.now(tz=timezone.utc).isoformat()}


@router.get(
    "/detailed",
    summary="Detailed readiness probe",
    description="Returns model load status and uptime. Suitable for readiness checks.",
)
async def health_detailed():
    """
    Detailed health check including model status and server uptime.
    Does NOT perform a DB query to remain fast and dependency-free.
    """
    settings = get_settings()
    uptime_s  = round(time.time() - _START_TIME, 1)

    model_status: dict = {"loaded": is_model_loaded()}
    if _MODEL_LOADED_AT:
        model_status["loaded_at"] = datetime.fromtimestamp(
            _MODEL_LOADED_AT, tz=timezone.utc
        ).isoformat()

    return {
        "status":      "ok",
        "app_name":    settings.APP_NAME,
        "version":     settings.APP_VERSION,
        "uptime_s":    uptime_s,
        "model":       model_status,
        "timestamp":   datetime.now(tz=timezone.utc).isoformat(),
    }
