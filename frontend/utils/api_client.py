"""
frontend/utils/api_client.py
-----------------------------
HTTP API client wrapper for the FastAPI backend.
"""
from __future__ import annotations

import os
import httpx
from typing import Any

API_BASE = os.getenv("API_BASE_URL", "http://localhost:8000/api/v1")
TIMEOUT  = 30.0


def _client() -> httpx.Client:
    return httpx.Client(base_url=API_BASE, timeout=TIMEOUT)


# ─── Health ─────────────────────────────────────────────────────────────────

def check_health() -> dict:
    try:
        with _client() as c:
            r = c.get("/health/detailed")
            r.raise_for_status()
            return r.json()
    except Exception as exc:
        return {"status": "error", "detail": str(exc)}


# ─── Predictions ─────────────────────────────────────────────────────────────

def predict(payload: dict) -> dict:
    """POST /predictions/predict"""
    with _client() as c:
        r = c.post("/predictions/predict", json={"property": payload})
        r.raise_for_status()
        return r.json()


def score(payload: dict) -> dict:
    """POST /predictions/score"""
    with _client() as c:
        r = c.post("/predictions/score", json={"property": payload})
        r.raise_for_status()
        return r.json()


# ─── History ─────────────────────────────────────────────────────────────────

def get_history(
    page: int = 1,
    page_size: int = 50,
    community: str | None = None,
    score_band: str | None = None,
    request_type: str | None = None,
) -> dict:
    params: dict[str, Any] = {"page": page, "page_size": page_size}
    if community:   params["community"]    = community
    if score_band:  params["score_band"]   = score_band
    if request_type: params["request_type"] = request_type
    with _client() as c:
        r = c.get("/predictions/history", params=params)
        r.raise_for_status()
        return r.json()


# ─── Analytics ───────────────────────────────────────────────────────────────

def get_analytics(days: int = 90) -> dict:
    with _client() as c:
        r = c.get("/analytics", params={"days": days})
        r.raise_for_status()
        return r.json()
