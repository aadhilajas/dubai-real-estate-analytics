"""
backend/schemas/prediction.py
-------------------------------
Pydantic schemas for prediction request / response payloads.

Schemas:
  PredictRequest  — POST /predict  (property features)
  ScoreRequest    — POST /score    (property features + optional listing_price)
  PredictionOut   — Full prediction result returned by both endpoints
  HistoryItem     — Single row in GET /history response
  HistoryResponse — Paginated list of HistoryItem
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Annotated

from pydantic import BaseModel, Field

from backend.schemas.property import PropertyInput


# ─────────────────────────────────────────────────────────────────────────────
# Requests
# ─────────────────────────────────────────────────────────────────────────────


class PredictRequest(BaseModel):
    """
    Request body for POST /predict.

    The property payload is embedded directly — callers do not need to
    create a property first.
    """

    property: PropertyInput = Field(
        description="Property features to run price prediction on"
    )


class ScoreRequest(BaseModel):
    """
    Request body for POST /score.

    ``listing_price`` inside the property payload is strongly recommended —
    without it the undervaluation dimension will use a neutral (0.5) fallback.
    """

    property: PropertyInput = Field(
        description="Property features to compute investment score for"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Score breakdown sub-schema
# ─────────────────────────────────────────────────────────────────────────────


class InvestmentScoreBreakdown(BaseModel):
    """Detailed breakdown of the composite investment score."""

    investment_score: Annotated[float, Field(
        ge=0, le=100,
        description="Composite Investment Score (0–100)",
    )]
    score_band: Annotated[str, Field(
        description="Score band: Strong Buy | Consider | Cautious | Avoid"
    )]
    score_undervaluation: Annotated[float, Field(
        ge=0, le=100,
        description="Undervaluation sub-score — how much below DLD market median (0–100)",
    )]
    score_rental_yield: Annotated[float, Field(
        ge=0, le=100,
        description="Rental yield sub-score (0–100)",
    )]
    score_area_growth: Annotated[float, Field(
        ge=0, le=100,
        description="Area growth sub-score based on YoY DLD appreciation (0–100)",
    )]
    score_volatility: Annotated[float, Field(
        ge=0, le=100,
        description="Risk/volatility sub-score — inverted price dispersion (0–100)",
    )]

    # Financial context
    rental_yield_pct: float | None = Field(
        default=None,
        description="Gross rental yield % (annual_rent / listing_price × 100)",
    )
    roi_estimate_pct: float | None = Field(
        default=None,
        description="Estimated net ROI % after operating expenses",
    )


# ─────────────────────────────────────────────────────────────────────────────
# Full prediction response
# ─────────────────────────────────────────────────────────────────────────────


class PredictionOut(BaseModel):
    """
    Full response returned by POST /predict and POST /score.

    - ``predicted_price`` and CI bounds are populated by /predict
    - ``investment_score`` breakdown is populated by /score
    - A "full" request (POST /predict) returns both
    """

    model_config = {"from_attributes": True}

    prediction_id:   uuid.UUID
    property_id:     uuid.UUID
    request_type:    str = Field(description="predict | score | full")

    # ── Price prediction ──────────────────────────────────────────────────────
    predicted_price:           float | None = None
    price_per_sqft:            float | None = None
    confidence_interval_low:   float | None = None
    confidence_interval_high:  float | None = None
    model_name:                str | None   = None
    model_version:             str | None   = None

    # ── Investment score ──────────────────────────────────────────────────────
    investment_score_breakdown: InvestmentScoreBreakdown | None = None

    # ── Meta ──────────────────────────────────────────────────────────────────
    latency_ms: int | None = None
    created_at: datetime


# ─────────────────────────────────────────────────────────────────────────────
# History response schemas
# ─────────────────────────────────────────────────────────────────────────────


class HistoryItem(BaseModel):
    """A single entry in the prediction history list."""

    model_config = {"from_attributes": True}

    prediction_id:    uuid.UUID
    property_id:      uuid.UUID
    community:        str | None = None
    property_type:    str | None = None
    bedrooms:         float | None = None
    area_sqft:        float | None = None
    listing_price:    float | None = None
    predicted_price:  float | None = None
    investment_score: float | None = None
    score_band:       str | None   = None
    request_type:     str
    latency_ms:       int | None   = None
    created_at:       datetime


class HistoryResponse(BaseModel):
    """Paginated prediction history."""

    total: int
    page:  int
    page_size: int
    items: list[HistoryItem]
