"""
backend/routers/history.py
----------------------------
GET /predictions/history

Returns paginated prediction history joined with property data,
with optional filtering by community, score_band, and date range.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Query, status
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import joinedload

from backend.database import get_db
from backend.exceptions import PredictionNotFoundError
from backend.models.prediction import Prediction
from backend.models.property import Property
from backend.schemas.prediction import HistoryItem, HistoryResponse, PredictionOut, InvestmentScoreBreakdown

log = logging.getLogger("backend.routers.history")

router = APIRouter(prefix="/predictions", tags=["History"])


# ─────────────────────────────────────────────────────────────────────────────
# GET /predictions/history
# ─────────────────────────────────────────────────────────────────────────────


@router.get(
    "/history",
    response_model=HistoryResponse,
    summary="Prediction history",
    description=(
        "Return paginated prediction history with optional filters. "
        "Results are sorted newest-first."
    ),
)
async def get_history(
    page:       Annotated[int,  Query(ge=1,   description="Page number (1-based)")] = 1,
    page_size:  Annotated[int,  Query(ge=1, le=100, description="Items per page")] = 20,
    community:  Annotated[str | None,  Query(description="Filter by community name (case-insensitive partial match)")] = None,
    score_band: Annotated[str | None,  Query(description="Filter by score band: Strong Buy | Consider | Cautious | Avoid")] = None,
    request_type: Annotated[str | None, Query(description="Filter by request type: predict | score")] = None,
    date_from:  Annotated[datetime | None, Query(description="ISO 8601 start date (UTC)")] = None,
    date_to:    Annotated[datetime | None, Query(description="ISO 8601 end date (UTC)")] = None,
    db: AsyncSession = Depends(get_db),
) -> HistoryResponse:
    log.info(
        "GET /history — page=%d size=%d community=%s band=%s",
        page, page_size, community, score_band,
    )

    # ── Base join query ──────────────────────────────────────────────────────
    stmt = (
        select(Prediction, Property)
        .join(Property, Prediction.property_id == Property.id)
        .order_by(Prediction.created_at.desc())
    )

    # ── Apply filters ─────────────────────────────────────────────────────────
    if community:
        stmt = stmt.where(Property.community.ilike(f"%{community}%"))
    if score_band:
        stmt = stmt.where(Prediction.score_band == score_band)
    if request_type:
        stmt = stmt.where(Prediction.request_type == request_type)
    if date_from:
        stmt = stmt.where(Prediction.created_at >= date_from)
    if date_to:
        stmt = stmt.where(Prediction.created_at <= date_to)

    # ── Count total (before pagination) ─────────────────────────────────────
    count_stmt = select(func.count()).select_from(stmt.subquery())
    total       = (await db.execute(count_stmt)).scalar_one()

    # ── Pagination ────────────────────────────────────────────────────────────
    offset = (page - 1) * page_size
    rows   = (await db.execute(stmt.offset(offset).limit(page_size))).all()

    items: list[HistoryItem] = []
    for pred, prop in rows:
        items.append(HistoryItem(
            prediction_id=pred.id,
            property_id=pred.property_id,
            community=prop.community,
            property_type=prop.property_type,
            bedrooms=prop.bedrooms,
            area_sqft=prop.area_sqft,
            listing_price=prop.listing_price,
            predicted_price=pred.predicted_price,
            investment_score=pred.investment_score,
            score_band=pred.score_band,
            request_type=pred.request_type,
            latency_ms=pred.latency_ms,
            created_at=pred.created_at,
        ))

    return HistoryResponse(
        total=total,
        page=page,
        page_size=page_size,
        items=items,
    )


# ─────────────────────────────────────────────────────────────────────────────
# GET /predictions/history/{prediction_id}
# ─────────────────────────────────────────────────────────────────────────────


@router.get(
    "/history/{prediction_id}",
    response_model=PredictionOut,
    summary="Get a single prediction by ID",
)
async def get_prediction_by_id(
    prediction_id: UUID,
    db: AsyncSession = Depends(get_db),
) -> PredictionOut:
    stmt = (
        select(Prediction)
        .where(Prediction.id == prediction_id)
    )
    pred = (await db.execute(stmt)).scalar_one_or_none()

    if pred is None:
        raise PredictionNotFoundError(prediction_id)

    breakdown = None
    if pred.investment_score is not None:
        breakdown = InvestmentScoreBreakdown(
            investment_score=pred.investment_score,
            score_band=pred.score_band or "Unknown",
            score_undervaluation=pred.score_undervaluation or 0.0,
            score_rental_yield=pred.score_rental_yield or 0.0,
            score_area_growth=pred.score_area_growth or 0.0,
            score_volatility=pred.score_volatility or 0.0,
            rental_yield_pct=pred.rental_yield_pct,
            roi_estimate_pct=pred.roi_estimate_pct,
        )

    return PredictionOut(
        prediction_id=pred.id,
        property_id=pred.property_id,
        request_type=pred.request_type,
        predicted_price=pred.predicted_price,
        price_per_sqft=pred.price_per_sqft,
        confidence_interval_low=pred.confidence_interval_low,
        confidence_interval_high=pred.confidence_interval_high,
        model_name=pred.model_name,
        model_version=pred.model_version,
        investment_score_breakdown=breakdown,
        latency_ms=pred.latency_ms,
        created_at=pred.created_at,
    )
