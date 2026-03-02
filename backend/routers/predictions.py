"""
backend/routers/predictions.py
--------------------------------
POST /predict  — Price prediction
POST /score    — Investment scoring (+ optional price prediction)

Both endpoints:
  1. Validate the request via Pydantic (automatic via FastAPI)
  2. Persist the property record to the ``properties`` table
  3. Run ML inference and/or investment scoring
  4. Persist the prediction result to the ``predictions`` table
  5. Return a structured ``PredictionOut`` response

POST /predict returns: predicted_price + confidence interval
POST /score   returns: full investment score breakdown (+ predicted_price if model is loaded)
"""

from __future__ import annotations

import logging
import time
import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, Request, status
from sqlalchemy.ext.asyncio import AsyncSession

from backend.database import get_db
from backend.exceptions import InferenceError, ModelNotReadyError
from backend.models.prediction import Prediction
from backend.models.property import Property
from backend.schemas.prediction import (
    InvestmentScoreBreakdown,
    PredictRequest,
    PredictionOut,
    ScoreRequest,
)
from backend.services import ml_service, scoring_service

log = logging.getLogger("backend.routers.predictions")

router = APIRouter(prefix="/predictions", tags=["Predictions"])


# ─────────────────────────────────────────────────────────────────────────────
# Shared helpers
# ─────────────────────────────────────────────────────────────────────────────


def _caller_ip(request: Request) -> str:
    """Extract the real client IP, accounting for reverse proxies."""
    forwarded_for = request.headers.get("X-Forwarded-For")
    if forwarded_for:
        return forwarded_for.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


async def _save_property(db: AsyncSession, prop_data: dict) -> Property:
    """Persist the property record and return the ORM object."""
    prop = Property(
        id=uuid.uuid4(),
        community=prop_data.get("community", "Unknown"),
        property_type=prop_data.get("property_type", "Unknown"),
        bedrooms=float(prop_data.get("bedrooms", 0)),
        bathrooms=float(prop_data.get("bathrooms", 1)),
        area_sqft=float(prop_data.get("area_sqft", 0)),
        listing_price=prop_data.get("listing_price"),
        build_year=prop_data.get("build_year"),
        dld_median_price=prop_data.get("dld_median_price"),
        annual_rent=prop_data.get("annual_rent"),
        location_growth_rate_pct=prop_data.get("location_growth_rate_pct"),
        ppsf_volatility=prop_data.get("ppsf_volatility"),
        notes=prop_data.get("notes"),
        source="api",
        created_at=datetime.now(tz=timezone.utc),
        updated_at=datetime.now(tz=timezone.utc),
    )
    db.add(prop)
    await db.flush()   # Get the auto-assigned id without committing
    return prop


# ─────────────────────────────────────────────────────────────────────────────
# POST /predict
# ─────────────────────────────────────────────────────────────────────────────


@router.post(
    "/predict",
    response_model=PredictionOut,
    status_code=status.HTTP_201_CREATED,
    summary="Predict property price",
    description=(
        "Run the ML model to predict the fair market price of a Dubai property. "
        "Returns the predicted price, price per sqft, and a 90% confidence interval. "
        "The property and prediction are persisted to the database."
    ),
)
async def predict_price(
    body: PredictRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
) -> PredictionOut:
    request_start = time.perf_counter()
    log.info(
        "POST /predict — community=%s type=%s beds=%s sqft=%s",
        body.property.community,
        body.property.property_type,
        body.property.bedrooms,
        body.property.area_sqft,
    )

    prop_data = body.property.model_dump()

    # 1. Validate model is ready
    try:
        ml_service.get_model()
    except FileNotFoundError as exc:
        raise ModelNotReadyError(str(exc)) from exc

    # 2. Persist property
    prop_record = await _save_property(db, prop_data)

    # 3. Run inference
    try:
        result = ml_service.predict_price(prop_data)
    except RuntimeError as exc:
        raise InferenceError(str(exc)) from exc

    # 4. Persist prediction
    latency_ms = int((time.perf_counter() - request_start) * 1000)
    prediction = Prediction(
        id=uuid.uuid4(),
        property_id=prop_record.id,
        predicted_price=result.predicted_price,
        model_name=result.model_name,
        model_version=result.model_version,
        price_per_sqft=result.price_per_sqft,
        confidence_interval_low=result.confidence_interval_low,
        confidence_interval_high=result.confidence_interval_high,
        feature_snapshot=result.feature_snapshot,
        request_type="predict",
        caller_ip=_caller_ip(request),
        latency_ms=latency_ms,
        created_at=datetime.now(tz=timezone.utc),
    )
    db.add(prediction)
    await db.flush()

    log.info(
        "Prediction complete — id=%s price=%.0f AED latency=%dms",
        prediction.id, result.predicted_price, latency_ms,
    )

    return PredictionOut(
        prediction_id=prediction.id,
        property_id=prop_record.id,
        request_type="predict",
        predicted_price=result.predicted_price,
        price_per_sqft=result.price_per_sqft,
        confidence_interval_low=result.confidence_interval_low,
        confidence_interval_high=result.confidence_interval_high,
        model_name=result.model_name,
        model_version=result.model_version,
        latency_ms=latency_ms,
        created_at=prediction.created_at,
    )


# ─────────────────────────────────────────────────────────────────────────────
# POST /score
# ─────────────────────────────────────────────────────────────────────────────


@router.post(
    "/score",
    response_model=PredictionOut,
    status_code=status.HTTP_201_CREATED,
    summary="Compute investment score",
    description=(
        "Compute the 4-dimension Investment Score (0–100) for a property. "
        "Also runs price prediction if the ML model is loaded. "
        "Returns the full breakdown: undervaluation, rental yield, area growth, volatility."
    ),
)
async def compute_investment_score(
    body: ScoreRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
) -> PredictionOut:
    request_start = time.perf_counter()
    log.info(
        "POST /score — community=%s type=%s beds=%s",
        body.property.community,
        body.property.property_type,
        body.property.bedrooms,
    )

    prop_data = body.property.model_dump()

    # 1. Persist property
    prop_record = await _save_property(db, prop_data)

    # 2. Compute investment score (always available — no model needed)
    score_result = scoring_service.compute_score(body.property)

    # 3. Optionally run price prediction
    pred_price = None
    pred_ppsf  = None
    ci_low     = None
    ci_high    = None
    model_name = None
    model_ver  = None
    feature_snapshot: dict = score_result.feature_row

    if ml_service.is_model_loaded():
        try:
            ml_result = ml_service.predict_price(prop_data)
            pred_price     = ml_result.predicted_price
            pred_ppsf      = ml_result.price_per_sqft
            ci_low         = ml_result.confidence_interval_low
            ci_high        = ml_result.confidence_interval_high
            model_name     = ml_result.model_name
            model_ver      = ml_result.model_version
            feature_snapshot = ml_result.feature_snapshot
        except Exception as exc:
            log.warning("Price prediction failed in /score (non-fatal): %s", exc)

    # 4. Persist prediction
    latency_ms = int((time.perf_counter() - request_start) * 1000)
    prediction = Prediction(
        id=uuid.uuid4(),
        property_id=prop_record.id,
        predicted_price=pred_price,
        model_name=model_name,
        model_version=model_ver,
        price_per_sqft=pred_ppsf,
        confidence_interval_low=ci_low,
        confidence_interval_high=ci_high,
        investment_score=score_result.investment_score,
        score_band=score_result.score_band,
        score_undervaluation=score_result.score_undervaluation,
        score_rental_yield=score_result.score_rental_yield,
        score_area_growth=score_result.score_area_growth,
        score_volatility=score_result.score_volatility,
        rental_yield_pct=score_result.rental_yield_pct,
        roi_estimate_pct=score_result.roi_estimate_pct,
        feature_snapshot=feature_snapshot,
        request_type="score",
        caller_ip=_caller_ip(request),
        latency_ms=latency_ms,
        created_at=datetime.now(tz=timezone.utc),
    )
    db.add(prediction)
    await db.flush()

    log.info(
        "Score complete — id=%s score=%.1f band=%s latency=%dms",
        prediction.id, score_result.investment_score,
        score_result.score_band, latency_ms,
    )

    breakdown = InvestmentScoreBreakdown(
        investment_score=score_result.investment_score,
        score_band=score_result.score_band,
        score_undervaluation=score_result.score_undervaluation,
        score_rental_yield=score_result.score_rental_yield,
        score_area_growth=score_result.score_area_growth,
        score_volatility=score_result.score_volatility,
        rental_yield_pct=score_result.rental_yield_pct,
        roi_estimate_pct=score_result.roi_estimate_pct,
    )

    return PredictionOut(
        prediction_id=prediction.id,
        property_id=prop_record.id,
        request_type="score",
        predicted_price=pred_price,
        price_per_sqft=pred_ppsf,
        confidence_interval_low=ci_low,
        confidence_interval_high=ci_high,
        model_name=model_name,
        model_version=model_ver,
        investment_score_breakdown=breakdown,
        latency_ms=latency_ms,
        created_at=prediction.created_at,
    )
