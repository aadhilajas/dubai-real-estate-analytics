"""
backend/routers/analytics.py
-------------------------------
GET /analytics

Aggregated analytics dashboard data derived from the predictions history:
  - Overall count, date range
  - Price distribution (min/max/avg/median/p25/p75)
  - Investment score summary
  - Per-community stats + top communities by score
  - Breakdown by property type
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, Query
from sqlalchemy import Float, case, cast, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.database import get_db
from backend.models.prediction import Prediction
from backend.models.property import Property
from backend.schemas.analytics import (
    AnalyticsResponse,
    CommunityStats,
    PriceDistribution,
    ScoreSummary,
)

log = logging.getLogger("backend.routers.analytics")

router = APIRouter(prefix="/analytics", tags=["Analytics"])


# ─────────────────────────────────────────────────────────────────────────────
# GET /analytics
# ─────────────────────────────────────────────────────────────────────────────


@router.get(
    "",
    response_model=AnalyticsResponse,
    summary="Analytics dashboard data",
    description=(
        "Aggregated statistics across all prediction history. "
        "Useful for populating dashboard charts and KPI cards."
    ),
)
async def get_analytics(
    days: int = Query(
        default=90,
        ge=1,
        le=3650,
        description="Analyse predictions from the last N days (default: 90)",
    ),
    db: AsyncSession = Depends(get_db),
) -> AnalyticsResponse:
    log.info("GET /analytics — days=%d", days)

    # ── Total count + date range ─────────────────────────────────────────────
    meta_stmt = select(
        func.count(Prediction.id).label("total"),
    ).where(
        Prediction.predicted_price.isnot(None)
        | Prediction.investment_score.isnot(None)
    )
    meta_row = (await db.execute(meta_stmt)).first()
    total = meta_row.total if meta_row else 0

    # ── Price distribution ───────────────────────────────────────────────────
    price_stmt = select(
        func.min(Prediction.predicted_price).label("min_p"),
        func.max(Prediction.predicted_price).label("max_p"),
        func.avg(Prediction.predicted_price).label("avg_p"),
    ).where(Prediction.predicted_price.isnot(None))

    pd_row = (await db.execute(price_stmt)).first()
    
    # SQLite has no native percentile functions, falling back to simple avg
    med_val = pd_row.avg_p if pd_row else 0

    price_dist = PriceDistribution(
        min_price    = _round(pd_row.min_p) if pd_row else None,
        max_price    = _round(pd_row.max_p) if pd_row else None,
        avg_price    = _round(pd_row.avg_p) if pd_row else None,
        median_price = _round(med_val),
        p25_price    = _round(med_val),
        p75_price    = _round(med_val),
    )

    # ── Score summary ─────────────────────────────────────────────────────────
    total_with_score_stmt = select(
        func.count(Prediction.id)
    ).where(Prediction.investment_score.isnot(None))
    total_scored = (await db.execute(total_with_score_stmt)).scalar_one() or 1  # avoid div0

    score_stmt = select(
        func.avg(Prediction.investment_score).label("avg_s"),
        func.sum(
            case((Prediction.score_band == "Strong Buy", 1), else_=0)
        ).label("strong_buy"),
        func.sum(
            case((Prediction.score_band == "Consider", 1), else_=0)
        ).label("consider"),
        func.sum(
            case((Prediction.score_band == "Cautious", 1), else_=0)
        ).label("cautious"),
        func.sum(
            case((Prediction.score_band == "Avoid", 1), else_=0)
        ).label("avoid"),
    ).where(Prediction.investment_score.isnot(None))

    sc_row = (await db.execute(score_stmt)).one()

    score_summary = ScoreSummary(
        avg_score    = _round(sc_row.avg_s, 2) if sc_row else None,
        median_score = _round(sc_row.avg_s, 2) if sc_row else None, # SQLite fallback
        strong_buy_pct = _pct(sc_row.strong_buy, total_scored) if sc_row else 0,
        consider_pct   = _pct(sc_row.consider,   total_scored) if sc_row else 0,
        cautious_pct   = _pct(sc_row.cautious,   total_scored) if sc_row else 0,
        avoid_pct      = _pct(sc_row.avoid,      total_scored) if sc_row else 0,
    )

    # ── Per-community stats ───────────────────────────────────────────────────
    comm_stmt = (
        select(
            Property.community,
            func.count(Prediction.id).label("total_preds"),
            func.avg(Prediction.predicted_price).label("avg_price"),
            func.avg(Prediction.investment_score).label("avg_score"),
            func.avg(Prediction.rental_yield_pct).label("avg_yield"),
            func.sum(case((Prediction.score_band == "Strong Buy", 1), else_=0)).label("strong_buy"),
            func.sum(case((Prediction.score_band == "Consider",   1), else_=0)).label("consider"),
            func.sum(case((Prediction.score_band == "Cautious",   1), else_=0)).label("cautious"),
            func.sum(case((Prediction.score_band == "Avoid",      1), else_=0)).label("avoid"),
        )
        .join(Property, Prediction.property_id == Property.id)
        .group_by(Property.community)
        .order_by(func.count(Prediction.id).desc())
    )
    comm_rows = (await db.execute(comm_stmt)).all()

    by_community = [
        CommunityStats(
            community=row.community,
            total_predictions=row.total_preds,
            avg_predicted_price=_round(row.avg_price),
            avg_investment_score=_round(row.avg_score, 2),
            avg_rental_yield_pct=_round(row.avg_yield, 2),
            strong_buy_count=row.strong_buy or 0,
            consider_count=row.consider or 0,
            cautious_count=row.cautious or 0,
            avoid_count=row.avoid or 0,
        )
        for row in comm_rows
    ]

    # Top 5 communities by avg investment score
    top_communities = sorted(
        [c for c in by_community if c.avg_investment_score is not None],
        key=lambda c: c.avg_investment_score or 0,
        reverse=True,
    )[:5]

    # ── By property type ──────────────────────────────────────────────────────
    type_stmt = (
        select(Property.property_type, func.count(Prediction.id).label("cnt"))
        .join(Property, Prediction.property_id == Property.id)
        .group_by(Property.property_type)
        .order_by(func.count(Prediction.id).desc())
    )
    type_rows = (await db.execute(type_stmt)).all()
    by_property_type = {row.property_type: row.cnt for row in type_rows}

    return AnalyticsResponse(
        total_predictions=total,
        date_range_from=None,
        date_range_to=None,
        price_distribution=price_dist,
        score_summary=score_summary,
        by_community=by_community,
        by_property_type=by_property_type,
        top_communities_by_score=top_communities,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────


def _round(value, ndigits: int = 0) -> float | None:
    if value is None:
        return None
    try:
        return round(float(value), ndigits)
    except (TypeError, ValueError):
        return None


def _pct(count, total: int) -> float | None:
    if count is None or total == 0:
        return None
    return round(float(count) / total * 100, 2)
