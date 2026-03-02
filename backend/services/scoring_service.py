"""
backend/services/scoring_service.py
--------------------------------------
Bridges the API layer to the pipeline's investment scoring engine.

Responsibilities:
  - Accept a PropertyInput dict
  - Derive the financial fields the scoring engine needs
  - Call pipeline.score_engine.compute_investment_score
  - Return a structured ScoreResult
"""

from __future__ import annotations

import logging
from typing import NamedTuple

from backend.schemas.property import PropertyInput

log = logging.getLogger("backend.services.scoring_service")


class ScoreResult(NamedTuple):
    """Structured investment score result."""
    investment_score:     float
    score_band:           str
    score_undervaluation: float
    score_rental_yield:   float
    score_area_growth:    float
    score_volatility:     float
    rental_yield_pct:     float | None
    roi_estimate_pct:     float | None
    feature_row:          dict


def compute_score(prop: PropertyInput) -> ScoreResult:
    """
    Compute the investment score for a given property.

    Derives ``rental_yield_pct`` and ``roi_estimate_pct`` from the
    PropertyInput payload, then delegates to the pipeline scoring engine.

    Args:
        prop: A validated ``PropertyInput`` instance.

    Returns:
        ScoreResult with the 4-dimension breakdown and composite score.
    """
    from pipeline.score_engine import compute_investment_score
    from pipeline.config import OPEX_RATE

    data = prop.model_dump()

    # Derive rental yield from annual_rent + listing_price
    rental_yield_pct: float | None = None
    roi_estimate_pct: float | None = None

    listing_price = data.get("listing_price")
    annual_rent   = data.get("annual_rent")

    if listing_price and listing_price > 0 and annual_rent and annual_rent > 0:
        rental_yield_pct = round((annual_rent / listing_price) * 100, 4)
        opex_annual      = listing_price * OPEX_RATE
        net_income       = annual_rent - opex_annual
        roi_estimate_pct = round((net_income / listing_price) * 100, 4)

    # Build the row dict the scoring engine expects
    feature_row = {
        "listing_price":            listing_price,
        "dld_median_price":         data.get("dld_median_price"),
        "rental_yield_pct":         rental_yield_pct if rental_yield_pct is not None else data.get("rental_yield_pct"),
        "location_growth_rate_pct": data.get("location_growth_rate_pct"),
        "ppsf_volatility":          data.get("ppsf_volatility"),
    }

    result = compute_investment_score(feature_row)

    log.info(
        "Investment score computed: score=%.1f band=%s community=%s",
        result["investment_score"],
        result["score_band"],
        data.get("community", "?"),
    )

    return ScoreResult(
        investment_score=result["investment_score"],
        score_band=result["score_band"],
        score_undervaluation=result["score_undervaluation"],
        score_rental_yield=result["score_rental_yield"],
        score_area_growth=result["score_area_growth"],
        score_volatility=result["score_volatility"],
        rental_yield_pct=rental_yield_pct,
        roi_estimate_pct=roi_estimate_pct,
        feature_row=feature_row,
    )
