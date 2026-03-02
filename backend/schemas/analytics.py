"""
backend/schemas/analytics.py
------------------------------
Pydantic schemas for GET /analytics response.
"""

from __future__ import annotations
from pydantic import BaseModel, Field


class CommunityStats(BaseModel):
    """Aggregated statistics for a single Dubai community."""
    community:              str
    total_predictions:      int
    avg_predicted_price:    float | None
    avg_investment_score:   float | None
    avg_rental_yield_pct:   float | None
    strong_buy_count:       int
    consider_count:         int
    cautious_count:         int
    avoid_count:            int


class PriceDistribution(BaseModel):
    """Overall price distribution from prediction history."""
    min_price:    float | None
    max_price:    float | None
    avg_price:    float | None
    median_price: float | None
    p25_price:    float | None
    p75_price:    float | None


class ScoreSummary(BaseModel):
    """Summary statistics for investment scores across all predictions."""
    avg_score:    float | None
    median_score: float | None
    strong_buy_pct: float | None = Field(description="% of predictions that are Strong Buy")
    consider_pct:   float | None
    cautious_pct:   float | None
    avoid_pct:      float | None


class AnalyticsResponse(BaseModel):
    """Full analytics response payload."""
    total_predictions:  int
    date_range_from:    str | None
    date_range_to:      str | None
    price_distribution: PriceDistribution
    score_summary:      ScoreSummary
    by_community:       list[CommunityStats]
    by_property_type:   dict[str, int]    = Field(description="prediction count by property type")
    top_communities_by_score: list[CommunityStats]
