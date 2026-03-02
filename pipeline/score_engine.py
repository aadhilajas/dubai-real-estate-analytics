"""
pipeline/score_engine.py
-------------------------
Investment Scoring Engine: compute a composite 0–100 Investment Score
for each property based on four independent dimensions.

============================================================
  INVESTMENT SCORE FORMULA
============================================================

  Final Score = Σ (weight_i × normalised_dim_i × 100)

  Dimensions & Weights
  ────────────────────
  1. Undervaluation Score  (w=0.30)
     ─────────────────────────────
     Measures how much cheaper the listing price is versus the
     DLD (transaction) market median for the same community/type/beds.

     raw  = (dld_median_price − listing_price) / dld_median_price × 100
              (positive = cheaper than market → good for buyer)

     norm = clip(raw, −40%, +40%) then scale to [0, 1]
              raw=−40 → 0.0 (severely overpriced)
              raw=  0 → 0.5 (fairly priced)
              raw=+40 → 1.0 (40% below market median)

     Falls back to 0.5 (neutral) when DLD data is unavailable.

  2. Rental Yield Score    (w=0.30)
     ─────────────────────────────
     Measures the gross rental yield against Dubai market benchmarks.

     raw  = rental_yield_pct  (annual_rent / price × 100)

     norm = clip(raw, YIELD_MIN=0%, YIELD_MAX=12%) scaled to [0, 1]
              0%  → 0.0 (no rental income)
              7%  → 0.583 (Dubai average)
              12% → 1.0 (exceptional)

     Falls back to 0.0 when rental data is unavailable (conservative).

  3. Area Growth Score     (w=0.25)
     ─────────────────────────────
     Measures the year-on-year price appreciation of the district
     based on DLD transaction data.

     raw  = location_growth_rate_pct  (float, can be negative)

     norm = clip(raw, GROWTH_MIN=−20%, GROWTH_MAX=+25%) scaled to [0, 1]
              −20% → 0.0 (severe market decline)
               0%  → 0.444 (flat market)
              +25% → 1.0 (exceptional growth)

  4. Risk / Volatility Score  (w=0.15)
     ──────────────────────────────────
     Measures price stability within the district.
     Low volatility = low risk → higher score.

     raw  = ppsf_volatility  (normalised CV, already in [0, 1])

     norm = 1 − raw
              0 volatility (perfectly stable) → 1.0
              1 volatility (highly dispersed)  → 0.0

     Falls back to 0.5 (moderate risk) when unavailable.

  Score Bands
  ───────────
  75–100 → Strong Buy  🟢
  50–74  → Consider    🟡
  25–49  → Cautious    🟠
   0–24  → Avoid       🔴

============================================================

Public API
----------
    compute_undervaluation_score(row)  -> float [0, 1]
    compute_yield_score(row)           -> float [0, 1]
    compute_growth_score(row)          -> float [0, 1]
    compute_volatility_score(row)      -> float [0, 1]
    compute_investment_score(row)      -> dict with final score + breakdown
    score_dataframe(df)                -> pd.DataFrame with score columns added
    score_band(score)                  -> str label
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pipeline.config import (
    GROWTH_MAX_BENCHMARK,
    GROWTH_MIN_BENCHMARK,
    SCORE_WEIGHT_AREA_GROWTH,
    SCORE_WEIGHT_RENTAL_YIELD,
    SCORE_WEIGHT_RISK_VOLATILITY,
    SCORE_WEIGHT_UNDERVALUATION,
    YIELD_MAX_BENCHMARK,
    YIELD_MIN_BENCHMARK,
)
from pipeline.logger import get_logger

log = get_logger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────


def _safe_get(row: pd.Series | dict, key: str, default: float) -> float:
    """Return row[key] as float, or *default* if missing / NaN / infinite."""
    val = row[key] if isinstance(row, dict) else row.get(key, default)
    if val is None or (isinstance(val, float) and (np.isnan(val) or np.isinf(val))):
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _normalise(value: float, low: float, high: float) -> float:
    """
    Min-max normalise *value* to [0, 1] given [low, high] boundaries.
    Values outside the range are clipped before normalisation.

    Args:
        value: Raw dimension value.
        low:   Lower bound (maps to 0.0).
        high:  Upper bound (maps to 1.0).

    Returns:
        Float in [0.0, 1.0].
    """
    if high == low:
        return 0.5  # degenerate range → neutral
    clipped = max(low, min(high, value))
    return (clipped - low) / (high - low)


# ─────────────────────────────────────────────────────────────────────────────
# Dimension 1 — Undervaluation
# ─────────────────────────────────────────────────────────────────────────────


def compute_undervaluation_score(row: pd.Series | dict) -> float:
    """
    Compute the undervaluation dimension score [0, 1].

    Formula:
        raw  = (dld_median_price − listing_price) / dld_median_price × 100
        norm = clip(raw, −40, +40) scaled to [0, 1]

    Returns 0.5 (neutral) when DLD data is unavailable.
    """
    dld_price    = _safe_get(row, "dld_median_price", 0.0)
    listing_price = _safe_get(row, "listing_price",   0.0)

    if dld_price <= 0 or listing_price <= 0:
        return 0.5   # neutral fallback

    raw_pct = (dld_price - listing_price) / dld_price * 100
    return _normalise(raw_pct, low=-40.0, high=40.0)


# ─────────────────────────────────────────────────────────────────────────────
# Dimension 2 — Rental Yield
# ─────────────────────────────────────────────────────────────────────────────


def compute_yield_score(row: pd.Series | dict) -> float:
    """
    Compute the rental yield dimension score [0, 1].

    Formula:
        raw  = rental_yield_pct
        norm = clip(raw, YIELD_MIN, YIELD_MAX) scaled to [0, 1]

    Returns 0.0 (worst case) when rental data is unavailable —
    conservative penalty for missing yield data.
    """
    yield_pct = _safe_get(row, "rental_yield_pct", -1.0)
    if yield_pct < 0:
        return 0.0  # no rental data → conservative zero

    return _normalise(yield_pct, low=YIELD_MIN_BENCHMARK, high=YIELD_MAX_BENCHMARK)


# ─────────────────────────────────────────────────────────────────────────────
# Dimension 3 — Area Growth
# ─────────────────────────────────────────────────────────────────────────────


def compute_growth_score(row: pd.Series | dict) -> float:
    """
    Compute the area growth dimension score [0, 1].

    Formula:
        raw  = location_growth_rate_pct  (YoY % change)
        norm = clip(raw, GROWTH_MIN, GROWTH_MAX) scaled to [0, 1]

    Returns 0.4 (slightly below neutral) for missing data — assumes
    a modest positive but uncertain growth environment.
    """
    growth = _safe_get(row, "location_growth_rate_pct", None)
    if growth is None or np.isnan(growth):
        return 0.4  # slightly-below-neutral fallback

    return _normalise(growth, low=GROWTH_MIN_BENCHMARK, high=GROWTH_MAX_BENCHMARK)


# ─────────────────────────────────────────────────────────────────────────────
# Dimension 4 — Risk / Volatility (inverted)
# ─────────────────────────────────────────────────────────────────────────────


def compute_volatility_score(row: pd.Series | dict) -> float:
    """
    Compute the risk/volatility dimension score [0, 1].

    Low volatility = low risk → high score.

    Formula:
        raw  = ppsf_volatility  (normalised CV ∈ [0, 1])
        score = 1 − raw

    Returns 0.5 (moderate risk) when volatility data is unavailable.
    """
    vol = _safe_get(row, "ppsf_volatility", -1.0)
    if vol < 0 or np.isnan(vol):
        return 0.5  # moderate-risk fallback

    # vol is already in [0,1], invert it
    return float(1.0 - max(0.0, min(1.0, vol)))


# ─────────────────────────────────────────────────────────────────────────────
# Composite score
# ─────────────────────────────────────────────────────────────────────────────


def compute_investment_score(row: pd.Series | dict) -> dict[str, float]:
    """
    Compute the composite Investment Score (0–100) for a single property row.

    Score formula:
        S = (w_uv × D_uv + w_ry × D_ry + w_ag × D_ag + w_rv × D_rv) × 100

    where:
        D_uv = undervaluation dimension  [0, 1]
        D_ry = rental yield dimension    [0, 1]
        D_ag = area growth dimension     [0, 1]
        D_rv = risk/volatility dimension [0, 1]

    Args:
        row: A single row as pd.Series or dict containing the relevant columns.

    Returns:
        Dict with keys:
            ``investment_score``        : composite score 0–100
            ``score_undervaluation``    : dimension sub-score 0–100
            ``score_rental_yield``      : dimension sub-score 0–100
            ``score_area_growth``       : dimension sub-score 0–100
            ``score_volatility``        : dimension sub-score 0–100
            ``score_band``              : string label (Strong Buy / Consider / ...)
    """
    d_uv = compute_undervaluation_score(row)
    d_ry = compute_yield_score(row)
    d_ag = compute_growth_score(row)
    d_rv = compute_volatility_score(row)

    composite = (
        SCORE_WEIGHT_UNDERVALUATION  * d_uv
        + SCORE_WEIGHT_RENTAL_YIELD  * d_ry
        + SCORE_WEIGHT_AREA_GROWTH   * d_ag
        + SCORE_WEIGHT_RISK_VOLATILITY * d_rv
    ) * 100

    composite = round(float(np.clip(composite, 0.0, 100.0)), 2)

    return {
        "investment_score":     composite,
        "score_undervaluation": round(d_uv * 100, 2),
        "score_rental_yield":   round(d_ry * 100, 2),
        "score_area_growth":    round(d_ag * 100, 2),
        "score_volatility":     round(d_rv * 100, 2),
        "score_band":           score_band(composite),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Score band classification
# ─────────────────────────────────────────────────────────────────────────────


def score_band(score: float) -> str:
    """
    Classify a composite score into a human-readable investment band.

    Bands:
        75–100 → "Strong Buy"
        50–74  → "Consider"
        25–49  → "Cautious"
         0–24  → "Avoid"

    Args:
        score: Composite investment score (0–100).

    Returns:
        String band label.
    """
    if score >= 75:
        return "Strong Buy"
    elif score >= 50:
        return "Consider"
    elif score >= 25:
        return "Cautious"
    else:
        return "Avoid"


# ─────────────────────────────────────────────────────────────────────────────
# Batch scoring
# ─────────────────────────────────────────────────────────────────────────────


def score_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply the investment scoring engine to every row of *df*.

    New columns added:
        ``investment_score``
        ``score_undervaluation``
        ``score_rental_yield``
        ``score_area_growth``
        ``score_volatility``
        ``score_band``

    Args:
        df: Feature-engineered master DataFrame (output of the pipeline).

    Returns:
        DataFrame with 6 new scoring columns.
    """
    log.info("Scoring %d properties...", len(df))

    score_records = df.apply(compute_investment_score, axis=1)
    score_df      = pd.DataFrame(score_records.tolist(), index=df.index)

    result = pd.concat([df, score_df], axis=1)

    # Summary statistics
    log.info(
        "Scoring complete — Mean: %.1f | Median: %.1f | "
        "Max: %.1f | Min: %.1f",
        result["investment_score"].mean(),
        result["investment_score"].median(),
        result["investment_score"].max(),
        result["investment_score"].min(),
    )
    log.info(
        "Band distribution:\n%s",
        result["score_band"].value_counts().to_string(),
    )
    return result


# ─────────────────────────────────────────────────────────────────────────────
# CLI helper — print top-N properties by investment score
# ─────────────────────────────────────────────────────────────────────────────


def print_top_investments(df: pd.DataFrame, top_n: int = 10) -> None:
    """
    Print the top-N highest-scoring properties in a readable table.

    Args:
        df:    DataFrame that has already been processed by :func:`score_dataframe`.
        top_n: Number of top properties to display.
    """
    if "investment_score" not in df.columns:
        log.warning("print_top_investments: 'investment_score' column missing.")
        return

    top = df.nlargest(top_n, "investment_score")
    divider = "─" * 100

    print(f"\n{divider}")
    print(f"  TOP {top_n} INVESTMENT OPPORTUNITIES")
    print(divider)
    header = (
        f"  {'Community':<28} {'Type':<12} {'Beds':>4} "
        f"{'Listing AED':>13} {'Score':>7} {'Band':<12} "
        f"{'Yield%':>7} {'Growth%':>8} {'Discount%':>10}"
    )
    print(header)
    print(f"  {'-'*96}")

    for _, row in top.iterrows():
        discount = row.get("price_discount_pct", float("nan"))
        print(
            f"  {str(row.get('community','?')):<28} "
            f"{str(row.get('property_type','?')):<12} "
            f"{int(row.get('bedrooms', 0)):>4} "
            f"{row.get('listing_price', 0):>13,.0f} "
            f"{row.get('investment_score', 0):>7.1f} "
            f"{str(row.get('score_band','?')):<12} "
            f"{row.get('rental_yield_pct', float('nan')):>7.2f} "
            f"{row.get('location_growth_rate_pct', float('nan')):>8.2f} "
            f"{discount:>10.2f}"
        )
    print(divider)
