"""
pipeline/tests/test_score_engine.py
-------------------------------------
Unit tests for pipeline/score_engine.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pipeline.score_engine import (
    compute_growth_score,
    compute_investment_score,
    compute_undervaluation_score,
    compute_volatility_score,
    compute_yield_score,
    score_band,
    score_dataframe,
)


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────


@pytest.fixture
def ideal_row() -> dict:
    """A property that should score very high on all dimensions."""
    return {
        "listing_price":           800_000,
        "dld_median_price":       1_100_000,    # listing is 27% below market
        "rental_yield_pct":        10.0,         # high yield
        "location_growth_rate_pct": 20.0,        # strong growth
        "ppsf_volatility":          0.05,         # very stable market
    }


@pytest.fixture
def poor_row() -> dict:
    """A property that should score low on all dimensions."""
    return {
        "listing_price":           2_000_000,
        "dld_median_price":        1_500_000,   # listing is 33% ABOVE market
        "rental_yield_pct":         1.0,          # very low yield
        "location_growth_rate_pct": -15.0,        # declining market
        "ppsf_volatility":           0.95,         # very volatile
    }


@pytest.fixture
def missing_data_row() -> dict:
    """A property with all optional fields missing."""
    return {
        "listing_price":  1_000_000,
        "dld_median_price": np.nan,
        "rental_yield_pct": np.nan,
        "location_growth_rate_pct": np.nan,
        "ppsf_volatility": np.nan,
    }


@pytest.fixture
def sample_score_df() -> pd.DataFrame:
    """Small DataFrame for batch scoring tests."""
    return pd.DataFrame([
        {
            "community": "Downtown Dubai", "property_type": "Apartment",
            "bedrooms": 1, "listing_price": 800_000,
            "dld_median_price": 1_000_000, "rental_yield_pct": 8.0,
            "location_growth_rate_pct": 10.0, "ppsf_volatility": 0.1,
        },
        {
            "community": "JVC", "property_type": "Apartment",
            "bedrooms": 2, "listing_price": 1_200_000,
            "dld_median_price": 1_100_000, "rental_yield_pct": 5.0,
            "location_growth_rate_pct": 3.0, "ppsf_volatility": 0.3,
        },
        {
            "community": "Dubai Marina", "property_type": "Villa",
            "bedrooms": 4, "listing_price": 5_000_000,
            "dld_median_price": 4_200_000, "rental_yield_pct": 2.0,
            "location_growth_rate_pct": -5.0, "ppsf_volatility": 0.8,
        },
    ])


# ─────────────────────────────────────────────────────────────────────────────
# 1. Undervaluation score
# ─────────────────────────────────────────────────────────────────────────────

class TestUndervaluationScore:
    def test_ideal_undervalued_scores_high(self, ideal_row):
        score = compute_undervaluation_score(ideal_row)
        assert score > 0.75, f"Expected >0.75, got {score}"

    def test_overpriced_scores_low(self, poor_row):
        score = compute_undervaluation_score(poor_row)
        assert score < 0.25, f"Expected <0.25, got {score}"

    def test_fairly_priced_scores_near_half(self):
        row = {"listing_price": 1_000_000, "dld_median_price": 1_000_000}
        score = compute_undervaluation_score(row)
        assert abs(score - 0.5) < 0.05, f"Expected ~0.5, got {score}"

    def test_missing_dld_returns_neutral(self, missing_data_row):
        score = compute_undervaluation_score(missing_data_row)
        assert score == 0.5, f"Expected 0.5 fallback, got {score}"

    def test_zero_listing_price_returns_neutral(self):
        row = {"listing_price": 0, "dld_median_price": 1_000_000}
        score = compute_undervaluation_score(row)
        assert score == 0.5

    def test_output_in_zero_one_range(self, ideal_row, poor_row):
        for row in [ideal_row, poor_row]:
            score = compute_undervaluation_score(row)
            assert 0.0 <= score <= 1.0


# ─────────────────────────────────────────────────────────────────────────────
# 2. Yield score
# ─────────────────────────────────────────────────────────────────────────────

class TestYieldScore:
    def test_high_yield_scores_high(self):
        score = compute_yield_score({"rental_yield_pct": 11.0})
        assert score > 0.85, f"Expected >0.85, got {score}"

    def test_zero_yield_scores_zero(self):
        score = compute_yield_score({"rental_yield_pct": 0.0})
        assert score == pytest.approx(0.0)

    def test_max_yield_scores_one(self):
        score = compute_yield_score({"rental_yield_pct": 12.0})
        assert score == pytest.approx(1.0)

    def test_missing_yield_returns_zero(self, missing_data_row):
        score = compute_yield_score(missing_data_row)
        assert score == 0.0, "Missing yield should return 0.0 (conservative)"

    def test_negative_yield_returns_zero(self):
        score = compute_yield_score({"rental_yield_pct": -5.0})
        assert score == 0.0

    def test_output_in_zero_one_range(self):
        for y in [0, 3, 7, 10, 12]:
            score = compute_yield_score({"rental_yield_pct": float(y)})
            assert 0.0 <= score <= 1.0, f"Yield {y}% gave out-of-range score {score}"


# ─────────────────────────────────────────────────────────────────────────────
# 3. Growth score
# ─────────────────────────────────────────────────────────────────────────────

class TestGrowthScore:
    def test_strong_growth_scores_high(self):
        score = compute_growth_score({"location_growth_rate_pct": 22.0})
        assert score > 0.8, f"Expected >0.8, got {score}"

    def test_negative_growth_scores_low(self):
        score = compute_growth_score({"location_growth_rate_pct": -18.0})
        assert score < 0.15, f"Expected <0.15, got {score}"

    def test_flat_growth_scores_below_half(self):
        # 0% growth in [−20, +25] range → normalises to 20/45 ≈ 0.44
        score = compute_growth_score({"location_growth_rate_pct": 0.0})
        assert 0.3 < score < 0.6, f"Expected ~0.44, got {score}"

    def test_missing_growth_returns_fallback(self, missing_data_row):
        score = compute_growth_score(missing_data_row)
        assert score == pytest.approx(0.4)

    def test_output_in_zero_one_range(self):
        for g in [-20, -10, 0, 10, 25]:
            score = compute_growth_score({"location_growth_rate_pct": float(g)})
            assert 0.0 <= score <= 1.0


# ─────────────────────────────────────────────────────────────────────────────
# 4. Volatility score (inverted)
# ─────────────────────────────────────────────────────────────────────────────

class TestVolatilityScore:
    def test_low_volatility_scores_high(self):
        score = compute_volatility_score({"ppsf_volatility": 0.05})
        assert score > 0.9, f"Expected >0.9, got {score}"

    def test_high_volatility_scores_low(self):
        score = compute_volatility_score({"ppsf_volatility": 0.9})
        assert score < 0.15, f"Expected <0.15, got {score}"

    def test_zero_volatility_scores_one(self):
        score = compute_volatility_score({"ppsf_volatility": 0.0})
        assert score == pytest.approx(1.0)

    def test_max_volatility_scores_zero(self):
        score = compute_volatility_score({"ppsf_volatility": 1.0})
        assert score == pytest.approx(0.0)

    def test_missing_volatility_returns_half(self, missing_data_row):
        score = compute_volatility_score(missing_data_row)
        assert score == pytest.approx(0.5)

    def test_output_in_zero_one_range(self):
        for v in [0.0, 0.25, 0.5, 0.75, 1.0]:
            score = compute_volatility_score({"ppsf_volatility": v})
            assert 0.0 <= score <= 1.0


# ─────────────────────────────────────────────────────────────────────────────
# 5. Composite investment score
# ─────────────────────────────────────────────────────────────────────────────

class TestComputeInvestmentScore:
    def test_ideal_row_scores_above_seventy_five(self, ideal_row):
        result = compute_investment_score(ideal_row)
        assert result["investment_score"] >= 75, f"Ideal row got {result['investment_score']}"

    def test_poor_row_scores_below_thirty(self, poor_row):
        result = compute_investment_score(poor_row)
        assert result["investment_score"] <= 30, f"Poor row got {result['investment_score']}"

    def test_all_keys_present(self, ideal_row):
        result = compute_investment_score(ideal_row)
        expected_keys = [
            "investment_score", "score_undervaluation",
            "score_rental_yield", "score_area_growth",
            "score_volatility",  "score_band",
        ]
        for key in expected_keys:
            assert key in result, f"Missing key: {key}"

    def test_score_in_zero_to_hundred_range(self, ideal_row, poor_row, missing_data_row):
        for row in [ideal_row, poor_row, missing_data_row]:
            result = compute_investment_score(row)
            assert 0 <= result["investment_score"] <= 100

    def test_sub_scores_in_zero_to_hundred(self, ideal_row):
        result = compute_investment_score(ideal_row)
        for key in ["score_undervaluation", "score_rental_yield",
                    "score_area_growth", "score_volatility"]:
            assert 0 <= result[key] <= 100, f"{key} out of bounds: {result[key]}"

    def test_missing_data_still_returns_valid_score(self, missing_data_row):
        result = compute_investment_score(missing_data_row)
        assert isinstance(result["investment_score"], float)
        assert 0 <= result["investment_score"] <= 100

    def test_weights_sum_reflected_in_score(self):
        """All dimensions at max (1.0) → score = 100."""
        perfect_row = {
            "listing_price":            1,
            "dld_median_price":         1_000_000,  # 40%+ discount
            "rental_yield_pct":         12.0,
            "location_growth_rate_pct": 25.0,
            "ppsf_volatility":          0.0,
        }
        result = compute_investment_score(perfect_row)
        assert result["investment_score"] == pytest.approx(100.0, abs=1.0)


# ─────────────────────────────────────────────────────────────────────────────
# 6. Score band classification
# ─────────────────────────────────────────────────────────────────────────────

class TestScoreBand:
    @pytest.mark.parametrize("score,expected", [
        (100, "Strong Buy"),
        (75,  "Strong Buy"),
        (74,  "Consider"),
        (50,  "Consider"),
        (49,  "Cautious"),
        (25,  "Cautious"),
        (24,  "Avoid"),
        (0,   "Avoid"),
    ])
    def test_band_boundaries(self, score, expected):
        assert score_band(score) == expected

    def test_score_band_in_result_dict(self, ideal_row):
        result = compute_investment_score(ideal_row)
        assert result["score_band"] in ("Strong Buy", "Consider", "Cautious", "Avoid")


# ─────────────────────────────────────────────────────────────────────────────
# 7. Batch scoring
# ─────────────────────────────────────────────────────────────────────────────

class TestScoreDataframe:
    def test_adds_score_columns(self, sample_score_df):
        result = score_dataframe(sample_score_df)
        for col in ["investment_score", "score_band",
                    "score_undervaluation", "score_rental_yield",
                    "score_area_growth",   "score_volatility"]:
            assert col in result.columns, f"Missing column: {col}"

    def test_row_count_preserved(self, sample_score_df):
        result = score_dataframe(sample_score_df)
        assert len(result) == len(sample_score_df)

    def test_all_scores_in_valid_range(self, sample_score_df):
        result = score_dataframe(sample_score_df)
        assert result["investment_score"].between(0, 100).all()

    def test_first_row_scores_highest(self, sample_score_df):
        """First row (undervalued + high yield + positive growth + low vol) should win."""
        result = score_dataframe(sample_score_df)
        best_idx = result["investment_score"].idxmax()
        assert best_idx == 0, f"Expected row 0 to be best, got {best_idx}"
