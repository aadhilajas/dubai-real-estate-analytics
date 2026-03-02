"""
pipeline/tests/test_feature_engineering.py
-------------------------------------------
Unit tests for pipeline/feature_engineering.py.
"""

import numpy as np
import pandas as pd
import pytest

from pipeline.feature_engineering import (
    add_area_avg_price,
    add_location_growth_rate,
    add_price_per_sqft,
    add_property_age_bucket,
    add_volatility,
    encode_bathrooms,
    encode_bedrooms,
    encode_property_type,
    run_feature_engineering,
)


# ── Helper to build a merged-style DataFrame for testing ─────────────────────

def _make_merged_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "community":         ["Downtown Dubai", "Downtown Dubai", "Dubai Marina", "Dubai Marina", "JVC"],
            "property_type":     ["Apartment", "Apartment", "Villa", "Villa", "Apartment"],
            "bedrooms":          [1, 2, 3, 4, 2],
            "bathrooms":         [1, 2, 3, 4, 2],
            "area_sqft":         [750, 1100, 2800, 3100, 1150],
            "listing_price":     [800_000, 1_200_000, 4_500_000, 5_100_000, 1_150_000],
            "dld_median_price":  [820_000, 1_250_000, 4_600_000, 5_000_000, 1_180_000],
            "transaction_year":  [2024, 2023, 2024, 2023, 2024],
            "has_dld_data":      [True, True, True, True, True],
            "median_annual_rent":[90_000, 130_000, 280_000, 350_000, 82_000],
            "build_year":        [2018, 2020, 2010, 2015, 2021],
            "sqft_bucket":       ["500–1000", "1000–2000", "2000–5000", "2000–5000", "1000–2000"],
            "source":            ["listings"] * 5,
        }
    )


# ─────────────────────────────────────────────────────────────────────────────
# add_price_per_sqft
# ─────────────────────────────────────────────────────────────────────────────

class TestAddPricePerSqft:
    def test_correct_calculation(self):
        df = pd.DataFrame({"listing_price": [1_000_000.0], "area_sqft": [1000.0]})
        result = add_price_per_sqft(df)
        assert "price_per_sqft" in result.columns
        assert result["price_per_sqft"].iloc[0] == pytest.approx(1000.0)

    def test_skips_if_already_exists(self):
        df = pd.DataFrame({
            "listing_price": [1_000_000.0],
            "area_sqft": [1000.0],
            "price_per_sqft": [999.0],      # pre-existing
        })
        result = add_price_per_sqft(df)
        assert result["price_per_sqft"].iloc[0] == 999.0  # unchanged

    def test_zero_area_produces_nan(self):
        df = pd.DataFrame({"listing_price": [500_000.0], "area_sqft": [0.0]})
        result = add_price_per_sqft(df)
        assert np.isnan(result["price_per_sqft"].iloc[0])


# ─────────────────────────────────────────────────────────────────────────────
# add_area_avg_price
# ─────────────────────────────────────────────────────────────────────────────

class TestAddAreaAvgPrice:
    def test_adds_area_avg_price_column(self):
        df = _make_merged_df()
        result = add_area_avg_price(df)
        assert "area_avg_price" in result.columns

    def test_downtown_avg_is_mean_of_its_listings(self):
        df = _make_merged_df()
        expected_avg = (800_000 + 1_200_000) / 2
        result = add_area_avg_price(df)
        dt_rows = result[result["community"] == "Downtown Dubai"]
        assert dt_rows["area_avg_price"].iloc[0] == pytest.approx(expected_avg)

    def test_missing_community_col_skips(self):
        df = pd.DataFrame({"listing_price": [100, 200, 300]})
        result = add_area_avg_price(df)
        assert "area_avg_price" not in result.columns


# ─────────────────────────────────────────────────────────────────────────────
# add_location_growth_rate
# ─────────────────────────────────────────────────────────────────────────────

class TestAddLocationGrowthRate:
    def test_adds_growth_rate_column(self):
        df = _make_merged_df()
        result = add_location_growth_rate(df)
        assert "location_growth_rate_pct" in result.columns

    def test_growth_rate_is_float(self):
        df = _make_merged_df()
        result = add_location_growth_rate(df)
        assert result["location_growth_rate_pct"].dtype in (float, "float64")

    def test_missing_dld_price_defaults_to_zero(self):
        df = pd.DataFrame({
            "community": ["Downtown", "Marina"],
            "listing_price": [1_000_000, 2_000_000],
        })
        result = add_location_growth_rate(df)
        assert "location_growth_rate_pct" in result.columns
        assert (result["location_growth_rate_pct"] == 0.0).all()


# ─────────────────────────────────────────────────────────────────────────────
# add_volatility
# ─────────────────────────────────────────────────────────────────────────────

class TestAddVolatility:
    def test_adds_volatility_column(self):
        df = _make_merged_df()
        # Need price_per_sqft_listing for volatility calculation
        df["price_per_sqft_listing"] = df["listing_price"] / df["area_sqft"]
        result = add_volatility(df)
        assert "ppsf_volatility" in result.columns

    def test_volatility_in_zero_to_one_range(self):
        df = _make_merged_df()
        df["price_per_sqft_listing"] = df["listing_price"] / df["area_sqft"]
        result = add_volatility(df)
        # Exclude NaN: single-member communities cannot compute std (expected NaN)
        non_null = result["ppsf_volatility"].dropna()
        assert len(non_null) > 0, "All volatility values are NaN"
        assert non_null.between(0, 1).all()

    def test_uniform_prices_give_zero_volatility(self):
        df = pd.DataFrame({
            "community": ["A", "A", "A"],
            "price_per_sqft_listing": [1000.0, 1000.0, 1000.0],
        })
        result = add_volatility(df)
        assert (result["ppsf_volatility"] == 0.0).all()


# ─────────────────────────────────────────────────────────────────────────────
# add_property_age_bucket
# ─────────────────────────────────────────────────────────────────────────────

class TestAddPropertyAgeBucket:
    def test_correct_bucket_assignment(self):
        df = pd.DataFrame({"build_year": [2022, 2016, 2010, 2000, 1990]})
        # reference year = 2024
        result = add_property_age_bucket(df)
        assert result["property_age_bucket"].tolist() == [
            "<5yr",     # 2 years old
            "5–10yr",   # 8 years old
            "10–20yr",  # 14 years old
            "20+yr",    # 24 years old
            "20+yr",    # 34 years old
        ]

    def test_missing_build_year_gives_unknown(self):
        df = pd.DataFrame({"listing_price": [100]})
        result = add_property_age_bucket(df)
        assert result["property_age_bucket"].iloc[0] == "Unknown"

    def test_nan_build_year_gives_unknown(self):
        df = pd.DataFrame({"build_year": [np.nan, 2020]})
        result = add_property_age_bucket(df)
        assert result["property_age_bucket"].iloc[0] == "Unknown"
        assert result["property_age_bucket"].iloc[1] == "<5yr"

    def test_property_age_column_present(self):
        df = pd.DataFrame({"build_year": [2018]})
        result = add_property_age_bucket(df)
        assert "property_age" in result.columns
        assert result["property_age"].iloc[0] == pytest.approx(6)


# ─────────────────────────────────────────────────────────────────────────────
# Encoders
# ─────────────────────────────────────────────────────────────────────────────

class TestEncoders:
    def test_bedroom_encoded_caps_at_5(self):
        df = pd.DataFrame({"bedrooms": [1, 2, 5, 7, 10]})
        result = encode_bedrooms(df)
        assert result["bedroom_encoded"].max() == 5

    def test_bathroom_encoded_caps_at_4(self):
        df = pd.DataFrame({"bathrooms": [1, 2, 4, 6, 8]})
        result = encode_bathrooms(df)
        assert result["bathroom_encoded"].max() == 4

    def test_property_type_apartment_encodes_to_zero(self):
        df = pd.DataFrame({"property_type": ["Apartment", "apartment", "APARTMENT"]})
        result = encode_property_type(df)
        assert (result["property_type_encoded"] == 0).all()

    def test_unknown_property_type_encodes_to_8(self):
        df = pd.DataFrame({"property_type": ["Chalet", "Caravan", "Unknown Type"]})
        result = encode_property_type(df)
        assert (result["property_type_encoded"] == 8).all()


# ─────────────────────────────────────────────────────────────────────────────
# run_feature_engineering (integration)
# ─────────────────────────────────────────────────────────────────────────────

class TestRunFeatureEngineering:
    def test_all_expected_columns_present(self):
        df = _make_merged_df()
        result = run_feature_engineering(df)
        expected_cols = [
            "area_avg_price",
            "location_growth_rate_pct",
            "ppsf_volatility",
            "property_age",
            "property_age_bucket",
            "bedroom_encoded",
            "property_type_encoded",
        ]
        for col in expected_cols:
            assert col in result.columns, f"Missing column: {col}"

    def test_output_has_same_row_count(self):
        df = _make_merged_df()
        result = run_feature_engineering(df)
        assert len(result) == len(df)

    def test_no_unexpected_all_null_columns(self):
        df = _make_merged_df()
        result = run_feature_engineering(df)
        all_null_cols = [c for c in result.columns if result[c].isnull().all()]
        assert all_null_cols == [], f"Entirely null columns found: {all_null_cols}"
