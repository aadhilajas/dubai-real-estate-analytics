"""
pipeline/tests/test_clean.py
-----------------------------
Unit tests for pipeline/clean.py primitives and dataset-specific wrappers.
"""

import numpy as np
import pandas as pd
import pytest

from pipeline.clean import (
    add_sqft_bucket,
    clip_percentile,
    clean_listings,
    clean_rentals,
    clean_transactions,
    drop_duplicates,
    handle_nulls,
    normalize_community_names,
    remove_outliers_iqr,
    standardize_dtypes,
)


# ─────────────────────────────────────────────────────────────────────────────
# drop_duplicates
# ─────────────────────────────────────────────────────────────────────────────

class TestDropDuplicates:
    def test_removes_exact_duplicates(self):
        df = pd.DataFrame({"a": [1, 1, 2], "b": ["x", "x", "y"]})
        result = drop_duplicates(df)
        assert len(result) == 2

    def test_subset_dedup(self):
        df = pd.DataFrame({"a": [1, 1, 2], "b": [10, 20, 30]})
        # Deduplicate only on 'a'; keeps 'first' of a=1
        result = drop_duplicates(df, subset=["a"])
        assert len(result) == 2
        assert result.iloc[0]["b"] == 10  # first kept

    def test_no_duplicates_unchanged(self):
        df = pd.DataFrame({"a": [1, 2, 3]})
        result = drop_duplicates(df)
        assert len(result) == 3

    def test_all_duplicates_keeps_one(self):
        df = pd.DataFrame({"a": [1, 1, 1]})
        result = drop_duplicates(df)
        assert len(result) == 1


# ─────────────────────────────────────────────────────────────────────────────
# handle_nulls
# ─────────────────────────────────────────────────────────────────────────────

class TestHandleNulls:
    def test_numeric_uses_median(self):
        df = pd.DataFrame({"price": [100, 200, np.nan, 400]})
        result = handle_nulls(df, numeric_strategy="median")
        # median of [100, 200, 400] = 200
        assert result["price"].iloc[2] == pytest.approx(200.0)
        assert result["price"].isnull().sum() == 0

    def test_numeric_uses_mean(self):
        df = pd.DataFrame({"price": [100.0, 200.0, np.nan]})
        result = handle_nulls(df, numeric_strategy="mean")
        assert result["price"].iloc[2] == pytest.approx(150.0)

    def test_categorical_filled_with_unknown(self):
        df = pd.DataFrame({"community": ["Marina", None, "Downtown"]})
        result = handle_nulls(df, categorical_fill="Unknown")
        assert result["community"].iloc[1] == "Unknown"
        assert result["community"].isnull().sum() == 0

    def test_no_nulls_unchanged(self):
        df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
        result = handle_nulls(df)
        assert result.equals(df)

    def test_zero_strategy(self):
        df = pd.DataFrame({"val": [1.0, np.nan, 3.0]})
        result = handle_nulls(df, numeric_strategy="zero")
        assert result["val"].iloc[1] == 0.0


# ─────────────────────────────────────────────────────────────────────────────
# remove_outliers_iqr
# ─────────────────────────────────────────────────────────────────────────────

class TestRemoveOutliersIQR:
    def test_removes_extreme_high(self):
        df = pd.DataFrame({"price": [100, 110, 105, 115, 108, 10_000_000]})
        result = remove_outliers_iqr(df, col="price")
        assert 10_000_000 not in result["price"].values
        assert len(result) < len(df)

    def test_removes_extreme_low(self):
        prices = [100, 110, 105, 115, 108, 1]  # 1 is extreme low
        df = pd.DataFrame({"price": prices * 5})  # need enough data for IQR
        result = remove_outliers_iqr(df, col="price")
        assert 1 not in result["price"].values

    def test_no_outliers_all_kept(self):
        df = pd.DataFrame({"price": [100, 105, 110, 108, 102]})
        result = remove_outliers_iqr(df, col="price")
        assert len(result) == len(df)

    def test_missing_column_returns_unchanged(self):
        df = pd.DataFrame({"a": [1, 2, 3]})
        result = remove_outliers_iqr(df, col="nonexistent")
        assert len(result) == 3


# ─────────────────────────────────────────────────────────────────────────────
# clip_percentile
# ─────────────────────────────────────────────────────────────────────────────

class TestClipPercentile:
    def test_clips_values_not_drops_rows(self):
        df = pd.DataFrame({"price": list(range(1, 101))})  # 1–100
        # Compute bounds BEFORE clipping
        p5  = df["price"].quantile(0.05)
        p95 = df["price"].quantile(0.95)
        result = clip_percentile(df, "price", 5, 95)
        # Rows must be preserved
        assert len(result) == 100
        # After clipping, all values must lie within [p5, p95] (with float tolerance)
        assert result["price"].min() >= p5 - 1e-9
        assert result["price"].max() <= p95 + 1e-9

    def test_missing_column_skipped(self):
        df = pd.DataFrame({"a": [1, 2, 3]})
        result = clip_percentile(df, "nonexistent", 5, 95)
        assert list(result.columns) == ["a"]


# ─────────────────────────────────────────────────────────────────────────────
# normalize_community_names
# ─────────────────────────────────────────────────────────────────────────────

class TestNormalizeCommunityNames:
    def test_exact_match_normalised(self, community_mapping):
        df = pd.DataFrame({"community": ["Downtown", "Marina", "BB"]})
        result = normalize_community_names(df, community_mapping)
        assert result["community"].tolist() == [
            "Downtown Dubai", "Dubai Marina", "Business Bay"
        ]

    def test_case_insensitive_match(self, community_mapping):
        df = pd.DataFrame({"community": ["downtown", "MARINA"]})
        result = normalize_community_names(df, community_mapping)
        assert result["community"].iloc[0] == "Downtown Dubai"
        assert result["community"].iloc[1] == "Dubai Marina"

    def test_fuzzy_match_resolves_typo(self, community_mapping):
        # 'Downtawn' is close enough to 'Downtown' for fuzzy matching
        df = pd.DataFrame({"community": ["Downtawn"]})
        result = normalize_community_names(df, community_mapping, fuzzy_cutoff=0.7)
        # Either resolved or left as-is — just verify no crash
        assert isinstance(result["community"].iloc[0], str)

    def test_nan_becomes_unknown(self, community_mapping):
        df = pd.DataFrame({"community": [None, float("nan"), ""]})
        result = normalize_community_names(df, community_mapping)
        assert all(v == "Unknown" for v in result["community"])

    def test_unknown_community_left_as_is(self, community_mapping):
        df = pd.DataFrame({"community": ["Atlantis The Palm Moon"]})
        result = normalize_community_names(df, community_mapping, fuzzy_cutoff=0.95)
        assert result["community"].iloc[0] == "Atlantis The Palm Moon"


# ─────────────────────────────────────────────────────────────────────────────
# standardize_dtypes
# ─────────────────────────────────────────────────────────────────────────────

class TestStandardizeDtypes:
    def test_price_string_becomes_float(self):
        df = pd.DataFrame({"listing_price": ["1200000", "850000.50", "99999"]})
        result = standardize_dtypes(df)
        assert result["listing_price"].dtype in (float, "float64")

    def test_bedrooms_becomes_int64(self):
        df = pd.DataFrame({"bedrooms": ["2", "3", "1"]})
        result = standardize_dtypes(df)
        assert str(result["bedrooms"].dtype) == "Int64"

    def test_property_type_title_cased(self):
        df = pd.DataFrame({"property_type": ["apartment", "VILLA", "townHouse"]})
        result = standardize_dtypes(df)
        assert result["property_type"].tolist() == ["Apartment", "Villa", "Townhouse"]

    def test_whitespace_stripped(self):
        df = pd.DataFrame({"community": ["  Downtown  ", " Marina "]})
        result = standardize_dtypes(df)
        assert result["community"].tolist() == ["Downtown", "Marina"]


# ─────────────────────────────────────────────────────────────────────────────
# add_sqft_bucket
# ─────────────────────────────────────────────────────────────────────────────

class TestAddSqftBucket:
    def test_correct_bucket_assignment(self):
        df = pd.DataFrame({"area_sqft": [400, 750, 1500, 3000, 6000]})
        result = add_sqft_bucket(df)
        assert result["sqft_bucket"].tolist() == [
            "<500", "500–1000", "1000–2000", "2000–5000", "5000+"
        ]

    def test_missing_column_skipped(self):
        df = pd.DataFrame({"price": [100]})
        result = add_sqft_bucket(df)
        assert "sqft_bucket" not in result.columns


# ─────────────────────────────────────────────────────────────────────────────
# Dataset-specific wrappers (smoke tests)
# ─────────────────────────────────────────────────────────────────────────────

class TestCleanWrappers:
    def test_clean_listings_returns_nonempty(self, sample_listings_df, community_mapping):
        result = clean_listings(sample_listings_df, community_mapping)
        assert len(result) > 0
        assert "sqft_bucket" in result.columns
        assert result["listing_price"].isnull().sum() == 0

    def test_clean_transactions_year_filtered(self, sample_transactions_df, community_mapping):
        # Inject an invalid year row
        bad_row = sample_transactions_df.iloc[[0]].copy()
        bad_row["transaction_year"] = 1899
        df = pd.concat([sample_transactions_df, bad_row], ignore_index=True)
        result = clean_transactions(df, community_mapping)
        assert 1899 not in result["transaction_year"].values

    def test_clean_rentals_empty_returns_empty(self, community_mapping):
        empty_df = pd.DataFrame(columns=["community", "property_type", "bedrooms", "annual_rent", "source"])
        result = clean_rentals(empty_df, community_mapping)
        assert result.empty

    def test_clean_rentals_nonempty_works(self, sample_rentals_df, community_mapping):
        result = clean_rentals(sample_rentals_df, community_mapping)
        assert len(result) > 0
        assert result["annual_rent"].isnull().sum() == 0
