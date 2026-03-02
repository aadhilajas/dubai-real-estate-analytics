"""
pipeline/tests/test_train.py
-----------------------------
Unit tests for pipeline/train.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from pipeline.train import (
    build_preprocessor,
    evaluate_on_split,
    select_best_model,
    split_data,
    train_all_models,
)


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────


@pytest.fixture
def synthetic_df() -> pd.DataFrame:
    """
    200-row synthetic DataFrame that mirrors the feature-engineered output.
    Uses deterministic random seed for reproducibility.
    """
    rng = np.random.default_rng(42)
    n = 200

    area_sqft = rng.uniform(400, 4000, n)
    bedrooms  = rng.integers(0, 6, n).astype(float)
    # Price is a (noisy) linear function of area and bedrooms
    listing_price = area_sqft * 1100 + bedrooms * 80_000 + rng.normal(0, 50_000, n)
    listing_price = listing_price.clip(200_000, 20_000_000)

    return pd.DataFrame({
        "community":              rng.choice(["Downtown Dubai", "Dubai Marina", "JVC", "Business Bay"], n),
        "property_type":          rng.choice(["Apartment", "Villa", "Townhouse"], n),
        "bedrooms":               bedrooms,
        "bathrooms":              rng.integers(1, 5, n).astype(float),
        "area_sqft":              area_sqft,
        "listing_price":          listing_price,
        "dld_median_price":       listing_price * rng.uniform(0.9, 1.1, n),
        "property_age":           rng.uniform(1, 25, n),
        "price_per_sqft_listing": listing_price / area_sqft,
        "area_avg_price":         listing_price * rng.uniform(0.95, 1.05, n),
        "area_median_ppsf":       (listing_price / area_sqft) * rng.uniform(0.95, 1.05, n),
        "location_growth_rate_pct": rng.uniform(-5, 15, n),
        "ppsf_volatility":        rng.uniform(0, 0.5, n),
        "rental_yield_pct":       rng.uniform(3, 10, n),
        "roi_estimate_pct":       rng.uniform(1, 8, n),
        "dld_price_per_sqft":     rng.uniform(800, 2500, n),
        "dld_transaction_count":  rng.integers(5, 200, n).astype(float),
        "bedroom_encoded":        bedrooms.astype(int).clip(0, 5),
        "bathroom_encoded":       rng.integers(1, 5, n).clip(0, 4),
        "property_type_encoded":  rng.integers(0, 3, n),
        "sqft_bucket":            pd.cut(
                                      area_sqft,
                                      bins=[0, 500, 1000, 2000, 5000, np.inf],
                                      labels=["<500","500–1000","1000–2000","2000–5000","5000+"],
                                  ).astype(str),
        "property_age_bucket":    rng.choice(["<5yr","5–10yr","10–20yr","20+yr"], n),
    })


# ─────────────────────────────────────────────────────────────────────────────
# build_preprocessor
# ─────────────────────────────────────────────────────────────────────────────

class TestBuildPreprocessor:
    def test_returns_column_transformer_and_cols(self, synthetic_df):
        from sklearn.compose import ColumnTransformer
        preprocessor, feature_cols = build_preprocessor(synthetic_df)
        assert hasattr(preprocessor, "fit_transform")
        assert len(feature_cols) > 0

    def test_feature_cols_exclude_target(self, synthetic_df):
        _, feature_cols = build_preprocessor(synthetic_df)
        assert "listing_price" not in feature_cols

    def test_can_fit_transform(self, synthetic_df):
        preprocessor, feature_cols = build_preprocessor(synthetic_df)
        X = synthetic_df[feature_cols]
        result = preprocessor.fit_transform(X)
        assert result.shape[0] == len(synthetic_df)
        assert result.shape[1] > 0


# ─────────────────────────────────────────────────────────────────────────────
# split_data
# ─────────────────────────────────────────────────────────────────────────────

class TestSplitData:
    def test_correct_split_sizes(self, synthetic_df):
        _, feature_cols = build_preprocessor(synthetic_df)
        X_train, X_val, X_test, y_train, y_val, y_test = split_data(synthetic_df, feature_cols)
        total = len(X_train) + len(X_val) + len(X_test)
        assert total == len(synthetic_df)

    def test_train_is_largest_split(self, synthetic_df):
        _, feature_cols = build_preprocessor(synthetic_df)
        X_train, X_val, X_test, *_ = split_data(synthetic_df, feature_cols)
        assert len(X_train) > len(X_val)
        assert len(X_train) > len(X_test)

    def test_val_and_test_approximately_equal(self, synthetic_df):
        _, feature_cols = build_preprocessor(synthetic_df)
        _, X_val, X_test, *_ = split_data(synthetic_df, feature_cols)
        # Val and test should be within 1 row of each other
        assert abs(len(X_val) - len(X_test)) <= 2

    def test_no_overlap_between_splits(self, synthetic_df):
        _, feature_cols = build_preprocessor(synthetic_df)
        X_train, X_val, X_test, *_ = split_data(synthetic_df, feature_cols)
        train_idx = set(X_train.index)
        val_idx   = set(X_val.index)
        test_idx  = set(X_test.index)
        assert train_idx.isdisjoint(val_idx)
        assert train_idx.isdisjoint(test_idx)
        assert val_idx.isdisjoint(test_idx)

    def test_raises_if_target_missing(self, synthetic_df):
        df_no_target = synthetic_df.drop(columns=["listing_price"])
        _, feature_cols = build_preprocessor(synthetic_df)
        with pytest.raises(ValueError, match="Target column"):
            split_data(df_no_target, feature_cols)


# ─────────────────────────────────────────────────────────────────────────────
# train_all_models
# ─────────────────────────────────────────────────────────────────────────────

class TestTrainAllModels:
    def test_returns_three_models(self, synthetic_df):
        preprocessor, feature_cols = build_preprocessor(synthetic_df)
        X_train, _, _, y_train, _, _ = split_data(synthetic_df, feature_cols)
        trained = train_all_models(X_train, y_train, preprocessor)
        assert len(trained) == 3

    def test_all_models_have_pipeline(self, synthetic_df):
        preprocessor, feature_cols = build_preprocessor(synthetic_df)
        X_train, _, _, y_train, _, _ = split_data(synthetic_df, feature_cols)
        trained = train_all_models(X_train, y_train, preprocessor)
        for name, info in trained.items():
            assert isinstance(info["pipeline"], Pipeline), f"{name} is not a Pipeline"

    def test_all_models_have_cv_metrics(self, synthetic_df):
        preprocessor, feature_cols = build_preprocessor(synthetic_df)
        X_train, _, _, y_train, _, _ = split_data(synthetic_df, feature_cols)
        trained = train_all_models(X_train, y_train, preprocessor)
        for name, info in trained.items():
            assert "cv_rmse_mean" in info["cv_metrics"], f"{name} missing CV RMSE"
            assert "cv_r2_mean"   in info["cv_metrics"], f"{name} missing CV R2"

    def test_models_can_predict(self, synthetic_df):
        preprocessor, feature_cols = build_preprocessor(synthetic_df)
        X_train, X_val, _, y_train, _, _ = split_data(synthetic_df, feature_cols)
        trained = train_all_models(X_train, y_train, preprocessor)
        for name, info in trained.items():
            preds = info["pipeline"].predict(X_val)
            assert len(preds) == len(X_val), f"{name} prediction length mismatch"
            assert not np.isnan(preds).any(), f"{name} produced NaN predictions"


# ─────────────────────────────────────────────────────────────────────────────
# evaluate_on_split
# ─────────────────────────────────────────────────────────────────────────────

class TestEvaluateOnSplit:
    def test_returns_all_five_metrics(self, synthetic_df):
        preprocessor, feature_cols = build_preprocessor(synthetic_df)
        X_train, X_val, _, y_train, y_val, _ = split_data(synthetic_df, feature_cols)
        trained = train_all_models(X_train, y_train, preprocessor)
        pipeline = trained["RandomForest"]["pipeline"]
        metrics = evaluate_on_split(pipeline, X_val, y_val)
        for key in ("mae", "rmse", "mape", "r2", "med_ae"):
            assert key in metrics, f"Missing metric: {key}"

    def test_mae_less_than_rmse(self, synthetic_df):
        # MAE ≤ RMSE always (convexity)
        preprocessor, feature_cols = build_preprocessor(synthetic_df)
        X_train, X_val, _, y_train, y_val, _ = split_data(synthetic_df, feature_cols)
        trained = train_all_models(X_train, y_train, preprocessor)
        pipeline = trained["GradientBoosting"]["pipeline"]
        metrics = evaluate_on_split(pipeline, X_val, y_val)
        assert metrics["mae"] <= metrics["rmse"]

    def test_r2_reasonable(self, synthetic_df):
        # Synthetic data has a clear signal; R² should be positive
        preprocessor, feature_cols = build_preprocessor(synthetic_df)
        X_train, X_val, _, y_train, y_val, _ = split_data(synthetic_df, feature_cols)
        trained = train_all_models(X_train, y_train, preprocessor)
        pipeline = trained["GradientBoosting"]["pipeline"]
        metrics = evaluate_on_split(pipeline, X_val, y_val)
        assert metrics["r2"] > 0.0, f"R² too low: {metrics['r2']}"


# ─────────────────────────────────────────────────────────────────────────────
# select_best_model
# ─────────────────────────────────────────────────────────────────────────────

class TestSelectBestModel:
    def test_returns_valid_best_name(self, synthetic_df):
        preprocessor, feature_cols = build_preprocessor(synthetic_df)
        X_train, X_val, _, y_train, y_val, _ = split_data(synthetic_df, feature_cols)
        trained = train_all_models(X_train, y_train, preprocessor)
        best_name, best_pipeline, results = select_best_model(trained, X_val, y_val)
        assert best_name in trained

    def test_best_has_lowest_val_rmse(self, synthetic_df):
        preprocessor, feature_cols = build_preprocessor(synthetic_df)
        X_train, X_val, _, y_train, y_val, _ = split_data(synthetic_df, feature_cols)
        trained = train_all_models(X_train, y_train, preprocessor)
        best_name, _, results = select_best_model(trained, X_val, y_val)
        best_rmse = results[best_name]["val_metrics"]["rmse"]
        for name, info in results.items():
            if name.startswith("_"):
                continue
            assert results[name]["val_metrics"]["rmse"] >= best_rmse

    def test_all_models_have_val_metrics(self, synthetic_df):
        preprocessor, feature_cols = build_preprocessor(synthetic_df)
        X_train, X_val, _, y_train, y_val, _ = split_data(synthetic_df, feature_cols)
        trained = train_all_models(X_train, y_train, preprocessor)
        _, _, results = select_best_model(trained, X_val, y_val)
        for name, info in results.items():
            if name.startswith("_"):
                continue
            assert "val_metrics" in info
            assert "cv_metrics"  in info
