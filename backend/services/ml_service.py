"""
backend/services/ml_service.py
--------------------------------
ML inference service.

Responsibilities:
  - Load the trained sklearn Pipeline from disk on first use (lazy singleton)
  - Assemble a feature DataFrame from the incoming PropertyInput
  - Run inference and return predicted price + confidence interval
  - Expose model name / version metadata

Design notes:
  - Model is loaded once per process and cached in module-level state.
  - A reload() function allows hot-swapping the model without restarting.
  - Confidence intervals are approximated via the forest's per-tree predictions
    (for RandomForest) or a fixed CV-derived uncertainty band (for other models).
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from backend.config import get_settings

log = logging.getLogger("backend.services.ml_service")

_MODEL: Pipeline | None = None
_MODEL_LOADED_AT: float | None = None
_MODEL_VERSION: str = "1.0.0"
_MODEL_NAME: str = "unknown"


# ─────────────────────────────────────────────────────────────────────────────
# Model loading
# ─────────────────────────────────────────────────────────────────────────────


def load_model(model_path: Path | None = None) -> Pipeline:
    """
    Load the trained sklearn Pipeline from disk and cache it in module state.

    Args:
        model_path: Explicit path override (defaults to settings.model_path).

    Returns:
        Loaded sklearn Pipeline.

    Raises:
        FileNotFoundError: If the .pkl file does not exist.
        RuntimeError:      If the file is found but cannot be loaded.
    """
    import joblib

    settings = get_settings()
    path = model_path or settings.model_path

    if not path.exists():
        raise FileNotFoundError(
            f"Model file not found: {path}. "
            "Run the training pipeline first: "
            "python -m pipeline.run_pipeline"
        )

    try:
        pipeline = joblib.load(path)
    except Exception as exc:
        raise RuntimeError(f"Failed to load model from {path}: {exc}") from exc

    log.info("ML model loaded from %s", path)
    return pipeline


def get_model() -> Pipeline:
    """
    Return the cached model, loading it on first call.

    Thread-safety note: Python's GIL ensures the assignment is atomic for
    simple module-level variables, which is sufficient for a single-process
    async server.
    """
    global _MODEL, _MODEL_LOADED_AT, _MODEL_NAME

    if _MODEL is None:
        _MODEL = load_model()
        _MODEL_LOADED_AT = time.time()
        # Extract model name from the pipeline's last step
        last_step_name = _MODEL.steps[-1][0] if _MODEL.steps else "unknown"
        last_step_obj  = _MODEL.steps[-1][1] if _MODEL.steps else None
        _MODEL_NAME = (
            type(last_step_obj).__name__ if last_step_obj else last_step_name
        )
        log.info("Cached model: %s", _MODEL_NAME)

    return _MODEL


def reload_model(model_path: Path | None = None) -> str:
    """
    Force-reload the model from disk (e.g. after retraining).

    Returns the model name string.
    """
    global _MODEL, _MODEL_LOADED_AT, _MODEL_NAME

    _MODEL = load_model(model_path)
    _MODEL_LOADED_AT = time.time()
    last_step_obj = _MODEL.steps[-1][1] if _MODEL.steps else None
    _MODEL_NAME = type(last_step_obj).__name__ if last_step_obj else "unknown"
    log.info("Model reloaded: %s", _MODEL_NAME)
    return _MODEL_NAME


def is_model_loaded() -> bool:
    """Return True if the model has been loaded."""
    return _MODEL is not None


# ─────────────────────────────────────────────────────────────────────────────
# Feature assembly
# ─────────────────────────────────────────────────────────────────────────────


def _build_feature_row(prop_data: dict) -> pd.DataFrame:
    """
    Transform a PropertyInput dict into a one-row DataFrame that matches
    the feature columns expected by the trained pipeline.

    Any feature not present in ``prop_data`` is filled with ``np.nan`` —
    the pipeline's SimpleImputer handles missing values gracefully.
    """
    from pipeline.config import (
        CATEGORICAL_FEATURES,
        NUMERIC_FEATURES,
        ORDINAL_FEATURES,
        REFERENCE_YEAR,
    )

    # Derived features
    listing_price = prop_data.get("listing_price") or np.nan
    area_sqft     = prop_data.get("area_sqft", 0) or 1  # avoid div0
    build_year    = prop_data.get("build_year")
    annual_rent   = prop_data.get("annual_rent")
    dld_price     = prop_data.get("dld_median_price")

    price_per_sqft_listing = (
        listing_price / area_sqft if listing_price and area_sqft else np.nan
    )
    property_age = (
        float(REFERENCE_YEAR - build_year) if build_year else np.nan
    )
    rental_yield = (
        (annual_rent / listing_price * 100)
        if annual_rent and listing_price and listing_price > 0
        else np.nan
    )
    roi_estimate = (
        rental_yield - 1.5  # opex = 1.5% of price
        if rental_yield else np.nan
    )
    dld_ppsf = (
        dld_price / area_sqft if dld_price and area_sqft else np.nan
    )

    # Sqft bucket (must match pipeline.config.SQFT_LABELS)
    sqft_bucket = _get_sqft_bucket(area_sqft)
    age_bucket  = _get_age_bucket(property_age)

    # Ordinal encoding — mirrors pipeline/feature_engineering.py
    bedroom_encoded    = min(int(prop_data.get("bedrooms", 0)), 5)
    bathroom_encoded   = min(int(prop_data.get("bathrooms", 1)), 4)
    pt_encoded         = _encode_property_type(prop_data.get("property_type", ""))

    row = {
        # Numeric
        "area_sqft":                area_sqft,
        "bedrooms":                 prop_data.get("bedrooms", 0),
        "bathrooms":                prop_data.get("bathrooms", 1),
        "property_age":             property_age,
        "price_per_sqft_listing":   price_per_sqft_listing,
        "area_avg_price":           listing_price,   # no aggregate available at serving time
        "area_median_ppsf":         price_per_sqft_listing,
        "location_growth_rate_pct": prop_data.get("location_growth_rate_pct", np.nan),
        "ppsf_volatility":          prop_data.get("ppsf_volatility", np.nan),
        "dld_median_price":         dld_price if dld_price else np.nan,
        "dld_price_per_sqft":       dld_ppsf,
        "dld_transaction_count":    np.nan,   # not available at serving time
        "rental_yield_pct":         rental_yield if rental_yield else np.nan,
        "roi_estimate_pct":         roi_estimate if roi_estimate else np.nan,
        # Categorical
        "property_type":            prop_data.get("property_type", "Unknown"),
        "sqft_bucket":              sqft_bucket,
        "property_age_bucket":      age_bucket,
        # Ordinal
        "bedroom_encoded":          bedroom_encoded,
        "bathroom_encoded":         bathroom_encoded,
        "property_type_encoded":    pt_encoded,
    }

    return pd.DataFrame([row])


def _get_sqft_bucket(sqft: float) -> str:
    if sqft < 500:
        return "<500"
    elif sqft < 1000:
        return "500–1000"
    elif sqft < 2000:
        return "1000–2000"
    elif sqft < 5000:
        return "2000–5000"
    else:
        return "5000+"


def _get_age_bucket(age: float) -> str:
    if np.isnan(age):
        return "Unknown"
    elif age < 5:
        return "<5yr"
    elif age < 10:
        return "5–10yr"
    elif age < 20:
        return "10–20yr"
    else:
        return "20+yr"


_PROPERTY_TYPE_MAP = {
    "apartment": 0, "flat": 0,
    "villa":     1,
    "townhouse": 2,
    "penthouse": 3,
    "studio":    4,
    "duplex":    5,
    "loft":      6,
    "chalet":    7,
}


def _encode_property_type(pt: str) -> int:
    return _PROPERTY_TYPE_MAP.get(pt.lower().strip(), 8)


# ─────────────────────────────────────────────────────────────────────────────
# Prediction result
# ─────────────────────────────────────────────────────────────────────────────


class PredictionResult(NamedTuple):
    """Container for model prediction output."""
    predicted_price:          float
    price_per_sqft:           float
    confidence_interval_low:  float
    confidence_interval_high: float
    model_name:               str
    model_version:            str
    feature_snapshot:         dict


# ─────────────────────────────────────────────────────────────────────────────
# Inference
# ─────────────────────────────────────────────────────────────────────────────


def predict_price(prop_data: dict) -> PredictionResult:
    """
    Run price prediction for a single property.

    Args:
        prop_data: Dict representation of the PropertyInput (``model.model_dump()``).

    Returns:
        PredictionResult NamedTuple.

    Raises:
        RuntimeError: If the model fails to produce a valid prediction.
    """
    model = get_model()
    X = _build_feature_row(prop_data)
    feature_snapshot = X.to_dict(orient="records")[0]

    try:
        y_pred = model.predict(X)
        predicted = float(y_pred[0])
    except Exception as exc:
        log.error("Model inference failed: %s", exc, exc_info=True)
        raise RuntimeError(f"Model inference error: {exc}") from exc

    if predicted <= 0 or np.isnan(predicted):
        raise RuntimeError(
            f"Model returned an invalid price prediction: {predicted}. "
            "Check that the model was trained on this feature schema."
        )

    # Confidence interval — use per-tree predictions for RandomForest
    ci_low, ci_high = _compute_confidence_interval(model, X, predicted)

    area_sqft = float(X["area_sqft"].iloc[0]) or 1.0
    ppsf      = round(predicted / area_sqft, 2)

    return PredictionResult(
        predicted_price=round(predicted, 0),
        price_per_sqft=ppsf,
        confidence_interval_low=round(ci_low, 0),
        confidence_interval_high=round(ci_high, 0),
        model_name=_MODEL_NAME,
        model_version=_MODEL_VERSION,
        feature_snapshot=feature_snapshot,
    )


def _compute_confidence_interval(
    pipeline: Pipeline,
    X: pd.DataFrame,
    predicted: float,
    alpha: float = 0.10,   # 90% CI
) -> tuple[float, float]:
    """
    Attempt to compute a confidence interval.

    - RandomForest: use the spread of per-tree predictions.
    - Other models: apply a fixed ±15% uncertainty band.

    Returns:
        (low, high)
    """
    try:
        model = pipeline.steps[-1][1]
        if hasattr(model, "estimators_"):
            # RandomForest — get predictions from each tree
            preprocessor = pipeline.steps[0][1]
            X_transformed = preprocessor.transform(X)
            tree_preds = np.array([
                est.predict(X_transformed)[0]
                for est in model.estimators_
            ])
            low  = float(np.percentile(tree_preds, alpha / 2 * 100))
            high = float(np.percentile(tree_preds, (1 - alpha / 2) * 100))
            return low, high
    except Exception as exc:
        log.debug("Tree-based CI failed, using fallback: %s", exc)

    # Fallback: ±15% band
    return predicted * 0.85, predicted * 1.15
