"""
pipeline/train.py
-----------------
ML training layer: build preprocessor → train 3 regression models →
cross-validate → compare on validation set → select & save best model.

Models trained
--------------
    1. LinearRegression         (baseline)
    2. RandomForestRegressor    (ensemble, non-linear)
    3. GradientBoostingRegressor(boosting, robust non-linear)

Public API
----------
    build_preprocessor(df)        -> ColumnTransformer
    split_data(df)                -> X_train, X_val, X_test, y_train, y_val, y_test
    train_all_models(X_train, y_train, preprocessor) -> dict[str, Pipeline]
    select_best_model(trained, X_val, y_val) -> (name, Pipeline, metrics_dict)
    save_model(model, path)
    save_preprocessor(preprocessor, path)
    run_training(df)              -> (best_name, best_pipeline, report)
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from pipeline.config import (
    BEST_MODEL_PATH,
    CATEGORICAL_FEATURES,
    CV_FOLDS,
    EVAL_REPORT_PATH,
    GRADIENT_BOOSTING_PARAMS,
    MODELS_DIR,
    NUMERIC_FEATURES,
    ORDINAL_FEATURES,
    PREPROCESSOR_PATH,
    PRICE_TARGET,
    RANDOM_FOREST_PARAMS,
    RANDOM_STATE,
    TEST_SIZE,
    TRAIN_SIZE,
    VAL_SIZE,
)
from pipeline.logger import get_logger

log = get_logger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Feature selection helpers
# ─────────────────────────────────────────────────────────────────────────────


def _available_features(
    df: pd.DataFrame,
    feature_lists: list[list[str]],
) -> list[str]:
    """
    Return only the feature names that actually exist in *df*.
    Logs a warning for any feature declared in config but absent from the data.
    """
    all_declared = [f for lst in feature_lists for f in lst]
    available = [f for f in all_declared if f in df.columns]
    missing = set(all_declared) - set(available)
    if missing:
        log.warning(
            "Features declared in config but not in dataset (will be skipped): %s",
            sorted(missing),
        )
    return available


def _split_feature_lists(
    df: pd.DataFrame,
) -> tuple[list[str], list[str], list[str]]:
    """
    Return (numeric_cols, cat_cols, ordinal_cols) filtered to those
    actually present in *df* and excluding the target column.
    """
    num_cols = [c for c in NUMERIC_FEATURES    if c in df.columns and c != PRICE_TARGET]
    cat_cols = [c for c in CATEGORICAL_FEATURES if c in df.columns]
    ord_cols = [c for c in ORDINAL_FEATURES     if c in df.columns]
    return num_cols, cat_cols, ord_cols


# ─────────────────────────────────────────────────────────────────────────────
# 2. Preprocessor
# ─────────────────────────────────────────────────────────────────────────────


def build_preprocessor(df: pd.DataFrame) -> tuple[ColumnTransformer, list[str]]:
    """
    Build a ``ColumnTransformer`` that:
      - Numeric features   → median impute → StandardScaler
      - Categorical features → constant-fill impute → OneHotEncoder (sparse=False)
      - Ordinal (int) features → median impute → no scaling (already integers)

    Args:
        df: The full feature DataFrame (pre-split) used to detect column presence.

    Returns:
        (preprocessor, all_feature_cols) where ``all_feature_cols`` is the
        ordered list of columns fed into the transformer.
    """
    num_cols, cat_cols, ord_cols = _split_feature_lists(df)

    log.info(
        "Preprocessor columns — numeric: %d, categorical: %d, ordinal: %d",
        len(num_cols), len(cat_cols), len(ord_cols),
    )

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    ordinal_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
    ])

    transformers: list[tuple] = []
    if num_cols:
        transformers.append(("numeric", numeric_pipeline, num_cols))
    if cat_cols:
        transformers.append(("categorical", categorical_pipeline, cat_cols))
    if ord_cols:
        transformers.append(("ordinal", ordinal_pipeline, ord_cols))

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",   # Drop any columns not in the lists
    )

    all_feature_cols = num_cols + cat_cols + ord_cols
    return preprocessor, all_feature_cols


# ─────────────────────────────────────────────────────────────────────────────
# 3. Data splitting
# ─────────────────────────────────────────────────────────────────────────────


def split_data(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str = PRICE_TARGET,
) -> tuple[
    pd.DataFrame, pd.DataFrame, pd.DataFrame,
    pd.Series,    pd.Series,    pd.Series,
]:
    """
    Perform a stratified 70/15/15 train/val/test split.

    Stratification is approximated by binning the target into deciles —
    this ensures each split has a representative price distribution.

    Args:
        df:          Feature-engineered, cleaned DataFrame.
        feature_cols: List of input feature columns to keep.
        target_col:  Name of the target variable column.

    Returns:
        (X_train, X_val, X_test, y_train, y_val, y_test)

    Raises:
        ValueError: If target column is missing or not enough rows.
    """
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in DataFrame.")

    # Drop rows where the target is null
    df_clean = df.dropna(subset=[target_col]).reset_index(drop=True)
    if len(df_clean) < 50:
        raise ValueError(
            f"Too few rows ({len(df_clean)}) after dropping null targets. "
            "Minimum 50 required for a meaningful train/val/test split."
        )

    # Ensure all feature_cols exist; fill missing columns with NaN
    for col in feature_cols:
        if col not in df_clean.columns:
            df_clean[col] = np.nan

    X = df_clean[feature_cols]
    y = df_clean[target_col]

    # Decile bins for stratification
    try:
        strat_bins = pd.qcut(y, q=10, labels=False, duplicates="drop")
    except ValueError:
        strat_bins = None  # Fall back to random split if binning fails
        log.warning("Stratification binning failed — using random split.")

    # First split: train vs (val+test)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y,
        test_size=(VAL_SIZE + TEST_SIZE),
        random_state=RANDOM_STATE,
        stratify=strat_bins if strat_bins is not None else None,
    )

    # Second split: val vs test (equal halves of the temp set)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        test_size=0.5,              # 50% of 30% = 15%
        random_state=RANDOM_STATE,
    )

    log.info(
        "Data split — train: %d | val: %d | test: %d",
        len(X_train), len(X_val), len(X_test),
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


# ─────────────────────────────────────────────────────────────────────────────
# 4. Model definitions
# ─────────────────────────────────────────────────────────────────────────────


def _build_model_pipelines(preprocessor: ColumnTransformer) -> dict[str, Pipeline]:
    """
    Return a dict of named sklearn Pipelines — each wraps the shared
    preprocessor with a different regression estimator.
    """
    return {
        "LinearRegression": Pipeline([
            ("preprocessor", preprocessor),
            ("model",        Ridge(alpha=1.0, random_state=RANDOM_STATE)),
        ]),
        "RandomForest": Pipeline([
            ("preprocessor", preprocessor),
            ("model",        RandomForestRegressor(**RANDOM_FOREST_PARAMS)),
        ]),
        "GradientBoosting": Pipeline([
            ("preprocessor", preprocessor),
            ("model",        GradientBoostingRegressor(**GRADIENT_BOOSTING_PARAMS)),
        ]),
    }


# ─────────────────────────────────────────────────────────────────────────────
# 5. Training with cross-validation
# ─────────────────────────────────────────────────────────────────────────────


def _cross_validate_model(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> dict[str, float]:
    """
    Run k-fold cross-validation on the training set.

    Returns:
        Dict with cv_rmse_mean, cv_rmse_std, cv_r2_mean.
    """
    kf = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    neg_mse_scores = cross_val_score(
        pipeline, X_train, y_train,
        scoring="neg_mean_squared_error",
        cv=kf, n_jobs=-1,
    )
    r2_scores = cross_val_score(
        pipeline, X_train, y_train,
        scoring="r2",
        cv=kf, n_jobs=-1,
    )

    rmse_scores = np.sqrt(-neg_mse_scores)
    return {
        "cv_rmse_mean": float(rmse_scores.mean()),
        "cv_rmse_std":  float(rmse_scores.std()),
        "cv_r2_mean":   float(r2_scores.mean()),
    }


def train_all_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    preprocessor: ColumnTransformer,
) -> dict[str, dict[str, Any]]:
    """
    Train all three model pipelines on the training set.
    Performs cross-validation on each before returning.

    Args:
        X_train:      Training features.
        y_train:      Training target.
        preprocessor: Fitted/unfitted ColumnTransformer (fitted during Pipeline.fit).

    Returns:
        Dict keyed by model name; each value has ``pipeline`` and ``cv_metrics``.
    """
    pipelines = _build_model_pipelines(preprocessor)
    results: dict[str, dict] = {}

    for name, pipeline in pipelines.items():
        log.info("Training %s ...", name)
        t0 = time.perf_counter()

        # Cross-validate BEFORE final fit (uses train set only)
        cv_metrics = _cross_validate_model(pipeline, X_train, y_train)
        log.info(
            "  %s CV — RMSE: %.0f ± %.0f | R²: %.4f",
            name, cv_metrics["cv_rmse_mean"], cv_metrics["cv_rmse_std"],
            cv_metrics["cv_r2_mean"],
        )

        # Final fit on full training set
        pipeline.fit(X_train, y_train)
        elapsed = time.perf_counter() - t0
        log.info("  %s trained in %.1f s", name, elapsed)

        results[name] = {
            "pipeline":   pipeline,
            "cv_metrics": cv_metrics,
            "train_time_s": round(elapsed, 2),
        }

    return results


# ─────────────────────────────────────────────────────────────────────────────
# 6. Validation evaluation & best model selection
# ─────────────────────────────────────────────────────────────────────────────


def evaluate_on_split(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    split_name: str = "val",
) -> dict[str, float]:
    """
    Evaluate a trained pipeline on a data split.

    Returns:
        Dict with mae, rmse, mape, r2, med_ae.
    """
    y_pred = pipeline.predict(X)
    mae  = mean_absolute_error(y, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y, y_pred)))
    r2   = r2_score(y, y_pred)
    # MAPE — guard against zero targets
    mask = y != 0
    mape = float(np.mean(np.abs((y[mask] - y_pred[mask]) / y[mask])) * 100)
    med_ae = float(np.median(np.abs(y - y_pred)))

    log.info(
        "[%s] %s → MAE=%.0f | RMSE=%.0f | MAPE=%.2f%% | R²=%.4f | MedAE=%.0f",
        split_name, pipeline.steps[-1][0], mae, rmse, mape, r2, med_ae,
    )
    return {
        "mae":    round(mae, 2),
        "rmse":   round(rmse, 2),
        "mape":   round(mape, 4),
        "r2":     round(r2, 4),
        "med_ae": round(med_ae, 2),
    }


def select_best_model(
    trained: dict[str, dict],
    X_val: pd.DataFrame,
    y_val: pd.Series,
) -> tuple[str, Pipeline, dict]:
    """
    Evaluate all trained models on the validation set and return the
    model with the lowest validation RMSE.

    Args:
        trained: Output of :func:`train_all_models`.
        X_val:   Validation features.
        y_val:   Validation targets.

    Returns:
        (best_model_name, best_pipeline, full_results_dict)
        where ``full_results_dict`` maps model_name → {cv_metrics, val_metrics, ...}.
    """
    log.info("── Evaluating models on validation set ──")
    full_results: dict[str, dict] = {}

    for name, info in trained.items():
        val_metrics = evaluate_on_split(info["pipeline"], X_val, y_val, split_name=f"val/{name}")
        full_results[name] = {
            "cv_metrics":    info["cv_metrics"],
            "val_metrics":   val_metrics,
            "train_time_s":  info["train_time_s"],
        }

    # Select by lowest validation RMSE
    best_name = min(
        full_results,
        key=lambda n: full_results[n]["val_metrics"]["rmse"],
    )
    best_pipeline = trained[best_name]["pipeline"]
    log.info("Best model: %s (val RMSE = %.0f)", best_name, full_results[best_name]["val_metrics"]["rmse"])

    return best_name, best_pipeline, full_results


# ─────────────────────────────────────────────────────────────────────────────
# 7. Persistence
# ─────────────────────────────────────────────────────────────────────────────


def save_model(pipeline: Pipeline, path: Path = BEST_MODEL_PATH) -> None:
    """Serialize the best pipeline to disk using joblib."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path)
    log.info("Best model saved to: %s (%.1f KB)", path, path.stat().st_size / 1024)


def load_model(path: Path = BEST_MODEL_PATH) -> Pipeline:
    """Load a serialized pipeline from disk."""
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")
    pipeline = joblib.load(path)
    log.info("Model loaded from: %s", path)
    return pipeline


def save_preprocessor(preprocessor: ColumnTransformer, path: Path = PREPROCESSOR_PATH) -> None:
    """Serialize the standalone preprocessor (useful for serving layer)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, path)
    log.info("Preprocessor saved to: %s", path)


# ─────────────────────────────────────────────────────────────────────────────
# 8. Orchestrator
# ─────────────────────────────────────────────────────────────────────────────


def run_training(
    df: pd.DataFrame,
    model_path: Path = BEST_MODEL_PATH,
    preprocessor_path: Path = PREPROCESSOR_PATH,
    report_path: Path = EVAL_REPORT_PATH,
) -> tuple[str, Pipeline, dict]:
    """
    Full training orchestrator.

    Steps:
        1. Build preprocessor & determine feature columns
        2. Split data: 70/15/15 train/val/test
        3. Train 3 models with cross-validation
        4. Select best by validation RMSE
        5. Evaluate best model on held-out test set
        6. Save best model + preprocessor to disk
        7. Return (best_name, best_pipeline, full_report_dict)

    Args:
        df:                Feature-engineered master DataFrame.
        model_path:        Destination for best_price_model.pkl
        preprocessor_path: Destination for preprocessor.pkl
        report_path:       Destination for evaluation_report.json (written by evaluate.py)

    Returns:
        (best_model_name, best_pipeline, full_report_dict)
    """
    log.info("╔══════════════════════════════════════════════════════════╗")
    log.info("║  Dubai Real Estate — ML Training Pipeline               ║")
    log.info("╚══════════════════════════════════════════════════════════╝")

    preprocessor, feature_cols = build_preprocessor(df)
    log.info("Total feature columns: %d", len(feature_cols))

    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df, feature_cols)

    trained = train_all_models(X_train, y_train, preprocessor)

    best_name, best_pipeline, full_results = select_best_model(trained, X_val, y_val)

    # Final test-set evaluation
    log.info("── Final test-set evaluation for best model (%s) ──", best_name)
    test_metrics = evaluate_on_split(best_pipeline, X_test, y_test, split_name=f"test/{best_name}")
    full_results[best_name]["test_metrics"] = test_metrics
    full_results["_meta"] = {
        "best_model":     best_name,
        "feature_count":  len(feature_cols),
        "train_rows":     len(X_train),
        "val_rows":       len(X_val),
        "test_rows":      len(X_test),
        "feature_cols":   feature_cols,
    }

    save_model(best_pipeline, model_path)
    save_preprocessor(preprocessor, preprocessor_path)

    # Persist report via evaluate module
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(full_results, fh, indent=2, default=str)
    log.info("Evaluation report saved to: %s", report_path)

    log.info(
        "Training complete. Best model: %s | Test R²: %.4f | Test RMSE: %.0f AED",
        best_name, test_metrics["r2"], test_metrics["rmse"],
    )
    return best_name, best_pipeline, full_results
