"""
pipeline/evaluate.py
---------------------
Model evaluation layer: load training report → render formatted comparison
table → produce feature importance chart data → generate residual analysis.

This module is deliberately decoupled from training — it reads the
``evaluation_report.json`` written by ``train.py`` and can be re-run
at any time without re-training.

Public API
----------
    load_report(path)            -> dict
    print_comparison_table(report)
    print_feature_importance(pipeline, feature_cols, top_n)
    residual_stats(pipeline, X, y) -> dict
    run_evaluation(report_path, model_path, X_test, y_test)
    model_comparison_summary(report) -> pd.DataFrame
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline

from pipeline.config import BEST_MODEL_PATH, EVAL_REPORT_PATH
from pipeline.logger import get_logger
from pipeline.train import evaluate_on_split, load_model

log = get_logger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Report I/O
# ─────────────────────────────────────────────────────────────────────────────


def load_report(path: Path = EVAL_REPORT_PATH) -> dict:
    """
    Load and return the evaluation report JSON written by ``train.py``.

    Args:
        path: Path to ``evaluation_report.json``.

    Returns:
        Parsed dict containing per-model CV metrics, val metrics, test metrics,
        and metadata.

    Raises:
        FileNotFoundError: If the report does not exist.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"Evaluation report not found: {path}. "
            "Run the training pipeline first."
        )
    with open(path, encoding="utf-8") as fh:
        report = json.load(fh)
    log.info("Loaded evaluation report from: %s", path)
    return report


# ─────────────────────────────────────────────────────────────────────────────
# 2. Comparison table
# ─────────────────────────────────────────────────────────────────────────────


def model_comparison_summary(report: dict) -> pd.DataFrame:
    """
    Build a tidy ``pd.DataFrame`` comparing all models across key metrics.

    Columns: Model | CV_RMSE | CV_R2 | Val_MAE | Val_RMSE | Val_MAPE | Val_R2 | Test_RMSE | Test_R2

    Args:
        report: Dict loaded by :func:`load_report`.

    Returns:
        DataFrame sorted by Val_RMSE ascending (best model first).
    """
    rows = []
    for model_name, info in report.items():
        if model_name.startswith("_"):
            continue  # skip metadata keys
        row: dict[str, Any] = {"Model": model_name}

        cv = info.get("cv_metrics", {})
        row["CV_RMSE"]     = cv.get("cv_rmse_mean", np.nan)
        row["CV_RMSE_std"] = cv.get("cv_rmse_std",  np.nan)
        row["CV_R²"]       = cv.get("cv_r2_mean",   np.nan)

        val = info.get("val_metrics", {})
        row["Val_MAE"]  = val.get("mae",    np.nan)
        row["Val_RMSE"] = val.get("rmse",   np.nan)
        row["Val_MAPE"] = val.get("mape",   np.nan)
        row["Val_R²"]   = val.get("r2",     np.nan)
        row["Val_MedAE"]= val.get("med_ae", np.nan)

        tst = info.get("test_metrics", {})
        row["Test_MAE"]  = tst.get("mae",  np.nan)
        row["Test_RMSE"] = tst.get("rmse", np.nan)
        row["Test_R²"]   = tst.get("r2",   np.nan)

        row["Train_Time_s"] = info.get("train_time_s", np.nan)
        rows.append(row)

    df = pd.DataFrame(rows).sort_values("Val_RMSE").reset_index(drop=True)
    return df


def print_comparison_table(report: dict) -> None:
    """
    Print a formatted model comparison table to stdout.
    Marks the best model with a ★ symbol.
    """
    df = model_comparison_summary(report)
    best_model = report.get("_meta", {}).get("best_model", "")

    divider = "─" * 90
    print(f"\n{divider}")
    print("  MODEL COMPARISON REPORT — Dubai Real Estate Price Predictor")
    print(divider)

    header = (
        f"  {'Model':<22} {'CV_RMSE':>10} {'CV_R²':>8} "
        f"{'Val_RMSE':>10} {'Val_MAPE%':>10} {'Val_R²':>8} "
        f"{'Test_R²':>8} {'Time(s)':>8}"
    )
    print(header)
    print(f"  {'-'*86}")

    for _, row in df.iterrows():
        flag = " ★" if row["Model"] == best_model else "  "
        print(
            f"{flag} {row['Model']:<22} "
            f"{row['CV_RMSE']:>10,.0f} {row['CV_R²']:>8.4f} "
            f"{row['Val_RMSE']:>10,.0f} {row['Val_MAPE']:>9.2f}% "
            f"{row['Val_R²']:>8.4f} {row['Test_R²']:>8.4f} "
            f"{row['Train_Time_s']:>7.1f}s"
        )

    meta = report.get("_meta", {})
    print(f"\n  Best Model : {best_model}")
    print(f"  Features   : {meta.get('feature_count', '?')}")
    print(f"  Train rows : {meta.get('train_rows', '?')}")
    print(f"  Val rows   : {meta.get('val_rows', '?')}")
    print(f"  Test rows  : {meta.get('test_rows', '?')}")
    print(divider)


# ─────────────────────────────────────────────────────────────────────────────
# 3. Feature importance
# ─────────────────────────────────────────────────────────────────────────────


def get_feature_importance(
    pipeline: Pipeline,
    feature_cols: list[str],
    top_n: int = 20,
) -> pd.DataFrame:
    """
    Extract feature importances from the trained model.

    Strategy:
        - For tree-based models (RandomForest, GradientBoosting): use the
          model's built-in ``feature_importances_`` attribute.
        - For linear models: use absolute coefficient values.
        - If the preprocessor expanded features (via OHE), map back to
          the original feature names where possible.

    Args:
        pipeline:      Fitted sklearn Pipeline with 'preprocessor' + 'model' steps.
        feature_cols:  List of original features (before transformation).
        top_n:         Number of top features to return.

    Returns:
        DataFrame with columns ``Feature`` and ``Importance``, sorted descending.
    """
    try:
        preprocessor = pipeline.named_steps["preprocessor"]
        model        = pipeline.named_steps["model"]

        # Get transformed feature names from ColumnTransformer
        transformed_names: list[str] = []
        for name, transformer, cols in preprocessor.transformers_:
            if name == "numeric" or name == "ordinal":
                transformed_names.extend(cols)
            elif name == "categorical":
                if hasattr(transformer, "named_steps"):
                    encoder = transformer.named_steps.get("encoder")
                    if encoder and hasattr(encoder, "get_feature_names_out"):
                        transformed_names.extend(encoder.get_feature_names_out(cols).tolist())
                    else:
                        transformed_names.extend(cols)
                else:
                    transformed_names.extend(cols)

        # Extract importance values
        if hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
        elif hasattr(model, "coef_"):
            importances = np.abs(model.coef_)
        else:
            log.warning("Model has no feature_importances_ or coef_ — skipping importance.")
            return pd.DataFrame(columns=["Feature", "Importance"])

        # Align importances with names
        n = min(len(transformed_names), len(importances))
        df = pd.DataFrame({
            "Feature":    transformed_names[:n],
            "Importance": importances[:n],
        })
        df = df.sort_values("Importance", ascending=False).head(top_n).reset_index(drop=True)
        return df

    except Exception as exc:
        log.warning("Could not extract feature importance: %s", exc)
        return pd.DataFrame(columns=["Feature", "Importance"])


def print_feature_importance(
    pipeline: Pipeline,
    feature_cols: list[str],
    top_n: int = 15,
) -> None:
    """Print the top-N feature importances for the best model to stdout."""
    df = get_feature_importance(pipeline, feature_cols, top_n)
    if df.empty:
        return

    divider = "─" * 60
    print(f"\n{divider}")
    print(f"  TOP {top_n} FEATURE IMPORTANCES")
    print(divider)
    max_imp = df["Importance"].max()
    for _, row in df.iterrows():
        bar_len = int(row["Importance"] / max_imp * 30)
        bar = "█" * bar_len
        print(f"  {row['Feature']:<35} {row['Importance']:.4f}  {bar}")
    print(divider)


# ─────────────────────────────────────────────────────────────────────────────
# 4. Residual analysis
# ─────────────────────────────────────────────────────────────────────────────


def residual_stats(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
) -> dict[str, float]:
    """
    Compute residual statistics on the test set:
        - mean residual       (bias; should be near 0)
        - std of residuals    (spread)
        - skewness            (symmetric errors → 0)
        - % within 10%        (practical accuracy at ±10% price band)
        - % within 20%        (broader practical accuracy)
        - max over-prediction (extreme upside miss)
        - max under-prediction(extreme downside miss)

    Args:
        pipeline: Trained sklearn Pipeline.
        X:        Feature DataFrame (typically X_test).
        y:        True target Series (typically y_test).

    Returns:
        Dict of residual statistics.
    """
    y_pred     = pipeline.predict(X)
    residuals  = y - y_pred
    pct_errors = np.abs(residuals / y.replace(0, np.nan)) * 100

    within_10 = float((pct_errors <= 10).mean() * 100)
    within_20 = float((pct_errors <= 20).mean() * 100)

    stats = {
        "mean_residual":      float(residuals.mean()),
        "std_residual":       float(residuals.std()),
        "skewness":           float(residuals.skew()),
        "pct_within_10_pct":  round(within_10, 2),
        "pct_within_20_pct":  round(within_20, 2),
        "max_over_pred":      float((-residuals).clip(lower=0).max()),
        "max_under_pred":     float(residuals.clip(lower=0).max()),
    }

    log.info(
        "Residual analysis — Bias: %.0f | Std: %.0f | "
        "Within 10%%: %.1f%% | Within 20%%: %.1f%%",
        stats["mean_residual"], stats["std_residual"],
        stats["pct_within_10_pct"], stats["pct_within_20_pct"],
    )
    return stats


def print_residual_analysis(stats: dict) -> None:
    """Print a formatted residual analysis block to stdout."""
    divider = "─" * 60
    print(f"\n{divider}")
    print("  RESIDUAL ANALYSIS (Test Set)")
    print(divider)
    print(f"  Mean Residual (Bias)  : {stats['mean_residual']:>12,.0f} AED")
    print(f"  Std of Residuals      : {stats['std_residual']:>12,.0f} AED")
    print(f"  Skewness              : {stats['skewness']:>12.4f}")
    print(f"  Predictions within 10%: {stats['pct_within_10_pct']:>11.1f}%")
    print(f"  Predictions within 20%: {stats['pct_within_20_pct']:>11.1f}%")
    print(f"  Max Over-prediction   : {stats['max_over_pred']:>12,.0f} AED")
    print(f"  Max Under-prediction  : {stats['max_under_pred']:>12,.0f} AED")
    print(divider)


# ─────────────────────────────────────────────────────────────────────────────
# 5. Orchestrator
# ─────────────────────────────────────────────────────────────────────────────


def run_evaluation(
    report_path: Path = EVAL_REPORT_PATH,
    model_path:  Path = BEST_MODEL_PATH,
    X_test:  pd.DataFrame | None = None,
    y_test:  pd.Series    | None = None,
) -> dict:
    """
    Full evaluation orchestrator — loads report, prints comparison table,
    prints feature importance, and (if test data provided) runs residual
    analysis.

    Args:
        report_path: Path to evaluation_report.json.
        model_path:  Path to best_price_model.pkl.
        X_test:      Optional test features for residual analysis.
        y_test:      Optional test targets for residual analysis.

    Returns:
        Full report dict augmented with residual stats (if X_test provided).
    """
    report  = load_report(report_path)
    model   = load_model(model_path)
    feature_cols = report.get("_meta", {}).get("feature_cols", [])

    print_comparison_table(report)
    print_feature_importance(model, feature_cols)

    if X_test is not None and y_test is not None:
        stats = residual_stats(model, X_test, y_test)
        print_residual_analysis(stats)
        report["_residual_stats"] = stats

    return report
