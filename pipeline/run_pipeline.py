"""
pipeline/run_pipeline.py
------------------------
End-to-end pipeline orchestrator (8 steps).

    Step 1 — Ingest             load raw CSVs
    Step 2 — Clean              dedup, nulls, outliers, name normalisation
    Step 3 — Merge              join DLD transactions + rentals into listings
    Step 4 — Feature Eng.       price_per_sqft, growth_rate, age_bucket, …
    Step 5 — Train              Linear, RandomForest, GradientBoosting
    Step 6 — Evaluate           comparison table, feature importance, residuals
    Step 7 — Score              Investment Score 0–100 per property
    Step 8 — Save               processed.csv (scored) + best model .pkl

Usage
-----
    python -m pipeline.run_pipeline                   # full pipeline
    python -m pipeline.run_pipeline --skip-training   # data only, no ML
    python -m pipeline.run_pipeline --listings path/to/listings.csv ...
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

from pipeline.config import (
    BEST_MODEL_PATH,
    EVAL_REPORT_PATH,
    LISTINGS_PATH,
    PREPROCESSOR_PATH,
    PROCESSED_DIR,
    PROCESSED_OUTPUT,
    RENTALS_PATH,
    TRANSACTIONS_PATH,
)
from pipeline.logger import get_logger
from pipeline.ingest import load_all, load_community_mapping
from pipeline.clean import clean_listings, clean_transactions, clean_rentals
from pipeline.merge import run_merge
from pipeline.feature_engineering import run_feature_engineering
from pipeline.train import run_training
from pipeline.evaluate import run_evaluation, print_comparison_table
from pipeline.score_engine import score_dataframe, print_top_investments

log = get_logger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline steps (Steps 1–4 unchanged, Steps 5–7 new)
# ─────────────────────────────────────────────────────────────────────────────


def step_ingest(
    listings_path: Path,
    transactions_path: Path,
    rentals_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Step 1 — Load all raw datasets."""
    log.info("━━━ STEP 1: INGEST ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    listings, transactions, rentals = load_all(
        listings_path=listings_path,
        transactions_path=transactions_path,
        rentals_path=rentals_path,
    )
    log.info(
        "Ingest complete. Listings=%d  Transactions=%d  Rentals=%d",
        len(listings), len(transactions), len(rentals),
    )
    return listings, transactions, rentals


def step_clean(
    listings: pd.DataFrame,
    transactions: pd.DataFrame,
    rentals: pd.DataFrame,
    community_mapping: dict,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Step 2 — Clean all datasets."""
    log.info("━━━ STEP 2: CLEAN ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    clean_lst = clean_listings(listings, community_mapping)
    clean_txn = clean_transactions(transactions, community_mapping)
    clean_ren = clean_rentals(rentals, community_mapping)
    log.info(
        "Cleaning complete. Listings=%d  Transactions=%d  Rentals=%d",
        len(clean_lst), len(clean_txn), len(clean_ren),
    )
    return clean_lst, clean_txn, clean_ren


def step_merge(
    listings: pd.DataFrame,
    transactions: pd.DataFrame,
    rentals: pd.DataFrame,
) -> pd.DataFrame:
    """Step 3 — Merge datasets on canonical key."""
    log.info("━━━ STEP 3: MERGE ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    merged = run_merge(listings, transactions, rentals)
    log.info("Merge complete. Shape: %s", merged.shape)
    return merged


def step_feature_engineering(merged: pd.DataFrame) -> pd.DataFrame:
    """Step 4 — Engineer ML features."""
    log.info("━━━ STEP 4: FEATURE ENGINEERING ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    df = run_feature_engineering(merged)
    log.info("Feature engineering complete. Shape: %s", df.shape)
    return df


def step_train(df: pd.DataFrame) -> tuple[str, object, dict]:
    """
    Step 5 — Train regression models and select the best.

    Returns:
        (best_model_name, best_pipeline, full_report_dict)
    """
    log.info("━━━ STEP 5: TRAIN ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    best_name, best_pipeline, report = run_training(
        df,
        model_path=BEST_MODEL_PATH,
        preprocessor_path=PREPROCESSOR_PATH,
        report_path=EVAL_REPORT_PATH,
    )
    return best_name, best_pipeline, report


def step_evaluate(report: dict) -> None:
    """Step 6 — Print the model comparison table and feature importances."""
    log.info("━━━ STEP 6: EVALUATE ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    print_comparison_table(report)


def step_score(df: pd.DataFrame) -> pd.DataFrame:
    """Step 7 — Compute Investment Score (0–100) for every property."""
    log.info("━━━ STEP 7: INVESTMENT SCORING ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    scored = score_dataframe(df)
    print_top_investments(scored, top_n=10)
    return scored


def step_save(df: pd.DataFrame, output_path: Path) -> None:
    """Step 8 — Save the final scored CSV to disk."""
    log.info("━━━ STEP 8: SAVE ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8")
    size_kb = output_path.stat().st_size / 1024
    log.info("Saved: %s (%.1f KB, %d rows, %d columns)", output_path, size_kb, len(df), len(df.columns))


# ─────────────────────────────────────────────────────────────────────────────
# Summary printer
# ─────────────────────────────────────────────────────────────────────────────


def print_summary(df: pd.DataFrame) -> None:
    """Print a compact summary of the final processed + scored dataset."""
    divider = "─" * 60
    print(f"\n{divider}")
    print("  Final Dataset Summary")
    print(divider)
    print(f"  Rows     : {len(df):,}")
    print(f"  Columns  : {len(df.columns)}")
    print(f"  Memory   : {df.memory_usage(deep=True).sum() / 1_048_576:.2f} MB")
    print(divider)

    key_cols = [c for c in [
        "listing_price", "area_sqft", "rental_yield_pct",
        "roi_estimate_pct", "location_growth_rate_pct",
        "investment_score",
    ] if c in df.columns]
    if key_cols:
        print("\n  Key Feature Statistics:")
        print(df[key_cols].describe().round(2).to_string())

    if "community" in df.columns:
        print(f"\n  Unique Communities : {df['community'].nunique()}")
        print("  Top 5 Communities  :")
        for comm, cnt in df["community"].value_counts().head(5).items():
            print(f"    {comm:<35} {cnt:>5} listings")

    if "score_band" in df.columns:
        print("\n  Investment Score Bands:")
        for band, cnt in df["score_band"].value_counts().items():
            bar = "█" * int(cnt / len(df) * 30)
            print(f"    {band:<12} {cnt:>5}  {bar}")

    if "has_dld_data" in df.columns:
        print(f"\n  DLD Match Rate     : {df['has_dld_data'].mean()*100:.1f}%")
    if "has_rental_data" in df.columns:
        print(f"  Rental Match Rate  : {df['has_rental_data'].mean()*100:.1f}%")

    print(f"\n  Overall Null Rate  : {df.isnull().mean().mean()*100:.2f}%")
    print(f"{divider}\n")


# ─────────────────────────────────────────────────────────────────────────────
# Main entry point
# ─────────────────────────────────────────────────────────────────────────────


def main(
    listings_path:     Path = LISTINGS_PATH,
    transactions_path: Path = TRANSACTIONS_PATH,
    rentals_path:      Path = RENTALS_PATH,
    output_path:       Path = PROCESSED_OUTPUT,
    skip_training:     bool = False,
) -> pd.DataFrame:
    """
    Run the full 8-step pipeline end-to-end.

    Args:
        listings_path:     Path to Kaggle listings CSV.
        transactions_path: Path to DLD transactions CSV.
        rentals_path:      Path to rental listings CSV (optional).
        output_path:       Destination path for processed+scored.csv.
        skip_training:     If True, skip Steps 5–6 (ML training and evaluation).

    Returns:
        Final scored DataFrame.
    """
    start = time.perf_counter()
    log.info("╔══════════════════════════════════════════════════════════╗")
    log.info("║  Dubai Real Estate — Full Pipeline  v2.0                ║")
    log.info("╚══════════════════════════════════════════════════════════╝")

    community_mapping = load_community_mapping()

    # Steps 1–4: Data pipeline
    listings, transactions, rentals = step_ingest(listings_path, transactions_path, rentals_path)
    listings, transactions, rentals = step_clean(listings, transactions, rentals, community_mapping)
    merged    = step_merge(listings, transactions, rentals)
    processed = step_feature_engineering(merged)

    # Steps 5–6: ML training (optional)
    if not skip_training and len(processed) >= 50:
        try:
            best_name, best_pipeline, report = step_train(processed)
            step_evaluate(report)
        except Exception as exc:
            log.warning("ML training failed (skipping): %s", exc)
    elif skip_training:
        log.info("ML training skipped (--skip-training flag set).")
    else:
        log.warning("Too few rows (%d) for ML training — skipped.", len(processed))

    # Step 7: Investment scoring
    scored = step_score(processed)

    # Step 8: Save
    step_save(scored, output_path)

    print_summary(scored)

    elapsed = time.perf_counter() - start
    log.info("Full pipeline completed in %.2f seconds.", elapsed)

    return scored


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="pipeline.run_pipeline",
        description="Dubai Real Estate — Full Data + ML Pipeline",
    )
    parser.add_argument("--listings",      type=Path, default=LISTINGS_PATH)
    parser.add_argument("--transactions",  type=Path, default=TRANSACTIONS_PATH)
    parser.add_argument("--rentals",       type=Path, default=RENTALS_PATH)
    parser.add_argument("--output",        type=Path, default=PROCESSED_OUTPUT)
    parser.add_argument(
        "--skip-training",
        action="store_true",
        help="Skip ML training steps (useful for data-only runs)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    try:
        main(
            listings_path=args.listings,
            transactions_path=args.transactions,
            rentals_path=args.rentals,
            output_path=args.output,
            skip_training=args.skip_training,
        )
    except FileNotFoundError as exc:
        log.error("File not found: %s", exc)
        sys.exit(1)
    except ValueError as exc:
        log.error("Schema validation error: %s", exc)
        sys.exit(2)
    except Exception as exc:
        log.exception("Unexpected pipeline error: %s", exc)
        sys.exit(99)
