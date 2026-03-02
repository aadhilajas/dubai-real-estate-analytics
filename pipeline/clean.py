"""
pipeline/clean.py
-----------------
Data cleaning layer: dedup → null imputation → outlier removal →
community name normalisation → type standardisation.

Public API
----------
    clean_listings(df)     -> pd.DataFrame
    clean_transactions(df) -> pd.DataFrame
    clean_rentals(df)      -> pd.DataFrame

Each dataset-specific function calls the shared primitives below and
applies dataset-specific business rules on top.
"""

from __future__ import annotations

from difflib import get_close_matches
from typing import Literal

import numpy as np
import pandas as pd

from pipeline.config import (
    AREA_LOWER_PERCENTILE,
    AREA_UPPER_PERCENTILE,
    IQR_MULTIPLIER,
    PRICE_LOWER_PERCENTILE,
    PRICE_UPPER_PERCENTILE,
    SQFT_BINS,
    SQFT_LABELS,
)
from pipeline.logger import get_logger

log = get_logger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Duplicate removal
# ─────────────────────────────────────────────────────────────────────────────


def drop_duplicates(
    df: pd.DataFrame,
    subset: list[str] | None = None,
    keep: Literal["first", "last"] = "first",
) -> pd.DataFrame:
    """
    Remove exact duplicate rows, optionally scoped to a subset of columns.

    Args:
        df: Input DataFrame.
        subset: Columns to consider for duplication. None = all columns.
        keep: Which duplicate occurrence to retain.

    Returns:
        Deduplicated DataFrame.
    """
    before = len(df)
    df = df.drop_duplicates(subset=subset, keep=keep).reset_index(drop=True)
    after = len(df)
    log.info("drop_duplicates: removed %d rows (%d → %d)", before - after, before, after)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 2. Null handling
# ─────────────────────────────────────────────────────────────────────────────


def handle_nulls(
    df: pd.DataFrame,
    numeric_strategy: Literal["median", "mean", "zero"] = "median",
    categorical_fill: str = "Unknown",
) -> pd.DataFrame:
    """
    Impute missing values.

    - Numeric columns → median / mean / zero fill (configurable).
    - Object/category columns → fill with *categorical_fill* string.

    Args:
        df: Input DataFrame.
        numeric_strategy: Aggregation to use for numeric imputation.
        categorical_fill: String used to fill missing categorical values.

    Returns:
        DataFrame with no remaining NaN values.
    """
    null_counts_before = df.isnull().sum()
    total_nulls = null_counts_before.sum()
    if total_nulls == 0:
        log.debug("handle_nulls: no null values found — skipping.")
        return df

    log.info("handle_nulls: %d total null values detected.", total_nulls)

    for col in df.select_dtypes(include=[np.number]).columns:
        null_count = df[col].isnull().sum()
        if null_count == 0:
            continue
        if numeric_strategy == "median":
            fill_val = df[col].median()
        elif numeric_strategy == "mean":
            fill_val = df[col].mean()
        else:
            fill_val = 0
        df[col] = df[col].fillna(fill_val)
        log.debug("  %-30s — %d nulls filled with %s=%.2f", col, null_count, numeric_strategy, fill_val)

    for col in df.select_dtypes(include=["object", "category"]).columns:
        null_count = df[col].isnull().sum()
        if null_count == 0:
            continue
        df[col] = df[col].fillna(categorical_fill)
        log.debug("  %-30s — %d nulls filled with '%s'", col, null_count, categorical_fill)

    remaining = df.isnull().sum().sum()
    log.info("handle_nulls: %d nulls remain after imputation.", remaining)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 3. Outlier removal
# ─────────────────────────────────────────────────────────────────────────────


def remove_outliers_iqr(
    df: pd.DataFrame,
    col: str,
    multiplier: float = IQR_MULTIPLIER,
) -> pd.DataFrame:
    """
    Remove rows where *col* falls outside the IQR fence.

    Fence:  [Q1 - multiplier×IQR,  Q3 + multiplier×IQR]

    Args:
        df: Input DataFrame.
        col: Target numeric column.
        multiplier: Standard IQR fence multiplier (default 1.5).

    Returns:
        DataFrame with outlier rows removed.
    """
    if col not in df.columns:
        log.warning("remove_outliers_iqr: column '%s' not found — skipped.", col)
        return df

    q1  = df[col].quantile(0.25)
    q3  = df[col].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - multiplier * iqr
    upper = q3 + multiplier * iqr

    before = len(df)
    df = df[(df[col] >= lower) & (df[col] <= upper)].reset_index(drop=True)
    after = len(df)
    log.info(
        "remove_outliers_iqr: '%s' fence [%.1f, %.1f] — removed %d rows.",
        col, lower, upper, before - after,
    )
    return df


def clip_percentile(
    df: pd.DataFrame,
    col: str,
    lower_pct: float,
    upper_pct: float,
) -> pd.DataFrame:
    """
    Clip values in *col* to the [lower_pct, upper_pct] percentile range.
    Unlike IQR removal, this clips rather than drops rows.

    Args:
        df: Input DataFrame.
        col: Target numeric column.
        lower_pct: Lower percentile (0–100).
        upper_pct: Upper percentile (0–100).

    Returns:
        DataFrame with clipped *col* values.
    """
    if col not in df.columns:
        log.warning("clip_percentile: column '%s' not found — skipped.", col)
        return df

    lower_val = df[col].quantile(lower_pct / 100)
    upper_val = df[col].quantile(upper_pct / 100)
    df[col] = df[col].clip(lower=lower_val, upper=upper_val)
    log.info(
        "clip_percentile: '%s' clipped to [P%d=%.0f, P%d=%.0f].",
        col, lower_pct, lower_val, upper_pct, upper_val,
    )
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 4. Community name normalisation
# ─────────────────────────────────────────────────────────────────────────────


def normalize_community_names(
    df: pd.DataFrame,
    mapping: dict[str, str],
    col: str = "community",
    fuzzy_cutoff: float = 0.7,
    fuzzy_n: int = 1,
) -> pd.DataFrame:
    """
    Standardise community/district names using a two-pass approach:

    Pass 1 — Exact lookup: strip + title-case the raw value and look it up
              in *mapping*.
    Pass 2 — Fuzzy match: if no exact hit, use ``difflib.get_close_matches``
              against mapping keys (threshold = *fuzzy_cutoff*).

    Unresolved names are left as-is (they will later be filled as 'Unknown'
    during null-handling if needed).

    Args:
        df: Input DataFrame.
        mapping: Dict of raw variant → canonical name.
        col: Column containing raw community names.
        fuzzy_cutoff: Minimum similarity score for fuzzy matching (0–1).
        fuzzy_n: Max number of close matches to consider.

    Returns:
        DataFrame with *col* normalised in place.
    """
    if col not in df.columns:
        log.warning("normalize_community_names: column '%s' not found.", col)
        return df

    mapping_keys = list(mapping.keys())

    # Build a case-insensitive lookup copy
    ci_mapping = {k.strip().lower(): v for k, v in mapping.items()}

    def _resolve(raw: str) -> str:
        if pd.isna(raw) or str(raw).strip() == "":
            return "Unknown"
        raw_str = str(raw).strip()
        # Pass 1: exact (case-insensitive)
        hit = ci_mapping.get(raw_str.lower())
        if hit:
            return hit
        # Pass 2: fuzzy
        close = get_close_matches(
            raw_str, mapping_keys, n=fuzzy_n, cutoff=fuzzy_cutoff
        )
        if close:
            return mapping[close[0]]
        return raw_str  # unresolved — keep original

    original = df[col].copy()
    df[col] = df[col].apply(_resolve)

    changed = (original != df[col]).sum()
    log.info(
        "normalize_community_names: %d/%d values normalised in '%s'.",
        changed, len(df), col,
    )
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 5. Type standardisation
# ─────────────────────────────────────────────────────────────────────────────


def standardize_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Enforce consistent data types across common columns.

    - Numeric price / area / bedroom columns are coerced to float/int.
    - String columns are stripped of whitespace.
    - ``property_type`` is title-cased for consistency.

    Returns:
        DataFrame with enforced dtypes; coercion errors become NaN.
    """
    numeric_cols = [
        "listing_price", "transaction_price", "annual_rent",
        "area_sqft", "price_per_sqft",
    ]
    int_cols = ["bedrooms", "bathrooms", "transaction_year", "build_year"]

    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    for col in int_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")

    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].astype(str).str.strip()

    if "property_type" in df.columns:
        df["property_type"] = df["property_type"].str.title()

    log.debug("standardize_dtypes: dtypes enforced.")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 6. sqft bucket assignment
# ─────────────────────────────────────────────────────────────────────────────


def add_sqft_bucket(df: pd.DataFrame, col: str = "area_sqft") -> pd.DataFrame:
    """
    Add a ``sqft_bucket`` column derived from *col* using the edges defined
    in ``config.SQFT_BINS``.  Used as a merge key between datasets.
    """
    if col not in df.columns:
        log.warning("add_sqft_bucket: column '%s' not found.", col)
        return df
    df["sqft_bucket"] = pd.cut(
        df[col], bins=SQFT_BINS, labels=SQFT_LABELS, right=False
    ).astype(str)
    log.debug("add_sqft_bucket: assigned sqft_bucket from '%s'.", col)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 7. Dataset-specific cleaning wrappers
# ─────────────────────────────────────────────────────────────────────────────


def clean_listings(df: pd.DataFrame, community_mapping: dict[str, str]) -> pd.DataFrame:
    """
    Full cleaning pipeline for the Kaggle listings dataset.

    Steps:
        1. Standardise dtypes
        2. Drop exact duplicates (by key columns)
        3. Clip price outliers at P2–P98
        4. Clip area_sqft outliers at P1–P99
        5. Remove physically impossible rows (price ≤ 0, area ≤ 0)
        6. Normalise community names
        7. Impute nulls
        8. Assign sqft_bucket

    Returns:
        Cleaned listings DataFrame.
    """
    log.info("=== Cleaning listings dataset ===")
    df = standardize_dtypes(df)
    df = drop_duplicates(df, subset=["community", "property_type", "bedrooms", "area_sqft", "listing_price"])
    df = clip_percentile(df, "listing_price", PRICE_LOWER_PERCENTILE, PRICE_UPPER_PERCENTILE)
    df = clip_percentile(df, "area_sqft", AREA_LOWER_PERCENTILE, AREA_UPPER_PERCENTILE)

    # Remove rows with non-positive prices or areas
    before = len(df)
    df = df[(df["listing_price"] > 0) & (df["area_sqft"] > 0)].reset_index(drop=True)
    log.info("clean_listings: dropped %d rows with price/area ≤ 0.", before - len(df))

    df = normalize_community_names(df, community_mapping)
    df = handle_nulls(df)
    df = add_sqft_bucket(df)
    log.info("=== Listings cleaned. Final shape: %s ===", df.shape)
    return df


def clean_transactions(df: pd.DataFrame, community_mapping: dict[str, str]) -> pd.DataFrame:
    """
    Full cleaning pipeline for the DLD transactions dataset.

    Steps:
        1. Standardise dtypes
        2. Drop duplicates (by transaction key columns)
        3. Filter valid transaction years (2000–2025)
        4. Clip transaction_price at P2–P98
        5. Clip area_sqft at P1–P99
        6. Remove non-positive values
        7. Normalise community names
        8. Impute nulls
        9. Assign sqft_bucket

    Returns:
        Cleaned transactions DataFrame.
    """
    log.info("=== Cleaning transactions dataset ===")
    df = standardize_dtypes(df)
    df = drop_duplicates(
        df, subset=["community", "property_type", "bedrooms", "area_sqft",
                    "transaction_price", "transaction_year"]
    )

    # Filter plausible years
    if "transaction_year" in df.columns:
        before = len(df)
        df = df[df["transaction_year"].between(2000, 2025)].reset_index(drop=True)
        log.info("clean_transactions: dropped %d rows with invalid years.", before - len(df))

    df = clip_percentile(df, "transaction_price", PRICE_LOWER_PERCENTILE, PRICE_UPPER_PERCENTILE)
    df = clip_percentile(df, "area_sqft", AREA_LOWER_PERCENTILE, AREA_UPPER_PERCENTILE)

    before = len(df)
    df = df[(df["transaction_price"] > 0) & (df["area_sqft"] > 0)].reset_index(drop=True)
    log.info("clean_transactions: dropped %d rows with price/area ≤ 0.", before - len(df))

    df = normalize_community_names(df, community_mapping)
    df = handle_nulls(df)
    df = add_sqft_bucket(df)
    log.info("=== Transactions cleaned. Final shape: %s ===", df.shape)
    return df


def clean_rentals(df: pd.DataFrame, community_mapping: dict[str, str]) -> pd.DataFrame:
    """
    Full cleaning pipeline for the rental listings dataset.

    Handles an empty input DataFrame gracefully (returns it unchanged).

    Steps:
        1. Guard for empty DF
        2. Standardise dtypes
        3. Drop duplicates
        4. Clip annual_rent at P2–P98
        5. Remove non-positive rents
        6. Normalise community names
        7. Impute nulls

    Returns:
        Cleaned rentals DataFrame (or original empty DF).
    """
    if df.empty:
        log.info("=== Rentals dataset is empty — skipping cleaning. ===")
        return df

    log.info("=== Cleaning rentals dataset ===")
    df = standardize_dtypes(df)
    df = drop_duplicates(df, subset=["community", "property_type", "bedrooms", "annual_rent"])
    df = clip_percentile(df, "annual_rent", PRICE_LOWER_PERCENTILE, PRICE_UPPER_PERCENTILE)

    before = len(df)
    df = df[df["annual_rent"] > 0].reset_index(drop=True)
    log.info("clean_rentals: dropped %d rows with rent ≤ 0.", before - len(df))

    df = normalize_community_names(df, community_mapping)
    df = handle_nulls(df)
    log.info("=== Rentals cleaned. Final shape: %s ===", df.shape)
    return df
