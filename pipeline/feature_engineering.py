"""
pipeline/feature_engineering.py
--------------------------------
Feature engineering layer: adds ML-ready derived features to the merged
master DataFrame.

Features added
--------------
    price_per_sqft          (listing price / sqft — also from merge layer,
                             kept here for completeness if running standalone)
    area_avg_price          district-level mean listing price
    area_median_ppsf        district-level median price per sqft
    location_growth_rate    YoY DLD price appreciation per community (%)
    volatility              normalised std dev of ppsf within community
    property_age            current year − build_year  (NaN if no build_year)
    property_age_bucket     categorical bucket (<5yr, 5–10yr, 10–20yr, 20+yr)
    bedroom_encoded         ordinal int (1,2,3,4,5+)
    bathroom_encoded        ordinal int (1,2,3,4+)

Public API
----------
    run_feature_engineering(df) -> pd.DataFrame
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pipeline.config import AGE_BINS, AGE_LABELS, REFERENCE_YEAR
from pipeline.logger import get_logger

log = get_logger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Price per sqft (standalone; merge layer already computes this,
#    but we re-derive it here so FE can run without the merge)
# ─────────────────────────────────────────────────────────────────────────────


def add_price_per_sqft(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add ``price_per_sqft`` = listing_price / area_sqft.
    Skipped if the column already exists (e.g., computed in merge layer).

    Returns:
        DataFrame with ``price_per_sqft`` column.
    """
    if "price_per_sqft" in df.columns:
        log.debug("add_price_per_sqft: column already exists — skipping.")
        return df

    price_col = "listing_price"
    if price_col not in df.columns:
        log.warning("add_price_per_sqft: '%s' not found — skipping.", price_col)
        return df

    df["price_per_sqft"] = (
        df[price_col] / df["area_sqft"].replace(0, np.nan)
    ).round(2)
    log.debug("add_price_per_sqft: computed from '%s' / area_sqft.", price_col)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 2. Area (community-level) aggregate price features
# ─────────────────────────────────────────────────────────────────────────────


def add_area_avg_price(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add ``area_avg_price`` = mean listing_price per community.
    Add ``area_median_ppsf`` = median price_per_sqft per community.

    These capture the district's overall price level and are strong
    predictors independent of individual property attributes.

    Returns:
        DataFrame with two new community-level aggregate columns.
    """
    if "community" not in df.columns:
        log.warning("add_area_avg_price: 'community' column missing — skipping.")
        return df

    price_col = "listing_price"
    ppsf_col  = "price_per_sqft_listing" if "price_per_sqft_listing" in df.columns else "price_per_sqft"

    community_agg = (
        df.groupby("community", observed=True)
        .agg(
            area_avg_price=(price_col, "mean") if price_col in df.columns else ("listing_price", "mean"),
            area_median_ppsf=(ppsf_col, "median") if ppsf_col in df.columns else ("listing_price", "median"),
        )
        .reset_index()
    )

    df = df.merge(community_agg, on="community", how="left")
    log.info("add_area_avg_price: area_avg_price and area_median_ppsf added.")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 3. Location growth rate (YoY price appreciation)
# ─────────────────────────────────────────────────────────────────────────────


def add_location_growth_rate(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute year-over-year DLD median price growth rate per community.

    Method:
        Uses ``dld_median_price`` (from merge layer) grouped by
        (community, transaction_year).  For each community, computes the
        % change from the prior year.  The most recent year's growth rate
        is then mapped back to the master DataFrame as ``location_growth_rate_pct``.

    Falls back to 0.0 if DLD data is unavailable.

    Returns:
        DataFrame with ``location_growth_rate_pct`` column (%).
    """
    required = {"community", "dld_median_price", "transaction_year"}
    if not required.issubset(df.columns):
        log.warning(
            "add_location_growth_rate: requires %s — missing: %s. Defaulting to 0.",
            required, required - set(df.columns),
        )
        df["location_growth_rate_pct"] = 0.0
        return df

    # Build per-(community, year) median price table using DLD data rows only
    dld_rows = df[df["has_dld_data"] == True].copy() if "has_dld_data" in df.columns else df.copy()

    yearly = (
        dld_rows.groupby(["community", "transaction_year"], observed=True)["dld_median_price"]
        .median()
        .reset_index()
        .sort_values(["community", "transaction_year"])
    )

    # YoY % change per community
    yearly["location_growth_rate_pct"] = (
        yearly.groupby("community", observed=True)["dld_median_price"]
        .pct_change() * 100
    ).round(2)

    # Keep only the most recent year per community for join
    latest_growth = (
        yearly.sort_values("transaction_year")
        .groupby("community", observed=True)
        .last()
        .reset_index()[["community", "location_growth_rate_pct"]]
    )

    df = df.merge(latest_growth, on="community", how="left")
    df["location_growth_rate_pct"] = df["location_growth_rate_pct"].fillna(0.0)

    log.info("add_location_growth_rate: location_growth_rate_pct added.")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 4. Volatility metric
# ─────────────────────────────────────────────────────────────────────────────


def add_volatility(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute the price volatility per community as the coefficient of variation
    (CV = std / mean) of price-per-sqft.

    A high CV indicates an unstable, volatile market segment.  The result is
    normalised to [0, 1] across the dataset for comparability.

    Output column: ``ppsf_volatility`` (float, 0–1 normalised CV).

    Returns:
        DataFrame with ``ppsf_volatility`` column.
    """
    ppsf_col = "price_per_sqft_listing" if "price_per_sqft_listing" in df.columns else "price_per_sqft"

    if "community" not in df.columns or ppsf_col not in df.columns:
        log.warning("add_volatility: requires 'community' and '%s' — setting to 0.", ppsf_col)
        df["ppsf_volatility"] = 0.0
        return df

    # Coefficient of variation per community
    community_cv = (
        df.groupby("community", observed=True)[ppsf_col]
        .agg(["std", "mean"])
        .assign(cv=lambda x: x["std"] / x["mean"].replace(0, np.nan))
        .reset_index()[["community", "cv"]]
    )

    df = df.merge(community_cv, on="community", how="left")
    df.rename(columns={"cv": "ppsf_cv"}, inplace=True)

    # Min-max normalise CV to [0, 1]
    cv_min = df["ppsf_cv"].min()
    cv_max = df["ppsf_cv"].max()
    if cv_max > cv_min:
        df["ppsf_volatility"] = (
            (df["ppsf_cv"] - cv_min) / (cv_max - cv_min)
        ).round(4)
    else:
        df["ppsf_volatility"] = 0.0

    df.drop(columns=["ppsf_cv"], inplace=True)
    log.info("add_volatility: ppsf_volatility added.")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 5. Property age features
# ─────────────────────────────────────────────────────────────────────────────


def add_property_age_bucket(df: pd.DataFrame) -> pd.DataFrame:
    """
    Derive property age from ``build_year`` and classify it into buckets.

    Output columns:
        ``property_age``        : integer years since build_year (NaN if no build_year)
        ``property_age_bucket`` : categorical (<5yr, 5–10yr, 10–20yr, 20+yr, Unknown)

    The reference year is taken from ``config.REFERENCE_YEAR`` (default 2024).

    Returns:
        DataFrame with two new age columns.
    """
    if "build_year" not in df.columns:
        log.warning(
            "add_property_age_bucket: 'build_year' column not found — "
            "property_age set to NaN, property_age_bucket set to 'Unknown'."
        )
        df["property_age"]        = np.nan
        df["property_age_bucket"] = "Unknown"
        return df

    df["property_age"] = REFERENCE_YEAR - pd.to_numeric(df["build_year"], errors="coerce")

    # Cap negative ages (future-dated builds) to 0
    df["property_age"] = df["property_age"].clip(lower=0)

    df["property_age_bucket"] = pd.cut(
        df["property_age"],
        bins=AGE_BINS,
        labels=AGE_LABELS,
        right=False,
    ).astype(str)

    # Rows where build_year was NaN (coercion to NaN → age = NaN)
    df.loc[df["property_age"].isna(), "property_age_bucket"] = "Unknown"

    log.info(
        "add_property_age_bucket: distribution:\n%s",
        df["property_age_bucket"].value_counts().to_string(),
    )
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 6. Categorical encoding
# ─────────────────────────────────────────────────────────────────────────────


def encode_bedrooms(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ordinal-encode the ``bedrooms`` column into ``bedroom_encoded``.

    Values > 5 are capped at 5 (representing "5+ bedrooms").

    Returns:
        DataFrame with ``bedroom_encoded`` (int 0–5).
    """
    if "bedrooms" not in df.columns:
        log.warning("encode_bedrooms: 'bedrooms' column not found — skipping.")
        return df

    df["bedroom_encoded"] = (
        pd.to_numeric(df["bedrooms"], errors="coerce")
        .fillna(0)
        .clip(upper=5)
        .astype(int)
    )
    log.debug("encode_bedrooms: bedroom_encoded distribution:\n%s",
              df["bedroom_encoded"].value_counts().sort_index().to_string())
    return df


def encode_bathrooms(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ordinal-encode the ``bathrooms`` column into ``bathroom_encoded``.

    Values > 4 are capped at 4 (representing "4+ bathrooms").

    Returns:
        DataFrame with ``bathroom_encoded`` (int 0–4).
    """
    if "bathrooms" not in df.columns:
        log.debug("encode_bathrooms: 'bathrooms' column not found — skipping.")
        return df

    df["bathroom_encoded"] = (
        pd.to_numeric(df["bathrooms"], errors="coerce")
        .fillna(0)
        .clip(upper=4)
        .astype(int)
    )
    return df


def encode_property_type(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ordinal-encode ``property_type`` into ``property_type_encoded``
    using a fixed mapping. Unknown types are encoded as -1.

    Encoding:
        Apartment    → 0
        Villa        → 1
        Townhouse    → 2
        Penthouse    → 3
        Studio       → 4
        Office       → 5
        Retail       → 6
        Warehouse    → 7
        (other)      → 8

    Returns:
        DataFrame with ``property_type_encoded`` column.
    """
    if "property_type" not in df.columns:
        log.warning("encode_property_type: 'property_type' not found — skipping.")
        return df

    pt_map = {
        "Apartment": 0, "Flat": 0,
        "Villa": 1,
        "Townhouse": 2,
        "Penthouse": 3,
        "Studio": 4,
        "Office": 5,
        "Retail": 6,
        "Warehouse": 7,
    }

    df["property_type_encoded"] = (
        df["property_type"]
        .str.title()
        .map(pt_map)
        .fillna(8)
        .astype(int)
    )
    log.debug("encode_property_type: encoded %d unique types.", df["property_type"].nunique())
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 7. Orchestrator
# ─────────────────────────────────────────────────────────────────────────────


def run_feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """
    Run all feature engineering steps in order on the merged master DataFrame.

    Execution order:
        1. add_price_per_sqft
        2. add_area_avg_price
        3. add_location_growth_rate
        4. add_volatility
        5. add_property_age_bucket
        6. encode_bedrooms
        7. encode_bathrooms
        8. encode_property_type

    Args:
        df: Merged master DataFrame from the merge layer.

    Returns:
        Feature-engineered DataFrame ready for ML training or saving.
    """
    log.info("=== Starting feature engineering. Input shape: %s ===", df.shape)

    df = add_price_per_sqft(df)
    df = add_area_avg_price(df)
    df = add_location_growth_rate(df)
    df = add_volatility(df)
    df = add_property_age_bucket(df)
    df = encode_bedrooms(df)
    df = encode_bathrooms(df)
    df = encode_property_type(df)

    log.info("=== Feature engineering complete. Output shape: %s ===", df.shape)
    log.info("Final columns: %s", df.columns.tolist())

    return df
