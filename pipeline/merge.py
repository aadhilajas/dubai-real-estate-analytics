"""
pipeline/merge.py
-----------------
Dataset merging layer: aggregate DLD transactions → aggregate rentals →
left-join into the master listings DataFrame → derive yield/ROI columns.

Public API
----------
    aggregate_transactions(df)         -> pd.DataFrame
    aggregate_rentals(df)              -> pd.DataFrame
    merge_all(listings, txn_agg, rent_agg) -> pd.DataFrame
    add_derived_merge_cols(df)         -> pd.DataFrame
    run_merge(listings, transactions, rentals) -> pd.DataFrame
"""

from __future__ import annotations

import pandas as pd
import numpy as np

from pipeline.config import OPEX_RATE
from pipeline.logger import get_logger

log = get_logger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Canonical merge key columns
# ─────────────────────────────────────────────────────────────────────────────

MERGE_KEY = ["community", "property_type", "bedrooms", "sqft_bucket"]
TXN_MERGE_KEY = MERGE_KEY + ["transaction_year"]


# ─────────────────────────────────────────────────────────────────────────────
# 1. Aggregate DLD transactions → district medians
# ─────────────────────────────────────────────────────────────────────────────


def aggregate_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """
    Group DLD transaction rows by the canonical merge key + ``transaction_year``
    and compute per-group aggregate statistics.

    Aggregations:
        - ``dld_median_price``   : median transaction price
        - ``dld_mean_price``     : mean transaction price
        - ``dld_transaction_count``: number of transactions in group
        - ``dld_price_per_sqft`` : median of (transaction_price / area_sqft)

    Args:
        df: Cleaned DLD transactions DataFrame.

    Returns:
        Aggregated DataFrame on (community, property_type, bedrooms,
        sqft_bucket, transaction_year).
    """
    if df.empty:
        log.warning("aggregate_transactions: input DataFrame is empty.")
        return pd.DataFrame()

    log.info("Aggregating DLD transactions. Input shape: %s", df.shape)

    # Compute per-row price per sqft before aggregation
    df = df.copy()
    df["_ppsf"] = df["transaction_price"] / df["area_sqft"].replace(0, np.nan)

    required = ["transaction_price", "transaction_year", "sqft_bucket"]
    for col in required:
        if col not in df.columns:
            raise ValueError(f"aggregate_transactions: column '{col}' is missing from transactions.")

    group_key = [c for c in TXN_MERGE_KEY if c in df.columns]

    agg = (
        df.groupby(group_key, observed=True)
        .agg(
            dld_median_price=("transaction_price", "median"),
            dld_mean_price=("transaction_price", "mean"),
            dld_transaction_count=("transaction_price", "count"),
            dld_price_per_sqft=("_ppsf", "median"),
        )
        .reset_index()
    )

    log.info("DLD aggregation complete. Shape: %s", agg.shape)
    return agg


# ─────────────────────────────────────────────────────────────────────────────
# 2. Aggregate rentals → district medians
# ─────────────────────────────────────────────────────────────────────────────


def aggregate_rentals(df: pd.DataFrame) -> pd.DataFrame:
    """
    Group rental rows by the canonical merge key (excluding year — rentals
    often don't have transaction dates) and compute median annual rent.

    Aggregations:
        - ``median_annual_rent``  : median annual rent per group
        - ``rental_listing_count``: number of rental listings in group

    Args:
        df: Cleaned rentals DataFrame (may be empty).

    Returns:
        Aggregated DataFrame on (community, property_type, bedrooms, sqft_bucket).
        Returns empty DataFrame if input is empty.
    """
    if df.empty or "annual_rent" not in df.columns:
        log.warning("aggregate_rentals: no rental data available — returning empty DataFrame.")
        return pd.DataFrame()

    log.info("Aggregating rentals. Input shape: %s", df.shape)

    group_key = [c for c in MERGE_KEY if c in df.columns]

    agg = (
        df.groupby(group_key, observed=True)
        .agg(
            median_annual_rent=("annual_rent", "median"),
            rental_listing_count=("annual_rent", "count"),
        )
        .reset_index()
    )

    log.info("Rental aggregation complete. Shape: %s", agg.shape)
    return agg


# ─────────────────────────────────────────────────────────────────────────────
# 3. Primary merge: listings ← DLD aggregates ← rental aggregates
# ─────────────────────────────────────────────────────────────────────────────


def _select_dld_year_for_listing(
    listings: pd.DataFrame,
    txn_agg: pd.DataFrame,
) -> pd.DataFrame:
    """
    Match each listing to the most recent available DLD aggregate year.

    Strategy:
        - If ``transaction_year`` is available on the listing, use it directly.
        - Otherwise, take the latest year available in txn_agg per group key.

    Returns:
        Merged DataFrame (listings + DLD columns).
    """
    if txn_agg.empty:
        log.warning("_select_dld_year_for_listing: no DLD aggregate data — skipping DLD join.")
        listings["has_dld_data"] = False
        return listings

    # Get the latest transaction year per (community, property_type, bedrooms, sqft_bucket)
    latest_year_df = (
        txn_agg.groupby(MERGE_KEY, observed=True)["transaction_year"]
        .max()
        .reset_index()
        .rename(columns={"transaction_year": "_latest_dld_year"})
    )

    # Attach latest year to each listing group
    listings = listings.merge(latest_year_df, on=[c for c in MERGE_KEY if c in listings.columns], how="left")
    listings["transaction_year"] = listings["_latest_dld_year"].astype("Int64")
    listings.drop(columns=["_latest_dld_year"], inplace=True)

    merge_cols = [c for c in TXN_MERGE_KEY if c in listings.columns and c in txn_agg.columns]
    merged = listings.merge(txn_agg, on=merge_cols, how="left")

    merged["has_dld_data"] = merged["dld_median_price"].notna()
    dld_hit_rate = merged["has_dld_data"].mean() * 100
    log.info("DLD join: %.1f%% of listings matched to a DLD aggregate.", dld_hit_rate)

    return merged


def merge_all(
    listings: pd.DataFrame,
    txn_agg: pd.DataFrame,
    rent_agg: pd.DataFrame,
) -> pd.DataFrame:
    """
    Perform the full three-way left join:

        listings
          LEFT JOIN txn_agg   ON (community, property_type, bedrooms, sqft_bucket, transaction_year)
          LEFT JOIN rent_agg  ON (community, property_type, bedrooms, sqft_bucket)

    Missing DLD / rental data is flagged with ``has_dld_data`` and
    ``has_rental_data`` boolean columns.

    Args:
        listings: Cleaned and sqft-bucketed listings DataFrame.
        txn_agg:  Output of :func:`aggregate_transactions`.
        rent_agg: Output of :func:`aggregate_rentals`.

    Returns:
        Master merged DataFrame.
    """
    log.info("Starting primary merge. Listings shape: %s", listings.shape)

    # Step 1: listings ← DLD aggregates
    merged = _select_dld_year_for_listing(listings, txn_agg)

    # Step 2: merged ← rental aggregates
    if not rent_agg.empty:
        rental_key = [c for c in MERGE_KEY if c in merged.columns and c in rent_agg.columns]
        merged = merged.merge(rent_agg, on=rental_key, how="left")
        merged["has_rental_data"] = merged["median_annual_rent"].notna()
        rental_hit_rate = merged["has_rental_data"].mean() * 100
        log.info("Rental join: %.1f%% of listings matched to a rental aggregate.", rental_hit_rate)
    else:
        merged["median_annual_rent"]  = np.nan
        merged["rental_listing_count"] = 0
        merged["has_rental_data"]     = False
        log.info("Rental join: skipped (no rental data).")

    log.info("Merge complete. Final shape: %s", merged.shape)
    return merged


# ─────────────────────────────────────────────────────────────────────────────
# 4. Derived columns added at merge time
# ─────────────────────────────────────────────────────────────────────────────


def add_derived_merge_cols(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute financial derived columns that require data from multiple sources
    and therefore can only be calculated after the merge step.

    Derived columns:
        ``price_per_sqft_listing``  : listing_price / area_sqft
        ``price_per_sqft_dld``      : dld_median_price / area_sqft (if DLD data present)
        ``price_discount_pct``      : how much cheaper listing is vs DLD median (%)
        ``rental_yield_pct``        : median_annual_rent / best_price_ref × 100
        ``opex_annual``             : estimated annual operating cost (OPEX_RATE × price)
        ``net_annual_income``       : median_annual_rent − opex_annual
        ``roi_estimate_pct``        : net_annual_income / best_price_ref × 100

    Where ``best_price_ref`` = dld_median_price if available, else listing_price.

    Args:
        df: Merged master DataFrame from :func:`merge_all`.

    Returns:
        DataFrame with additional derived columns.
    """
    log.info("Computing derived merge columns...")

    df = df.copy()

    # ── Price per sqft (listing source) ────────────────────────────────────
    df["price_per_sqft_listing"] = (
        df["listing_price"] / df["area_sqft"].replace(0, np.nan)
    ).round(2)

    # ── DLD price per sqft ─────────────────────────────────────────────────
    if "dld_median_price" in df.columns:
        df["price_per_sqft_dld"] = (
            df["dld_median_price"] / df["area_sqft"].replace(0, np.nan)
        ).round(2)

        # Discount: positive = listing is cheaper than DLD median (good for buyer)
        df["price_discount_pct"] = (
            (df["dld_median_price"] - df["listing_price"])
            / df["dld_median_price"].replace(0, np.nan)
            * 100
        ).round(2)
    else:
        df["price_per_sqft_dld"] = np.nan
        df["price_discount_pct"] = np.nan

    # ── Reference price (DLD preferred, fallback to listing) ───────────────
    df["_price_ref"] = df.get("dld_median_price", pd.Series(np.nan, index=df.index))
    df["_price_ref"] = df["_price_ref"].fillna(df["listing_price"])

    # ── Rental yield % ─────────────────────────────────────────────────────
    if "median_annual_rent" in df.columns:
        df["rental_yield_pct"] = (
            df["median_annual_rent"] / df["_price_ref"].replace(0, np.nan) * 100
        ).round(3)
    else:
        df["rental_yield_pct"] = np.nan

    # ── Operating expense estimate ─────────────────────────────────────────
    df["opex_annual"] = (df["_price_ref"] * OPEX_RATE).round(2)

    # ── ROI estimate % ─────────────────────────────────────────────────────
    if "median_annual_rent" in df.columns:
        net_income = df["median_annual_rent"] - df["opex_annual"]
        df["roi_estimate_pct"] = (
            net_income / df["_price_ref"].replace(0, np.nan) * 100
        ).round(3)
    else:
        df["roi_estimate_pct"] = np.nan

    df.drop(columns=["_price_ref"], inplace=True)

    log.info(
        "Derived columns added: price_per_sqft_listing, price_per_sqft_dld, "
        "price_discount_pct, rental_yield_pct, opex_annual, roi_estimate_pct"
    )
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 5. Orchestrator
# ─────────────────────────────────────────────────────────────────────────────


def run_merge(
    listings: pd.DataFrame,
    transactions: pd.DataFrame,
    rentals: pd.DataFrame,
) -> pd.DataFrame:
    """
    Full merge pipeline orchestrator.

    Args:
        listings:     Cleaned listings DataFrame.
        transactions: Cleaned DLD transactions DataFrame.
        rentals:      Cleaned rentals DataFrame (may be empty).

    Returns:
        Fully merged and derived-column-enriched master DataFrame.
    """
    log.info("=== Starting merge pipeline ===")
    txn_agg  = aggregate_transactions(transactions)
    rent_agg = aggregate_rentals(rentals)
    merged   = merge_all(listings, txn_agg, rent_agg)
    merged   = add_derived_merge_cols(merged)
    log.info("=== Merge pipeline complete. Output shape: %s ===", merged.shape)
    return merged
