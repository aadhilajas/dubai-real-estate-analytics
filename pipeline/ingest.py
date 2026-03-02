"""
pipeline/ingest.py
------------------
Data ingestion layer: load raw CSVs → validate schema → tag source.

Public API
----------
    load_listings(path)      -> pd.DataFrame
    load_transactions(path)  -> pd.DataFrame
    load_rentals(path)       -> pd.DataFrame   (returns empty DF if file missing)
    load_all()               -> tuple[DF, DF, DF]
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import pandas as pd

from pipeline.config import (
    COMMUNITY_MAP,
    LISTINGS_PATH,
    LISTINGS_REQUIRED_COLS,
    RENTALS_PATH,
    RENTALS_REQUIRED_COLS,
    TRANSACTIONS_PATH,
    TRANSACTIONS_REQUIRED_COLS,
)
from pipeline.logger import get_logger

log = get_logger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Schema validation
# ─────────────────────────────────────────────────────────────────────────────


def validate_schema(df: pd.DataFrame, required_cols: list[str], source: str) -> None:
    """
    Raise ValueError if any required columns are missing from *df*.

    Args:
        df: DataFrame to validate.
        required_cols: List of column names that MUST exist.
        source: Human-readable name used in error messages.

    Raises:
        ValueError: With a clear list of missing columns.
    """
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(
            f"[{source}] Missing required columns: {missing}. "
            f"Found columns: {df.columns.tolist()}"
        )
    log.debug("[%s] Schema validation passed. Shape: %s", source, df.shape)


# ─────────────────────────────────────────────────────────────────────────────
# Column name normalisation helpers
# ─────────────────────────────────────────────────────────────────────────────

def _normalize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """
    Lowercase and strip all column names; replace spaces/dashes with underscores.
    Ensures consistent column names across different CSV exports.
    """
    df.columns = (
        df.columns.str.strip()
        .str.lower()
        .str.replace(r"[\s\-]+", "_", regex=True)
        .str.replace(r"[^\w]", "", regex=True)
    )
    return df


def _rename_columns(df: pd.DataFrame, rename_map: dict[str, str]) -> pd.DataFrame:
    """Apply a rename mapping, only renaming columns that exist."""
    existing = {k: v for k, v in rename_map.items() if k in df.columns}
    return df.rename(columns=existing)


# ─────────────────────────────────────────────────────────────────────────────
# Dataset loaders
# ─────────────────────────────────────────────────────────────────────────────


def load_listings(path: Optional[Path | str] = None) -> pd.DataFrame:
    """
    Load the Kaggle property listings CSV.

    Expected columns (after normalisation):
        community, property_type, bedrooms, bathrooms, area_sqft, listing_price

    Args:
        path: Override default path from config.

    Returns:
        Validated DataFrame tagged with ``source='listings'``.

    Raises:
        FileNotFoundError: If the CSV does not exist.
        ValueError: If required columns are missing.
    """
    src_path = Path(path) if path else LISTINGS_PATH
    log.info("Loading listings from: %s", src_path)

    if not src_path.exists():
        raise FileNotFoundError(f"Listings CSV not found: {src_path}")

    df = pd.read_csv(src_path, low_memory=False)
    df = _normalize_column_names(df)

    # ── Common column aliases from Kaggle datasets ──────────────────────────
    alias_map = {
        "area": "area_sqft",
        "size": "area_sqft",
        "size_sqft": "area_sqft",
        "price": "listing_price",
        "asking_price": "listing_price",
        "type": "property_type",
        "sub_type": "property_type",
        "rooms": "bedrooms",
        "beds": "bedrooms",
        "baths": "bathrooms",
        "location": "community",
        "neighborhood": "community",
        "neighbourhood": "community",
        "project": "community",
    }
    df = _rename_columns(df, alias_map)

    validate_schema(df, LISTINGS_REQUIRED_COLS, source="listings")

    df["source"] = "listings"
    log.info("Listings loaded. Shape: %s", df.shape)
    return df


def load_transactions(path: Optional[Path | str] = None) -> pd.DataFrame:
    """
    Load the Dubai Pulse / DLD transactions CSV.

    Expected columns (after normalisation):
        community, property_type, bedrooms, area_sqft,
        transaction_price, transaction_year

    Args:
        path: Override default path from config.

    Returns:
        Validated DataFrame tagged with ``source='dld'``.

    Raises:
        FileNotFoundError: If the CSV does not exist.
        ValueError: If required columns are missing.
    """
    src_path = Path(path) if path else TRANSACTIONS_PATH
    log.info("Loading DLD transactions from: %s", src_path)

    if not src_path.exists():
        raise FileNotFoundError(f"Transactions CSV not found: {src_path}")

    df = pd.read_csv(src_path, low_memory=False)
    df = _normalize_column_names(df)

    alias_map = {
        "trans_value": "transaction_price",
        "amount": "transaction_price",
        "sale_price": "transaction_price",
        "price": "transaction_price",
        "year": "transaction_year",
        "trans_year": "transaction_year",
        "area": "area_sqft",
        "size": "area_sqft",
        "size_sqft": "area_sqft",
        "type": "property_type",
        "property_usage": "property_type",
        "beds": "bedrooms",
        "rooms": "bedrooms",
        "location": "community",
        "area_name": "community",
        "project_name": "community",
    }
    df = _rename_columns(df, alias_map)

    # Derive transaction_year from a date column if not already present
    if "transaction_year" not in df.columns:
        for date_col in ("transaction_date", "trans_date", "date"):
            if date_col in df.columns:
                log.debug("Deriving transaction_year from column '%s'", date_col)
                df["transaction_year"] = pd.to_datetime(
                    df[date_col], errors="coerce"
                ).dt.year
                break

    validate_schema(df, TRANSACTIONS_REQUIRED_COLS, source="dld")

    df["source"] = "dld"
    log.info("Transactions loaded. Shape: %s", df.shape)
    return df


def load_rentals(path: Optional[Path | str] = None) -> pd.DataFrame:
    """
    Load the rental listings CSV.

    This dataset is **optional** — if the file is missing the function returns
    an empty DataFrame with the correct schema so downstream code stays uniform.

    Expected columns (after normalisation):
        community, property_type, bedrooms, annual_rent

    Args:
        path: Override default path from config.

    Returns:
        Validated DataFrame tagged with ``source='rentals'``,
        or an empty DataFrame if the file does not exist.
    """
    src_path = Path(path) if path else RENTALS_PATH

    if not src_path.exists():
        log.warning(
            "Rental CSV not found at %s — rental data will be skipped. "
            "Rental yield will be estimated from DLD data only.",
            src_path,
        )
        return pd.DataFrame(columns=RENTALS_REQUIRED_COLS + ["source"])

    log.info("Loading rentals from: %s", src_path)
    df = pd.read_csv(src_path, low_memory=False)
    df = _normalize_column_names(df)

    alias_map = {
        "rent": "annual_rent",
        "yearly_rent": "annual_rent",
        "annual_rent_aed": "annual_rent",
        "rent_per_year": "annual_rent",
        "type": "property_type",
        "sub_type": "property_type",
        "beds": "bedrooms",
        "rooms": "bedrooms",
        "location": "community",
        "neighborhood": "community",
        "neighbourhood": "community",
    }
    df = _rename_columns(df, alias_map)

    # If monthly rent is given, annualize it
    if "monthly_rent" in df.columns and "annual_rent" not in df.columns:
        log.debug("Converting monthly_rent → annual_rent (×12)")
        df["annual_rent"] = pd.to_numeric(df["monthly_rent"], errors="coerce") * 12

    validate_schema(df, RENTALS_REQUIRED_COLS, source="rentals")

    df["source"] = "rentals"
    log.info("Rentals loaded. Shape: %s", df.shape)
    return df


def load_community_mapping() -> dict[str, str]:
    """
    Load and return the community name normalization lookup table.

    Returns:
        Dict mapping raw variant strings → canonical district names.
    """
    log.debug("Loading community mapping from: %s", COMMUNITY_MAP)
    with open(COMMUNITY_MAP, encoding="utf-8") as fh:
        mapping = json.load(fh)
    # Remove the metadata key
    mapping.pop("_meta", None)
    log.debug("Community mapping loaded. %d entries.", len(mapping))
    return mapping


def load_all(
    listings_path: Optional[Path | str] = None,
    transactions_path: Optional[Path | str] = None,
    rentals_path: Optional[Path | str] = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Convenience function — load all three datasets in one call.

    Returns:
        (listings_df, transactions_df, rentals_df)
        rentals_df may be empty if the file does not exist.
    """
    listings     = load_listings(listings_path)
    transactions = load_transactions(transactions_path)
    rentals      = load_rentals(rentals_path)
    return listings, transactions, rentals
