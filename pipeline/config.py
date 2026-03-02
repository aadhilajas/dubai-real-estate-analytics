"""
pipeline/config.py
------------------
Centralized configuration: paths, column schemas, and pipeline hyperparameters.
All other modules import from here — no magic strings scattered in code.
"""

from pathlib import Path

# ─────────────────────────────────────────────
# Project root (two levels up from this file)
# ─────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ─────────────────────────────────────────────
# Directory paths
# ─────────────────────────────────────────────
DATA_DIR        = PROJECT_ROOT / "data"
RAW_DIR         = DATA_DIR / "raw"
PROCESSED_DIR   = DATA_DIR / "processed"
LOOKUP_DIR      = DATA_DIR / "lookup"
LOGS_DIR        = PROJECT_ROOT / "logs"

# ─────────────────────────────────────────────
# File paths
# ─────────────────────────────────────────────
LISTINGS_PATH     = RAW_DIR / "kaggle_listings.csv"
TRANSACTIONS_PATH = RAW_DIR / "dubai_pulse_transactions.csv"
RENTALS_PATH      = RAW_DIR / "rental_listings.csv"
COMMUNITY_MAP     = LOOKUP_DIR / "community_mapping.json"
PROCESSED_OUTPUT  = PROCESSED_DIR / "processed.csv"
LOG_FILE          = LOGS_DIR / "pipeline.log"

# ─────────────────────────────────────────────
# Required column schemas per dataset
# Missing any of these raises ValueError at ingest
# ─────────────────────────────────────────────
LISTINGS_REQUIRED_COLS = [
    "community",
    "property_type",
    "bedrooms",
    "bathrooms",
    "area_sqft",
    "listing_price",
]

TRANSACTIONS_REQUIRED_COLS = [
    "community",
    "property_type",
    "bedrooms",
    "area_sqft",
    "transaction_price",
    "transaction_year",
]

RENTALS_REQUIRED_COLS = [
    "community",
    "property_type",
    "bedrooms",
    "annual_rent",
]

# ─────────────────────────────────────────────
# Outlier removal hyperparameters
# ─────────────────────────────────────────────
IQR_MULTIPLIER = 1.5          # Standard IQR fence multiplier
PRICE_LOWER_PERCENTILE = 2    # Clip listing prices below P2 (remove data errors)
PRICE_UPPER_PERCENTILE = 98   # Clip listing prices above P98 (remove ultra-luxury outliers)
AREA_LOWER_PERCENTILE  = 1
AREA_UPPER_PERCENTILE  = 99

# ─────────────────────────────────────────────
# Area (sqft) bucket edges — used as merge key
# ─────────────────────────────────────────────
SQFT_BINS   = [0, 500, 1000, 2000, 5000, float("inf")]
SQFT_LABELS = ["<500", "500–1000", "1000–2000", "2000–5000", "5000+"]

# ─────────────────────────────────────────────
# Property age bucket edges (years since build_year)
# ─────────────────────────────────────────────
AGE_BINS   = [0, 5, 10, 20, float("inf")]
AGE_LABELS = ["<5yr", "5–10yr", "10–20yr", "20+yr"]

# ─────────────────────────────────────────────
# Derived feature defaults
# ─────────────────────────────────────────────
# Estimated annual operating expense as % of property value
# Used for ROI estimate when real opex data is unavailable
OPEX_RATE = 0.015   # 1.5% of property price per year

# Dubai market benchmark gross rental yield (%)
# Used to normalize the yield dimension in the investment score
MARKET_YIELD_BENCHMARK = 7.0

REFERENCE_YEAR = 2024   # Used as the "current" year for age calculations

# ─────────────────────────────────────────────
# ML — Model output paths
# ─────────────────────────────────────────────
MODELS_DIR          = PROJECT_ROOT / "models"
BEST_MODEL_PATH     = MODELS_DIR / "best_price_model.pkl"
PREPROCESSOR_PATH   = MODELS_DIR / "preprocessor.pkl"
EVAL_REPORT_PATH    = MODELS_DIR / "evaluation_report.json"

# ─────────────────────────────────────────────
# ML — Feature definitions
# ─────────────────────────────────────────────
# Target variable for price prediction
PRICE_TARGET = "listing_price"

# Numeric features fed to the model
NUMERIC_FEATURES = [
    "area_sqft",
    "bedrooms",
    "bathrooms",
    "property_age",
    "price_per_sqft_listing",
    "area_avg_price",
    "area_median_ppsf",
    "location_growth_rate_pct",
    "ppsf_volatility",
    "dld_median_price",
    "dld_price_per_sqft",
    "dld_transaction_count",
    "rental_yield_pct",
    "roi_estimate_pct",
]

# Categorical features — will be one-hot encoded
CATEGORICAL_FEATURES = [
    "property_type",
    "sqft_bucket",
    "property_age_bucket",
]

# Ordinal-encoded numeric proxies (already ints after FE step)
ORDINAL_FEATURES = [
    "bedroom_encoded",
    "bathroom_encoded",
    "property_type_encoded",
]

# ─────────────────────────────────────────────
# ML — Training hyperparameters
# ─────────────────────────────────────────────
TRAIN_SIZE      = 0.70   # 70% training
VAL_SIZE        = 0.15   # 15% validation
TEST_SIZE       = 0.15   # 15% held-out test
RANDOM_STATE    = 42
CV_FOLDS        = 5

RANDOM_FOREST_PARAMS = {
    "n_estimators":      300,
    "max_depth":         None,   # fully grown trees
    "min_samples_split": 5,
    "min_samples_leaf":  2,
    "max_features":      "sqrt",
    "random_state":      RANDOM_STATE,
    "n_jobs":            -1,
}

GRADIENT_BOOSTING_PARAMS = {
    "n_estimators":    300,
    "learning_rate":   0.05,
    "max_depth":       5,
    "min_samples_leaf":4,
    "subsample":       0.85,
    "random_state":    RANDOM_STATE,
}

# ─────────────────────────────────────────────
# Investment Scoring — Dimension weights
# Must sum to 1.0
# ─────────────────────────────────────────────
SCORE_WEIGHT_UNDERVALUATION  = 0.30   # Price below market (DLD) median
SCORE_WEIGHT_RENTAL_YIELD    = 0.30   # Gross rental yield vs market benchmark
SCORE_WEIGHT_AREA_GROWTH     = 0.25   # YoY price appreciation of the district
SCORE_WEIGHT_RISK_VOLATILITY = 0.15   # Inverse of price dispersion (lower = safer)

assert abs(
    SCORE_WEIGHT_UNDERVALUATION + SCORE_WEIGHT_RENTAL_YIELD
    + SCORE_WEIGHT_AREA_GROWTH + SCORE_WEIGHT_RISK_VOLATILITY - 1.0
) < 1e-9, "Scoring weights must sum to 1.0"

# Benchmarks used for normalisation
YIELD_MIN_BENCHMARK  = 0.0    # 0% yield = worst case
YIELD_MAX_BENCHMARK  = 12.0   # 12% gross yield = exceptional

GROWTH_MIN_BENCHMARK = -20.0  # -20% YoY = extreme crash
GROWTH_MAX_BENCHMARK =  25.0  # +25% YoY = exceptional growth

