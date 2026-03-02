"""
pipeline/tests/conftest.py
---------------------------
Shared pytest fixtures providing small synthetic DataFrames for each dataset.

Fixtures
--------
    sample_listings_df     → 10-row Kaggle-style listings
    sample_transactions_df → 15-row DLD-style transactions across 3 years
    sample_rentals_df      → 8-row rental listings
    community_mapping      → small subset of the full lookup table
"""

import pandas as pd
import pytest


@pytest.fixture
def community_mapping() -> dict:
    """Minimal community mapping for testing normalisation logic."""
    return {
        "Downtown": "Downtown Dubai",
        "DT": "Downtown Dubai",
        "Downtown Dubai": "Downtown Dubai",
        "Marina": "Dubai Marina",
        "Dubai Marina": "Dubai Marina",
        "JVC": "Jumeirah Village Circle",
        "Jumeirah Village Circle": "Jumeirah Village Circle",
        "JBR": "Jumeirah Beach Residence",
        "Business Bay": "Business Bay",
        "BB": "Business Bay",
        "Unknown": "Unknown",
    }


@pytest.fixture
def sample_listings_df() -> pd.DataFrame:
    """10 synthetic listing rows with common Kaggle column names."""
    return pd.DataFrame(
        {
            "community":     ["Downtown", "Marina", "JVC", "Business Bay", "JBR",
                              "Downtown", "Marina", "JVC", "Business Bay", "JBR"],
            "property_type": ["Apartment", "Villa", "Apartment", "Apartment", "Penthouse",
                              "Studio", "apartment", "APARTMENT", "Villa", "Apartment"],
            "bedrooms":      [1, 3, 2, 1, 4, 0, 2, 2, 4, 3],
            "bathrooms":     [1, 4, 2, 1, 5, 1, 2, 2, 4, 3],
            "area_sqft":     [750, 2800, 1100, 650, 3200, 400, 1050, 1200, 2900, 1800],
            "listing_price": [800_000, 4_500_000, 1_200_000, 750_000, 8_000_000,
                              450_000, 1_100_000, 1_300_000, 4_800_000, 2_200_000],
            "build_year":    [2018, 2010, 2020, 2015, 2022, 2019, 2011, 2021, 2009, 2016],
            "source":        ["listings"] * 10,
        }
    )


@pytest.fixture
def sample_transactions_df() -> pd.DataFrame:
    """15 synthetic DLD transaction rows across 3 communities and 3 years."""
    return pd.DataFrame(
        {
            "community":        ["Downtown", "Downtown", "Downtown", "Downtown", "Downtown",
                                 "Marina", "Marina", "Marina", "Marina", "Marina",
                                 "JVC", "JVC", "JVC", "JVC", "JVC"],
            "property_type":    ["Apartment"] * 5 + ["Villa"] * 5 + ["Apartment"] * 5,
            "bedrooms":         [1, 1, 2, 2, 1, 3, 3, 4, 4, 3, 2, 2, 2, 1, 1],
            "area_sqft":        [750, 800, 1100, 1050, 780, 2800, 2900, 3100, 2950, 2750,
                                 1100, 1150, 1050, 650, 700],
            "transaction_price":[820_000, 790_000, 1_250_000, 1_180_000, 810_000,
                                 4_600_000, 4_700_000, 5_100_000, 4_900_000, 4_550_000,
                                 1_180_000, 1_220_000, 1_150_000, 720_000, 710_000],
            "transaction_year": [2022, 2023, 2022, 2023, 2024,
                                 2022, 2023, 2022, 2023, 2024,
                                 2022, 2023, 2024, 2023, 2024],
            "source":           ["dld"] * 15,
        }
    )


@pytest.fixture
def sample_rentals_df() -> pd.DataFrame:
    """8 synthetic rental rows."""
    return pd.DataFrame(
        {
            "community":    ["Downtown", "Downtown", "Marina", "Marina",
                             "JVC", "JVC", "Business Bay", "JBR"],
            "property_type":["Apartment", "Apartment", "Villa", "Villa",
                             "Apartment", "Apartment", "Apartment", "Penthouse"],
            "bedrooms":     [1, 2, 3, 4, 2, 1, 1, 4],
            "annual_rent":  [90_000, 130_000, 280_000, 350_000,
                             80_000, 65_000, 85_000, 520_000],
            "source":       ["rentals"] * 8,
        }
    )
