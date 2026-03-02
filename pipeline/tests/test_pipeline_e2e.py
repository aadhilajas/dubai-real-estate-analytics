"""
pipeline/tests/test_pipeline_e2e.py
-------------------------------------
End-to-end smoke test for the full pipeline.

Generates three synthetic CSV files in a temporary directory, runs
``run_pipeline.main()``, and verifies:
    - processed.csv is created
    - It has more than 0 rows
    - All expected feature columns are present
    - Null rate is below 80% (sanity check)
"""

import pandas as pd
import pytest
from pathlib import Path

from pipeline.run_pipeline import main as run_pipeline_main


# ─────────────────────────────────────────────────────────────────────────────
# Helpers to generate synthetic CSVs
# ─────────────────────────────────────────────────────────────────────────────

def _write_synthetic_listings(path: Path) -> None:
    df = pd.DataFrame(
        {
            "community":     ["Downtown Dubai", "Dubai Marina", "JVC",
                              "Business Bay", "JBR", "Downtown Dubai",
                              "Dubai Marina", "JVC"],
            "property_type": ["Apartment", "Villa", "Apartment",
                              "Apartment", "Penthouse", "Studio",
                              "Villa", "Apartment"],
            "bedrooms":      [1, 3, 2, 1, 4, 0, 3, 2],
            "bathrooms":     [1, 4, 2, 1, 5, 1, 4, 2],
            "area_sqft":     [750, 2800, 1100, 650, 3200, 400, 2900, 1150],
            "listing_price": [800_000, 4_500_000, 1_200_000, 750_000,
                              8_000_000, 450_000, 4_700_000, 1_180_000],
            "build_year":    [2018, 2010, 2020, 2015, 2022, 2019, 2012, 2021],
        }
    )
    df.to_csv(path, index=False)


def _write_synthetic_transactions(path: Path) -> None:
    df = pd.DataFrame(
        {
            "community":          ["Downtown Dubai"] * 6 + ["Dubai Marina"] * 6 + ["JVC"] * 3,
            "property_type":      (["Apartment"] * 3 + ["Studio"] * 3 +
                                   ["Villa"] * 3 + ["Apartment"] * 3 +
                                   ["Apartment"] * 3),
            "bedrooms":           [1, 1, 2, 0, 0, 1, 3, 3, 4, 2, 2, 2, 2, 1, 2],
            "area_sqft":          [750, 780, 1100, 400, 420, 430,
                                   2800, 2900, 3100, 1100, 1150, 1050,
                                   1100, 670, 1130],
            "transaction_price":  [820_000, 790_000, 1_250_000, 460_000, 445_000, 455_000,
                                   4_600_000, 4_700_000, 5_100_000,
                                   1_190_000, 1_210_000, 1_160_000,
                                   1_180_000, 720_000, 1_200_000],
            "transaction_year":   [2022, 2023, 2024, 2022, 2023, 2024,
                                   2022, 2023, 2024, 2022, 2023, 2024,
                                   2023, 2023, 2024],
        }
    )
    df.to_csv(path, index=False)


def _write_synthetic_rentals(path: Path) -> None:
    df = pd.DataFrame(
        {
            "community":    ["Downtown Dubai", "Downtown Dubai", "Dubai Marina",
                             "JVC", "Business Bay"],
            "property_type":["Apartment", "Studio", "Villa", "Apartment", "Apartment"],
            "bedrooms":     [1, 0, 3, 2, 1],
            "annual_rent":  [90_000, 55_000, 280_000, 80_000, 85_000],
        }
    )
    df.to_csv(path, index=False)


# ─────────────────────────────────────────────────────────────────────────────
# E2E test
# ─────────────────────────────────────────────────────────────────────────────

EXPECTED_FEATURE_COLS = [
    "community",
    "property_type",
    "bedrooms",
    "area_sqft",
    "listing_price",
    "sqft_bucket",
    "area_avg_price",
    "location_growth_rate_pct",
    "ppsf_volatility",
    "property_age_bucket",
    "bedroom_encoded",
    "property_type_encoded",
]


class TestPipelineE2E:
    @pytest.fixture(autouse=True)
    def setup_synthetic_files(self, tmp_path):
        """Write synthetic CSVs and configure output path before each test."""
        self.listings_path     = tmp_path / "listings.csv"
        self.transactions_path = tmp_path / "transactions.csv"
        self.rentals_path      = tmp_path / "rentals.csv"
        self.output_path       = tmp_path / "processed.csv"

        _write_synthetic_listings(self.listings_path)
        _write_synthetic_transactions(self.transactions_path)
        _write_synthetic_rentals(self.rentals_path)

    def _run(self) -> pd.DataFrame:
        return run_pipeline_main(
            listings_path=self.listings_path,
            transactions_path=self.transactions_path,
            rentals_path=self.rentals_path,
            output_path=self.output_path,
        )

    def test_output_file_created(self):
        self._run()
        assert self.output_path.exists(), "processed.csv was not created"

    def test_output_has_rows(self):
        result = self._run()
        assert len(result) > 0, "processed.csv is empty"

    def test_all_expected_columns_present(self):
        result = self._run()
        missing = [c for c in EXPECTED_FEATURE_COLS if c not in result.columns]
        assert missing == [], f"Missing columns in output: {missing}"

    def test_null_rate_below_threshold(self):
        result = self._run()
        null_rate = result.isnull().mean().mean()
        assert null_rate < 0.80, f"Null rate too high: {null_rate:.2%}"

    def test_listing_price_all_positive(self):
        result = self._run()
        assert (result["listing_price"] > 0).all(), "listing_price contains non-positive values"

    def test_sqft_bucket_no_nulls(self):
        result = self._run()
        assert result["sqft_bucket"].isnull().sum() == 0

    def test_pipeline_without_rentals(self):
        """Pipeline must succeed gracefully when rental CSV is absent."""
        self.rentals_path.unlink()   # Delete the rental file
        result = run_pipeline_main(
            listings_path=self.listings_path,
            transactions_path=self.transactions_path,
            rentals_path=self.rentals_path,    # points to deleted file
            output_path=self.output_path,
        )
        assert len(result) > 0, "Pipeline failed without rental data"

    def test_csv_readable_by_pandas(self):
        """Verify the saved CSV can be read back without errors."""
        self._run()
        reloaded = pd.read_csv(self.output_path)
        assert len(reloaded) > 0
