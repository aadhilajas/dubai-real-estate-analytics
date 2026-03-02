"""
backend/schemas/property.py
-----------------------------
Pydantic schemas for property request/response payloads.

Separation of concerns:
  PropertyInput  — what the API caller sends
  PropertyOut    — what the API returns (includes db-assigned fields)
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Annotated

from pydantic import BaseModel, Field, field_validator, model_validator


# ─────────────────────────────────────────────────────────────────────────────
# Request model
# ─────────────────────────────────────────────────────────────────────────────


class PropertyInput(BaseModel):
    """
    Input schema for property data submitted to /predict and /score.

    All ML-required fields are validated and constrained here so that
    the service layer receives clean, typed data.
    """

    model_config = {"str_strip_whitespace": True}

    # ── Required core features ────────────────────────────────────────────────
    community: Annotated[str, Field(
        min_length=2,
        max_length=120,
        description="Dubai community/district name (e.g. 'Downtown Dubai')",
        examples=["Downtown Dubai", "Dubai Marina", "JVC"],
    )]
    property_type: Annotated[str, Field(
        description="Property type",
        examples=["Apartment", "Villa", "Townhouse", "Penthouse", "Studio"],
    )]
    bedrooms: Annotated[float, Field(
        ge=0,
        le=20,
        description="Number of bedrooms. Use 0 for Studio.",
    )]
    bathrooms: Annotated[float, Field(
        ge=1,
        le=20,
        description="Number of bathrooms",
    )]
    area_sqft: Annotated[float, Field(
        gt=0,
        le=100_000,
        description="Gross floor area in square feet",
    )]

    # ── Optional features ────────────────────────────────────────────────────
    listing_price: Annotated[float | None, Field(
        default=None,
        gt=0,
        le=1_000_000_000,
        description="Advertised listing price in AED (optional — used for scoring)",
    )]
    build_year: Annotated[int | None, Field(
        default=None,
        ge=1950,
        le=2030,
        description="Year the property was built",
    )]
    dld_median_price: Annotated[float | None, Field(
        default=None,
        gt=0,
        description="DLD transaction median price for this community/type/beds (AED)",
    )]
    annual_rent: Annotated[float | None, Field(
        default=None,
        gt=0,
        description="Annual rental income in AED (for yield calculation)",
    )]
    location_growth_rate_pct: Annotated[float | None, Field(
        default=None,
        ge=-100,
        le=200,
        description="YoY price appreciation % for this community",
    )]
    ppsf_volatility: Annotated[float | None, Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Price-per-sqft volatility (normalised coefficient of variation)",
    )]

    # ── Optional call metadata ─────────────────────────────────────────────────
    notes: Annotated[str | None, Field(
        default=None,
        max_length=500,
        description="Free-text notes from the caller",
    )]

    @field_validator("property_type")
    @classmethod
    def title_case_property_type(cls, v: str) -> str:
        return v.strip().title()

    @field_validator("community")
    @classmethod
    def title_case_community(cls, v: str) -> str:
        return v.strip().title()

    @model_validator(mode="after")
    def listing_price_required_for_scoring(self) -> "PropertyInput":
        """
        Warn callers (via a permissive validator) that scoring accuracy is
        reduced without listing_price. No hard error — allow the call to proceed
        so the scoring engine can apply neutral fallbacks.
        """
        return self


# ─────────────────────────────────────────────────────────────────────────────
# Response model
# ─────────────────────────────────────────────────────────────────────────────


class PropertyOut(BaseModel):
    """Serialised property record as returned by the API."""

    model_config = {"from_attributes": True}

    id: uuid.UUID
    community: str
    property_type: str
    bedrooms: float
    bathrooms: float
    area_sqft: float
    listing_price: float | None
    build_year: int | None
    dld_median_price: float | None
    annual_rent: float | None
    location_growth_rate_pct: float | None
    ppsf_volatility: float | None
    source: str | None
    notes: str | None
    created_at: datetime
