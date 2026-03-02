"""
backend/models/property.py
---------------------------
ORM model for the ``properties`` table.

Stores a snapshot of every property submitted to the API,
independent of whether a prediction is requested. This allows
the prediction and analytics layers to join against a consistent
property record rather than duplicating attributes.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import DateTime, Float, Index, Integer, String, Text, Uuid
from sqlalchemy.orm import Mapped, mapped_column

from backend.database import Base


class Property(Base):
    """
    Represents a single Dubai property listing record.

    Primary key is a UUID so records can be safely created across
    distributed processes without coordinating integer sequences.
    """

    __tablename__ = "properties"

    # ── Identity ────────────────────────────────────────────────────────────
    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        comment="Surrogate primary key (UUID v4)",
    )

    # ── Core property attributes ─────────────────────────────────────────────
    community: Mapped[str] = mapped_column(
        String(120),
        nullable=False,
        index=True,
        comment="Dubai community / district name (normalised)",
    )
    property_type: Mapped[str] = mapped_column(
        String(60),
        nullable=False,
        comment="e.g. Apartment, Villa, Townhouse, Penthouse",
    )
    bedrooms: Mapped[float] = mapped_column(
        Float,
        nullable=False,
        comment="Number of bedrooms (0 = Studio)",
    )
    bathrooms: Mapped[float] = mapped_column(
        Float,
        nullable=False,
        comment="Number of bathrooms",
    )
    area_sqft: Mapped[float] = mapped_column(
        Float,
        nullable=False,
        comment="Gross floor area in square feet",
    )
    listing_price: Mapped[float | None] = mapped_column(
        Float,
        nullable=True,
        comment="Advertised listing price in AED (optional; may be null for scoring-only requests)",
    )
    build_year: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True,
        comment="Year of construction",
    )

    # ── Optional enrichment fields (may come from front-end or API callers) ──
    dld_median_price: Mapped[float | None] = mapped_column(
        Float,
        nullable=True,
        comment="DLD transaction market median for this community/type/beds",
    )
    annual_rent: Mapped[float | None] = mapped_column(
        Float,
        nullable=True,
        comment="Annual rental income in AED (for yield calculation)",
    )
    location_growth_rate_pct: Mapped[float | None] = mapped_column(
        Float,
        nullable=True,
        comment="YoY price appreciation % for this community",
    )
    ppsf_volatility: Mapped[float | None] = mapped_column(
        Float,
        nullable=True,
        comment="Normalised price-per-sqft coefficient of variation",
    )

    # ── Source metadata ──────────────────────────────────────────────────────
    source: Mapped[str | None] = mapped_column(
        String(40),
        nullable=True,
        default="api",
        comment="How this record arrived: api | batch | import",
    )
    notes: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
        comment="Free-text notes (e.g. from caller)",
    )

    # ── Audit timestamps ─────────────────────────────────────────────────────
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(tz=timezone.utc),
        comment="UTC timestamp of record creation",
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(tz=timezone.utc),
        onupdate=lambda: datetime.now(tz=timezone.utc),
        comment="UTC timestamp of last update",
    )

    # ── Composite indexes for frequent query patterns ─────────────────────────
    __table_args__ = (
        Index("ix_properties_community_type", "community", "property_type"),
        Index("ix_properties_created_at", "created_at"),
    )

    def __repr__(self) -> str:
        return (
            f"<Property id={self.id!s:.8} community={self.community!r} "
            f"type={self.property_type!r} beds={self.bedrooms} "
            f"sqft={self.area_sqft}>"
        )
