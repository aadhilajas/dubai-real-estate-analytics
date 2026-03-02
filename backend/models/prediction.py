"""
backend/models/prediction.py
------------------------------
ORM model for the ``predictions`` table.

Every call to POST /predict or POST /score creates one row here.
The prediction stores the raw model output, investment score breakdown,
and a snapshot of all features used — enabling full audit trail and
analytics queries.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import DateTime, Float, ForeignKey, Index, Integer, String, JSON, Uuid
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.database import Base


class Prediction(Base):
    """
    Stores the result of a price prediction and/or investment scoring call.

    Every row is linked to a ``properties`` row (FK) to avoid denormalising
    the full property payload on each prediction record.
    """

    __tablename__ = "predictions"

    # ── Identity ─────────────────────────────────────────────────────────────
    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        comment="Surrogate prediction ID",
    )

    # ── Foreign key to properties ─────────────────────────────────────────────
    property_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("properties.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        comment="FK to the properties table",
    )

    # ── Price prediction outputs ──────────────────────────────────────────────
    predicted_price: Mapped[float | None] = mapped_column(
        Float,
        nullable=True,
        comment="ML model predicted price in AED",
    )
    model_name: Mapped[str | None] = mapped_column(
        String(60),
        nullable=True,
        comment="Name of the ML model that produced this prediction",
    )
    model_version: Mapped[str | None] = mapped_column(
        String(30),
        nullable=True,
        comment="Model version/tag (e.g. v1.0.0)",
    )

    # ── Derived price metrics ─────────────────────────────────────────────────
    price_per_sqft: Mapped[float | None] = mapped_column(
        Float,
        nullable=True,
        comment="Predicted price per square foot",
    )
    confidence_interval_low: Mapped[float | None] = mapped_column(
        Float,
        nullable=True,
        comment="Lower bound of 90% CI on predicted price",
    )
    confidence_interval_high: Mapped[float | None] = mapped_column(
        Float,
        nullable=True,
        comment="Upper bound of 90% CI on predicted price",
    )

    # ── Investment score breakdown ────────────────────────────────────────────
    investment_score: Mapped[float | None] = mapped_column(
        Float,
        nullable=True,
        comment="Composite Investment Score (0–100)",
    )
    score_band: Mapped[str | None] = mapped_column(
        String(20),
        nullable=True,
        comment="Score band label: Strong Buy | Consider | Cautious | Avoid",
    )
    score_undervaluation: Mapped[float | None] = mapped_column(
        Float, nullable=True, comment="Undervaluation sub-score (0–100)"
    )
    score_rental_yield: Mapped[float | None] = mapped_column(
        Float, nullable=True, comment="Rental yield sub-score (0–100)"
    )
    score_area_growth: Mapped[float | None] = mapped_column(
        Float, nullable=True, comment="Area growth sub-score (0–100)"
    )
    score_volatility: Mapped[float | None] = mapped_column(
        Float, nullable=True, comment="Risk/volatility sub-score (0–100)"
    )

    # ── Financial derived metrics ─────────────────────────────────────────────
    rental_yield_pct: Mapped[float | None] = mapped_column(
        Float, nullable=True, comment="Gross rental yield %"
    )
    roi_estimate_pct: Mapped[float | None] = mapped_column(
        Float, nullable=True, comment="Estimated net ROI %"
    )

    # ── Feature snapshot (for audit / retraining) ─────────────────────────────
    feature_snapshot: Mapped[dict | None] = mapped_column(
        JSON,
        nullable=True,
        comment="All input features used for this prediction (JSON blob)",
    )

    # ── Request metadata ──────────────────────────────────────────────────────
    request_type: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        default="predict",
        comment="predict | score | full",
    )
    caller_ip: Mapped[str | None] = mapped_column(
        String(45),     # IPv6-safe
        nullable=True,
        comment="IP address of the API caller",
    )
    latency_ms: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True,
        comment="End-to-end request latency in milliseconds",
    )

    # ── Audit timestamp ───────────────────────────────────────────────────────
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(tz=timezone.utc),
        comment="UTC timestamp of prediction creation",
    )

    # ── Relationship ──────────────────────────────────────────────────────────
    property: Mapped["backend.models.property.Property"] = relationship(  # type: ignore[name-defined]
        "Property",
        lazy="select",
        foreign_keys=[property_id],
    )

    # ── Indexes ───────────────────────────────────────────────────────────────
    __table_args__ = (
        Index("ix_predictions_created_at", "created_at"),
        Index("ix_predictions_investment_score", "investment_score"),
        Index("ix_predictions_score_band", "score_band"),
    )

    def __repr__(self) -> str:
        return (
            f"<Prediction id={self.id!s:.8} "
            f"price={self.predicted_price} score={self.investment_score}>"
        )
