"""
frontend/components/kpi_cards.py
----------------------------------
KPI card HTML builder for the top metrics row.
"""
from __future__ import annotations


def kpi_card(label: str, value: str, delta: str = "", trend: str = "neutral", icon: str = "") -> str:
    """Render a single KPI card as HTML."""
    delta_html = ""
    if delta:
        arrow = "▲" if trend == "up" else ("▼" if trend == "down" else "•")
        delta_html = f'<div class="kpi-delta {trend}">{arrow} {delta}</div>'

    icon_html = f'<div class="kpi-icon">{icon}</div>' if icon else ""

    return f"""
    <div class="kpi-card">
        {icon_html}
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
        {delta_html}
    </div>
    """


def score_band_pill(band: str) -> str:
    css_class = {
        "Strong Buy": "band-strong-buy",
        "Consider":   "band-consider",
        "Cautious":   "band-cautious",
        "Avoid":      "band-avoid",
    }.get(band, "band-consider")
    return f'<span class="score-band-pill {css_class}">{band}</span>'


def dimension_bar(label: str, score: float, weight_label: str = "") -> str:
    """Render a single score dimension progress bar row."""
    pct = max(0, min(100, score))
    return f"""
    <div class="dim-row">
        <span class="dim-label">{label} <span style="color:#475569;font-size:0.7rem">{weight_label}</span></span>
        <div class="dim-bar-wrap"><div class="dim-bar-fill" style="width:{pct}%"></div></div>
        <span class="dim-score">{score:.0f}</span>
    </div>
    """


def score_display_card(score: float, band: str, breakdown: dict) -> str:
    """Full investment score result card with breakdown bars."""
    pill      = score_band_pill(band)
    dims = (
        dimension_bar("Undervaluation",  breakdown.get("score_undervaluation", 0), "30%") +
        dimension_bar("Rental Yield",    breakdown.get("score_rental_yield",   0), "30%") +
        dimension_bar("Area Growth",     breakdown.get("score_area_growth",    0), "25%") +
        dimension_bar("Risk / Stability",breakdown.get("score_volatility",     0), "15%")
    )

    color = {
        "Strong Buy": "#00D4AA",
        "Consider":   "#C9A84C",
        "Cautious":   "#FB923C",
        "Avoid":      "#FF6B6B",
    }.get(band, "#C9A84C")

    return f"""
    <div class="score-display">
        <div class="score-number" style="color:{color}">{score:.0f}</div>
        <div style="margin:0.5rem 0">{pill}</div>
        <div style="font-size:0.7rem;color:#475569;letter-spacing:0.06em;text-transform:uppercase;margin-bottom:1.25rem">Investment Score</div>
        {dims}
    </div>
    """
