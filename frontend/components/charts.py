"""
frontend/components/charts.py
--------------------------------
All Plotly chart builders for the Analytics dashboard.
Dark theme, gold accent, consistent with the CSS palette.
"""
from __future__ import annotations
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np

# ── Shared theme ──────────────────────────────────────────────────────────────
GOLD    = "#C9A84C"
TEAL    = "#00D4AA"
RED     = "#FF6B6B"
ORANGE  = "#FB923C"
BG      = "#0D1B2A"
GRID    = "rgba(255,255,255,0.04)"
FONT    = "Inter, sans-serif"


def _layout(title: str = "", height: int = 340) -> dict:
    return dict(
        title=dict(text=title, font=dict(family="Space Grotesk", size=14, color="#94A3B8"), x=0.01),
        paper_bgcolor=BG,
        plot_bgcolor=BG,
        font=dict(family=FONT, color="#94A3B8", size=11),
        margin=dict(l=12, r=12, t=40, b=12),
        height=height,
        showlegend=False,
        xaxis=dict(gridcolor=GRID, linecolor=GRID, zerolinecolor=GRID),
        yaxis=dict(gridcolor=GRID, linecolor=GRID, zerolinecolor=GRID),
    )


# ─────────────────────────────────────────────────────────────────────────────
# 1. Price Distribution Histogram
# ─────────────────────────────────────────────────────────────────────────────

def price_distribution_chart(items: list[dict]) -> go.Figure:
    prices = [x["predicted_price"] for x in items if x.get("predicted_price")]
    if not prices:
        return _empty_fig("No price data yet")

    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=prices,
        nbinsx=25,
        marker=dict(
            color=GOLD,
            opacity=0.8,
            line=dict(color="#A8843C", width=0.5),
        ),
        hovertemplate="<b>AED %{x:,.0f}</b><br>Count: %{y}<extra></extra>",
    ))
    fig.update_layout(**_layout("Price Distribution", 320))
    fig.update_xaxes(title_text="Predicted Price (AED)", tickformat=",.0f")
    fig.update_yaxes(title_text="Frequency")
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 2. ROI / Yield by Community (horizontal bar)
# ─────────────────────────────────────────────────────────────────────────────

def roi_by_community_chart(community_stats: list[dict]) -> go.Figure:
    if not community_stats:
        return _empty_fig("No data available")

    df = (
        pd.DataFrame(community_stats)
        .dropna(subset=["avg_rental_yield_pct"])
        .sort_values("avg_rental_yield_pct", ascending=True)
        .tail(12)
    )

    colors = [
        TEAL if v >= 7 else (GOLD if v >= 5 else RED)
        for v in df["avg_rental_yield_pct"]
    ]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=df["community"],
        x=df["avg_rental_yield_pct"],
        orientation="h",
        marker=dict(color=colors, line=dict(width=0)),
        text=[f"{v:.1f}%" for v in df["avg_rental_yield_pct"]],
        textposition="outside",
        textfont=dict(size=10, color="#94A3B8"),
        hovertemplate="<b>%{y}</b><br>Avg Yield: %{x:.2f}%<extra></extra>",
    ))
    layout = _layout("Avg Rental Yield by Community (%)", 380)
    layout["xaxis"]["title_text"] = "Gross Yield (%)"
    layout["showlegend"] = False
    fig.update_layout(**layout)
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 3. Investment Score Distribution (Donut)
# ─────────────────────────────────────────────────────────────────────────────

def score_donut_chart(score_summary: dict) -> go.Figure:
    labels = ["Strong Buy", "Consider", "Cautious", "Avoid"]
    values = [
        score_summary.get("strong_buy_pct") or 0,
        score_summary.get("consider_pct")   or 0,
        score_summary.get("cautious_pct")   or 0,
        score_summary.get("avoid_pct")      or 0,
    ]
    colors = [TEAL, GOLD, ORANGE, RED]

    fig = go.Figure(go.Pie(
        labels=labels,
        values=values,
        hole=0.62,
        marker=dict(colors=colors, line=dict(color=BG, width=2)),
        textinfo="label+percent",
        textfont=dict(size=11, family=FONT),
        hovertemplate="<b>%{label}</b><br>%{value:.1f}%<extra></extra>",
        pull=[0.04, 0, 0, 0],
    ))

    avg = score_summary.get("avg_score") or 0
    fig.add_annotation(
        text=f"<b>{avg:.0f}</b><br><span style='font-size:9px'>AVG SCORE</span>",
        x=0.5, y=0.5, showarrow=False,
        font=dict(family="Space Grotesk", size=20, color="#E2E8F0"),
        align="center",
    )
    fig.update_layout(**_layout("Investment Score Breakdown", 300))
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 4. Area Growth Trend (line chart by community)
# ─────────────────────────────────────────────────────────────────────────────

def area_growth_chart(community_stats: list[dict]) -> go.Figure:
    if not community_stats:
        return _empty_fig("No data available")

    df = (
        pd.DataFrame(community_stats)
        .dropna(subset=["avg_predicted_price"])
        .sort_values("avg_predicted_price", ascending=False)
        .head(10)
    )

    palette = [GOLD, TEAL, ORANGE, "#818CF8", "#FB7185",
               "#34D399", "#60A5FA", "#A78BFA", "#F472B6", "#4ADE80"]

    fig = go.Figure()
    for i, (_, row) in enumerate(df.iterrows()):
        fig.add_trace(go.Bar(
            x=[row["community"]],
            y=[row["avg_predicted_price"]],
            name=row["community"],
            marker_color=palette[i % len(palette)],
            hovertemplate=f"<b>{row['community']}</b><br>Avg Price: AED %{{y:,.0f}}<extra></extra>",
        ))

    layout = _layout("Average Predicted Price by Community", 340)
    layout["xaxis"]["tickangle"] = -30
    layout["yaxis"]["title_text"] = "AED"
    layout["yaxis"]["tickformat"] = ",.0f"
    layout["showlegend"] = False
    fig.update_layout(**layout)
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 5. Property Type Breakdown (radial bar / pie)
# ─────────────────────────────────────────────────────────────────────────────

def property_type_chart(by_type: dict) -> go.Figure:
    if not by_type:
        return _empty_fig("No type data available")

    labels = list(by_type.keys())
    values = list(by_type.values())
    palette = [GOLD, TEAL, ORANGE, "#818CF8", "#FB7185", "#34D399"]

    fig = go.Figure(go.Pie(
        labels=labels,
        values=values,
        hole=0.45,
        marker=dict(colors=palette[:len(labels)], line=dict(color=BG, width=2)),
        textinfo="label+percent",
        textfont=dict(size=10, family=FONT),
        hovertemplate="<b>%{label}</b><br>Count: %{value}<br>%{percent}<extra></extra>",
    ))
    fig.update_layout(**_layout("Predictions by Property Type", 280))
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 6. Score Gauge (single property result)
# ─────────────────────────────────────────────────────────────────────────────

def score_gauge_chart(score: float, band: str) -> go.Figure:
    band_color = {
        "Strong Buy": TEAL,
        "Consider":   GOLD,
        "Cautious":   ORANGE,
        "Avoid":      RED,
    }.get(band, GOLD)

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        number=dict(font=dict(family="Space Grotesk", size=36, color=band_color)),
        gauge=dict(
            axis=dict(range=[0, 100], tickfont=dict(size=9, color="#64748B"), tickwidth=1),
            bar=dict(color=band_color, thickness=0.25),
            bgcolor=BG,
            borderwidth=0,
            steps=[
                dict(range=[0, 25],  color="rgba(255,107,107,0.08)"),
                dict(range=[25, 50], color="rgba(251,146,60,0.08)"),
                dict(range=[50, 75], color="rgba(201,168,76,0.08)"),
                dict(range=[75, 100],color="rgba(0,212,170,0.08)"),
            ],
            threshold=dict(line=dict(color=band_color, width=2), thickness=0.7, value=score),
        ),
    ))
    fig.update_layout(
        paper_bgcolor=BG,
        font=dict(family=FONT, color="#94A3B8"),
        height=200,
        margin=dict(l=20, r=20, t=20, b=0),
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 7. Prediction history line chart
# ─────────────────────────────────────────────────────────────────────────────

def history_score_timeseries(items: list[dict]) -> go.Figure:
    data = [x for x in items if x.get("investment_score") and x.get("created_at")]
    if not data:
        return _empty_fig("No scored predictions yet")

    df = pd.DataFrame(data)
    df["created_at"] = pd.to_datetime(df["created_at"])
    df = df.sort_values("created_at")

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["created_at"],
        y=df["investment_score"],
        mode="lines+markers",
        line=dict(color=GOLD, width=2),
        marker=dict(color=GOLD, size=5),
        fill="tozeroy",
        fillcolor="rgba(201,168,76,0.06)",
        hovertemplate="<b>%{x|%Y-%m-%d %H:%M}</b><br>Score: %{y:.1f}<extra></extra>",
    ))
    layout = _layout("Investment Score Over Time", 260)
    layout["yaxis"]["range"] = [0, 100]
    layout["yaxis"]["title_text"] = "Score"
    fig.update_layout(**layout)
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Helper
# ─────────────────────────────────────────────────────────────────────────────

def _empty_fig(msg: str) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(
        text=msg, xref="paper", yref="paper",
        x=0.5, y=0.5, showarrow=False,
        font=dict(size=13, color="#475569", family=FONT),
    )
    fig.update_layout(
        paper_bgcolor=BG, plot_bgcolor=BG,
        height=260, margin=dict(l=0, r=0, t=0, b=0),
        xaxis=dict(visible=False), yaxis=dict(visible=False),
    )
    return fig
