"""
frontend/app.py
----------------
Dubai Real Estate Analytics — Premium Streamlit Dashboard

Run:
    streamlit run frontend/app.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
import plotly.express as px

# ── Path setup so we can import frontend packages regardless of cwd ──────────
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# ── Page config (MUST be first Streamlit call) ───────────────────────────────
st.set_page_config(
    page_title="Dubai RE Analytics",
    page_icon="🏙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Inject custom CSS ─────────────────────────────────────────────────────────
CSS_PATH = Path(__file__).parent / "styles" / "custom.css"
if CSS_PATH.exists():
    with open(CSS_PATH) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# ── Local imports ─────────────────────────────────────────────────────────────
from frontend.utils.api_client import (
    check_health, predict, score
)
from frontend.components.charts import score_gauge_chart
from frontend.components.kpi_cards import kpi_card, score_display_card

# ─────────────────────────────────────────────────────────────────────────────
# Session state init
# ─────────────────────────────────────────────────────────────────────────────

for key in ("prediction_result", "score_result", "last_error"):
    if key not in st.session_state:
        st.session_state[key] = None

# ─────────────────────────────────────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────────────────────────────────────

health = check_health()
api_ok = health.get("status") == "ok"
model_loaded = health.get("model", {}).get("loaded", False)

status_text  = "API Connected" if api_ok else "API Offline"
status_color = "rgba(0,212,170,0.15)" if api_ok else "rgba(255,107,107,0.15)"
status_bc    = "rgba(0,212,170,0.3)"  if api_ok else "rgba(255,107,107,0.3)"
status_tc    = "#00D4AA" if api_ok else "#FF6B6B"

st.markdown(f"""
<div class="dash-header">
    <div>
        <div class="dash-brand">🏙️ Dubai Real Estate Analytics</div>
        <div class="dash-subtitle">Investment Intelligence Platform · v1.0</div>
    </div>
    <div style="display:flex;align-items:center;gap:12px">
        <div style="background:{status_color};border:1px solid {status_bc};color:{status_tc};
                    border-radius:999px;padding:4px 14px;font-size:0.75rem;font-weight:500;
                    display:flex;align-items:center;gap:6px">
            <span style="width:6px;height:6px;border-radius:50%;background:{status_tc};display:inline-block"></span>
            {status_text}
        </div>
        {"<div style='background:rgba(201,168,76,0.1);border:1px solid rgba(201,168,76,0.3);color:#C9A84C;border-radius:999px;padding:4px 14px;font-size:0.75rem;font-weight:500'>⚡ ML Model Ready</div>" if model_loaded else ""}
    </div>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("""
    <div style="text-align:center;padding:0.5rem 0 1.5rem 0">
        <div style="font-family:'Space Grotesk',sans-serif;font-size:2rem;font-weight:700;
                    background:linear-gradient(135deg,#D4AF37,#FFF5D1);
                    -webkit-background-clip:text;-webkit-text-fill-color:transparent;
                    letter-spacing: 0.05em;">
            Dubai
        </div>
        <div style="font-size:0.65rem;color:#D4AF37;letter-spacing:0.15em;text-transform:uppercase;">Real Estate Analytics</div>
    </div>
    """, unsafe_allow_html=True)
    
    selected_community = None
    selected_type = None
    selected_band = None

    st.markdown("""
    <div style="margin-top:2rem;padding:1rem;background:rgba(201,168,76,0.05);
                border:1px solid rgba(201,168,76,0.12);border-radius:10px;
                font-size:0.72rem;color:#475569;line-height:1.6">
        <b style="color:#94A3B8">Investment Score Formula</b><br><br>
        Score = 0.30 × Undervaluation<br>
        + 0.30 × Rental Yield<br>
        + 0.25 × Area Growth<br>
        + 0.15 × Risk Stability<br><br>
        <span style="color:#C9A84C">75–100</span> Strong Buy &nbsp;
        <span style="color:#C9A84C">50–74</span> Consider<br>
        <span style="color:#FB923C">25–49</span> Cautious &nbsp;
        <span style="color:#FF6B6B">0–24</span> Avoid
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Cached data loaders
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def load_market_data() -> pd.DataFrame:
    try:
        csv_path = Path(__file__).parent.parent / "data" / "processed" / "processed.csv"
        if csv_path.exists():
            return pd.read_csv(csv_path)
    except Exception:
        pass
    return pd.DataFrame()

# ─────────────────────────────────────────────────────────────────────────────
# Top KPI Row (True Market Insights)
# ─────────────────────────────────────────────────────────────────────────────

market_df = load_market_data()
filtered_market = market_df.copy()

if not filtered_market.empty:
    if selected_community:
        filtered_market = filtered_market[filtered_market["community"] == selected_community]
    if selected_type:
        filtered_market = filtered_market[filtered_market["property_type"] == selected_type]
    if selected_band:
        filtered_market = filtered_market[filtered_market["score_band"] == selected_band]

if not filtered_market.empty:
    total_listings  = len(filtered_market)
    avg_price       = filtered_market["listing_price"].mean()
    avg_yield       = filtered_market["rental_yield_pct"].mean()
    strong_buys     = len(filtered_market[filtered_market["score_band"] == "Strong Buy"])
    strong_buy_pct  = (strong_buys / total_listings * 100) if total_listings else 0
else:
    total_listings  = 0
    avg_price       = 0
    avg_yield       = 0
    strong_buy_pct  = 0

k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(kpi_card(
        "Market Listings", f"{total_listings:,}",
        delta="", icon="🏢"
    ), unsafe_allow_html=True)
with k2:
    yield_str = f"{avg_yield:.1f}%" if avg_yield else "—"
    st.markdown(kpi_card(
        "Avg Market Yield", yield_str,
        delta="Gross ROI", trend="neutral", icon="📈"
    ), unsafe_allow_html=True)
with k3:
    avg_fmt = f"AED {avg_price/1_000_000:.2f}M" if avg_price else "—"
    st.markdown(kpi_card(
        "Avg Market Price", avg_fmt,
        icon="💰"
    ), unsafe_allow_html=True)
with k4:
    best_comm = "—"
    if not market_df.empty:
        # Show top overall community for yield as a fun fact
        top = market_df.groupby("community")["rental_yield_pct"].mean().idxmax()
        if isinstance(top, str):
            best_comm = top
            
    st.markdown(kpi_card(
        "Strong Market Buys", f"{strong_buy_pct:.1f}%",
        delta=f"Top Yield: {best_comm}", trend="up" if strong_buy_pct > 20 else "neutral", icon="🏆"
    ), unsafe_allow_html=True)

st.markdown("<div style='height:1.5rem'></div>", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — PREDICTION
# ══════════════════════════════════════════════════════════════════════════════
if True: # Main App Content
    col_form, col_result = st.columns([1, 1], gap="large")

    with col_form:
        st.markdown("""
        <div class="section-title">
            <span class="icon">🏠</span> Property Details
        </div>
        """, unsafe_allow_html=True)

        with st.form("predict_form", clear_on_submit=False):
            f1, f2 = st.columns(2)
            with f1:
                community = st.selectbox(
                    "Community *",
                    ["Downtown Dubai", "Dubai Marina", "Business Bay", "JVC",
                     "Palm Jumeirah", "DIFC", "Arabian Ranches", "Dubai Hills",
                     "JBR", "Al Barsha", "Mirdif", "Jumeirah",
                     "Dubai Creek Harbour", "City Walk"],
                )
                bedrooms  = st.number_input("Bedrooms", min_value=0, max_value=10, value=2, step=1)
                area_sqft = st.number_input("Area (sqft) *", min_value=100, max_value=50000, value=1200, step=50)
            with f2:
                prop_type = st.selectbox("Property Type *", ["Apartment", "Villa", "Townhouse", "Penthouse", "Studio"])
                bathrooms = st.number_input("Bathrooms", min_value=1, max_value=10, value=2, step=1)
                build_year= st.number_input("Build Year", min_value=1970, max_value=2026, value=2018, step=1)

            st.markdown("<div style='margin-top:0.75rem'></div>", unsafe_allow_html=True)
            st.markdown("**💰 Financial Details** *(for Investment Score)*")
            g1, g2, g3 = st.columns(3)
            with g1:
                listing_price = st.number_input("Listing Price (AED)", min_value=0, value=1_200_000, step=50_000, format="%d")
            with g2:
                annual_rent   = st.number_input("Annual Rent (AED)", min_value=0, value=72_000, step=5_000, format="%d")
            with g3:
                dld_price     = st.number_input("DLD Median Price (AED)", min_value=0, value=0, step=50_000, format="%d")

            h1, h2 = st.columns(2)
            with h1:
                growth_rate = st.number_input("Area Growth Rate (%)", min_value=-20.0, max_value=50.0, value=5.0, step=0.5)
            with h2:
                volatility  = st.slider("Price Volatility (0=stable, 1=volatile)", 0.0, 1.0, 0.2, 0.05)

            st.markdown("<div style='margin-top:0.5rem'></div>", unsafe_allow_html=True)
            btn_col_a, btn_col_b = st.columns(2)
            with btn_col_a:
                submit_predict = st.form_submit_button("🔮 Predict Price", use_container_width=True, type="primary")
            with btn_col_b:
                submit_score   = st.form_submit_button("🎯 Score Investment", use_container_width=True)

        if submit_predict or submit_score:
            payload = {
                "community":             community,
                "property_type":         prop_type,
                "bedrooms":              float(bedrooms),
                "bathrooms":             float(bathrooms),
                "area_sqft":             float(area_sqft),
                "listing_price":         float(listing_price) if listing_price > 0 else None,
                "build_year":            int(build_year),
                "annual_rent":           float(annual_rent) if annual_rent > 0 else None,
                "dld_median_price":      float(dld_price) if dld_price > 0 else None,
                "location_growth_rate_pct": float(growth_rate),
                "ppsf_volatility":       float(volatility),
            }

            if submit_predict:
                st.info("🔮 Running ML inference model, please wait...")
                try:
                    st.session_state.prediction_result = predict(payload)
                    st.session_state.last_error        = None
                    st.session_state.submitted_growth  = payload["location_growth_rate_pct"]
                    st.rerun()
                except Exception as exc:
                    st.session_state.last_error = str(exc)

            if submit_score:
                st.info("🎯 Computing investment score, please wait...")
                try:
                    st.session_state.score_result = score(payload)
                    st.session_state.last_error   = None
                    st.session_state.submitted_growth  = payload["location_growth_rate_pct"]
                    st.rerun()
                except Exception as exc:
                    st.session_state.last_error = str(exc)

    # Results panel
    with col_result:
        if st.session_state.last_error:
            st.error(f"❌ Request failed: {st.session_state.last_error}")

        pred = st.session_state.prediction_result
        sc   = st.session_state.score_result

        if not pred and not sc:
            st.markdown("""
            <div style="height:100%;display:flex;flex-direction:column;align-items:center;
                        justify-content:center;padding:3rem 1rem;text-align:center;
                        border:1px dashed rgba(201,168,76,0.2);border-radius:16px;
                        background:#0D1B2A;min-height:400px">
                <div style="font-size:3rem;margin-bottom:1rem">🏙️</div>
                <div style="font-size:1rem;color:#94A3B8;font-weight:500">Fill in property details</div>
                <div style="font-size:0.8rem;color:#475569;margin-top:0.5rem">
                    Click Predict Price or Score Investment to see results
                </div>
            </div>
            """, unsafe_allow_html=True)

        if pred:
            price  = pred.get("predicted_price")
            ci_low = pred.get("confidence_interval_low")
            ci_hi  = pred.get("confidence_interval_high")
            ppsf   = pred.get("price_per_sqft")
            mname  = pred.get("model_name") or "ML Model"

            st.markdown(f"""
            <div class="price-prediction-box" style="margin-bottom: 1.5rem;">
                <div class="price-label">Predicted Market Price</div>
                <span class="predicted-price">AED {price:,.0f}</span>
                <div class="ci-range">
                    90% Confidence: AED {ci_low:,.0f} – AED {ci_hi:,.0f}
                </div>
                <div style="margin-top:1rem;display:flex;justify-content:center;gap:2rem">
                    <div>
                        <div style="font-size:0.65rem;color:#64748B;text-transform:uppercase;letter-spacing:0.06em">Price / sqft</div>
                        <div style="font-weight:600;color:#E2E8F0">AED {ppsf:,.0f}</div>
                    </div>
                    <div>
                        <div style="font-size:0.65rem;color:#64748B;text-transform:uppercase;letter-spacing:0.06em">Model</div>
                        <div style="font-weight:600;color:#E2E8F0">{mname}</div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            gr = st.session_state.get("submitted_growth", 5.0)
            st.markdown(f"""
            <div style="font-size: 0.85rem; font-weight: 600; color: #D4AF37; margin-bottom: 0.5rem; text-transform: uppercase; letter-spacing: 0.05em; margin-top: 1rem; text-align: center;">
                📈 5-Year Market Value Projection ({gr}% YoY)
            </div>
            """, unsafe_allow_html=True)
            
            # Build dataframe for chart
            years = ["Today", "Year 1", "Year 2", "Year 3", "Year 4", "Year 5"]
            values = [price]
            current = price
            for y in range(1, 6):
                current *= (1 + gr/100)
                values.append(current)
                
            chart_df = pd.DataFrame({
                "Year": years,
                "Market Value (AED)": values
            }).set_index("Year")
            
            # Render styled Plotly area chart
            fig = px.area(
                chart_df,
                x=chart_df.index,
                y="Market Value (AED)",
                markers=True,
                color_discrete_sequence=["#D4AF37"]
            )
            
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#94A3B8"),
                margin=dict(l=0, r=0, t=10, b=20),
                height=250,
                xaxis=dict(
                    showgrid=False,
                    zeroline=False,
                    title="",
                    tickfont=dict(color="#94A3B8")
                ),
                yaxis=dict(
                    showgrid=True,
                    gridcolor="rgba(255,255,255,0.05)",
                    zeroline=False,
                    title="",
                    range=[price * 0.95, current * 1.05],
                    tickfont=dict(color="#94A3B8")
                )
            )
            fig.update_traces(
                fillcolor="rgba(212, 175, 55, 0.1)",
                line=dict(color="#D4AF37", width=3)
            )
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

        if sc:
            breakdown = sc.get("investment_score_breakdown") or {}
            inv_score = breakdown.get("investment_score", 0)
            band      = breakdown.get("score_band", "—")

            # Emphasized Investment Verdict Badge
            band_colors = {
                "Strong Buy": ("rgba(0,212,170,0.15)", "#00D4AA"),
                "Consider":   ("rgba(212,175,55,0.15)", "#D4AF37"),
                "Cautious":   ("rgba(251,146,60,0.15)", "#FB923C"),
                "Avoid":      ("rgba(255,107,107,0.15)", "#FF6B6B")
            }
            bg_col, txt_col = band_colors.get(band, ("rgba(100,116,139,0.15)", "#94A3B8"))

            st.markdown(f"""
            <div style="text-align: center; margin-bottom: 1rem;">
                <div style="font-size: 0.75rem; color: #64748B; text-transform: uppercase; letter-spacing: 0.1em; margin-bottom: 8px;">Investment Verdict</div>
                <div style="display: inline-block; background: {bg_col}; color: {txt_col}; border: 1px solid {txt_col}; border-radius: 999px; padding: 8px 32px; font-size: 1.25rem; font-weight: 700; font-family: 'Space Grotesk', sans-serif;">
                    {band}
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Gauge chart
            st.plotly_chart(
                score_gauge_chart(inv_score, band),
                use_container_width=True,
                config={"displayModeBar": False},
            )
            # Dimension breakdown card
            st.markdown(score_display_card(inv_score, band, breakdown), unsafe_allow_html=True)

            # Financial metrics row
            ry  = breakdown.get("rental_yield_pct")
            roi = breakdown.get("roi_estimate_pct")
            if ry or roi:
                m1, m2 = st.columns(2)
                with m1:
                    st.metric("Gross Rental Yield", f"{ry:.2f}%" if ry else "—")
                with m2:
                    st.metric("Net ROI Estimate",   f"{roi:.2f}%" if roi else "—")



