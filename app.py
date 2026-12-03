"""Global Spillover, FX Treasury & External Balance Pressure Terminal.

Interactive Streamlit cockpit integrating:
- ``data/processed/daily_fx_treasury.parquet`` & ``monthly_emp_macro.parquet``
- ``src/fx_treasury_engine.py`` (EMP, CIP Forward/Hedging, GARCH(1,1) & HAC Spillover, Stress-Tester)
- ``src/policy_brief_gen.py`` (Automated Executive FX Treasury & External Balance Brief)
"""

from __future__ import annotations

import calendar
from pathlib import Path
import sys
from typing import Any, Dict

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.fx_treasury_engine import (  # noqa: E402
    analyze_emp_dynamics,
    compute_fx_hedging_analytics,
    estimate_spillover_models,
    load_processed_data,
    run_external_shock_simulation,
)
from src.policy_brief_gen import generate_executive_policy_brief  # noqa: E402

st.set_page_config(
    page_title="FX Treasury & External Pressure Terminal",
    page_icon="🌐",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def _clean_html(raw: str) -> str:
    """Strip leading indentation from every line so Streamlit never renders HTML as code blocks."""
    return "\n".join(line.strip() for line in raw.splitlines() if line.strip())


# ---------------------------------------------------------------------------
# Cached Data & Model Loaders
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def get_datasets() -> tuple[pd.DataFrame, pd.DataFrame]:
    return load_processed_data()


@st.cache_data(show_spinner=False)
def get_emp_analysis(_monthly_df: pd.DataFrame) -> Dict[str, Any]:
    return analyze_emp_dynamics(_monthly_df)


@st.cache_data(show_spinner="Estimating GARCH(1,1) & Newey-West Spillover Models...")
def get_spillover_models(
    _daily_df: pd.DataFrame, _monthly_df: pd.DataFrame
) -> Dict[str, Any]:
    return estimate_spillover_models(_daily_df, _monthly_df)


# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------
DEFAULTS = {
    "active_tab": "Overview",
    "regime_filter": "All Regimes",
    "selected_tenor": "3M",
    "notional_usd": 10_000_000.0,
    "position": "Long USD (Importer)",
    "basis_spread_bps": 15.0,
    "shock_dxy_pct": 3.0,
    "shock_ust10y_bps": 75.0,
    "shock_brent_pct": 15.0,
    "shock_vix_pts": 10.0,
    "bi_intervention_intensity": 50.0,
    "show_custom_shock": False,
    "reserve_alert_on": True,
    "hedge_active_on": True,
}
for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ---------------------------------------------------------------------------
# Custom CSS Injection — Soft-Rounded Bright Blue UI (Zero Sharp Corners)
# ---------------------------------------------------------------------------
CUSTOM_CSS = _clean_html("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Nunito:wght@600;700;800;900&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

:root {
    --bg-ice: #EAF4FF;
    --bg-ice-2: #DCEEFF;
    --surface-white: #FFFFFF;
    --surface-sky: #F4F9FF;
    --border-blue: #BFDBFE;
    --accent-azure: #2563EB;
    --accent-sky: #0EA5E9;
    --text-navy: #0F294A;
    --text-steel: #476589;
    --shadow-soft: 0 10px 30px rgba(37, 99, 235, 0.06);
}

html, body, [class*="css"], .stApp {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
    color: var(--text-navy) !important;
    background: linear-gradient(160deg, #EAF4FF 0%, #DCEEFF 100%) !important;
}

#MainMenu, footer, header[data-testid="stHeader"] {
    visibility: hidden;
    height: 0;
}

.block-container {
    padding-top: 1.5rem !important;
    padding-bottom: 2rem !important;
    padding-left: 2rem !important;
    padding-right: 2rem !important;
    max-width: 1440px !important;
}

/* 100% Rounded Corners across all Streamlit widgets */
div[data-testid="stVerticalBlockBorderWrapper"],
div[data-testid="stExpander"],
div[data-testid="stDataFrame"],
.stTextInput > div > div,
.stNumberInput > div > div,
.stSelectbox > div > div,
.stMultiSelect > div > div,
div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {
    border-radius: 24px !important;
    border-color: #BFDBFE !important;
}

/* Style bordered containers marked as cockpit / cards */
div[data-testid="stVerticalBlockBorderWrapper"]:has(.cockpit-panel-marker) {
    background: #F4F9FF !important;
    border: 1px solid #BFDBFE !important;
    border-radius: 32px !important;
    padding: 18px 20px !important;
    box-shadow: 0 10px 30px rgba(37, 99, 235, 0.06) !important;
}

div[data-testid="stVerticalBlockBorderWrapper"]:has(.nav-pill-marker) {
    background: #DCEEFF !important;
    border: 1px solid #BFDBFE !important;
    border-radius: 9999px !important;
    padding: 6px 10px !important;
    box-shadow: inset 0 2px 6px rgba(37, 99, 235, 0.06) !important;
}

div[data-testid="stVerticalBlockBorderWrapper"]:has(.tenor-card-marker) {
    background: #FFFFFF !important;
    border: 1px solid #BFDBFE !important;
    border-radius: 28px !important;
    padding: 18px 18px !important;
    min-height: 315px !important;
    box-shadow: 0 8px 24px rgba(37, 99, 235, 0.05) !important;
}

div[data-testid="stVerticalBlockBorderWrapper"]:has(.right-card-marker) {
    background: #FFFFFF !important;
    border: 1px solid #BFDBFE !important;
    border-radius: 28px !important;
    padding: 18px 20px !important;
    box-shadow: 0 10px 30px rgba(37, 99, 235, 0.06) !important;
    margin-bottom: 18px !important;
}

.stButton > button,
.stDownloadButton > button {
    border-radius: 9999px !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.83rem !important;
    padding: 0.48rem 0.9rem !important;
    border: 1px solid #BFDBFE !important;
    background-color: #FFFFFF !important;
    color: #0F294A !important;
    box-shadow: 0 4px 12px rgba(37, 99, 235, 0.05) !important;
    transition: all 0.2s ease !important;
    white-space: nowrap !important;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    border-color: #2563EB !important;
    color: #2563EB !important;
    transform: translateY(-1px);
    box-shadow: 0 6px 16px rgba(37, 99, 235, 0.12) !important;
}

.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #2563EB 0%, #0EA5E9 100%) !important;
    color: #FFFFFF !important;
    border: none !important;
    box-shadow: 0 6px 18px rgba(37, 99, 235, 0.28) !important;
}

.stButton > button[kind="primary"]:hover {
    color: #FFFFFF !important;
    opacity: 0.95;
}

/* Slider styling: thin bright blue line + round knob */
div[data-testid="stSlider"] > div > div > div > div {
    background-color: #2563EB !important;
    height: 5px !important;
    border-radius: 9999px !important;
}
div[data-testid="stSlider"] div[role="slider"] {
    background-color: #FFFFFF !important;
    border: 3px solid #2563EB !important;
    width: 18px !important;
    height: 18px !important;
    border-radius: 9999px !important;
    box-shadow: 0 2px 8px rgba(37, 99, 235, 0.35) !important;
}

div[data-testid="stToggle"] label span {
    font-weight: 600 !important;
    color: #476589 !important;
    font-size: 0.82rem !important;
}

.logo-emblem {
    display: inline-flex;
    align-items: center;
    gap: 10px;
    background: #FFFFFF;
    border: 1px solid #BFDBFE;
    border-radius: 9999px;
    padding: 6px 16px 6px 7px;
    box-shadow: var(--shadow-soft);
}

.logo-circle {
    width: 36px;
    height: 36px;
    border-radius: 9999px;
    background: linear-gradient(135deg, #2563EB 0%, #0EA5E9 100%);
    color: #FFFFFF;
    font-family: 'Nunito', sans-serif;
    font-weight: 900;
    font-size: 0.70rem;
    display: flex;
    align-items: center;
    justify-content: center;
}

.profile-pill {
    display: inline-flex;
    align-items: center;
    gap: 10px;
    background: #FFFFFF;
    border: 1px solid #BFDBFE;
    border-radius: 9999px;
    padding: 6px 14px 6px 7px;
    box-shadow: var(--shadow-soft);
    width: 100%;
}

.profile-avatar {
    width: 34px;
    height: 34px;
    border-radius: 9999px;
    background: linear-gradient(135deg, #0EA5E9 0%, #2563EB 100%);
    color: #FFFFFF;
    font-weight: 800;
    font-size: 0.78rem;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}

.hero-title {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-weight: 800;
    font-size: 2.0rem;
    line-height: 1.12;
    color: #0F294A;
    letter-spacing: -0.02em;
    margin: 0;
}

.hero-kpi-card {
    background: rgba(255, 255, 255, 0.82);
    border: 1px solid #BFDBFE;
    border-radius: 26px;
    padding: 14px 18px;
    box-shadow: var(--shadow-soft);
}

.kpi-label {
    font-size: 0.74rem;
    font-weight: 700;
    color: #476589;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-bottom: 2px;
}

.kpi-big-num {
    font-family: 'Nunito', sans-serif;
    font-weight: 800;
    font-size: 2.0rem;
    line-height: 1.05;
    color: #0F294A;
}

.kpi-sup {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 0.76rem;
    font-weight: 700;
    color: #2563EB;
    vertical-align: super;
    margin-left: 4px;
}

.kpi-delta {
    font-size: 0.77rem;
    font-weight: 600;
    color: #476589;
    margin-top: 4px;
}

.inner-card {
    background: #FFFFFF;
    border: 1px solid #BFDBFE;
    border-radius: 28px;
    padding: 20px;
    box-shadow: 0 8px 24px rgba(37, 99, 235, 0.05);
    min-height: 315px;
    box-sizing: border-box;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
}

.card-title-sm {
    font-size: 0.92rem;
    font-weight: 700;
    color: #0F294A;
    margin-bottom: 2px;
}

.card-sub-sm {
    font-size: 0.75rem;
    font-weight: 600;
    color: #476589;
}

.driver-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: #FFFFFF;
    border: 1px solid #BFDBFE;
    border-radius: 9999px;
    padding: 5px 12px;
    font-size: 0.75rem;
    font-weight: 700;
    color: #0F294A;
    margin-right: 6px;
    margin-bottom: 6px;
    box-shadow: 0 2px 8px rgba(37, 99, 235, 0.04);
}

.driver-dot {
    width: 8px;
    height: 8px;
    border-radius: 9999px;
    background: #0EA5E9;
    display: inline-block;
}

.footer-summary-box {
    background: #FFFFFF;
    border: 1px solid #BFDBFE;
    border-radius: 24px;
    padding: 14px 18px;
    margin-top: 14px;
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 12px;
}

.footer-cell {
    border-right: 1px solid #E0EEFF;
    padding-right: 10px;
}
.footer-cell:last-child {
    border-right: none;
}

.footer-val {
    font-family: 'Nunito', sans-serif;
    font-weight: 800;
    font-size: 1.2rem;
    color: #0F294A;
}

.icon-circle-blue {
    width: 44px;
    height: 44px;
    border-radius: 9999px;
    background: linear-gradient(135deg, #2563EB 0%, #0EA5E9 100%);
    color: #FFFFFF;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.15rem;
    font-weight: 700;
    flex-shrink: 0;
}

.section-card-white {
    background: #FFFFFF;
    border: 1px solid #BFDBFE;
    border-radius: 28px;
    padding: 22px 26px;
    box-shadow: var(--shadow-soft);
    margin-top: 12px;
}

.status-pill-active {
    display: inline-block;
    background: #DBEAFE;
    color: #1D4ED8;
    border-radius: 9999px;
    padding: 3px 11px;
    font-size: 0.72rem;
    font-weight: 700;
    white-space: nowrap;
}

.status-pill-warn {
    display: inline-block;
    background: #FEF3C7;
    color: #B45309;
    border-radius: 9999px;
    padding: 3px 11px;
    font-size: 0.72rem;
    font-weight: 700;
    white-space: nowrap;
}
</style>
""")
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# SVG Visual Helpers (Zero Leading Indentation via _clean_html)
# ---------------------------------------------------------------------------
def render_progress_ring_svg(pct: float) -> str:
    pct_clamped = max(0.0, min(100.0, pct))
    radius = 28
    circumference = 2 * np.pi * radius
    offset = circumference * (1.0 - pct_clamped / 100.0)
    return _clean_html(f"""
<div style="display:inline-flex; align-items:center; gap:10px; background:#FFFFFF; border:1px solid #BFDBFE; border-radius:9999px; padding:6px 14px 6px 8px; box-shadow:0 6px 18px rgba(37,99,235,0.07);">
<svg width="64" height="64" viewBox="0 0 68 68">
<circle cx="34" cy="34" r="{radius}" fill="none" stroke="#DCEEFF" stroke-width="7"/>
<circle cx="34" cy="34" r="{radius}" fill="none" stroke="url(#blueGrad)" stroke-width="7" stroke-linecap="round" stroke-dasharray="{circumference:.2f}" stroke-dashoffset="{offset:.2f}" transform="rotate(-90 34 34)"/>
<defs>
<linearGradient id="blueGrad" x1="0%" y1="0%" x2="100%" y2="100%">
<stop offset="0%" stop-color="#2563EB"/>
<stop offset="100%" stop-color="#0EA5E9"/>
</linearGradient>
</defs>
<text x="34" y="38" text-anchor="middle" font-family="Nunito, sans-serif" font-weight="800" font-size="14" fill="#0F294A">{pct_clamped:.0f}%</text>
</svg>
<div>
<div style="font-size:0.68rem; font-weight:700; color:#476589; text-transform:uppercase; letter-spacing:0.04em;">EMP Stress</div>
<div style="font-size:0.82rem; font-weight:800; color:#0F294A;">Percentile</div>
</div>
</div>
""")


def render_calendar_html(obs_date: pd.Timestamp) -> str:
    year, month, highlight_day = obs_date.year, obs_date.month, obs_date.day
    month_name = obs_date.strftime("%B %Y")
    cal = calendar.monthcalendar(year, month)
    days_hdr = "".join(
        f"<div style='font-size:0.68rem; font-weight:700; color:#476589; text-align:center;'>{d}</div>"
        for d in ["M", "T", "W", "T", "F", "S", "S"]
    )
    cells = []
    for week in cal[:5]:
        for d in week:
            if d == 0:
                cells.append("<div></div>")
            elif d == highlight_day:
                cells.append(
                    f"<div style='width:26px; height:26px; margin:auto; border-radius:9999px; background:#2563EB; color:#FFFFFF; font-weight:800; font-size:0.73rem; display:flex; align-items:center; justify-content:center; box-shadow:0 4px 10px rgba(37,99,235,0.35);'>{d}</div>"
                )
            else:
                cells.append(
                    f"<div style='width:26px; height:26px; margin:auto; border-radius:9999px; color:#0F294A; font-weight:600; font-size:0.73rem; display:flex; align-items:center; justify-content:center;'>{d}</div>"
                )
    grid_html = "".join(cells)
    return _clean_html(f"""
<div class="inner-card">
<div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;">
<div>
<div class="card-title-sm">Observation & RDG/FOMC</div>
<div class="card-sub-sm">{month_name}</div>
</div>
<span class="status-pill-active">Active</span>
</div>
<div>
<div style="display:grid; grid-template-columns:repeat(7, 1fr); gap:4px; margin-bottom:6px;">
{days_hdr}
</div>
<div style="display:grid; grid-template-columns:repeat(7, 1fr); gap:5px;">
{grid_html}
</div>
</div>
</div>
""")


def render_pill_bar_chart_html(fx_pct: float, res_pct: float, rate_pct: float) -> str:
    bars = [
        ("FX Spot", fx_pct, "#2563EB"),
        ("Reserves", res_pct, "#0EA5E9"),
        ("Spread", rate_pct, "#38BDF8"),
    ]
    cols_html = []
    for label, pct, color in bars:
        h = max(18.0, min(100.0, pct * 1.6))
        cols_html.append(
            f"<div style='display:flex; flex-direction:column; align-items:center; flex:1; min-width:0;'>"
            f"<div style='font-family:Nunito,sans-serif; font-size:0.80rem; font-weight:800; color:#0F294A; margin-bottom:6px;'>{pct:.1f}%</div>"
            f"<div style='width:30px; height:125px; background:#EAF4FF; border-radius:9999px; display:flex; align-items:flex-end; padding:4px; box-sizing:border-box;'>"
            f"<div style='width:100%; height:{h:.0f}%; background:{color}; border-radius:9999px; box-shadow:0 4px 12px rgba(37,99,235,0.22);'></div>"
            f"</div>"
            f"<div style='margin-top:8px; background:#F4F9FF; border:1px solid #BFDBFE; border-radius:9999px; padding:3px 9px; font-size:0.68rem; font-weight:700; color:#0F294A; white-space:nowrap;'>{label}</div>"
            f"</div>"
        )
    return _clean_html(f"""
<div class="inner-card">
<div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;">
<div>
<div class="card-title-sm">EMP Decomposition</div>
<div class="card-sub-sm">Stress Share (%)</div>
</div>
<span class="status-pill-active">Eichengreen</span>
</div>
<div style="display:flex; justify-content:space-around; align-items:flex-end; width:100%; padding-top:6px;">
{''.join(cols_html)}
</div>
</div>
""")


def style_plotly_fig(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Plus Jakarta Sans, sans-serif", color="#0F294A", size=12),
        margin=dict(l=16, r=16, t=36, b=16),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            bgcolor="rgba(255,255,255,0.75)",
            bordercolor="#BFDBFE",
            borderwidth=1,
        ),
        xaxis=dict(showgrid=False, zeroline=False, linecolor="#BFDBFE"),
        yaxis=dict(gridcolor="#E0EEFF", zeroline=False),
    )
    return fig


# ---------------------------------------------------------------------------
# Load Data & Core Analytics
# ---------------------------------------------------------------------------
daily_df, monthly_df = get_datasets()
emp_res = get_emp_analysis(monthly_df)
spill_res = get_spillover_models(daily_df, monthly_df)

garch_vol_dec = spill_res["garch_usdidr"]["latest_annual_vol_decimal"]
hedge_res = compute_fx_hedging_analytics(
    daily_df,
    notional_usd=float(st.session_state.notional_usd),
    position=str(st.session_state.position),
    tenor=str(st.session_state.selected_tenor),
    basis_spread_bps=float(st.session_state.basis_spread_bps),
    garch_vol_annual=garch_vol_dec,
)
shock_res = run_external_shock_simulation(
    daily_df,
    monthly_df,
    spillover_results=spill_res,
    shock_dxy_pct=float(st.session_state.shock_dxy_pct),
    shock_ust10y_bps=float(st.session_state.shock_ust10y_bps),
    shock_brent_pct=float(st.session_state.shock_brent_pct),
    shock_vix_pts=float(st.session_state.shock_vix_pts),
    bi_intervention_intensity=float(st.session_state.bi_intervention_intensity),
)
brief_md = generate_executive_policy_brief(emp_res, hedge_res, spill_res, shock_res)


# ---------------------------------------------------------------------------
# 1. Top Navigation Bar (Pill Bar — Vertically Aligned, Zero Empty Containers)
# ---------------------------------------------------------------------------
nav_left, nav_mid, nav_right = st.columns([1.6, 5.8, 2.6], gap="medium", vertical_alignment="center")

with nav_left:
    st.markdown(
        _clean_html("""
<div class="logo-emblem">
<div class="logo-circle">FX•EMP</div>
<div>
<div style="font-weight:800; font-size:0.86rem; color:#0F294A; line-height:1.1;">Terminal</div>
<div style="font-size:0.68rem; font-weight:600; color:#476589;">BI & Treasury</div>
</div>
</div>
"""),
        unsafe_allow_html=True,
    )

with nav_mid:
    with st.container(border=True):
        st.markdown('<span class="nav-pill-marker" style="display:none;"></span>', unsafe_allow_html=True)
        tabs = ["Overview", "EMP & Reserves", "FX Swap & CIP", "Spillover", "Policy Memo"]
        tab_widths = [1.0, 1.35, 1.35, 1.05, 1.15]
        t_cols = st.columns(tab_widths, gap="small", vertical_alignment="center")
        for idx, t_name in enumerate(tabs):
            with t_cols[idx]:
                is_active = st.session_state.active_tab == t_name
                if st.button(
                    t_name,
                    key=f"nav_{t_name}",
                    type="primary" if is_active else "secondary",
                    use_container_width=True,
                ):
                    st.session_state.active_tab = t_name
                    st.rerun()

with nav_right:
    p_col, s_col = st.columns([4.2, 1.0], gap="small", vertical_alignment="center")
    with p_col:
        st.markdown(
            _clean_html("""
<div class="profile-pill">
<div class="profile-avatar">RA</div>
<div>
<div style="font-weight:800; font-size:0.78rem; color:#0F294A; line-height:1.1;">Regan Alif A.</div>
<div style="font-size:0.67rem; font-weight:600; color:#476589;">FX & Macro Desk</div>
</div>
</div>
"""),
            unsafe_allow_html=True,
        )
    with s_col:
        if st.button("⚙", key="btn_settings", help="Toggle Stress-Test Scenario Controls", use_container_width=True):
            st.session_state.show_custom_shock = not st.session_state.show_custom_shock
            st.rerun()

st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# 2. Header Metrik Utama (Hero KPI Row)
# ---------------------------------------------------------------------------
valid_emp_series = monthly_df["emp_index"].dropna()
emp_latest = emp_res["latest_resilience"]["latest_emp"]
emp_percentile = float((valid_emp_series <= emp_latest).mean() * 100.0)

latest_d = daily_df.dropna(subset=["usdidr", "swap_pts_3m"]).iloc[-1]
prev_d = daily_df.dropna(subset=["usdidr", "swap_pts_3m"]).iloc[-2]
spot_now = float(latest_d["usdidr"])
spot_delta_pct = (spot_now / float(prev_d["usdidr"]) - 1.0) * 100.0

resil = emp_res["latest_resilience"]
swap_3m_row = hedge_res["forward_curve"].loc[hedge_res["forward_curve"]["tenor"] == "3M"].iloc[0]

hero_left, hero_k1, hero_k2, hero_k3 = st.columns([3.5, 2.15, 2.15, 2.2], gap="medium", vertical_alignment="center")

with hero_left:
    h_title_col, h_ring_col = st.columns([1.45, 1.0], gap="small", vertical_alignment="center")
    with h_title_col:
        st.markdown('<h1 class="hero-title">FX Treasury &<br/>External Pressure</h1>', unsafe_allow_html=True)
    with h_ring_col:
        st.markdown(render_progress_ring_svg(emp_percentile), unsafe_allow_html=True)

with hero_k1:
    st.markdown(
        _clean_html(f"""
<div class="hero-kpi-card">
<div class="kpi-label">Spot USD/IDR</div>
<div class="kpi-big-num">{spot_now:,.0f}<span class="kpi-sup">IDR</span></div>
<div class="kpi-delta">Daily: {spot_delta_pct:+.2f}% • {daily_df.index[-1].strftime('%d %b %Y')}</div>
</div>
"""),
        unsafe_allow_html=True,
    )

with hero_k2:
    st.markdown(
        _clean_html(f"""
<div class="hero-kpi-card">
<div class="kpi-label">FX Reserves</div>
<div class="kpi-big-num">{resil['fx_reserves_usd_bn']:.2f}<span class="kpi-sup">USD Bn</span></div>
<div class="kpi-delta">MoM: {resil['reserves_mom_usd_bn']:+.2f}B ({resil['reserves_mom_pct']:+.2f}%)</div>
</div>
"""),
        unsafe_allow_html=True,
    )

with hero_k3:
    st.markdown(
        _clean_html(f"""
<div class="hero-kpi-card">
<div class="kpi-label">3M Swap Points</div>
<div class="kpi-big-num">{swap_3m_row['swap_points']:+,.1f}<span class="kpi-sup">IDR</span></div>
<div class="kpi-delta">Implied Carry: {swap_3m_row['implied_carry_pct_pa']:.2f}% p.a.</div>
</div>
"""),
        unsafe_allow_html=True,
    )

st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# 3. Filter & Scenario Bar (Row of Pill Buttons)
# ---------------------------------------------------------------------------
f_cols = st.columns([1.25, 2.05, 1.4, 1.3, 1.4, 0.55, 1.15, 1.05], gap="small", vertical_alignment="center")
regime_options = [
    "All Regimes",
    "High Pressure / BI Intervention",
    "Reserve Defense",
    "Normal Regime",
    "2020–2026 Cycle",
]
for i, r_opt in enumerate(regime_options):
    with f_cols[i]:
        if st.button(
            r_opt,
            key=f"reg_{r_opt}",
            type="primary" if st.session_state.regime_filter == r_opt else "secondary",
            use_container_width=True,
        ):
            st.session_state.regime_filter = r_opt
            st.rerun()

with f_cols[5]:
    if st.button("＋", key="btn_add_shock", help="Custom Stress-Test Parameters", use_container_width=True):
        st.session_state.show_custom_shock = not st.session_state.show_custom_shock
        st.rerun()

with f_cols[6]:
    st.download_button(
        label="Export Brief",
        data=brief_md,
        file_name=f"FX_Treasury_Brief_{daily_df.index[-1].strftime('%Y%m%d')}.md",
        mime="text/markdown",
        use_container_width=True,
    )

with f_cols[7]:
    if st.button("Reset Shock", key="btn_reset_shock", use_container_width=True):
        st.session_state.shock_dxy_pct = 3.0
        st.session_state.shock_ust10y_bps = 75.0
        st.session_state.shock_brent_pct = 15.0
        st.session_state.shock_vix_pts = 10.0
        st.session_state.bi_intervention_intensity = 50.0
        st.rerun()

if st.session_state.show_custom_shock:
    with st.expander("Custom External Shock & Treasury Parameters", expanded=True):
        sc1, sc2, sc3, sc4, sc5 = st.columns(5)
        st.session_state.shock_dxy_pct = sc1.number_input("DXY Shock (%)", -10.0, 15.0, float(st.session_state.shock_dxy_pct), 0.5)
        st.session_state.shock_ust10y_bps = sc2.number_input("UST 10Y Shock (bps)", -150.0, 250.0, float(st.session_state.shock_ust10y_bps), 25.0)
        st.session_state.shock_brent_pct = sc3.number_input("Brent Shock (%)", -40.0, 60.0, float(st.session_state.shock_brent_pct), 5.0)
        st.session_state.shock_vix_pts = sc4.number_input("VIX Shock (pts)", -10.0, 40.0, float(st.session_state.shock_vix_pts), 2.5)
        st.session_state.basis_spread_bps = sc5.number_input("CIP Basis (bps)", -100.0, 200.0, float(st.session_state.basis_spread_bps), 5.0)


# ---------------------------------------------------------------------------
# Filter Helper for Monthly Data
# ---------------------------------------------------------------------------
filtered_monthly = monthly_df.dropna(subset=["emp_index"]).copy()
rf = st.session_state.regime_filter
if rf == "High Pressure / BI Intervention":
    filtered_monthly = filtered_monthly[filtered_monthly["regime_label"] == "High Pressure / BI Intervention"]
elif rf == "Reserve Defense":
    filtered_monthly = filtered_monthly[filtered_monthly["regime_label"] == "Reserve Defense (FX Stabilized)"]
elif rf == "Normal Regime":
    filtered_monthly = filtered_monthly[filtered_monthly["regime_label"] == "Normal"]
elif rf == "2020–2026 Cycle":
    filtered_monthly = filtered_monthly[filtered_monthly.index >= "2020-01-01"]

if filtered_monthly.empty:
    filtered_monthly = monthly_df.dropna(subset=["emp_index"]).copy()


# ---------------------------------------------------------------------------
# 4. Main Content Area by Active Pill Tab
# ---------------------------------------------------------------------------
active_tab = st.session_state.active_tab

if active_tab == "Overview":
    col_left, col_right = st.columns([68, 32], gap="large")

    with col_left:
        with st.container(border=True):
            st.markdown('<span class="cockpit-panel-marker" style="display:none;"></span>', unsafe_allow_html=True)

            # Control Strip: External Driver Badges + Interactive Shock Slider
            strip_l, strip_r = st.columns([1.35, 1.0], gap="medium", vertical_alignment="center")
            with strip_l:
                sofr_val = float(latest_d["sofr"]) if pd.notna(latest_d.get("sofr")) else float(latest_d["effr"])
                st.markdown(
                    _clean_html(f"""
<div>
<span class="driver-badge"><span class="driver-dot"></span>DXY {latest_d['dxy']:.2f}</span>
<span class="driver-badge"><span class="driver-dot"></span>UST 10Y {latest_d['ust_10y']:.2f}%</span>
<span class="driver-badge"><span class="driver-dot"></span>Brent ${latest_d['brent']:.1f}</span>
<span class="driver-badge"><span class="driver-dot"></span>VIX {latest_d['vix']:.1f}</span>
<span class="driver-badge"><span class="driver-dot"></span>SOFR {sofr_val:.2f}%</span>
<span class="driver-badge"><span class="driver-dot"></span>IndONIA {latest_d['indonia']:.2f}%</span>
</div>
"""),
                    unsafe_allow_html=True,
                )
            with strip_r:
                st.session_state.bi_intervention_intensity = st.slider(
                    "BI Intervention Intensity (%)",
                    min_value=0,
                    max_value=100,
                    value=int(st.session_state.bi_intervention_intensity),
                    step=5,
                    help="0% = Pure Float | 100% = Heavy Reserve & DNDF Defense",
                )

            st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)

            # Middle Row: 3 Parallel Rounded Cards (Equal Height 315px)
            c1, c2, c3 = st.columns(3, gap="medium")

            with c1:
                obs_dt = filtered_monthly.index[-1]
                st.markdown(render_calendar_html(obs_dt), unsafe_allow_html=True)

            with c2:
                with st.container(border=True):
                    st.markdown('<span class="tenor-card-marker" style="display:none;"></span>', unsafe_allow_html=True)
                    st.markdown(
                        _clean_html("""
<div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;">
<div>
<div class="card-title-sm">Tenor & Hedge</div>
<div class="card-sub-sm">CIP Forward Pricing</div>
</div>
<span class="status-pill-active">Desk</span>
</div>
"""),
                        unsafe_allow_html=True,
                    )
                    # Clean 2x2 grid of Tenor Pills so nothing overflows
                    r1_c1, r1_c2 = st.columns(2, gap="small")
                    r2_c1, r2_c2 = st.columns(2, gap="small")
                    tenor_slots = [("1M", r1_c1), ("3M", r1_c2), ("6M", r2_c1), ("12M", r2_c2)]
                    for tn, slot in tenor_slots:
                        with slot:
                            if st.button(
                                f"{tn} Tenor",
                                key=f"tn_{tn}",
                                type="primary" if st.session_state.selected_tenor == tn else "secondary",
                                use_container_width=True,
                            ):
                                st.session_state.selected_tenor = tn
                                st.rerun()

                    sim = hedge_res["simulation"]
                    st.markdown(
                        _clean_html(f"""
<div style="margin-top:12px; padding-top:10px; border-top:1px solid #E0EEFF;">
<div class="kpi-label">{sim['tenor']} Forward Rate</div>
<div class="kpi-big-num" style="font-size:1.68rem;">{sim['hedged_forward_rate']:,.2f}<span class="kpi-sup">IDR</span></div>
<div class="kpi-delta" style="margin-top:6px;">
Cost: <b>{sim['implied_carry_pct_pa']:.2f}% p.a.</b> • Pts: <b>{sim['swap_points']:+,.1f}</b>
</div>
</div>
"""),
                        unsafe_allow_html=True,
                    )

            with c3:
                shares = emp_res["stress_component_share_pct"]
                st.markdown(
                    render_pill_bar_chart_html(
                        shares["fx_depreciation"],
                        shares["reserve_change"],
                        shares["rate_differential"],
                    ),
                    unsafe_allow_html=True,
                )

            # Bottom Row: 4-Metric Footer Summary
            g_idr = spill_res["garch_usdidr"]
            st.markdown(
                _clean_html(f"""
<div class="footer-summary-box">
<div class="footer-cell">
<div class="kpi-label">Intervention Regime</div>
<div class="footer-val" style="font-size:1.0rem;">{resil['latest_regime']}</div>
</div>
<div class="footer-cell">
<div class="kpi-label">CIP Basis</div>
<div class="footer-val">{st.session_state.basis_spread_bps:+.0f} bps</div>
</div>
<div class="footer-cell">
<div class="kpi-label">Breakeven Spot</div>
<div class="footer-val">Rp {sim['breakeven_spot']:,.0f}</div>
</div>
<div class="footer-cell">
<div class="kpi-label">GARCH Vol (Ann.)</div>
<div class="footer-val">{g_idr['latest_annual_vol_pct']:.2f}%</div>
</div>
</div>
"""),
                unsafe_allow_html=True,
            )

    with col_right:
        # Top Right Card: BI External Buffer & Intervention Monitor
        sh_proj = shock_res["projections"]
        alert_badge = (
            '<span class="status-pill-warn">Alert Active</span>'
            if st.session_state.reserve_alert_on
            else '<span class="status-pill-active">Muted</span>'
        )
        with st.container(border=True):
            st.markdown('<span class="right-card-marker" style="display:none;"></span>', unsafe_allow_html=True)
            st.markdown(
                _clean_html(f"""
<div style="display:flex; justify-content:space-between; align-items:flex-start;">
<div style="display:flex; gap:12px; align-items:center;">
<div class="icon-circle-blue">🛡️</div>
<div>
<div class="card-title-sm">BI External Buffer</div>
<div class="card-sub-sm">Monthly • BI Reserves</div>
</div>
</div>
{alert_badge}
</div>
<div style="margin-top:16px; margin-bottom:10px;">
<div class="kpi-label">Stress-Test Reserve Drain</div>
<div class="kpi-big-num" style="font-size:1.95rem;">-{sh_proj['reserve_drain_usd_bn']:.2f}<span class="kpi-sup">USD Bn</span></div>
<div class="kpi-delta">
Projected Spot: <b>Rp {sh_proj['projected_spot_usdidr']:,.0f}</b> ({sh_proj['projected_fx_pct']:+.2f}%)<br/>
Projected EMP: <b>{sh_proj['projected_emp_index']:+.2f}</b> | Implied Hike: <b>+{sh_proj['implied_rate_hike_bps']:.0f} bps</b>
</div>
</div>
"""),
                unsafe_allow_html=True,
            )
            _, tog_col1 = st.columns([1.2, 1.0])
            with tog_col1:
                st.session_state.reserve_alert_on = st.toggle(
                    "Reserve Alert", value=bool(st.session_state.reserve_alert_on), key="tog_res_alert"
                )

        # Bottom Right Card: Corporate FX Hedge & Spillover Alert
        unhedged_p95 = sim["unhedged_distribution"]["P95"]["cashflow_idr"]
        hedged_cf = sim["hedged_cashflow_idr"]
        var_saved_bn = (unhedged_p95 - hedged_cf) / 1e9
        hedge_badge = (
            '<span class="status-pill-active">Hedge On</span>'
            if st.session_state.hedge_active_on
            else '<span class="status-pill-warn">Unhedged</span>'
        )
        with st.container(border=True):
            st.markdown('<span class="right-card-marker" style="display:none;"></span>', unsafe_allow_html=True)
            st.markdown(
                _clean_html(f"""
<div style="display:flex; justify-content:space-between; align-items:flex-start;">
<div style="display:flex; gap:12px; align-items:center;">
<div class="icon-circle-blue">💱</div>
<div>
<div class="card-title-sm">Corporate FX Hedge</div>
<div class="card-sub-sm">{sim['tenor']} Forward • CIP Engine</div>
</div>
</div>
{hedge_badge}
</div>
<div style="margin-top:16px; margin-bottom:10px;">
<div class="kpi-label">P95 Tail Risk Mitigated (USD 10M)</div>
<div class="kpi-big-num" style="font-size:1.95rem;">{var_saved_bn:,.2f}<span class="kpi-sup">IDR Bn</span></div>
<div class="kpi-delta">
Locked Cashflow: <b>Rp {hedged_cf/1e9:,.2f} Bn</b><br/>
Swap Cost: <b>Rp {sim['hedge_swap_cost_idr']/1e6:,.1f} Mn</b> ({sim['vol_source']})
</div>
</div>
"""),
                unsafe_allow_html=True,
            )
            _, tog_col2 = st.columns([1.2, 1.0])
            with tog_col2:
                st.session_state.hedge_active_on = st.toggle(
                    "Active Hedge", value=bool(st.session_state.hedge_active_on), key="tog_hedge"
                )


# ---------------------------------------------------------------------------
# Tab 2: EMP & Reserves Deep-Dive
# ---------------------------------------------------------------------------
elif active_tab == "EMP & Reserves":
    st.markdown('<div class="section-card-white">', unsafe_allow_html=True)
    st.subheader("External Balance Pressure: USD/IDR vs FX Reserves")

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Scatter(
            x=filtered_monthly.index,
            y=filtered_monthly["usdidr"],
            name="USD/IDR Spot",
            line=dict(color="#2563EB", width=2.8),
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=filtered_monthly.index,
            y=filtered_monthly["fx_reserves"],
            name="FX Reserves (USD Bn)",
            line=dict(color="#0EA5E9", width=2.5, dash="dot"),
        ),
        secondary_y=True,
    )

    stress_months = filtered_monthly[filtered_monthly["bi_intervention_regime"] == True]
    for dt in stress_months.index:
        fig.add_vrect(
            x0=dt - pd.Timedelta(days=15),
            x1=dt + pd.Timedelta(days=15),
            fillcolor="rgba(37, 99, 235, 0.10)",
            line_width=0,
        )

    fig.update_yaxes(title_text="USD/IDR", secondary_y=False)
    fig.update_yaxes(title_text="FX Reserves (USD Bn)", secondary_y=True)
    st.plotly_chart(style_plotly_fig(fig, height=400), use_container_width=True)

    st.subheader("Top-5 Historical External Stress Episodes")
    top5_df = pd.DataFrame(emp_res["top5_episodes"])
    st.dataframe(top5_df, use_container_width=True, hide_index=True)
    st.markdown("</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Tab 3: FX Swap & CIP Desk
# ---------------------------------------------------------------------------
elif active_tab == "FX Swap & CIP":
    st.markdown('<div class="section-card-white">', unsafe_allow_html=True)
    st.subheader("Corporate FX Treasury & CIP Forward Curve Simulator")

    in1, in2, in3, in4 = st.columns(4)
    st.session_state.notional_usd = in1.number_input(
        "Notional Exposure (USD)", 100_000.0, 500_000_000.0, float(st.session_state.notional_usd), 1_000_000.0
    )
    st.session_state.position = in2.selectbox(
        "Corporate Position",
        ["Long USD (Importer)", "Short USD (Exporter)"],
        index=0 if "Importer" in st.session_state.position else 1,
    )
    st.session_state.selected_tenor = in3.selectbox(
        "Hedge Tenor",
        ["1M", "3M", "6M", "12M"],
        index=["1M", "3M", "6M", "12M"].index(st.session_state.selected_tenor),
    )
    st.session_state.basis_spread_bps = in4.number_input(
        "Cross-Currency Basis (bps)", -100.0, 200.0, float(st.session_state.basis_spread_bps), 5.0
    )

    fwd_curve = hedge_res["forward_curve"]
    c_left, c_right = st.columns([1.2, 1.0], gap="large")
    with c_left:
        fig_cip = make_subplots(specs=[[{"secondary_y": True}]])
        fig_cip.add_trace(
            go.Bar(
                x=fwd_curve["tenor"],
                y=fwd_curve["swap_points"],
                name="Swap Points (IDR)",
                marker_color="#2563EB",
                marker_line_width=0,
            ),
            secondary_y=False,
        )
        fig_cip.add_trace(
            go.Scatter(
                x=fwd_curve["tenor"],
                y=fwd_curve["implied_carry_pct_pa"],
                name="Implied Carry (% p.a.)",
                line=dict(color="#0EA5E9", width=3),
                mode="lines+markers",
            ),
            secondary_y=True,
        )
        st.plotly_chart(style_plotly_fig(fig_cip, height=340), use_container_width=True)

    with c_right:
        sim = hedge_res["simulation"]
        st.markdown(
            _clean_html(f"""
<div style="background:#F4F9FF; border:1px solid #BFDBFE; border-radius:24px; padding:20px;">
<div class="kpi-label">Locked Forward ({sim['tenor']})</div>
<div class="kpi-big-num">Rp {sim['hedged_forward_rate']:,.2f}</div>
<p style="color:#476589; font-size:0.86rem; margin-top:8px;">
<b>Breakeven Condition:</b> {sim['breakeven_condition']}<br/>
<b>Swap Cost:</b> Rp {sim['hedge_swap_cost_idr']:,.0f} ({sim['implied_carry_pct_pa']:.2f}% p.a.)<br/>
<b>Unhedged P5 – P95 Range:</b> Rp {sim['unhedged_distribution']['P5']['projected_spot']:,.2f} – Rp {sim['unhedged_distribution']['P95']['projected_spot']:,.2f}
</p>
</div>
"""),
            unsafe_allow_html=True,
        )
        st.dataframe(fwd_curve.round(2), use_container_width=True, hide_index=True)

    st.markdown("</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Tab 4: Global Spillover & GARCH(1,1)
# ---------------------------------------------------------------------------
elif active_tab == "Spillover":
    st.markdown('<div class="section-card-white">', unsafe_allow_html=True)
    st.subheader("GARCH(1,1) Conditional Volatility & Newey-West Spillover")

    g_idr_s = spill_res["garch_usdidr"]["conditional_vol_annual_series"]
    g_dxy_s = spill_res["garch_dxy"]["conditional_vol_annual_series"]

    fig_g = go.Figure()
    fig_g.add_trace(
        go.Scatter(x=g_idr_s.index, y=g_idr_s.values, name="USD/IDR GARCH(1,1) Vol (% p.a.)", line=dict(color="#2563EB", width=2.2))
    )
    fig_g.add_trace(
        go.Scatter(x=g_dxy_s.index, y=g_dxy_s.values, name="DXY GARCH(1,1) Vol (% p.a.)", line=dict(color="#38BDF8", width=2.0))
    )
    st.plotly_chart(style_plotly_fig(fig_g, height=360), use_container_width=True)

    col_hac1, col_hac2 = st.columns(2, gap="large")
    with col_hac1:
        st.markdown("**Daily FX Spillover Regression (`ret_usdidr %`, Newey-West HAC)**")
        st.dataframe(spill_res["daily_fx_spillover"]["table"].round(4), use_container_width=True, hide_index=True)
    with col_hac2:
        st.markdown("**Monthly EMP Spillover Regression (`emp_index`, Newey-West HAC)**")
        st.dataframe(spill_res["monthly_emp_spillover"]["table"].round(4), use_container_width=True, hide_index=True)

    st.markdown("</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Tab 5: Policy Memo
# ---------------------------------------------------------------------------
elif active_tab == "Policy Memo":
    st.markdown('<div class="section-card-white">', unsafe_allow_html=True)
    m_head, m_btn = st.columns([4, 1])
    with m_head:
        st.subheader("Executive FX Treasury & External Balance Brief")
    with m_btn:
        st.download_button(
            label="Download .MD",
            data=brief_md,
            file_name=f"FX_Treasury_Brief_{daily_df.index[-1].strftime('%Y%m%d')}.md",
            mime="text/markdown",
            use_container_width=True,
        )
    st.markdown(brief_md)
    st.markdown("</div>", unsafe_allow_html=True)
