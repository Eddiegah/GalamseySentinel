"""
app.py — GalamseySentinel Dashboard (Streamlit)
Satellite change detection · Mining classification · Severity prioritization
"""

import streamlit as st
import folium
from streamlit_folium import st_folium
import pandas as pd
import numpy as np
import json
import ee
from datetime import date, timedelta

from src.imagery import PRESET_REGIONS, fetch_image_pair
from src.change_detection import run_change_detection, DEFAULT_THRESHOLDS
from src.classification import classify_candidates, get_score_explanation
from src.severity import (
    compute_drinking_water_proximity_score,
    compute_protected_area_proximity_score,
    score_and_rank_sites,
    DEFAULT_SEVERITY_WEIGHTS,
    get_severity_explanation,
)
from src.trends import (
    record_analysis_run, save_detections,
    get_prior_records_for_region, get_regional_trend_summary,
    get_all_detections_for_map, get_public_aggregate_stats,
)

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="GalamseySentinel · Illegal Mining Detection",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
def inject_css():
    st.markdown("""
<style>
/* ── Google Fonts ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');

/* ── Root variables ── */
:root {
  --bg-primary:   #050c15;
  --bg-card:      #0a1628;
  --bg-card2:     #0d1f38;
  --accent-green: #00ff88;
  --accent-blue:  #0ea5e9;
  --accent-amber: #f59e0b;
  --accent-red:   #ef4444;
  --text-primary: #e2e8f0;
  --text-muted:   #64748b;
  --border:       rgba(14, 165, 233, 0.15);
  --glow-green:   0 0 20px rgba(0,255,136,0.3);
  --glow-blue:    0 0 20px rgba(14,165,233,0.3);
  --glow-red:     0 0 20px rgba(239,68,68,0.4);
  --glow-amber:   0 0 20px rgba(245,158,11,0.3);
}

/* ── App background ── */
.stApp {
  background: var(--bg-primary) !important;
  background-image:
    radial-gradient(ellipse at 20% 10%, rgba(14,165,233,0.04) 0%, transparent 50%),
    radial-gradient(ellipse at 80% 80%, rgba(0,255,136,0.03) 0%, transparent 50%) !important;
  font-family: 'Inter', sans-serif !important;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #060e1a 0%, #080f1e 100%) !important;
  border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] * { color: var(--text-primary) !important; }
[data-testid="stSidebar"] .stSelectbox > div > div,
[data-testid="stSidebar"] .stDateInput > div > div > input {
  background: var(--bg-card) !important;
  border: 1px solid var(--border) !important;
  color: var(--text-primary) !important;
  border-radius: 8px !important;
}

/* ── Primary button ── */
.stButton > button[kind="primary"] {
  background: linear-gradient(135deg, #0ea5e9, #00ff88) !important;
  color: #050c15 !important;
  font-weight: 700 !important;
  font-family: 'Space Grotesk', sans-serif !important;
  font-size: 0.95rem !important;
  letter-spacing: 0.05em !important;
  border: none !important;
  border-radius: 10px !important;
  padding: 0.6rem 1.5rem !important;
  box-shadow: 0 0 25px rgba(14,165,233,0.4) !important;
  transition: all 0.3s ease !important;
  width: 100% !important;
}
.stButton > button[kind="primary"]:hover {
  box-shadow: 0 0 40px rgba(0,255,136,0.5) !important;
  transform: translateY(-1px) !important;
}

/* ── Secondary buttons ── */
.stButton > button:not([kind="primary"]) {
  background: var(--bg-card) !important;
  color: var(--accent-blue) !important;
  border: 1px solid var(--border) !important;
  border-radius: 8px !important;
}

/* ── Metrics ── */
[data-testid="metric-container"] {
  background: var(--bg-card) !important;
  border: 1px solid var(--border) !important;
  border-radius: 14px !important;
  padding: 1.2rem 1rem !important;
  backdrop-filter: blur(10px) !important;
  transition: all 0.3s ease !important;
}
[data-testid="metric-container"]:hover {
  border-color: rgba(14,165,233,0.4) !important;
  box-shadow: var(--glow-blue) !important;
  transform: translateY(-2px) !important;
}
[data-testid="stMetricValue"] {
  color: var(--accent-green) !important;
  font-family: 'Space Grotesk', sans-serif !important;
  font-size: 2rem !important;
  font-weight: 700 !important;
}
[data-testid="stMetricLabel"] {
  color: var(--text-muted) !important;
  font-size: 0.78rem !important;
  letter-spacing: 0.08em !important;
  text-transform: uppercase !important;
}
[data-testid="stMetricDelta"] { color: var(--accent-blue) !important; }

/* ── Headings ── */
h1, h2, h3 {
  font-family: 'Space Grotesk', sans-serif !important;
  color: var(--text-primary) !important;
  letter-spacing: -0.02em !important;
}

/* ── Dataframe ── */
[data-testid="stDataFrame"] {
  background: var(--bg-card) !important;
  border: 1px solid var(--border) !important;
  border-radius: 12px !important;
  overflow: hidden !important;
}

/* ── Expanders ── */
[data-testid="stExpander"] {
  background: var(--bg-card) !important;
  border: 1px solid var(--border) !important;
  border-radius: 12px !important;
  margin-bottom: 0.5rem !important;
}
[data-testid="stExpander"]:hover {
  border-color: rgba(14,165,233,0.35) !important;
}
[data-testid="stExpander"] summary {
  color: var(--text-primary) !important;
  font-family: 'Space Grotesk', sans-serif !important;
}

/* ── Tabs ── */
[data-testid="stTabs"] button {
  color: var(--text-muted) !important;
  font-family: 'Inter', sans-serif !important;
  font-weight: 500 !important;
}
[data-testid="stTabs"] button[aria-selected="true"] {
  color: var(--accent-blue) !important;
  border-bottom-color: var(--accent-blue) !important;
}

/* ── Info / Warning / Error boxes ── */
[data-testid="stAlert"] {
  border-radius: 12px !important;
  border-left-width: 4px !important;
}

/* ── Sliders ── */
[data-testid="stSlider"] [role="slider"] {
  background: var(--accent-blue) !important;
  box-shadow: var(--glow-blue) !important;
}
[data-testid="stSlider"] [data-baseweb="slider"] > div:first-child {
  background: var(--bg-card2) !important;
}

/* ── Radio ── */
[data-testid="stRadio"] label { color: var(--text-primary) !important; }
[data-testid="stRadio"] [data-baseweb="radio"] span {
  border-color: var(--accent-blue) !important;
}

/* ── Spinner ── */
[data-testid="stSpinner"] { color: var(--accent-green) !important; }

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: var(--bg-primary); }
::-webkit-scrollbar-thumb { background: #1e3a5f; border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: var(--accent-blue); }
</style>
""", unsafe_allow_html=True)


# ── Component helpers ─────────────────────────────────────────────────────────
def hero_header():
    st.markdown("""
<div style="
  padding: 2.5rem 1rem 1.5rem;
  text-align: center;
  background: linear-gradient(135deg, rgba(14,165,233,0.06) 0%, rgba(0,255,136,0.04) 100%);
  border: 1px solid rgba(14,165,233,0.12);
  border-radius: 20px;
  margin-bottom: 2rem;
  position: relative;
  overflow: hidden;
">
  <div style="
    position: absolute; top: 0; left: 0; right: 0; height: 2px;
    background: linear-gradient(90deg, transparent, #0ea5e9, #00ff88, transparent);
  "></div>
  <div style="font-size: 3rem; margin-bottom: 0.3rem;">🛰️</div>
  <h1 style="
    font-family: 'Space Grotesk', sans-serif;
    font-size: 2.6rem;
    font-weight: 700;
    background: linear-gradient(135deg, #0ea5e9, #00ff88);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0 0 0.5rem;
    letter-spacing: -0.03em;
  ">GalamseySentinel</h1>
  <p style="
    color: #64748b;
    font-size: 1rem;
    font-weight: 400;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    margin: 0;
  ">Satellite Change Detection · Mining Classification · Severity Prioritization</p>
  <div style="
    display: flex;
    justify-content: center;
    gap: 1rem;
    margin-top: 1.2rem;
    flex-wrap: wrap;
  ">
    <span style="background:rgba(14,165,233,0.15);color:#0ea5e9;padding:0.3rem 0.9rem;border-radius:20px;font-size:0.78rem;font-weight:600;letter-spacing:0.06em;border:1px solid rgba(14,165,233,0.25);">SENTINEL-2 IMAGERY</span>
    <span style="background:rgba(0,255,136,0.12);color:#00ff88;padding:0.3rem 0.9rem;border-radius:20px;font-size:0.78rem;font-weight:600;letter-spacing:0.06em;border:1px solid rgba(0,255,136,0.2);">GOOGLE EARTH ENGINE</span>
    <span style="background:rgba(245,158,11,0.12);color:#f59e0b;padding:0.3rem 0.9rem;border-radius:20px;font-size:0.78rem;font-weight:600;letter-spacing:0.06em;border:1px solid rgba(245,158,11,0.2);">RESEARCH PROTOTYPE</span>
  </div>
</div>
""", unsafe_allow_html=True)


def severity_badge(level: str, score: float = None) -> str:
    cfg = {
        "CRITICAL": ("🔴", "#ef4444", "rgba(239,68,68,0.15)", "rgba(239,68,68,0.4)"),
        "HIGH":     ("🟠", "#f59e0b", "rgba(245,158,11,0.15)", "rgba(245,158,11,0.4)"),
        "MODERATE": ("🟡", "#eab308", "rgba(234,179,8,0.12)",  "rgba(234,179,8,0.3)"),
        "LOW":      ("🟢", "#22c55e", "rgba(34,197,94,0.12)",  "rgba(34,197,94,0.3)"),
    }
    icon, color, bg, border = cfg.get(level, ("⚪", "#64748b", "rgba(100,116,139,0.1)", "rgba(100,116,139,0.3)"))
    score_str = f" · {score:.2f}" if score is not None else ""
    return (
        f'<span style="background:{bg};color:{color};padding:0.25rem 0.7rem;'
        f'border-radius:20px;font-size:0.78rem;font-weight:700;'
        f'border:1px solid {border};letter-spacing:0.05em;">'
        f'{icon} {level}{score_str}</span>'
    )


def mining_class_badge(cls: str) -> str:
    cfg = {
        "high_likelihood":   ("⚠", "#ef4444", "rgba(239,68,68,0.15)"),
        "medium_likelihood": ("⚡", "#f59e0b", "rgba(245,158,11,0.12)"),
        "low_likelihood":    ("✓",  "#22c55e", "rgba(34,197,94,0.12)"),
    }
    icon, color, bg = cfg.get(cls, ("?", "#64748b", "rgba(100,116,139,0.1)"))
    label = cls.replace("_likelihood", "").replace("_", " ").upper()
    return (
        f'<span style="background:{bg};color:{color};padding:0.2rem 0.6rem;'
        f'border-radius:6px;font-size:0.72rem;font-weight:600;">'
        f'{icon} {label}</span>'
    )


def stat_card(title: str, value: str, subtitle: str = "", color: str = "#0ea5e9", icon: str = ""):
    return f"""
<div style="
  background: linear-gradient(135deg, #0a1628 0%, #0d1f38 100%);
  border: 1px solid rgba(14,165,233,0.15);
  border-radius: 16px;
  padding: 1.4rem 1.2rem;
  text-align: center;
  transition: all 0.3s ease;
  height: 100%;
">
  <div style="font-size: 1.5rem; margin-bottom: 0.3rem;">{icon}</div>
  <div style="color: {color}; font-family: 'Space Grotesk', sans-serif;
              font-size: 2.2rem; font-weight: 700; line-height: 1;">{value}</div>
  <div style="color: #94a3b8; font-size: 0.75rem; font-weight: 600;
              letter-spacing: 0.1em; text-transform: uppercase;
              margin-top: 0.4rem;">{title}</div>
  {f'<div style="color:#64748b;font-size:0.7rem;margin-top:0.3rem;">{subtitle}</div>' if subtitle else ''}
</div>"""


def section_header(title: str, subtitle: str = ""):
    st.markdown(f"""
<div style="margin: 2rem 0 1rem; padding-bottom: 0.75rem;
            border-bottom: 1px solid rgba(14,165,233,0.12);">
  <h2 style="font-family:'Space Grotesk',sans-serif; font-size:1.4rem;
             font-weight:600; color:#e2e8f0; margin:0 0 0.2rem;">{title}</h2>
  {f'<p style="color:#64748b;font-size:0.85rem;margin:0;">{subtitle}</p>' if subtitle else ''}
</div>
""", unsafe_allow_html=True)


# ── Earth Engine init ─────────────────────────────────────────────────────────
@st.cache_resource
def init_ee():
    try:
        if "gee_service_account" in st.secrets:
            sa = st.secrets["gee_service_account"]["service_account"]
            key = st.secrets["gee_service_account"]["private_key"]
            creds = ee.ServiceAccountCredentials(sa, key_data=key)
            ee.Initialize(creds)
        else:
            ee.Initialize(project='galamsey-sentinel-503406')
        return True
    except Exception as e:
        return str(e)


# ── Severity / class colour maps ──────────────────────────────────────────────
SEV_COLORS = {
    "CRITICAL": "#ef4444",
    "HIGH":     "#f59e0b",
    "MODERATE": "#eab308",
    "LOW":      "#22c55e",
}

# ── Sidebar ───────────────────────────────────────────────────────────────────
def render_sidebar():
    with st.sidebar:
        st.markdown("""
<div style="text-align:center; padding: 1rem 0 0.5rem;">
  <div style="font-size:2.5rem;">🛰️</div>
  <div style="font-family:'Space Grotesk',sans-serif; font-weight:700;
              font-size:1.3rem; color:#e2e8f0; letter-spacing:-0.02em;">
    GalamseySentinel
  </div>
  <div style="color:#0ea5e9; font-size:0.7rem; letter-spacing:0.15em;
              text-transform:uppercase; margin-top:0.2rem;">
    Mining Detection Platform
  </div>
</div>
<div style="height:1px; background:linear-gradient(90deg,transparent,#0ea5e9,transparent);
            margin: 0.8rem 0;"></div>
""", unsafe_allow_html=True)

        view = st.radio(
            "Dashboard view",
            ["🏛️  Institutional", "🌍  Public Aggregate"],
            help="Institutional: precise sites. Public: aggregate trends only."
        )

        st.markdown('<div style="height:1px;background:rgba(14,165,233,0.12);margin:0.8rem 0;"></div>', unsafe_allow_html=True)
        st.markdown('<div style="color:#94a3b8;font-size:0.72rem;font-weight:600;letter-spacing:0.1em;text-transform:uppercase;margin-bottom:0.6rem;">Analysis Region</div>', unsafe_allow_html=True)

        region_key = st.selectbox(
            "Region",
            options=list(PRESET_REGIONS.keys()),
            format_func=lambda k: PRESET_REGIONS[k]["name"],
            label_visibility="collapsed"
        )
        st.markdown(f'<div style="color:#64748b;font-size:0.75rem;margin-bottom:0.5rem;padding:0.4rem 0.6rem;background:rgba(14,165,233,0.06);border-radius:6px;">{PRESET_REGIONS[region_key]["description"]}</div>', unsafe_allow_html=True)

        st.markdown('<div style="height:1px;background:rgba(14,165,233,0.12);margin:0.8rem 0;"></div>', unsafe_allow_html=True)
        st.markdown('<div style="color:#94a3b8;font-size:0.72rem;font-weight:600;letter-spacing:0.1em;text-transform:uppercase;margin-bottom:0.6rem;">Time Periods</div>', unsafe_allow_html=True)

        today = date.today()
        c1, c2 = st.columns(2)
        with c1:
            st.caption("Baseline")
            baseline_start = st.date_input("B start", value=today - timedelta(days=455), label_visibility="collapsed")
            baseline_end   = st.date_input("B end",   value=today - timedelta(days=365), label_visibility="collapsed")
        with c2:
            st.caption("Current")
            current_start = st.date_input("C start", value=today - timedelta(days=90), label_visibility="collapsed")
            current_end   = st.date_input("C end",   value=today, label_visibility="collapsed")

        st.markdown('<div style="height:1px;background:rgba(14,165,233,0.12);margin:0.8rem 0;"></div>', unsafe_allow_html=True)
        st.markdown('<div style="color:#94a3b8;font-size:0.72rem;font-weight:600;letter-spacing:0.1em;text-transform:uppercase;margin-bottom:0.6rem;">Detection Thresholds</div>', unsafe_allow_html=True)

        ndvi_threshold = st.slider(
            "NDVI loss", min_value=-0.40, max_value=-0.05,
            value=DEFAULT_THRESHOLDS["ndvi_loss_threshold"], step=0.01,
            help="More negative = larger vegetation loss required"
        )
        ndti_threshold = st.slider(
            "Turbidity increase", min_value=0.02, max_value=0.25,
            value=DEFAULT_THRESHOLDS["ndti_increase_threshold"], step=0.01,
            help="Higher = larger turbidity increase required"
        )

        st.markdown("<div style='height:0.8rem'></div>", unsafe_allow_html=True)
        run_analysis = st.button("▶  Run Analysis", type="primary")

        st.markdown('<div style="height:1px;background:rgba(14,165,233,0.12);margin:0.8rem 0;"></div>', unsafe_allow_html=True)
        st.markdown('<div style="color:#334155;font-size:0.68rem;text-align:center;line-height:1.5;">Research prototype · Not an official government system<br><a href="https://github.com/Eddiegah/GalamseySentinel" style="color:#0ea5e9;">GitHub →</a></div>', unsafe_allow_html=True)

    return dict(
        view=view, region_key=region_key,
        baseline_start=str(baseline_start), baseline_end=str(baseline_end),
        current_start=str(current_start), current_end=str(current_end),
        ndvi_threshold=ndvi_threshold, ndti_threshold=ndti_threshold,
        run_analysis=run_analysis,
    )


# ── Core analysis pipeline ────────────────────────────────────────────────────
@st.cache_data(ttl=3600, show_spinner=False)
def run_full_analysis(region_key, baseline_start, baseline_end,
                      current_start, current_end, ndvi_threshold, ndti_threshold):
    try:
        baseline_img, current_img, geometry = fetch_image_pair(
            region_key=region_key,
            baseline_start=baseline_start, baseline_end=baseline_end,
            current_start=current_start, current_end=current_end,
        )
        candidates, ndvi_delta, ndti_delta = run_change_detection(
            baseline_img, current_img, geometry,
            ndvi_threshold=ndvi_threshold, ndti_threshold=ndti_threshold,
        )
        n_candidates = candidates.size().getInfo()
        if n_candidates == 0:
            return {"sites_df": pd.DataFrame(), "n_candidates": 0, "error": None,
                    "region_info": PRESET_REGIONS[region_key]}

        classified = classify_candidates(candidates, geometry)
        classified = classified.map(compute_drinking_water_proximity_score)
        classified = classified.map(compute_protected_area_proximity_score)

        features_info = classified.getInfo()
        site_dicts = []
        for feat in features_info.get('features', []):
            props = feat.get('properties', {})
            props['.geo'] = feat.get('geometry')
            props['system:index'] = feat.get('id', '')
            site_dicts.append(props)

        prior_records = get_prior_records_for_region(region_key, current_end)
        sites_df = score_and_rank_sites(site_dicts, prior_records_map=prior_records)

        ndvi_vis = ndvi_delta.visualize(min=-0.4, max=0.1,
            palette=['#7f0000','#d62728','#ff7f0e','#ffffcc','#41ab5d','#006d2c'])
        ndti_vis = ndti_delta.visualize(min=-0.1, max=0.3,
            palette=['#006d2c','#41ab5d','#ffffcc','#ff7f0e','#d62728'])

        return {
            "sites_df": sites_df,
            "n_candidates": n_candidates,
            "ndvi_tile_url": ndvi_vis.getMapId()['tile_fetcher'].url_format,
            "ndti_tile_url": ndti_vis.getMapId()['tile_fetcher'].url_format,
            "region_info": PRESET_REGIONS[region_key],
            "error": None,
        }
    except Exception as e:
        return {"sites_df": pd.DataFrame(), "error": str(e),
                "region_info": PRESET_REGIONS.get(region_key, {})}


# ── Map builders ──────────────────────────────────────────────────────────────
def build_institutional_map(sites_df, region_key, ndvi_tile_url=None, ndti_tile_url=None):
    bounds = PRESET_REGIONS[region_key]["bounds"]
    clat = (bounds[1] + bounds[3]) / 2
    clon = (bounds[0] + bounds[2]) / 2

    m = folium.Map(location=[clat, clon], zoom_start=11, tiles=None)
    folium.TileLayer(
        "https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png",
        name="Dark", attr="CartoDB", max_zoom=19
    ).add_to(m)
    folium.TileLayer(
        "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        name="Satellite", attr="Esri", max_zoom=19
    ).add_to(m)

    if ndvi_tile_url:
        folium.TileLayer(tiles=ndvi_tile_url, name="🌿 NDVI Change",
            attr="GEE/Sentinel-2", overlay=True, opacity=0.7).add_to(m)
    if ndti_tile_url:
        folium.TileLayer(tiles=ndti_tile_url, name="💧 Turbidity Change",
            attr="GEE/Sentinel-2", overlay=True, opacity=0.65).add_to(m)

    if not sites_df.empty:
        for _, row in sites_df.iterrows():
            lat, lon = row.get('centroid_lat'), row.get('centroid_lon')
            if pd.isna(lat) or pd.isna(lon):
                continue
            level = row.get('severity_level', 'LOW')
            color = SEV_COLORS.get(level, '#64748b')
            radius = max(9, min(28, (row.get('area_ha', 1) ** 0.5) * 5))
            water_m = row.get('drinking_water_dist_m') or 0
            popup_html = f"""
<div style="font-family:'Inter',sans-serif;background:#0a1628;color:#e2e8f0;
            padding:1rem;border-radius:10px;min-width:230px;
            border:1px solid {color}44;">
  <div style="font-weight:700;font-size:1rem;margin-bottom:0.5rem;">
    Site #{int(row.get('rank', 0))}
    <span style="background:{color}22;color:{color};padding:0.15rem 0.5rem;
                 border-radius:10px;font-size:0.72rem;margin-left:0.4rem;
                 border:1px solid {color}55;">{level}</span>
  </div>
  <table style="width:100%;font-size:0.8rem;border-collapse:collapse;">
    <tr><td style="color:#64748b;padding:2px 0;">Severity score</td>
        <td style="text-align:right;font-weight:600;color:{color};">{row.get('severity_score',0):.3f}</td></tr>
    <tr><td style="color:#64748b;padding:2px 0;">Area</td>
        <td style="text-align:right;">{row.get('area_ha',0):.2f} ha</td></tr>
    <tr><td style="color:#64748b;padding:2px 0;">Mining likelihood</td>
        <td style="text-align:right;">{row.get('mining_likelihood',0):.2f}</td></tr>
    <tr><td style="color:#64748b;padding:2px 0;">NDVI Δ</td>
        <td style="text-align:right;">{row.get('ndvi_delta',0):.3f}</td></tr>
    <tr><td style="color:#64748b;padding:2px 0;">Water distance</td>
        <td style="text-align:right;">{water_m/1000:.1f} km</td></tr>
    <tr><td style="color:#64748b;padding:2px 0;">Class</td>
        <td style="text-align:right;">{row.get('mining_class','?')}</td></tr>
  </table>
</div>"""
            folium.CircleMarker(
                location=[lat, lon], radius=radius,
                color=color, fill=True, fill_color=color, fill_opacity=0.75,
                weight=2,
                popup=folium.Popup(popup_html, max_width=270),
                tooltip=f"#{int(row.get('rank',0))} · {level} · {row.get('area_ha',0):.1f} ha"
            ).add_to(m)

    folium.LayerControl(collapsed=False).add_to(m)
    return m


def build_public_map(region_key):
    bounds = PRESET_REGIONS[region_key]["bounds"]
    clat = (bounds[1] + bounds[3]) / 2
    clon = (bounds[0] + bounds[2]) / 2
    m = folium.Map(location=[clat, clon], zoom_start=9, tiles=None)
    folium.TileLayer(
        "https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png",
        name="Dark", attr="CartoDB", max_zoom=19
    ).add_to(m)
    folium.Rectangle(
        bounds=[[bounds[1], bounds[0]], [bounds[3], bounds[2]]],
        color="#0ea5e9", fill=True, fill_color="#0ea5e9", fill_opacity=0.08,
        weight=2, dash_array="6 4",
        popup=f"Monitoring corridor: {PRESET_REGIONS[region_key]['name']}"
    ).add_to(m)
    folium.Marker(
        location=[clat, clon],
        icon=folium.DivIcon(html=f"""
          <div style="background:#0ea5e920;border:2px solid #0ea5e9;
                      border-radius:50%;width:60px;height:60px;
                      display:flex;align-items:center;justify-content:center;
                      font-size:1.5rem;">🛰️</div>"""),
        popup=PRESET_REGIONS[region_key]["name"]
    ).add_to(m)
    return m


# ── Institutional view ────────────────────────────────────────────────────────
def render_institutional_view(params):
    section_header("🏛️ Institutional Analysis View",
                   "Precise site locations · Severity ranking · Spectral classification")

    st.markdown("""
<div style="background:rgba(245,158,11,0.08);border:1px solid rgba(245,158,11,0.3);
            border-radius:12px;padding:0.8rem 1rem;margin-bottom:1.5rem;
            display:flex;align-items:center;gap:0.6rem;">
  <span style="font-size:1.1rem;">⚠️</span>
  <span style="color:#fbbf24;font-size:0.82rem;">
    <strong>Restricted view.</strong> Precise coordinates shown for authorised agency/NGO users only.
    Do not share raw site data publicly — see README for responsible-use guidance.
  </span>
</div>
""", unsafe_allow_html=True)

    if params["run_analysis"]:
        prog_container = st.empty()
        with prog_container:
            st.markdown("""
<div style="background:rgba(14,165,233,0.08);border:1px solid rgba(14,165,233,0.2);
            border-radius:14px;padding:1.5rem;text-align:center;">
  <div style="font-size:2rem;margin-bottom:0.5rem;">🛰️</div>
  <div style="color:#0ea5e9;font-family:'Space Grotesk',sans-serif;font-weight:600;font-size:1rem;">
    Querying Google Earth Engine…
  </div>
  <div style="color:#64748b;font-size:0.82rem;margin-top:0.3rem;">
    Fetching Sentinel-2 imagery · Running change detection · Classifying sites
  </div>
  <div style="color:#475569;font-size:0.75rem;margin-top:0.5rem;">This may take 1–3 minutes</div>
</div>""", unsafe_allow_html=True)

        result = run_full_analysis(
            params["region_key"], params["baseline_start"], params["baseline_end"],
            params["current_start"], params["current_end"],
            params["ndvi_threshold"], params["ndti_threshold"],
        )
        prog_container.empty()

        if result.get("error"):
            st.markdown(f"""
<div style="background:rgba(239,68,68,0.08);border:1px solid rgba(239,68,68,0.3);
            border-radius:12px;padding:1rem 1.2rem;">
  <div style="color:#ef4444;font-weight:600;margin-bottom:0.3rem;">Analysis Error</div>
  <code style="color:#fca5a5;font-size:0.82rem;">{result['error']}</code>
</div>""", unsafe_allow_html=True)
            return

        sites_df = result["sites_df"]
        if not sites_df.empty:
            run_id = record_analysis_run(
                region_key=params["region_key"],
                baseline_start=params["baseline_start"], baseline_end=params["baseline_end"],
                current_start=params["current_start"], current_end=params["current_end"],
                ndvi_threshold=params["ndvi_threshold"], ndti_threshold=params["ndti_threshold"],
                site_count=len(sites_df),
            )
            save_detections(run_id, sites_df, params["region_key"], params["current_end"])

        st.session_state["last_result"] = result
        st.session_state["last_params"] = params

    result = st.session_state.get("last_result")
    if result is None:
        st.markdown("""
<div style="text-align:center;padding:3rem 1rem;color:#334155;">
  <div style="font-size:3rem;margin-bottom:1rem;">🔍</div>
  <div style="font-family:'Space Grotesk',sans-serif;font-size:1.1rem;color:#64748b;">
    Configure parameters in the sidebar and click <strong style="color:#0ea5e9;">▶ Run Analysis</strong>
  </div>
  <div style="font-size:0.8rem;color:#334155;margin-top:0.5rem;">
    First run will take 1–3 minutes while GEE processes satellite imagery
  </div>
</div>""", unsafe_allow_html=True)
        hist = get_all_detections_for_map()
        if not hist.empty:
            section_header("📂 Previously Detected Sites")
            _render_map_and_table(hist, params["region_key"])
        return

    sites_df = result.get("sites_df", pd.DataFrame())
    n = result.get("n_candidates", 0)

    # ── Summary metrics ──
    critical = len(sites_df[sites_df['severity_level'] == 'CRITICAL']) if not sites_df.empty else 0
    high     = len(sites_df[sites_df['severity_level'] == 'HIGH'])     if not sites_df.empty else 0
    total_ha = round(sites_df['area_ha'].sum(), 1) if not sites_df.empty else 0

    c1, c2, c3, c4, c5 = st.columns(5)
    for col, title, val, icon, color, sub in [
        (c1, "Candidate Regions", str(n),             "🔎", "#0ea5e9", "change detected"),
        (c2, "Sites Classified",  str(len(sites_df)), "🗂️", "#0ea5e9", "after filtering"),
        (c3, "Critical Sites",    str(critical),       "🔴", "#ef4444", "immediate attention"),
        (c4, "High Severity",     str(high),           "🟠", "#f59e0b", "priority response"),
        (c5, "Total Area",        f"{total_ha} ha",    "📐", "#00ff88", "flagged this period"),
    ]:
        col.markdown(stat_card(title, val, sub, color, icon), unsafe_allow_html=True)

    st.markdown("<div style='height:1.5rem'></div>", unsafe_allow_html=True)

    if sites_df.empty:
        st.markdown("""
<div style="text-align:center;padding:2rem;background:rgba(34,197,94,0.08);
            border:1px solid rgba(34,197,94,0.2);border-radius:12px;">
  <div style="font-size:2rem;">✅</div>
  <div style="color:#22c55e;font-weight:600;margin-top:0.5rem;">
    No significant change regions detected for these settings
  </div>
</div>""", unsafe_allow_html=True)
        return

    _render_map_and_table(
        sites_df, params["region_key"],
        ndvi_tile_url=result.get("ndvi_tile_url"),
        ndti_tile_url=result.get("ndti_tile_url"),
    )
    _render_site_details(sites_df)
    _render_trend_chart(params["region_key"])


def _render_map_and_table(sites_df, region_key, ndvi_tile_url=None, ndti_tile_url=None):
    col_map, col_table = st.columns([3, 2], gap="medium")

    with col_map:
        section_header("🗺️ Site Map", "Click markers for site details · Toggle layers in top-right")
        m = build_institutional_map(sites_df, region_key, ndvi_tile_url, ndti_tile_url)
        st_folium(m, height=520, width=None, returned_objects=[])

    with col_table:
        section_header("📋 Ranked Sites", "Sorted by environmental severity")
        if 'severity_level' in sites_df.columns and 'rank' in sites_df.columns:
            for _, row in sites_df.head(15).iterrows():
                level = row.get('severity_level', 'LOW')
                color = SEV_COLORS.get(level, '#64748b')
                rank = int(row.get('rank', 0))
                area = row.get('area_ha', 0)
                score = row.get('severity_score', 0)
                likelihood = row.get('mining_likelihood', 0)
                cls = row.get('mining_class', 'unknown')

                st.markdown(f"""
<div style="background:linear-gradient(135deg,#0a1628,#0d1f38);
            border:1px solid {color}33;border-left:3px solid {color};
            border-radius:10px;padding:0.7rem 0.9rem;margin-bottom:0.4rem;
            display:flex;align-items:center;justify-content:space-between;">
  <div>
    <span style="color:#64748b;font-size:0.7rem;font-weight:600;">#{rank}</span>
    <span style="color:#e2e8f0;font-weight:600;font-size:0.85rem;margin-left:0.4rem;">
      {area:.2f} ha
    </span>
    <div style="margin-top:0.15rem;">
      {mining_class_badge(cls)}
    </div>
  </div>
  <div style="text-align:right;">
    {severity_badge(level, score)}
    <div style="color:#64748b;font-size:0.7rem;margin-top:0.2rem;">
      likelihood: {likelihood:.2f}
    </div>
  </div>
</div>""", unsafe_allow_html=True)


def _render_site_details(sites_df):
    section_header("🔬 Site Detail Breakdown", "Expand each site for classification and severity analysis")
    for _, row in sites_df.head(10).iterrows():
        level = row.get('severity_level', 'LOW')
        color = SEV_COLORS.get(level, '#64748b')
        rank = int(row.get('rank', 0))
        label = f"Site #{rank} · {level} · {row.get('area_ha',0):.2f} ha · {row.get('mining_class','?')}"

        with st.expander(label):
            c1, c2 = st.columns(2)
            with c1:
                st.markdown('<div style="color:#0ea5e9;font-size:0.78rem;font-weight:600;letter-spacing:0.08em;text-transform:uppercase;margin-bottom:0.5rem;">Severity Breakdown</div>', unsafe_allow_html=True)
                score_items = [
                    ("Drinking water risk", row.get('drinking_water_score', 0), "#ef4444"),
                    ("Activity trend",      row.get('expansion_score', 0),      "#f59e0b"),
                    ("Protected area risk", row.get('protected_area_score', 0), "#a78bfa"),
                ]
                for label_s, val, bar_color in score_items:
                    pct = int(val * 100)
                    st.markdown(f"""
<div style="margin-bottom:0.5rem;">
  <div style="display:flex;justify-content:space-between;
              color:#94a3b8;font-size:0.75rem;margin-bottom:0.2rem;">
    <span>{label_s}</span><span style="color:{bar_color};font-weight:600;">{val:.2f}</span>
  </div>
  <div style="background:#0d1f38;border-radius:4px;height:6px;overflow:hidden;">
    <div style="background:{bar_color};width:{pct}%;height:100%;border-radius:4px;
                box-shadow:0 0 8px {bar_color}66;transition:width 0.5s ease;"></div>
  </div>
</div>""", unsafe_allow_html=True)

                water_km = (row.get('drinking_water_dist_m') or 0) / 1000
                pa_km    = (row.get('protected_area_dist_m') or 0) / 1000
                st.markdown(f"""
<div style="background:#050c15;border-radius:8px;padding:0.6rem 0.8rem;margin-top:0.5rem;font-size:0.75rem;color:#64748b;">
  💧 Water: <strong style="color:#e2e8f0;">{water_km:.1f} km</strong> &nbsp;|&nbsp;
  🌿 Protected area: <strong style="color:#e2e8f0;">{pa_km:.1f} km</strong><br>
  {row.get('expansion_note','No trend data')}
</div>""", unsafe_allow_html=True)

            with c2:
                st.markdown('<div style="color:#00ff88;font-size:0.78rem;font-weight:600;letter-spacing:0.08em;text-transform:uppercase;margin-bottom:0.5rem;">Classification Signals</div>', unsafe_allow_html=True)
                class_items = [
                    ("Shape irregularity",   row.get('shape_irregularity_score', 0),  "#0ea5e9"),
                    ("Water proximity",      row.get('water_proximity_score', 0),     "#06b6d4"),
                    ("Spectral bare soil",   row.get('spectral_bare_soil_score', 0),  "#00ff88"),
                    ("Mining likelihood",    row.get('mining_likelihood', 0),         "#f59e0b"),
                ]
                for label_s, val, bar_color in class_items:
                    pct = int(val * 100)
                    st.markdown(f"""
<div style="margin-bottom:0.5rem;">
  <div style="display:flex;justify-content:space-between;
              color:#94a3b8;font-size:0.75rem;margin-bottom:0.2rem;">
    <span>{label_s}</span><span style="color:{bar_color};font-weight:600;">{val:.2f}</span>
  </div>
  <div style="background:#0d1f38;border-radius:4px;height:6px;overflow:hidden;">
    <div style="background:{bar_color};width:{pct}%;height:100%;border-radius:4px;
                box-shadow:0 0 8px {bar_color}55;"></div>
  </div>
</div>""", unsafe_allow_html=True)

                ndvi_d = row.get('ndvi_delta', 0) or 0
                ndti_d = row.get('ndti_delta', 0) or 0
                final  = row.get('severity_score', 0) or 0
                st.markdown(f"""
<div style="background:#050c15;border-radius:8px;padding:0.6rem 0.8rem;margin-top:0.5rem;font-size:0.75rem;color:#64748b;">
  🌿 NDVI Δ: <strong style="color:#e2e8f0;">{ndvi_d:.3f}</strong> &nbsp;|&nbsp;
  💧 NDTI Δ: <strong style="color:#e2e8f0;">{ndti_d:.3f}</strong><br>
  <span style="color:#f59e0b;font-weight:700;">Final severity: {final:.3f}</span> ·
  {severity_badge(row.get('severity_level','LOW'))}
</div>""", unsafe_allow_html=True)


def _render_trend_chart(region_key):
    section_header("📈 Historical Trend", "Activity over time for this corridor")
    trend_df = get_regional_trend_summary(region_key)
    if not trend_df.empty:
        tab1, tab2 = st.tabs(["🌍 Affected Area (ha)", "⚠️ Avg Severity Score"])
        with tab1:
            st.bar_chart(trend_df.set_index('detection_date')['total_area_ha'],
                         color="#0ea5e9", height=220)
        with tab2:
            st.line_chart(trend_df.set_index('detection_date')['avg_severity'],
                          color="#ef4444", height=220)
    else:
        st.markdown("""
<div style="text-align:center;padding:1.5rem;color:#334155;background:#0a1628;
            border:1px dashed #1e3a5f;border-radius:10px;">
  📊 Trend data appears after multiple analysis runs across different time periods
</div>""", unsafe_allow_html=True)


# ── Public view ───────────────────────────────────────────────────────────────
def render_public_view(params):
    section_header("🌍 Public Aggregate View",
                   "Regional trend statistics · No precise site coordinates")

    st.markdown("""
<div style="background:rgba(14,165,233,0.07);border:1px solid rgba(14,165,233,0.2);
            border-radius:12px;padding:0.8rem 1rem;margin-bottom:1.5rem;">
  <span style="color:#7dd3fc;font-size:0.82rem;">
    ℹ️ <strong>Designed for public transparency.</strong>
    Precise coordinates are omitted — this is intentional.
    See <em>About</em> below for the responsible-use rationale.
  </span>
</div>
""", unsafe_allow_html=True)

    col_map, col_stats = st.columns([3, 2], gap="medium")
    with col_map:
        section_header("Regional Overview")
        m = build_public_map(params["region_key"])
        st_folium(m, height=420, width=None, returned_objects=[])

    with col_stats:
        section_header("Current Quarter")
        today = pd.Timestamp.today()
        q_start = str(today - pd.Timedelta(days=90))[:10]
        stats = get_public_aggregate_stats(params["region_key"], q_start)
        if stats and stats.get('total_sites_flagged', 0) > 0:
            items = [
                ("Sites flagged (90 days)", stats.get('total_sites_flagged',0), "🔍", "#0ea5e9"),
                ("Estimated area (ha)",     stats.get('estimated_area_ha',0),    "📐", "#00ff88"),
                ("High/Critical sites",     stats.get('high_severity_count',0),  "⚠️", "#ef4444"),
                ("Avg severity score",      f"{stats.get('avg_severity',0):.2f}", "📊", "#f59e0b"),
            ]
            for title, val, icon, color in items:
                st.markdown(stat_card(title, str(val), "", color, icon), unsafe_allow_html=True)
                st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
        else:
            st.markdown("""
<div style="text-align:center;padding:2rem;color:#334155;">
  <div style="font-size:2rem;">📡</div>
  <div style="color:#475569;margin-top:0.5rem;font-size:0.85rem;">
    Run an analysis from the Institutional view to populate statistics
  </div>
</div>""", unsafe_allow_html=True)

    # Corridor summary table
    section_header("📊 All Corridors — Aggregate Summary")
    rows = []
    for rk, rv in PRESET_REGIONS.items():
        s = get_public_aggregate_stats(rk)
        if s and s.get('total_sites_flagged', 0) > 0:
            rows.append({
                "Corridor": rv["name"],
                "Sites Flagged": s.get('total_sites_flagged', 0),
                "Area (ha)": s.get('estimated_area_ha', 0),
                "High Severity": s.get('high_severity_count', 0),
                "Avg Severity": round(s.get('avg_severity', 0), 3),
            })
    if rows:
        df = pd.DataFrame(rows)
        st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        st.markdown('<div style="color:#334155;font-size:0.82rem;text-align:center;padding:1rem;">No cross-corridor data yet</div>', unsafe_allow_html=True)

    # Trend chart
    trend_df = get_regional_trend_summary(params["region_key"])
    if not trend_df.empty:
        section_header("📈 Activity Trend",
                       f"{PRESET_REGIONS[params['region_key']]['name']} — estimated hectares per detection period")
        st.bar_chart(trend_df.set_index('detection_date')['total_area_ha'],
                     color="#0ea5e9", height=200)


# ── About section ─────────────────────────────────────────────────────────────
def render_about():
    st.markdown("<div style='height:2rem'></div>", unsafe_allow_html=True)
    st.markdown('<div style="height:1px;background:linear-gradient(90deg,transparent,rgba(14,165,233,0.2),transparent);margin-bottom:1.5rem;"></div>', unsafe_allow_html=True)

    with st.expander("ℹ️  About GalamseySentinel — Read before use"):
        st.markdown("""
<div style="color:#94a3b8;line-height:1.7;font-size:0.88rem;">

<h3 style="color:#0ea5e9;font-family:'Space Grotesk',sans-serif;">Research Prototype — Not an official government system</h3>

<p>GalamseySentinel demonstrates a specific technical contribution:
<strong style="color:#e2e8f0;">satellite change detection + mining classification + severity prioritization</strong>
for illegal artisanal gold mining ("galamsey") monitoring in Ghana.</p>

<h4 style="color:#e2e8f0;">What it does</h4>
<ul>
  <li>Fetches Sentinel-2 imagery via Google Earth Engine for known mining corridors</li>
  <li>Detects vegetation loss (NDVI) and water turbidity increase (NDTI) as primary signals</li>
  <li>Classifies candidate changes by shape irregularity, water proximity, and spectral signature</li>
  <li>Ranks sites by environmental severity: water contamination risk, expansion rate, protected-area proximity</li>
</ul>

<h4 style="color:#e2e8f0;">Existing real systems — acknowledgement</h4>
<p>Real deployed monitoring already exists in Ghana:
<strong style="color:#e2e8f0;">Ghana Minerals Commission digital monitoring</strong>,
the <strong style="color:#e2e8f0;">National Mine Surveillance Centre (NMSC)</strong>,
and community/NGO satellite tools.
This prototype does not claim to replace those systems — it demonstrates a methodology
that could complement them with real labeled training data and government partnership.</p>

<h4 style="color:#e2e8f0;">Responsible use</h4>
<p>Given documented violence against anti-galamsey enforcement personnel in Ghana,
this tool intentionally separates the institutional view (precise coordinates) from
the public view (aggregate only). Precise site data should only be shared through
secure institutional channels. Do not broadcast coordinates publicly.</p>

<h4 style="color:#e2e8f0;">Data sources</h4>
<ul>
  <li>Sentinel-2 Surface Reflectance: ESA/Copernicus via Google Earth Engine</li>
  <li>JRC Global Surface Water: Pekel et al. (2016), Nature 540, 418–422</li>
  <li>WDPA Protected Areas: IUCN / UNEP-WCMC</li>
</ul>

<p style="color:#475569;">Classification is a probability indicator, not ground truth.
Human verification is required before any operational use.</p>

</div>
""", unsafe_allow_html=True)


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    inject_css()
    ee_status = init_ee()

    if ee_status is not True:
        st.markdown(f"""
<div style="background:rgba(239,68,68,0.08);border:1px solid rgba(239,68,68,0.3);
            border-radius:12px;padding:1rem 1.2rem;margin-bottom:1rem;">
  <div style="color:#ef4444;font-weight:600;margin-bottom:0.4rem;">
    ⚠️ Earth Engine not initialized
  </div>
  <code style="color:#fca5a5;font-size:0.8rem;">{ee_status}</code>
  <div style="color:#94a3b8;font-size:0.8rem;margin-top:0.5rem;">
    Run <code>earthengine authenticate</code> in your terminal,
    or configure a service account in <code>.streamlit/secrets.toml</code>.
  </div>
</div>""", unsafe_allow_html=True)

    hero_header()
    params = render_sidebar()

    if "Institutional" in params["view"]:
        render_institutional_view(params)
    else:
        render_public_view(params)

    render_about()


if __name__ == "__main__":
    main()
