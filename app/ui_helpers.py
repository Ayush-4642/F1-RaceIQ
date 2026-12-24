"""Shared F1 Broadcast Glassmorphic UI Design System, Background Loader & Data Helpers."""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import pandas as pd
import plotly.io as pio
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
PROCESSED = ROOT / "data" / "processed"
ML_READY = ROOT / "data" / "ml_ready"
REPORTS = ROOT / "reports"
DIAG = REPORTS / "model_diagnostics"
SRC = ROOT / "src"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

F1_RED = "#E10600"
PAPAYA = "#FF8000"
MERC_TEAL = "#27F4D2"
RB_BLUE = "#3671C6"
ASTON_GREEN = "#229971"
GOLD = "#FFD700"
SILVER = "#C9D1D9"
BRONZE = "#CD7F32"

COMPOUND_COLORS = {
    "SOFT": "#FF2E2E",
    "MEDIUM": "#FFD400",
    "HARD": "#F0F6FC",
    "INTERMEDIATE": "#39B54A",
    "WET": "#2F81F7",
    "SUPERSOFT": "#FF5C8D",
    "ULTRASOFT": "#B24BF3",
    "HYPERSOFT": "#FFB6C1",
    "UNKNOWN": "#8B949E",
}

TEAM_COLORS = {
    "Red Bull": "#3671C6",
    "Red Bull Racing": "#3671C6",
    "Ferrari": "#E8002D",
    "Mercedes": "#27F4D2",
    "McLaren": "#FF8000",
    "Aston Martin": "#229971",
    "Alpine": "#FF87BC",
    "Alpine F1 Team": "#FF87BC",
    "Williams": "#64C4FF",
    "RB": "#6692FF",
    "RB F1 Team": "#6692FF",
    "AlphaTauri": "#5E8FAA",
    "Haas F1 Team": "#B6BABD",
    "Sauber": "#52E252",
    "Alfa Romeo": "#C92D4B",
    "Racing Point": "#F596C8",
    "Renault": "#FFF500",
    "Force India": "#F596C8",
    "Lotus F1": "#FFB800",
    "Brawn": "#B8F500",
    "Toro Rosso": "#469BFF",
    "Racing Bulls": "#6692FF",
    "Audi": "#E10600",
    "Cadillac": "#E6EDF3",
}

pio.templates.default = "plotly_dark"


def get_team_color(name: str | None) -> str:
    if not name:
        return F1_RED
    for key, color in TEAM_COLORS.items():
        if key.lower() in str(name).lower():
            return color
    return "#FF5A36"


@st.cache_data(show_spinner=False)
def _load_bg_base64(filename: str) -> str:
    p = ASSETS / filename
    if not p.exists():
        # Fallback if a generated file was saved with a slightly different extension
        stem = p.stem
        for ext in (".png", ".jpg", ".jpeg", ".webp"):
            alt = ASSETS / f"{stem}{ext}"
            if alt.exists():
                p = alt
                break
    if not p.exists():
        return ""
    mime = "image/jpeg" if p.suffix.lower() in (".jpg", ".jpeg") else "image/png"
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def inject_theme(bg_image: str | None = "bg_home.png", overlay_alpha: float = 0.76) -> None:
    """Apply F1 broadcast glassmorphic CSS and page-specific atmospheric background."""
    bg_url = _load_bg_base64(bg_image) if bg_image else ""
    if bg_url:
        bg_css = f"""
        .stApp {{
            background:
                radial-gradient(ellipse at top right, rgba(225, 6, 0, 0.16), transparent 52%),
                radial-gradient(ellipse at bottom left, rgba(54, 113, 198, 0.12), transparent 50%),
                linear-gradient(180deg, rgba(6, 8, 13, {overlay_alpha:.2f}) 0%, rgba(8, 10, 16, {min(overlay_alpha + 0.08, 0.90):.2f}) 100%),
                url("{bg_url}") center center / cover no-repeat fixed !important;
        }}
        """
    else:
        bg_css = """
        .stApp {
            background:
                radial-gradient(ellipse at top right, rgba(225, 6, 0, 0.22), transparent 52%),
                linear-gradient(180deg, #07090e 0%, #0d1118 100%) !important;
        }
        """

    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Orbitron:wght@600;700;800&family=Rajdhani:wght@600;700&display=swap');

        {bg_css}

        html, body, [class*="css"] {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }}
        .main .block-container {{
            padding-top: 1.4rem;
            padding-bottom: 3rem;
            max-width: 1360px;
        }}
        header[data-testid="stHeader"] {{
            background: transparent !important;
        }}
        div[data-testid="stSidebar"] {{
            background: linear-gradient(180deg, rgba(8, 10, 16, 0.92) 0%, rgba(16, 8, 12, 0.90) 100%) !important;
            backdrop-filter: blur(18px);
            -webkit-backdrop-filter: blur(18px);
            border-right: 1px solid rgba(225, 6, 0, 0.35);
        }}
        div[data-testid="stSidebarNav"] a {{
            border-radius: 8px;
            margin: 2px 8px;
            font-family: 'Rajdhani', sans-serif;
            font-size: 1.02rem;
            letter-spacing: 0.03em;
            transition: all 0.2s ease;
        }}
        div[data-testid="stSidebarNav"] a:hover {{
            background: rgba(225, 6, 0, 0.16) !important;
        }}

        /* HERO BANNER */
        .f1-hero {{
            position: relative;
            background: linear-gradient(115deg, rgba(22, 6, 10, 0.84) 0%, rgba(14, 18, 28, 0.78) 55%, rgba(10, 14, 24, 0.72) 100%);
            backdrop-filter: blur(16px);
            -webkit-backdrop-filter: blur(16px);
            border: 1px solid rgba(255, 255, 255, 0.14);
            border-left: 6px solid {F1_RED};
            border-radius: 16px;
            padding: 1.55rem 2rem;
            margin-bottom: 1.25rem;
            box-shadow: 0 18px 42px rgba(0, 0, 0, 0.45), inset 0 1px 0 rgba(255,255,255,0.08);
            overflow: hidden;
        }}
        .f1-hero::after {{
            content: "";
            position: absolute;
            top: 0;
            right: -30px;
            width: 240px;
            height: 100%;
            background: repeating-linear-gradient(-35deg, rgba(225, 6, 0, 0.16), rgba(225, 6, 0, 0.16) 10px, transparent 10px, transparent 22px);
            pointer-events: none;
        }}
        .f1-badge {{
            display: inline-block;
            background: rgba(225, 6, 0, 0.22);
            border: 1px solid rgba(225, 6, 0, 0.65);
            color: #ff6b66;
            font-family: 'Rajdhani', sans-serif;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.14em;
            text-transform: uppercase;
            padding: 3px 10px;
            border-radius: 999px;
            margin-bottom: 0.5rem;
        }}
        .f1-hero h1 {{
            font-family: 'Orbitron', 'Rajdhani', sans-serif;
            margin: 0;
            font-size: 2.05rem;
            font-weight: 800;
            letter-spacing: 0.04em;
            color: #ffffff;
            text-transform: uppercase;
            text-shadow: 0 2px 18px rgba(225, 6, 0, 0.35);
        }}
        .f1-hero p {{
            margin: 0.45rem 0 0 0;
            color: #d0d7de;
            font-size: 1.0rem;
            max-width: 900px;
        }}

        /* SIMPLE "BABY-WAY" GUIDE BANNER */
        .f1-guide {{
            background: linear-gradient(120deg, rgba(16, 22, 34, 0.80), rgba(24, 14, 20, 0.78));
            backdrop-filter: blur(14px);
            border: 1px solid rgba(255, 255, 255, 0.12);
            border-left: 4px solid #27F4D2;
            border-radius: 14px;
            padding: 1.05rem 1.35rem;
            margin-bottom: 1.2rem;
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.30);
        }}
        .f1-guide-title {{
            font-family: 'Rajdhani', sans-serif;
            font-size: 0.96rem;
            font-weight: 700;
            letter-spacing: 0.09em;
            text-transform: uppercase;
            color: #27F4D2;
            margin-bottom: 0.35rem;
        }}
        .f1-guide-body {{
            color: #e6edf3;
            font-size: 0.94rem;
            line-height: 1.55;
        }}

        /* GLASS KPI CARD */
        .f1-kpi {{
            position: relative;
            background: linear-gradient(145deg, rgba(18, 23, 34, 0.84) 0%, rgba(10, 13, 20, 0.88) 100%);
            backdrop-filter: blur(14px);
            border: 1px solid rgba(255, 255, 255, 0.11);
            border-top: 3px solid var(--accent, {F1_RED});
            border-radius: 14px;
            padding: 1.05rem 1.15rem;
            box-shadow: 0 10px 28px rgba(0, 0, 0, 0.38);
            transition: transform 0.2s ease, border-color 0.2s ease;
            height: 100%;
        }}
        .f1-kpi:hover {{
            transform: translateY(-2px);
            border-color: rgba(255, 255, 255, 0.26);
        }}
        .f1-kpi .kpi-top {{
            display: flex;
            justify-content: space-between;
            align-items: center;
        }}
        .f1-kpi .label {{
            font-family: 'Rajdhani', sans-serif;
            color: #9ba7b4;
            font-size: 0.82rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
        }}
        .f1-kpi .icon {{
            font-size: 1.15rem;
            opacity: 0.92;
        }}
        .f1-kpi .value {{
            font-family: 'Orbitron', sans-serif;
            color: #ffffff;
            font-size: 1.52rem;
            font-weight: 700;
            margin-top: 0.38rem;
            letter-spacing: 0.02em;
        }}
        .f1-kpi .sub {{
            color: var(--sub-color, #7ee787);
            font-size: 0.78rem;
            font-weight: 500;
            margin-top: 0.28rem;
        }}

        /* SECTION HEADER */
        .f1-sec {{
            display: flex;
            align-items: center;
            gap: 0.55rem;
            margin: 1.2rem 0 0.65rem 0;
            padding-bottom: 0.35rem;
            border-bottom: 1px solid rgba(255, 255, 255, 0.12);
        }}
        .f1-sec .bar {{
            width: 5px;
            height: 20px;
            border-radius: 3px;
            background: {F1_RED};
        }}
        .f1-sec span {{
            font-family: 'Rajdhani', sans-serif;
            font-size: 1.28rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: #ffffff;
        }}

        /* CHART STORY CAPTION */
        .f1-story {{
            background: rgba(13, 17, 26, 0.74);
            border: 1px solid rgba(255, 255, 255, 0.09);
            border-left: 3px solid #FF8000;
            border-radius: 9px;
            padding: 0.6rem 0.9rem;
            margin: -0.25rem 0 0.95rem 0;
            font-size: 0.86rem;
            color: #c9d1d9;
            line-height: 1.45;
        }}
        .f1-story b {{
            color: #ffb86c;
        }}

        /* MODULE / INFO TILE */
        .f1-tile {{
            background: linear-gradient(155deg, rgba(18, 23, 35, 0.84) 0%, rgba(12, 14, 22, 0.86) 100%);
            backdrop-filter: blur(12px);
            border: 1px solid rgba(255, 255, 255, 0.11);
            border-left: 4px solid var(--accent, {F1_RED});
            border-radius: 12px;
            padding: 0.95rem 1.05rem;
            height: 100%;
            box-shadow: 0 8px 22px rgba(0, 0, 0, 0.32);
        }}
        .f1-tile .t-head {{
            font-family: 'Rajdhani', sans-serif;
            font-size: 1.08rem;
            font-weight: 700;
            color: #ffffff;
            letter-spacing: 0.03em;
            margin-bottom: 0.25rem;
        }}
        .f1-tile .t-desc {{
            font-size: 0.85rem;
            color: #b7c2cd;
            line-height: 1.45;
        }}

        /* DRIVER / PODIUM / TEAM BANNER */
        .f1-podium {{
            background: linear-gradient(145deg, rgba(20, 25, 38, 0.88), rgba(10, 12, 19, 0.92));
            border: 1px solid rgba(255,255,255,0.14);
            border-top: 4px solid var(--accent, {GOLD});
            border-radius: 14px;
            padding: 1rem 1.1rem;
            text-align: center;
            box-shadow: 0 12px 30px rgba(0, 0, 0, 0.42);
        }}
        .f1-podium .p-pos {{
            font-family: 'Orbitron', sans-serif;
            font-size: 1.3rem;
            font-weight: 800;
            color: var(--accent, {GOLD});
        }}
        .f1-podium .p-name {{
            font-family: 'Rajdhani', sans-serif;
            font-size: 1.25rem;
            font-weight: 700;
            color: #ffffff;
            margin-top: 0.25rem;
        }}
        .f1-podium .p-team {{
            font-size: 0.82rem;
            color: #9ba7b4;
            margin-top: 0.1rem;
        }}
        .f1-podium .p-stat {{
            display: inline-block;
            margin-top: 0.5rem;
            padding: 3px 10px;
            border-radius: 999px;
            background: rgba(255,255,255,0.08);
            font-size: 0.78rem;
            color: #e6edf3;
            font-weight: 600;
        }}

        /* TEAM COLOR COLUMN STRIP (inspired by Know Your Drivers) */
        .f1-driver-strip {{
            background: linear-gradient(180deg, var(--tc, {F1_RED}) 0%, rgba(12, 15, 22, 0.94) 68%);
            border: 1px solid rgba(255,255,255,0.16);
            border-radius: 14px;
            padding: 1rem 1.05rem;
            color: #ffffff;
            box-shadow: 0 12px 26px rgba(0, 0, 0, 0.42);
        }}
        .f1-driver-strip .ds-team {{
            font-family: 'Rajdhani', sans-serif;
            font-size: 0.76rem;
            font-weight: 700;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            opacity: 0.9;
        }}
        .f1-driver-strip .ds-name {{
            font-family: 'Orbitron', sans-serif;
            font-size: 1.08rem;
            font-weight: 700;
            margin: 0.2rem 0 0.55rem 0;
        }}
        .f1-driver-strip .ds-stats {{
            display: flex;
            justify-content: space-between;
            font-size: 0.82rem;
            background: rgba(0,0,0,0.38);
            padding: 0.45rem 0.65rem;
            border-radius: 8px;
        }}

        /* FORM / INPUT SECTION HEADER BAR (valid self-contained DOM element) */
        .f1-panel-head {{
            display: inline-block;
            background: linear-gradient(90deg, rgba(225, 6, 0, 0.24), rgba(14, 18, 28, 0.65));
            border: 1px solid rgba(225, 6, 0, 0.45);
            border-left: 4px solid {F1_RED};
            border-radius: 8px;
            padding: 0.35rem 0.9rem;
            font-family: 'Rajdhani', sans-serif;
            font-size: 0.95rem;
            font-weight: 700;
            letter-spacing: 0.09em;
            text-transform: uppercase;
            color: #ff9490;
            margin: 0.35rem 0 0.55rem 0;
        }}

        /* TEAM RADIO CALLOUT */
        .f1-radio {{
            background: linear-gradient(135deg, var(--rbg, rgba(225,6,0,0.22)), rgba(10,12,18,0.92));
            border: 2px solid var(--rborder, {F1_RED});
            border-radius: 16px;
            padding: 1.15rem 1.4rem;
            box-shadow: 0 0 28px var(--rglow, rgba(225,6,0,0.24));
            margin-bottom: 0.9rem;
        }}
        .f1-radio .r-tag {{
            font-family: 'Rajdhani', sans-serif;
            font-size: 0.8rem;
            font-weight: 700;
            letter-spacing: 0.14em;
            text-transform: uppercase;
            color: var(--rborder, {F1_RED});
        }}
        .f1-radio .r-call {{
            font-family: 'Orbitron', sans-serif;
            font-size: 1.65rem;
            font-weight: 800;
            color: #ffffff;
            margin: 0.25rem 0;
        }}
        .f1-radio .r-msg {{
            color: #d0d7de;
            font-size: 0.92rem;
            line-height: 1.45;
        }}

        /* COMPOUND PILL */
        .comp-pill {{
            display: inline-block;
            padding: 2px 10px;
            border-radius: 999px;
            font-family: 'Rajdhani', sans-serif;
            font-weight: 700;
            font-size: 0.82rem;
            letter-spacing: 0.06em;
            color: #090b10;
            margin-right: 4px;
        }}

        /* MAKE DATAFRAMES & TABS SLEEK GLASS */
        div[data-testid="stDataFrame"] {{
            background: rgba(12, 16, 24, 0.78);
            border: 1px solid rgba(255,255,255,0.10);
            border-radius: 12px;
            overflow: hidden;
        }}
        button[data-baseweb="tab"] {{
            font-family: 'Rajdhani', sans-serif !important;
            font-size: 1.02rem !important;
            font-weight: 700 !important;
            letter-spacing: 0.05em !important;
        }}
        div[data-testid="stExpander"] {{
            background: rgba(12, 16, 24, 0.76);
            border: 1px solid rgba(255,255,255,0.12);
            border-radius: 12px;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def hero(title: str, subtitle: str, badge: str = "F1 RACEIQ · TELEMETRY & AI PLATFORM") -> None:
    st.markdown(
        f'<div class="f1-hero">'
        f'<div class="f1-badge">{badge}</div>'
        f'<h1>{title}</h1>'
        f'<p>{subtitle}</p>'
        f'</div>',
        unsafe_allow_html=True,
    )


def simple_guide(title: str, body_html: str, icon: str = "💡") -> None:
    st.markdown(
        f'<div class="f1-guide">'
        f'<div class="f1-guide-title">{icon} {title}</div>'
        f'<div class="f1-guide-body">{body_html}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def section_header(title: str) -> None:
    st.markdown(
        f'<div class="f1-sec"><div class="bar"></div><span>{title}</span></div>',
        unsafe_allow_html=True,
    )


def chart_story(title: str, text: str) -> None:
    st.markdown(
        f'<div class="f1-story"><b>📌 {title}:</b> {text}</div>',
        unsafe_allow_html=True,
    )


def kpi_card(
    label: str,
    value: str,
    sub: str = "",
    icon: str = "⚡",
    accent: str = F1_RED,
    sub_color: str = "#7ee787",
) -> None:
    sub_html = f'<div class="sub" style="--sub-color:{sub_color}">{sub}</div>' if sub else ""
    st.markdown(
        f'<div class="f1-kpi" style="--accent:{accent}">'
        f'<div class="kpi-top"><span class="label">{label}</span><span class="icon">{icon}</span></div>'
        f'<div class="value">{value}</div>{sub_html}'
        f'</div>',
        unsafe_allow_html=True,
    )


def module_tile(title: str, desc: str, accent: str = F1_RED) -> None:
    st.markdown(
        f'<div class="f1-tile" style="--accent:{accent}">'
        f'<div class="t-head">{title}</div>'
        f'<div class="t-desc">{desc}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def compound_pill(comp: str) -> str:
    c = str(comp).upper()
    color = COMPOUND_COLORS.get(c, "#8B949E")
    return f'<span class="comp-pill" style="background:{color}">{c}</span>'


def style_plotly(fig, height: int = 410):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(10,14,22,0.72)",
        plot_bgcolor="rgba(14,19,29,0.58)",
        font=dict(family="Inter, sans-serif", color="#E6EDF3", size=12),
        title_font=dict(family="Rajdhani, sans-serif", size=18, color="#FFFFFF"),
        margin=dict(l=44, r=26, t=54, b=42),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=11)),
        hoverlabel=dict(bgcolor="#0d1117", bordercolor="#E10600", font=dict(color="#ffffff")),
    )
    fig.update_xaxes(gridcolor="rgba(255,255,255,0.08)", zerolinecolor="rgba(255,255,255,0.16)")
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.08)", zerolinecolor="rgba(255,255,255,0.16)")
    return fig


@st.cache_data
def load_core_tables() -> dict[str, pd.DataFrame]:
    return {
        "races": pd.read_csv(PROCESSED / "races_clean.csv"),
        "circuits": pd.read_csv(PROCESSED / "circuits_clean.csv"),
        "drivers": pd.read_csv(PROCESSED / "drivers_clean.csv"),
        "constructors": pd.read_csv(PROCESSED / "constructors_clean.csv"),
        "results": pd.read_csv(PROCESSED / "results_clean.csv"),
        "qualifying": pd.read_csv(PROCESSED / "qualifying_clean.csv"),
        "status": pd.read_csv(PROCESSED / "status_clean.csv"),
        "pit_stops": pd.read_csv(PROCESSED / "pit_stops_clean.csv"),
        "driver_standings": pd.read_csv(PROCESSED / "driver_standings_clean.csv"),
        "constructor_standings": pd.read_csv(PROCESSED / "constructor_standings_clean.csv"),
        "modern_races": pd.read_csv(PROCESSED / "modern_races_2025_2026.csv"),
        "modern_results": pd.read_csv(PROCESSED / "modern_results_2025_2026.csv"),
        "modern_quali": pd.read_csv(PROCESSED / "modern_qualifying_2025_2026.csv"),
        "weather_summary": pd.read_csv(PROCESSED / "weather_race_summary.csv"),
        "tyre_clean": pd.read_csv(PROCESSED / "tyre_strategy_clean.csv"),
    }


@st.cache_data
def load_modern_laps() -> pd.DataFrame:
    return pd.read_csv(PROCESSED / "modern_laps_enriched_2020_2024.csv", low_memory=False)


@st.cache_data
def load_historical_laps() -> pd.DataFrame:
    return pd.read_csv(PROCESSED / "F1_RaceIQ_Historical_Lap_Dataset.csv")


@st.cache_data
def load_reports() -> tuple[dict, dict]:
    with open(REPORTS / "data_quality_report.json", "r", encoding="utf-8") as f:
        dq = json.load(f)
    with open(REPORTS / "model_metrics.json", "r", encoding="utf-8") as f:
        mm = json.load(f)
    return dq, mm
