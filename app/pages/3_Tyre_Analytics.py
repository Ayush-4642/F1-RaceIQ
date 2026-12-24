"""Page 4 — Tyre & Weather Analytics."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from ui_helpers import (
    COMPOUND_COLORS,
    F1_RED,
    MERC_TEAL,
    PAPAYA,
    chart_story,
    compound_pill,
    hero,
    inject_theme,
    kpi_card,
    load_core_tables,
    section_header,
    simple_guide,
    style_plotly,
)

st.set_page_config(page_title="Tyre & Weather Lab · F1 RaceIQ", page_icon="🛞", layout="wide")
inject_theme("bg_tyre_weather.jpg", overlay_alpha=0.72)

hero(
    "🛞 TYRE & WEATHER LAB",
    "Why do tyres wear out? How hot does the track get? See how rubber, heat, and rain shape every Formula 1 race.",
    badge="RUBBER SCIENCE · 2018–2023 TELEMETRY",
)

simple_guide(
    "F1 Tyres explained like you're 5!",
    f"{compound_pill('SOFT')} <b>Super sticky & FAST</b> — like soft candy, it grips great but melts quickly!<br>"
    f"{compound_pill('MEDIUM')} <b>All-rounder</b> — balanced speed and life, used in almost every race.<br>"
    f"{compound_pill('HARD')} <b>Tough marathon tyre</b> — slower at first, but lasts way longer before dying!<br>"
    f"When the <b>track gets hotter</b> or <b>rain hits</b>, tyres behave completely differently — explore the real data below.",
    icon="🧪",
)

core = load_core_tables()
tyre = core["tyre_clean"].copy()
weather = core["weather_summary"].copy()

st.markdown('<div class="f1-panel-head">🎛️ Filter Circuit & Years</div>', unsafe_allow_html=True)
c1, c2 = st.columns([1.4, 1])
with c1:
    events = ["All Circuits"] + sorted(tyre["EventName"].dropna().unique().tolist())
    sel_event = st.selectbox("Grand Prix Circuit", events)
with c2:
    sel_years = st.multiselect("Seasons", [2018, 2019, 2020, 2021, 2022], default=[2018, 2019, 2020, 2021, 2022])

sub = tyre[tyre["eventYear"].isin(sel_years) & tyre["is_dry_compound"] & tyre["is_dry_stint"] & tyre["is_valid_stint_len"]].copy()
if sel_event != "All Circuits":
    sub = sub[sub["EventName"] == sel_event]

deg_sub = sub[sub["has_verified_deg_slope"]].copy()
deg_sub["fuel_adj_deg_slope"] = deg_sub["deg_slope"] + 0.055

# Quick KPI strip
soft_med = sub.loc[sub["compound_tier"] == "SOFT", "StintLen"].median()
med_med = sub.loc[sub["compound_tier"] == "MEDIUM", "StintLen"].median()
hard_med = sub.loc[sub["compound_tier"] == "HARD", "StintLen"].median()
rain_pct = (weather["any_rain"].mean() * 100) if not weather.empty else 0.0

k1, k2, k3, k4 = st.columns(4)
with k1:
    kpi_card("SOFT Typical Life", f"{soft_med:.0f} laps" if pd.notna(soft_med) else "N/A", "Fastest sprint tyre", icon="🔴", accent="#FF2E2E", sub_color="#ff9a9a")
with k2:
    kpi_card("MEDIUM Typical Life", f"{med_med:.0f} laps" if pd.notna(med_med) else "N/A", "Balanced workhorse", icon="🟡", accent="#FFD400", sub_color="#ffe97f")
with k3:
    kpi_card("HARD Typical Life", f"{hard_med:.0f} laps" if pd.notna(hard_med) else "N/A", "Longest endurance tyre", icon="⚪", accent="#F0F6FC", sub_color="#d0d7de")
with k4:
    kpi_card("Rainy Races (2018–23)", f"{rain_pct:.0f}%", f"{int(weather['any_rain'].sum())} of {len(weather)} rounds saw rain", icon="🌧️", accent="#2F81F7", sub_color="#9ec5ff")

section_header("How Long Do Tyres Last & How Fast Do They Fade?")
col_a, col_b = st.columns(2)
with col_a:
    fig_v = px.violin(
        sub, x="compound_tier", y="StintLen", color="compound_tier",
        box=True, points="outliers",
        category_orders={"compound_tier": ["SOFT", "MEDIUM", "HARD"]},
        color_discrete_map=COMPOUND_COLORS,
        title="How Many Laps Each Tyre Usually Survives",
    )
    fig_v.update_xaxes(title="Tyre Type")
    fig_v.update_yaxes(title="Laps Completed in One Stint")
    fig_v.update_layout(showlegend=False)
    st.plotly_chart(style_plotly(fig_v, 400), width="stretch")
    chart_story("Read it in 2 seconds", "The fat part of each shape shows the most common stint length. Notice HARD is stretched higher — teams can stay out much longer on it!")

with col_b:
    fig_deg = px.box(
        deg_sub, x="compound_tier", y="fuel_adj_deg_slope", color="compound_tier",
        category_orders={"compound_tier": ["SOFT", "MEDIUM", "HARD"]},
        color_discrete_map=COMPOUND_COLORS,
        title="How Much Slower Cars Get Each Lap (Tyre Wear)",
    )
    fig_deg.add_hline(y=0, line_dash="dash", line_color="rgba(255,255,255,0.45)")
    fig_deg.update_xaxes(title="Tyre Type")
    fig_deg.update_yaxes(title="Seconds Slower per Lap (above 0 = wearing out)")
    fig_deg.update_layout(showlegend=False)
    st.plotly_chart(style_plotly(fig_deg, 400), width="stretch")
    chart_story("Read it in 2 seconds", "Higher dots mean tyres are fading faster (losing grip every lap). Dots near 0 mean the tyre stayed consistent and healthy!")

section_header("Heat, Track Temperature & Rain Impact")
col_c, col_d = st.columns(2)
with col_c:
    fig_temp = px.scatter(
        deg_sub, x="meanTrackTemp", y="fuel_adj_deg_slope", color="compound_tier",
        opacity=0.60, color_discrete_map=COMPOUND_COLORS,
        hover_data=["EventName", "eventYear", "Driver", "StintLen"],
        title="Does a Baking-Hot Track Kill Tyres Faster?",
    )
    fig_temp.add_hline(y=0, line_dash="dash", line_color="rgba(255,255,255,0.3)")
    fig_temp.update_xaxes(title="Track Surface Temperature (°C)")
    fig_temp.update_yaxes(title="Wear Slope (s/lap)")
    st.plotly_chart(style_plotly(fig_temp, 400), width="stretch")
    chart_story("Read it in 2 seconds", "Each dot is one driver's tyre stint. Tracks over 45°C cook the rubber much harder — especially SOFT tyres (red dots)!")

with col_d:
    w_plot = weather.copy()
    w_plot["Condition"] = w_plot["any_rain"].map({True: "Rain Affected 🌧️", False: "Dry Track ☀️"})
    fig_w = px.scatter(
        w_plot, x="air_temp_mean", y="track_temp_mean", color="Condition",
        size="humidity_mean", hover_data=["year", "round", "rainfall_ratio"],
        color_discrete_map={"Dry Track ☀️": "#FFD400", "Rain Affected 🌧️": "#2F81F7"},
        title="Air Temp vs Track Temp Across 120 Race Weekends",
    )
    fig_w.update_xaxes(title="Mean Air Temperature (°C)")
    fig_w.update_yaxes(title="Mean Track Asphalt Temperature (°C)")
    st.plotly_chart(style_plotly(fig_w, 400), width="stretch")
    chart_story("Read it in 2 seconds", "Dark black asphalt absorbs sunlight — so track temp is often 10–20°C hotter than the air! Big blue bubbles = humid, rainy races.")

st.caption(
    "Data Integrity Note: 582 exact duplicate weather rows were removed during cleaning. "
    "Unverified raw engineered slopes are NEVER used as ML input predictors — we add a standard ~0.055 s/lap fuel-burn offset strictly so positive values clearly mean slower laps."
)
