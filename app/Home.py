"""F1 RaceIQ — Home Dashboard (Page 1)."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from ui_helpers import (
    ASTON_GREEN,
    F1_RED,
    GOLD,
    MERC_TEAL,
    PAPAYA,
    RB_BLUE,
    chart_story,
    hero,
    inject_theme,
    kpi_card,
    load_core_tables,
    load_reports,
    module_tile,
    section_header,
    simple_guide,
    style_plotly,
)

st.set_page_config(page_title="F1 RaceIQ — Home Command Center", page_icon="🏎️", layout="wide")
inject_theme("bg_home.jpg", overlay_alpha=0.72)

hero(
    "🏎️ F1 RACEIQ",
    "Your Formula 1 Pit Wall in One App — Explore 75+ years of races, compare legends, predict pit stops & build winning tyre strategies.",
    badge="LIVE ANALYTICS · AI PREDICTIONS · RACE STRATEGY",
)

simple_guide(
    "New here? Here is F1 RaceIQ in 10 seconds",
    "Think of this app like a <b>Formula 1 team's computer screen</b> on the pit wall. "
    "We took <b>real F1 race records from 1950 to 2026*</b>, cleaned out all the messy data, "
    "trained <b>AI brain models</b> to guess lap times, tyre wear, and pit stops — and turned it into easy charts anyone can enjoy!",
    icon="👋",
)

core = load_core_tables()
dq, mm = load_reports()

races = core["races"]
drivers = core["drivers"]
results = core["results"]
modern_races = core["modern_races"]
modern_results = core["modern_results"]

total_races = (
    len(races)
    + int((modern_races["season"] == 2025).sum())
    + int(modern_results.loc[modern_results["season"] == 2026, "round"].nunique())
)
total_drivers = dq["modern_extension"]["drivers_mapped_exact"] + dq["modern_extension"]["drivers_new_modern"]
total_constructors = dq["modern_extension"]["constructors_mapped_exact"] + dq["modern_extension"]["constructors_new_modern"]

section_header("Formula 1 Universe at a Glance")
c1, c2, c3, c4, c5 = st.columns(5)
with c1:
    kpi_card("Grands Prix", f"{total_races:,}", "1950–2025 + 3 rounds (2026*)", icon="🏁", accent=F1_RED)
with c2:
    kpi_card("Drivers", f"{total_drivers:,}", "Every legend + 2025/26 rookies", icon="🪖", accent=PAPAYA, sub_color="#ffd180")
with c3:
    kpi_card("Teams", f"{total_constructors:,}", "Ferrari, McLaren, Audi & more", icon="🏗️", accent=MERC_TEAL, sub_color="#7efce6")
with c4:
    kpi_card("Timed Laps", f"{dq['historical_rows']['lap_times']:,}", "Every lap timed since 1996", icon="⏱️", accent=RB_BLUE, sub_color="#9ec5ff")
with c5:
    kpi_card("Pit Stops", f"{dq['historical_rows']['pit_stops']:,}", "Every stop logged since 2011", icon="🛞", accent=ASTON_GREEN, sub_color="#7ee7a8")

st.markdown("")
left, right = st.columns([1.4, 1.05])
with left:
    races_per_year = races.groupby("year").size().reset_index(name="races")
    ext_2025 = pd.DataFrame([{"year": 2025, "races": int((modern_races["season"] == 2025).sum())}])
    ext_2026 = pd.DataFrame([{"year": 2026, "races": int(modern_results.loc[modern_results["season"] == 2026, "round"].nunique())}])
    rpy = pd.concat([races_per_year, ext_2025, ext_2026], ignore_index=True)

    fig = px.area(
        rpy, x="year", y="races",
        title="How Big Has Formula 1 Grown? (Races per Season, 1950–2026*)",
        color_discrete_sequence=[F1_RED],
    )
    fig.update_traces(
        line=dict(width=2.8, color=F1_RED),
        fillcolor="rgba(225,6,0,0.22)",
    )
    fig.update_layout(xaxis_title="Season Year", yaxis_title="Number of Grands Prix")
    st.plotly_chart(style_plotly(fig, 355), width="stretch")
    chart_story(
        "What this shows",
        "In 1950, F1 had only 7 races a year! Today, drivers race 24 weekends across the whole world. (*2026 shows the first 3 completed rounds only.)",
    )

with right:
    hist_wins = (
        results[results["positionOrder"] == 1]
        .groupby("driverId").size().reset_index(name="wins")
        .merge(drivers[["driverId", "full_name"]], on="driverId", how="left")
    )
    mod_wins = (
        modern_results[(modern_results["position"] == 1) & (modern_results["season"] == 2025)]
        .groupby("driver_name").size().reset_index(name="wins_2025")
        .rename(columns={"driver_name": "full_name"})
    )
    all_wins = hist_wins.merge(mod_wins, on="full_name", how="outer")
    all_wins["wins"] = all_wins["wins"].fillna(0) + all_wins["wins_2025"].fillna(0)
    top_w = all_wins.sort_values("wins", ascending=False).head(10).sort_values("wins")

    fig_w = go.Figure(go.Bar(
        x=top_w["wins"],
        y=top_w["full_name"],
        orientation="h",
        text=top_w["wins"].astype(int),
        textposition="outside",
        marker=dict(
            color=top_w["wins"],
            colorscale=[[0, "#FF8000"], [0.6, "#E10600"], [1.0, "#FFD700"]],
            line=dict(color="rgba(255,255,255,0.2)", width=1),
        ),
    ))
    fig_w.update_layout(
        title="Hall of Fame — Top 10 All-Time Race Winners (1950–2025)",
        xaxis_title="Grand Prix Wins",
        yaxis_title="",
    )
    st.plotly_chart(style_plotly(fig_w, 355), width="stretch")
    chart_story(
        "What this shows",
        "The tallest golden/red bars are the greatest winners in F1 history — every bar counts real Grand Prix victories up through 2025.",
    )

section_header("AI Brain Snapshot (Tested on Future Unseen Seasons)")
m1, m2, m3, m4 = st.columns(4)
lt = mm["lap_time"]
lt_te = lt["models"][lt["best_model"]]["test"]
with m1:
    kpi_card("Lap Time Guesser", f"±{lt_te['mae']:.2f}s", f"2024 test · {lt['best_model']}", icon="⏱️", accent=F1_RED)

ps = mm["pit_stop_next_3_laps"]
ps_te = ps["models"][ps["best_model"]]["test"]
with m2:
    kpi_card("Pit Stop Radar", f"AUC {ps_te['roc_auc']:.2f}", f"Catches stops 3 laps early", icon="📡", accent=PAPAYA, sub_color="#ffd180")

td = mm["tyre_degradation"]
td_te = td["models"][td["best_model"]]["test"]
with m3:
    kpi_card("Tyre Wear Estimator", f"±{td_te['mae']:.3f}s/L", f"Speed lost per lap on tyre", icon="🛞", accent=MERC_TEAL, sub_color="#7efce6")

sl = mm["stint_length"]
sl_te = sl["models"][sl["best_model"]]["test"]
with m4:
    kpi_card("Stint Life Guesser", f"±{sl_te['mae']:.1f} laps", f"How long a tyre set lasts", icon="🔋", accent=GOLD, sub_color="#ffe97f")

section_header("Explore the App — Simple Guide to Every Page")
r1c1, r1c2, r1c3 = st.columns(3)
with r1c1:
    module_tile("🏁 1. Race Explorer", "Pick any Grand Prix from 1950 to 2026*. See the podium, who passed whom every lap, lap times, and pit stops.", accent=F1_RED)
with r1c2:
    module_tile("📊 2. Performance Analytics", "Put drivers & teams side-by-side. Who scores more? Who climbs from the back of the grid on Sunday?", accent=PAPAYA)
with r1c3:
    module_tile("🛞 3. Tyre & Weather Lab", "Soft tyres are fast but die early. Hard tyres last forever. See how heat and rain change every race.", accent=MERC_TEAL)

st.markdown("")
r2c1, r2c2, r2c3 = st.columns(3)
with r2c1:
    module_tile("⛽ 4. Pit Stop Predictor", "Pretend you're the race engineer! Move the sliders and ask our AI: 'Will this car BOX in the next 3 laps?'", accent="#FF5A36")
with r2c2:
    module_tile("🧠 5. Strategy Simulator", "1 pit stop or 2 pit stops? Pick a circuit and let our AI simulate the entire race lap-by-lap to find the winner.", accent=GOLD)
with r2c3:
    module_tile("🧪 6. ML Model Insights", "Look under the hood in plain English: which AI model we picked for each job, how accurate it is, and why.", accent=RB_BLUE)

section_header("Where Our Data Comes From (Clean & Verified)")
d1, d2, d3, d4 = st.columns(4)
with d1:
    module_tile("📚 History (1950–2024)", "14 cleaned tables: races, drivers, teams, qualifying, lap times & pit stops. Zero raw files modified.", accent=F1_RED)
with d2:
    module_tile("🆕 Modern (2025–2026*)", "Full 2025 season (24 races) + first 3 rounds of 2026*. Driver & team IDs carefully matched.", accent=PAPAYA)
with d3:
    module_tile("🛞 Tyre Data (2018–2022)", "4,611 real tyre stints cleaned. Leaky/mystery columns strictly blocked from training our AI.", accent=MERC_TEAL)
with d4:
    module_tile("🌦️ Weather (2018–2023)", "17,632 clean race weather readings (582 exact duplicates removed) — air temp, track temp & rain.", accent=RB_BLUE)
