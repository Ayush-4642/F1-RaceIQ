"""Page 5 — Pit Stop Predictor."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from prediction import predict_pit_stop_probability
from ui_helpers import (
    DIAG,
    F1_RED,
    GOLD,
    MERC_TEAL,
    PAPAYA,
    chart_story,
    hero,
    inject_theme,
    kpi_card,
    load_core_tables,
    load_reports,
    section_header,
    simple_guide,
    style_plotly,
)

st.set_page_config(page_title="Pit Stop Predictor · F1 RaceIQ", page_icon="⛽", layout="wide")
inject_theme("bg_pit_stop.jpg", overlay_alpha=0.70)

hero(
    "⛽ PIT STOP PREDICTOR",
    "You're the Race Engineer on the pit wall — Adjust the live race situation and ask our AI: 'BOX THIS LAP or STAY OUT?'",
    badge="LIVE PIT-WALL AI · NEXT 3 LAPS RADAR",
)

simple_guide(
    "How does this work? (Super simple!)",
    "In F1, pitting too early wastes tyres, and pitting too late loses huge time. "
    "Our AI looks at <b>which track</b> you're on, <b>how old the tyres are</b>, and <b>whether lap times are slowing down</b> — "
    "then guesses the chance the driver will dive into the pits in the <b>next 3 laps</b>!",
    icon="🎧",
)

core = load_core_tables()
dq, mm = load_reports()
ps_meta = mm["pit_stop_next_3_laps"]

circuits = core["circuits"].sort_values("name")
drivers = core["drivers"].sort_values("full_name")
constructors = core["constructors"].sort_values("name")

modern_races = core["races"][core["races"]["year"].between(2020, 2024)]
active_circ_ids = set(modern_races["circuitId"].unique())
modern_res = core["results"][core["results"]["raceId"].isin(modern_races["raceId"])]
active_driver_ids = set(modern_res["driverId"].unique())
active_const_ids = set(modern_res["constructorId"].unique())

c_opts = {row["name"]: int(row["circuitId"]) for _, row in circuits[circuits["circuitId"].isin(active_circ_ids)].iterrows()}
d_opts = {row["full_name"]: int(row["driverId"]) for _, row in drivers[drivers["driverId"].isin(active_driver_ids)].iterrows()}
t_opts = {row["name"]: int(row["constructorId"]) for _, row in constructors[constructors["constructorId"].isin(active_const_ids)].iterrows()}

section_header("Set Up the Live Race Moment (3 Easy Steps)")

# Spacious, comfortable, zero-congestion 3-card layout
st.markdown('<div class="f1-panel-head">Step 1 · Who & Where?</div>', unsafe_allow_html=True)
s1a, s1b, s1c, s1d = st.columns([1.3, 1.2, 1.1, 0.8])
with s1a:
    circ_name = st.selectbox("Circuit", list(c_opts.keys()), index=list(c_opts.keys()).index("Silverstone Circuit") if "Silverstone Circuit" in c_opts else 0)
with s1b:
    driver_name = st.selectbox("Driver", list(d_opts.keys()), index=list(d_opts.keys()).index("Max Verstappen") if "Max Verstappen" in d_opts else 0)
with s1c:
    team_name = st.selectbox("Team", list(t_opts.keys()), index=list(t_opts.keys()).index("Red Bull") if "Red Bull" in t_opts else 0)
with s1d:
    round_num = st.number_input("Season Round", 1, 24, 10)

col_step2, col_step3 = st.columns(2, gap="large")
with col_step2:
    st.markdown('<div class="f1-panel-head">Step 2 · Where Are We in the Race?</div>', unsafe_allow_html=True)
    r2a, r2b = st.columns(2)
    with r2a:
        race_total_laps = st.slider("Total Race Laps", 44, 78, 52, help="How long the full Grand Prix is.")
        lap = st.slider("Current Lap", 2, race_total_laps - 1, 20, help="What lap the car is about to start.")
        prev_laps_in_stint = st.slider("Tyre Age (Laps Used)", 0, 50, min(lap - 1, 18), help="How many laps this tyre set has already run.")
    with r2b:
        stint_num = st.selectbox("Current Stint #", [1, 2, 3, 4], index=0, help="Stint 1 = starting tyres (0 stops made yet).")
        grid = st.slider("Starting Grid Position", 1, 20, 3)
        prev_position = st.slider("Current Track Position", 1, 20, 3)

with col_step3:
    st.markdown('<div class="f1-panel-head">Step 3 · Car Pace & Weather</div>', unsafe_allow_html=True)
    r3a, r3b = st.columns(2)
    with r3a:
        prev_rolling5 = st.number_input("5-Lap Avg Pace (s)", 65.0, 130.0, 91.5, step=0.1, help="Recent average lap time.")
        prev_rolling3 = st.number_input("3-Lap Avg Pace (s)", 65.0, 130.0, 92.1, step=0.1)
        prev_lap_time = st.number_input("Last Lap Time (s)", 65.0, 135.0, 92.6, step=0.1, help="If slower than average, tyres may be fading!")
    with r3b:
        gap_to_best = st.number_input("Slower Than Own Best (s)", 0.0, 15.0, 1.8, step=0.1, help="How much pace has dropped off.")
        track_temp = st.slider("Track Temp (°C)", 12.0, 60.0, 34.0)
        rainfall_ratio = st.slider("Rain Level (0 = Dry, 1 = Wet)", 0.0, 1.0, 0.0, step=0.05)

prev_cum_pits = max(0, stint_num - 1)
out = predict_pit_stop_probability(
    circuit_id=c_opts[circ_name],
    driver_id=d_opts[driver_name],
    constructor_id=t_opts[team_name],
    round_num=int(round_num),
    grid=grid,
    lap=lap,
    race_total_laps=race_total_laps,
    prev_position=prev_position,
    stint_num_est=stint_num,
    prev_laps_in_stint=prev_laps_in_stint,
    prev_cum_pits=prev_cum_pits,
    prev_lap_time=prev_lap_time,
    prev_rolling3_mean=prev_rolling3,
    prev_rolling5_mean=prev_rolling5,
    prev_gap_to_own_best=gap_to_best,
    prev_lap_time_valid_delta=prev_lap_time - prev_rolling3,
    track_temp_start=track_temp,
    rainfall_ratio=rainfall_ratio,
)

section_header("Live Pit Wall Radio Decision")
prob_pct = out["probability"] * 100

if out["risk_band"] == "HIGH":
    r_bg, r_border, r_glow = "rgba(225, 6, 0, 0.25)", "#FF2E2E", "rgba(225, 6, 0, 0.32)"
    r_call = "🔴 BOX! BOX! BOX!"
    r_msg = f"High pit probability ({prob_pct:.1f}%). Our AI expects <b>{driver_name}</b> to pit within the next 3 laps — get the pit crew ready with fresh tyres!"
elif out["risk_band"] == "MEDIUM":
    r_bg, r_border, r_glow = "rgba(255, 212, 0, 0.20)", "#FFD400", "rgba(255, 212, 0, 0.26)"
    r_call = "🟡 STANDBY — WINDOW OPENING"
    r_msg = f"Moderate chance ({prob_pct:.1f}%). Keep an eye on lap-time drop-off and rivals around <b>{driver_name}</b> — pit window is heating up!"
else:
    r_bg, r_border, r_glow = "rgba(57, 181, 74, 0.20)", "#39B54A", "rgba(57, 181, 74, 0.24)"
    r_call = "🟢 STAY OUT — PUSH NOW!"
    r_msg = f"Low chance ({prob_pct:.1f}%). Tyres look fine for the next 3 laps — tell <b>{driver_name}</b> to keep pushing!"

st.markdown(
    f'<div class="f1-radio" style="--rbg:{r_bg};--rborder:{r_border};--rglow:{r_glow}">'
    f'<div class="r-tag">📻 TEAM RADIO · {circ_name.upper()} · LAP {lap}/{race_total_laps}</div>'
    f'<div class="r-call">{r_call}</div>'
    f'<div class="r-msg">{r_msg}</div>'
    f'</div>',
    unsafe_allow_html=True,
)

res_left, res_right = st.columns([1.15, 1])
with res_left:
    fig_g = go.Figure(go.Indicator(
        mode="gauge+number",
        value=prob_pct,
        number={"suffix": "%", "font": {"size": 48, "family": "Orbitron"}},
        title={"text": "Pit Probability (Next 3 Laps)", "font": {"family": "Rajdhani", "size": 20}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1},
            "bar": {"color": r_border},
            "bgcolor": "rgba(10,14,22,0.7)",
            "steps": [
                {"range": [0, 35], "color": "rgba(57,181,74,0.22)"},
                {"range": [35, 55], "color": "rgba(255,212,0,0.22)"},
                {"range": [55, 100], "color": "rgba(255,46,46,0.24)"},
            ],
            "threshold": {"line": {"color": "#FFFFFF", "width": 4}, "thickness": 0.82, "value": out["threshold"] * 100},
        },
    ))
    st.plotly_chart(style_plotly(fig_g, 330), width="stretch")

    k1, k2, k3 = st.columns(3)
    with k1:
        kpi_card("Alert Level", out["risk_band"], "Based on AI score", icon="🚨", accent=r_border, sub_color="#e6edf3")
    with k2:
        kpi_card("Normal 1st Pit", f"Lap {out['circuit_median_first_pit_lap']:.0f}", "Circuit typical lap", icon="📍", accent=MERC_TEAL, sub_color="#7efce6")
    with k3:
        kpi_card("Laps Left", f"{race_total_laps - lap}", f"Decision threshold {out['threshold']*100:.0f}%", icon="⏳", accent=PAPAYA, sub_color="#ffd180")

with res_right:
    fi_path = DIAG / "pit_stop_next_3_laps_feature_importance.csv"
    if fi_path.exists():
        fi_df = pd.read_csv(fi_path).head(12).sort_values("importance")
        fig_fi = px.bar(
            fi_df, x="importance", y="feature", orientation="h",
            title=f"What Does the AI Look At Most? ({ps_meta['best_model']})",
            color_discrete_sequence=[F1_RED],
        )
        st.plotly_chart(style_plotly(fig_fi, 435), width="stretch")
        chart_story("Read it in 2 seconds", "Longer bars = bigger clues! The circuit itself, how many stops you already made, and rain are the strongest signals.")
