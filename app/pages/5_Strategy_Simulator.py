"""Page 6 — Race Strategy Simulator."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from strategy_simulator import SimulationInputs, optimize_strategies
from ui_helpers import (
    COMPOUND_COLORS,
    F1_RED,
    GOLD,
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

st.set_page_config(page_title="Strategy Simulator · F1 RaceIQ", page_icon="🧠", layout="wide")
inject_theme("bg_strategy_car.jpg", overlay_alpha=0.70)

hero(
    "🧠 RACE STRATEGY SIMULATOR",
    "Play Chief Strategist — Test 1-Stop vs 2-Stop plans, choose your tyre combos, and find the fastest way to the chequered flag!",
    badge="AI STRATEGY ENGINE · 1-STOP VS 2-STOP",
)

simple_guide(
    "What is F1 race strategy in 10 seconds?",
    "Every time you pit for fresh tyres, you lose about <b>22 seconds</b> driving slowly through the pit lane — "
    "BUT fresh tyres are <b>way faster</b> than old worn-out rubber!<br>"
    "• <b>1-Stop</b> = fewer pit breaks, longer careful stints. &nbsp;&nbsp;"
    "• <b>2-Stop</b> = one extra pit break, fresher grippy tyres to attack! &nbsp;&nbsp;"
    "Rule: Dry races MUST use at least <b>2 different tyre colours</b> "
    f"({compound_pill('SOFT')} {compound_pill('MEDIUM')} {compound_pill('HARD')}).",
    icon="🏁",
)

core = load_core_tables()
tyre = core["tyre_clean"]
events_meta = (
    tyre.groupby("EventName", as_index=False)
    .agg(
        designed_laps=("designedLaps", "median"),
        circuit_len=("CircuitLength", "median"),
        best_pre_race=("bestPreRaceTime", "median"),
        round_num=("RoundNumber", "median"),
        air_temp=("meanAirTemp", "median"),
        track_temp=("meanTrackTemp", "median"),
        humidity=("meanHumid", "median"),
    )
    .sort_values("EventName")
)

teams = sorted(tyre["Team"].dropna().unique().tolist())
drivers = sorted(tyre["Driver"].dropna().unique().tolist())

section_header("Build Your Race Setup (Comfortable 2-Step Panel)")
p_left, p_right = st.columns(2, gap="large")
with p_left:
    st.markdown('<div class="f1-panel-head">Step 1 · Track, Team & Driver</div>', unsafe_allow_html=True)
    sel_event = st.selectbox(
        "Grand Prix Circuit",
        events_meta["EventName"].tolist(),
        index=events_meta["EventName"].tolist().index("Bahrain Grand Prix") if "Bahrain Grand Prix" in events_meta["EventName"].values else 0,
    )
    em = events_meta[events_meta["EventName"] == sel_event].iloc[0]
    tc1, tc2 = st.columns(2)
    with tc1:
        sel_team = st.selectbox("Team", teams, index=teams.index("Red Bull Racing") if "Red Bull Racing" in teams else 0)
    with tc2:
        sel_driver = st.selectbox("Driver", drivers, index=drivers.index("VER") if "VER" in drivers else 0)

with p_right:
    st.markdown('<div class="f1-panel-head">Step 2 · Race Conditions & Pit Loss</div>', unsafe_allow_html=True)
    rc1, rc2 = st.columns(2)
    with rc1:
        designed_laps = st.number_input("Race Distance (laps)", 40, 80, int(round(em["designed_laps"])))
        base_pace = st.number_input("Base Pace (s/lap)", 62.0, 125.0, round(float(em["best_pre_race"]) + 5.0, 2), step=0.2)
    with rc2:
        pit_loss = st.slider("Pit-Lane Time Loss (s)", 16.0, 30.0, 22.0, step=0.5, help="Total time lost driving through pits + tyre change.")
        track_temp = st.slider("Track Temp (°C)", 15.0, 58.0, float(round(em["track_temp"], 1)))

with st.expander("⚙️ Fine-Tune Tyre Speed Differences (Optional — for F1 nerds!)"):
    oc1, oc2, oc3, oc4 = st.columns(4)
    with oc1:
        soft_off = st.slider("SOFT speed advantage (s/lap)", -1.2, -0.1, -0.55, step=0.05)
    with oc2:
        hard_off = st.slider("HARD speed trade-off (s/lap)", 0.1, 1.2, 0.48, step=0.05)
    with oc3:
        grid_pos = st.slider("Starting Grid Position", 1, 20, 3)
    with oc4:
        step_laps = st.selectbox("Search Precision (lap step)", [2, 3], index=0)

sim_inputs = SimulationInputs(
    event_name=sel_event,
    round_num=int(round(em["round_num"])),
    team=sel_team,
    driver=sel_driver,
    base_race_pace_sec=float(base_pace),
    best_pre_race_time_sec=float(em["best_pre_race"]),
    designed_laps=int(designed_laps),
    circuit_length_km=float(em["circuit_len"]),
    air_temp=float(em["air_temp"]),
    track_temp=float(track_temp),
    humidity=float(em["humidity"]),
    grid_position=int(grid_pos),
    pit_loss_sec=float(pit_loss),
    soft_pace_offset=float(soft_off),
    hard_pace_offset=float(hard_off),
)

with st.spinner("🏎️ Simulating every 1-stop and 2-stop race plan lap by lap..."):
    summary_df, sims = optimize_strategies(sim_inputs, step_laps=int(step_laps))

if summary_df.empty:
    st.error("No valid strategy fits these tyre-life limits — try adjusting race distance.")
    st.stop()

best_1 = next((s for s in sims if s["stops"] == 1), None)
best_2 = next((s for s in sims if s["stops"] == 2), None)
best_overall = sims[0]

# Trophy Winner Banner
pills_html = " <span style='color:#9ba7b4;margin:0 4px'>→</span> ".join(compound_pill(c) for c in best_overall["compounds"])
pit_str = " & ".join(f"Lap {p}" for p in best_overall["pit_laps"])
st.markdown(
    f'<div class="f1-radio" style="--rbg:rgba(255,215,0,0.16);--rborder:{GOLD};--rglow:rgba(255,215,0,0.22)">'
    f'<div class="r-tag">🏆 FASTEST PREDICTED STRATEGY · {sel_event.upper()} ({designed_laps} LAPS)</div>'
    f'<div class="r-call">{best_overall["stops"]}-STOP WINS &nbsp;&nbsp;{pills_html}</div>'
    f'<div class="r-msg">Box on <b>{pit_str}</b> &nbsp;·&nbsp; Estimated Total Race Time: <b>{summary_df.iloc[0]["total_time_min"]}</b> '
    f'&nbsp;·&nbsp; Average Lap: <b>{best_overall["avg_lap_sec"]:.2f}s</b></div>'
    f'</div>',
    unsafe_allow_html=True,
)

k1, k2, k3, k4 = st.columns(4)
with k1:
    kpi_card("Winning Plan", f"{best_overall['stops']}-Stop", " → ".join(best_overall["compounds"]), icon="🏆", accent=GOLD, sub_color="#ffe97f")
with k2:
    kpi_card("Est. Race Time", summary_df.iloc[0]["total_time_min"], f"Avg {best_overall['avg_lap_sec']:.2f}s/lap", icon="⏱️", accent=F1_RED)
with k3:
    if best_1:
        gap1 = best_1["total_time_sec"] - best_overall["total_time_sec"]
        kpi_card("Best 1-Stop", "WINNER!" if gap1 == 0 else f"+{gap1:.2f}s", " → ".join(best_1["compounds"]), icon="1️⃣", accent=MERC_TEAL, sub_color="#7efce6")
    else:
        kpi_card("Best 1-Stop", "N/A", "Exceeds tyre life cap", icon="1️⃣", accent=MERC_TEAL)
with k4:
    if best_2:
        gap2 = best_2["total_time_sec"] - best_overall["total_time_sec"]
        kpi_card("Best 2-Stop", "WINNER!" if gap2 == 0 else f"+{gap2:.2f}s", " → ".join(best_2["compounds"]), icon="2️⃣", accent=PAPAYA, sub_color="#ffd180")
    else:
        kpi_card("Best 2-Stop", "N/A", icon="2️⃣", accent=PAPAYA)

section_header("Visual Tyre Strategy Timeline (Top 6 Plans)")
top_sims = sims[:6]
gantt_fig = go.Figure()
for idx, s in enumerate(top_sims):
    y_label = f"#{idx + 1} ({s['stops']}-Stop) " + "→".join(c[0] for c in s["compounds"])
    for st_info in s["stint_summaries"]:
        comp = st_info["compound"]
        gantt_fig.add_trace(go.Bar(
            y=[y_label],
            x=[st_info["length_laps"]],
            base=[st_info["start_lap"] - 1],
            orientation="h",
            marker=dict(color=COMPOUND_COLORS[comp], line=dict(color="#0d1117", width=2)),
            name=comp,
            showlegend=False,
            text=f"{comp[0]} · {st_info['length_laps']}L",
            textposition="inside",
            insidetextfont=dict(color="#000000", size=12, family="Rajdhani"),
            hovertemplate=(
                f"{y_label}<br>Stint {st_info['stint']}: {comp}<br>"
                f"Laps {st_info['start_lap']}–{st_info['end_lap']} ({st_info['length_laps']} laps)<br>"
                f"Wear: {st_info['deg_slope_s_per_lap']:.3f} s/lap<extra></extra>"
            ),
        ))
gantt_fig.update_layout(
    barmode="stack",
    title="When to Pit & Which Tyre Colour to Fit (Best Strategy on Top!)",
    xaxis_title="Race Lap Number",
    yaxis=dict(autorange="reversed"),
)
st.plotly_chart(style_plotly(gantt_fig, 355), width="stretch")
chart_story("Read it in 2 seconds", "Every coloured bar is one tyre stint from start to pit stop. Red = SOFT, Yellow = MEDIUM, White = HARD. Row #1 gets to the finish line fastest!")

compare_list = [s for s in [best_1, best_2] if s is not None]
if len(compare_list) >= 1:
    c_left, c_right = st.columns(2)
    with c_left:
        pace_fig = go.Figure()
        for s in compare_list:
            ldf = s["laps_df"][~s["laps_df"]["is_pit_lap"]]
            pace_fig.add_trace(go.Scatter(
                x=ldf["lap"], y=ldf["lap_time_sec"], mode="lines",
                line=dict(width=2.6, color=GOLD if s["stops"] == 2 else MERC_TEAL),
                name=f"Best {s['stops']}-Stop ({'→'.join(c[0] for c in s['compounds'])})",
            ))
        pace_fig.update_layout(title="Lap Speed Battle (1-Stop vs 2-Stop, pit stops hidden)", xaxis_title="Lap", yaxis_title="Seconds per Lap (lower = faster!)")
        st.plotly_chart(style_plotly(pace_fig, 375), width="stretch")
        chart_story("Read it in 2 seconds", "Watch the curve suddenly DROP right after a pit stop — that's fresh sticky tyres giving instant speed!")

    with c_right:
        if len(compare_list) == 2:
            df1 = best_1["laps_df"][["lap", "cum_time_sec"]].rename(columns={"cum_time_sec": "t1"})
            df2 = best_2["laps_df"][["lap", "cum_time_sec"]].rename(columns={"cum_time_sec": "t2"})
            merged = df1.merge(df2, on="lap")
            merged["delta_2_minus_1"] = merged["t2"] - merged["t1"]
            dfig = px.area(
                merged, x="lap", y="delta_2_minus_1",
                title="Who Is Ahead on Track? (2-Stop minus 1-Stop)",
            )
            dfig.update_traces(line=dict(width=2.6, color=PAPAYA), fillcolor="rgba(255,128,0,0.18)")
            dfig.add_hline(y=0, line_dash="dash", line_color="rgba(255,255,255,0.6)")
            dfig.update_yaxes(title="Seconds Difference (Below 0 = 2-Stop Wins!)")
            dfig.update_xaxes(title="Lap")
            st.plotly_chart(style_plotly(dfig, 375), width="stretch")
            chart_story("Read it in 2 seconds", "When the orange line dips BELOW the zero line, the 2-stop car has caught and passed the 1-stop car!")

section_header("Full Strategy Leaderboard")
st.dataframe(summary_df, width="stretch", hide_index=True)

st.caption(
    "Honest Note: This is an analytical simulator built for learning and portfolio demonstration — "
    "not a secret Formula 1 team supercomputer. It combines our trained ML tyre/stint models with realistic F1 physics (~0.055 s/lap fuel burn, tyre cliff past 85% life, and configurable pit-lane loss)."
)
