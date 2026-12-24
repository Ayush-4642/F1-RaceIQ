"""Page 2 — Race Explorer."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from ui_helpers import (
    BRONZE,
    F1_RED,
    GOLD,
    MERC_TEAL,
    PAPAYA,
    SILVER,
    chart_story,
    get_team_color,
    hero,
    inject_theme,
    kpi_card,
    load_core_tables,
    load_historical_laps,
    load_modern_laps,
    section_header,
    simple_guide,
    style_plotly,
)

st.set_page_config(page_title="Race Explorer · F1 RaceIQ", page_icon="🏁", layout="wide")
inject_theme("bg_race_explorer.jpg", overlay_alpha=0.72)

hero(
    "🏁 RACE EXPLORER",
    "Relive any Grand Prix from 1950 to 2026* — Podium finishers, lap-by-lap overtaking drama, pace battles & pit stops.",
    badge="GRAND PRIX ARCHIVE · 1950–2026*",
)

simple_guide(
    "What happens on this page? (Super simple!)",
    "1️⃣ Pick a <b>year</b> and a <b>race</b> below. &nbsp;&nbsp;"
    "2️⃣ See the <b>top 3 trophy winners</b> right away on the podium cards. &nbsp;&nbsp;"
    "3️⃣ Switch tabs to watch cars <b>swap places lap by lap</b> (a line going UP means a driver passed someone!) and see how fast the mechanics changed their tyres in the pits!",
    icon="🎬",
)

core = load_core_tables()
races = core["races"]
results = core["results"]
drivers = core["drivers"]
constructors = core["constructors"]
status = core["status"]
pit_stops = core["pit_stops"]
modern_races = core["modern_races"]
modern_results = core["modern_results"]

hist_years = sorted(races["year"].unique().tolist(), reverse=True)
all_years = [2026, 2025] + hist_years

st.markdown('<div class="f1-panel-head">🎯 Choose Your Grand Prix</div>', unsafe_allow_html=True)
col_s1, col_s2 = st.columns([1, 2.6])
with col_s1:
    sel_year = st.selectbox("Season", all_years, index=2)  # Default 2024


def render_podium(p_rows: list[dict]) -> None:
    medals = [("P1 · WINNER 🏆", GOLD), ("P2 · RUNNER-UP 🥈", SILVER), ("P3 · THIRD 🥉", BRONZE)]
    cols = st.columns(3)
    # Visual podium order: P2 left, P1 center, P3 right — true F1 vibe!
    display_order = [1, 0, 2]
    for col, idx in zip(cols, display_order):
        if idx < len(p_rows):
            r = p_rows[idx]
            label, accent = medals[idx]
            tc = get_team_color(r["team"])
            with col:
                st.markdown(
                    f'<div class="f1-podium" style="--accent:{accent}">'
                    f'<div class="p-pos">{label}</div>'
                    f'<div class="p-name">{r["driver"]}</div>'
                    f'<div class="p-team" style="color:{tc}">● {r["team"]}</div>'
                    f'<div class="p-stat">Grid P{r["grid"]} &nbsp;|&nbsp; {r["extra"]}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )


if sel_year >= 2025:
    if sel_year == 2026:
        st.warning("2026 is a partial snapshot — only the first 3 completed rounds are included in this download.")
    avail_rounds = sorted(modern_results.loc[modern_results["season"] == sel_year, "round"].unique().tolist())
    r_sub = modern_races[(modern_races["season"] == sel_year) & (modern_races["round"].isin(avail_rounds))].sort_values("round")
    r_options = {f"R{int(row['round']):02d} — {row['race_name']}": int(row["round"]) for _, row in r_sub.iterrows()}
    with col_s2:
        sel_label = st.selectbox("Grand Prix", list(r_options.keys()))
    sel_round = r_options[sel_label]

    res_df = modern_results[(modern_results["season"] == sel_year) & (modern_results["round"] == sel_round)].copy()
    res_df = res_df.sort_values("position", na_position="last").reset_index(drop=True)

    section_header(f"{sel_year} {sel_label} — Podium")
    p_rows = [
        {
            "driver": row["driver_name"],
            "team": row["constructor"],
            "grid": int(row["grid"]) if pd.notna(row["grid"]) else "?",
            "extra": f"{row['time']}" if pd.notna(row["time"]) else str(row["status"]),
        }
        for _, row in res_df.head(3).iterrows()
    ]
    render_podium(p_rows)
    st.markdown("")
    section_header("Full Race Classification")
    st.dataframe(
        res_df[["position", "grid", "driver_name", "constructor", "laps", "points", "time", "status", "fastest_lap"]]
        .rename(columns={
            "position": "Pos", "grid": "Grid", "driver_name": "Driver",
            "constructor": "Team", "laps": "Laps", "points": "Pts",
            "time": "Time / Gap", "status": "Status", "fastest_lap": "Fastest Lap",
        }),
        width="stretch",
        hide_index=True,
    )
    st.info("Tip: Select any season from 1996–2024 to unlock live lap-by-lap overtaking charts and pit-stop timelines!")
else:
    r_sub = races[races["year"] == sel_year].sort_values("round")
    r_options = {f"R{int(row['round']):02d} — {row['name']} ({row['date']})": int(row["raceId"]) for _, row in r_sub.iterrows()}
    with col_s2:
        sel_label = st.selectbox("Grand Prix", list(r_options.keys()))
    sel_race_id = r_options[sel_label]

    res_df = (
        results[results["raceId"] == sel_race_id]
        .merge(drivers[["driverId", "full_name", "code"]], on="driverId", how="left")
        .merge(constructors[["constructorId", "name"]].rename(columns={"name": "constructor"}), on="constructorId", how="left")
        .merge(status, on="statusId", how="left")
        .sort_values("positionOrder")
        .reset_index(drop=True)
    )

    section_header(f"{sel_year} {sel_label} — Podium")
    p_rows = [
        {
            "driver": row["full_name"],
            "team": row["constructor"],
            "grid": int(row["grid"]) if pd.notna(row["grid"]) else "?",
            "extra": f"FL {row['fastestLapTime']}" if pd.notna(row.get("fastestLapTime")) else str(row["status"]),
        }
        for _, row in res_df.head(3).iterrows()
    ]
    render_podium(p_rows)

    st.markdown("")
    finishers = int((res_df["statusId"] == 1).sum())
    dnfs = len(res_df) - finishers
    biggest_mover = res_df[res_df["grid"] > 0].copy()
    biggest_mover["gain"] = biggest_mover["grid"] - biggest_mover["positionOrder"]
    bm_row = biggest_mover.sort_values("gain", ascending=False).iloc[0] if not biggest_mover.empty else None

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        kpi_card("Cars on Grid", f"{len(res_df)}", "Drivers started this GP", icon="🏎️", accent=F1_RED)
    with k2:
        kpi_card("Lead Lap Finishers", f"{finishers}", f"{dnfs} retired / lapped", icon="🏁", accent=MERC_TEAL, sub_color="#7efce6")
    with k3:
        if bm_row is not None:
            kpi_card("Hard Charger", str(bm_row["code"] if pd.notna(bm_row["code"]) else bm_row["full_name"][:10]), f"{int(bm_row['gain']):+d} places (P{int(bm_row['grid'])}→P{int(bm_row['positionOrder'])})", icon="🚀", accent=PAPAYA, sub_color="#ffd180")
    with k4:
        fl_rows = res_df[res_df["fastestLapTime_sec"].notna()].sort_values("fastestLapTime_sec")
        if not fl_rows.empty:
            flr = fl_rows.iloc[0]
            kpi_card("Fastest Lap", str(flr["fastestLapTime"]), str(flr["full_name"]), icon="⚡", accent=GOLD, sub_color="#ffe97f")

    st.markdown("")
    tab1, tab2, tab3 = st.tabs(["🏆 Classification & Gains", "📈 Overtaking & Lap Pace", "🛠️ Pit Stop Speed"])

    with tab1:
        gc = res_df[res_df["grid"] > 0].copy()
        gc["gain"] = gc["grid"] - gc["positionOrder"]
        gc["short"] = gc["code"].fillna(gc["full_name"])
        gc["color"] = gc["gain"].apply(lambda g: "#39B54A" if g > 0 else ("#FF2E2E" if g < 0 else "#8B949E"))
        fig_g = go.Figure(go.Bar(
            x=gc["short"],
            y=gc["gain"],
            marker_color=gc["color"],
            text=gc["gain"].apply(lambda g: f"{int(g):+d}"),
            textposition="outside",
        ))
        fig_g.add_hline(y=0, line_color="rgba(255,255,255,0.4)", line_dash="dash")
        fig_g.update_layout(title="Who Climbed Up & Who Dropped Back? (Grid → Finish)", xaxis_title="Driver", yaxis_title="Places Gained / Lost")
        st.plotly_chart(style_plotly(fig_g, 330), width="stretch")
        chart_story("Read it in 2 seconds", "Green bars going UP mean a driver passed people during the race. Red bars going DOWN mean they lost positions from where they started.")

        st.dataframe(
            res_df[["positionOrder", "grid", "full_name", "constructor", "laps", "points", "time", "fastestLapTime", "status"]]
            .rename(columns={
                "positionOrder": "Pos", "grid": "Grid", "full_name": "Driver",
                "constructor": "Team", "laps": "Laps", "points": "Pts",
                "time": "Time / Gap", "fastestLapTime": "Fastest Lap", "status": "Status",
            }),
            width="stretch",
            hide_index=True,
        )

    with tab2:
        if sel_year < 1996:
            st.info("Lap-by-lap timing begins in the 1996 season. Pick 1996–2024 to watch the live race story!")
        else:
            laps_df = load_modern_laps() if sel_year >= 2020 else load_historical_laps()
            race_laps = laps_df[laps_df["raceId"] == sel_race_id].copy()
            if race_laps.empty:
                st.warning("No lap records found for this Grand Prix.")
            else:
                race_laps = race_laps.merge(drivers[["driverId", "code", "full_name"]], on="driverId", how="left")
                race_laps = race_laps.merge(res_df[["driverId", "constructor"]], on="driverId", how="left")
                race_laps["driver_label"] = race_laps["code"].fillna(race_laps["full_name"])

                top_drivers = res_df["driverId"].head(10).tolist()
                avail_labels = sorted(race_laps["driver_label"].dropna().unique().tolist())
                default_labels = race_laps[race_laps["driverId"].isin(top_drivers)]["driver_label"].dropna().unique().tolist()[:8]
                sel_drivers = st.multiselect("Pick Drivers to Track", avail_labels, default=default_labels)

                sub_laps = race_laps[race_laps["driver_label"].isin(sel_drivers)].copy()
                c1, c2 = st.columns(2)
                with c1:
                    fig_pos = px.line(sub_laps, x="lap", y="position", color="driver_label", title="Lap-by-Lap Race Battle (P1 at Top!)")
                    fig_pos.update_traces(line=dict(width=2.6))
                    fig_pos.update_yaxes(autorange="reversed", title="Position")
                    fig_pos.update_xaxes(title="Lap Number")
                    st.plotly_chart(style_plotly(fig_pos, 410), width="stretch")
                    chart_story("Read it in 2 seconds", "The top of the chart is 1st place. Every time two lines cross, that's an overtake or a pit stop shuffle!")
                with c2:
                    cap_val = float(sub_laps["LapTimeSeconds"].quantile(0.95)) if not sub_laps.empty else 150.0
                    clean_plot = sub_laps[sub_laps["LapTimeSeconds"] <= max(cap_val * 1.08, 120.0)]
                    fig_lt = px.line(clean_plot, x="lap", y="LapTimeSeconds", color="driver_label", title="Lap Time Speed Wave (lower = faster!)")
                    fig_lt.update_traces(line=dict(width=2.1))
                    fig_lt.update_yaxes(title="Seconds per Lap")
                    fig_lt.update_xaxes(title="Lap Number")
                    st.plotly_chart(style_plotly(fig_lt, 410), width="stretch")
                    chart_story("Read it in 2 seconds", "As cars burn heavy fuel they go faster (lines slope down). Sudden spikes usually mean a pit stop, traffic, or a Safety Car.")

    with tab3:
        if sel_year < 2011:
            st.info("Pit-stop duration logs begin in the 2011 season.")
        else:
            ps = (
                pit_stops[pit_stops["raceId"] == sel_race_id]
                .merge(drivers[["driverId", "full_name", "code"]], on="driverId", how="left")
                .sort_values(["lap", "stop"])
            )
            if ps.empty:
                st.warning("No pit-stop records for this race.")
            else:
                normal_ps = ps[~ps["duration_review"]]
                fastest_pit = normal_ps.sort_values("duration").iloc[0] if not normal_ps.empty else None
                if fastest_pit is not None:
                    kpi_card("Fastest Pit-Lane Time", f"{fastest_pit['duration']:.2f}s", f"{fastest_pit['full_name']} · Lap {int(fastest_pit['lap'])}", icon="⚡", accent=F1_RED)
                    st.markdown("")

                fig_ps = px.scatter(
                    normal_ps, x="lap", y="duration", color="code", size="stop",
                    hover_data=["full_name", "stop"],
                    title="When Did Everyone Pit & How Fast Was It? (Normal Stops Only)",
                )
                fig_ps.update_yaxes(title="Pit-Lane Duration (seconds)")
                fig_ps.update_xaxes(title="Lap Number")
                st.plotly_chart(style_plotly(fig_ps, 370), width="stretch")
                chart_story("Read it in 2 seconds", "Dots clustered around the same lap show the popular pit window. Lower dots mean quicker pit-lane stops!")
                st.dataframe(
                    ps[["full_name", "stop", "lap", "duration", "duration_review"]].rename(columns={
                        "full_name": "Driver", "stop": "Stop #", "lap": "Lap",
                        "duration": "Duration (s)", "duration_review": "Long Red-Flag Stop (>120s)",
                    }),
                    width="stretch",
                    hide_index=True,
                )
