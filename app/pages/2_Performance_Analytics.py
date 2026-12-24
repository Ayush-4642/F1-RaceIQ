"""Page 3 — Performance Analytics."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from ui_helpers import (
    F1_RED,
    GOLD,
    MERC_TEAL,
    PAPAYA,
    chart_story,
    get_team_color,
    hero,
    inject_theme,
    load_core_tables,
    section_header,
    simple_guide,
    style_plotly,
)

st.set_page_config(page_title="Performance Analytics · F1 RaceIQ", page_icon="📊", layout="wide")
inject_theme("bg_performance.jpg", overlay_alpha=0.72)

hero(
    "📊 PERFORMANCE ANALYTICS",
    "Know Your Drivers & Teams — Head-to-head battles, championship momentum, and Sunday overtaking masters.",
    badge="DRIVERS · CONSTRUCTORS · QUALI VS RACE",
)

simple_guide(
    "What happens on this page? (Super simple!)",
    "Pick a range of years below, then jump between 3 fun battles: "
    "<b>1) Driver vs Driver</b> (who won more points & trophies?), "
    "<b>2) Team vs Team</b> (which car dominated?), and "
    "<b>3) Saturday vs Sunday</b> (who is fast in Qualifying vs who climbs places in the real race!).",
    icon="⚔️",
)

core = load_core_tables()
races = core["races"]
results = core["results"].merge(races[["raceId", "year", "round"]], on="raceId", how="left")
drivers = core["drivers"]
constructors = core["constructors"]

st.markdown('<div class="f1-panel-head">📅 Pick Your Era</div>', unsafe_allow_html=True)
c_yr1, c_yr2 = st.columns(2)
with c_yr1:
    start_year = st.slider("From Season", 1950, 2024, 2018)
with c_yr2:
    end_year = st.slider("To Season", start_year, 2024, 2024)

res_win = (
    results[(results["year"] >= start_year) & (results["year"] <= end_year)]
    .merge(drivers[["driverId", "full_name", "code"]], on="driverId", how="left")
    .merge(constructors[["constructorId", "name"]].rename(columns={"name": "constructor"}), on="constructorId", how="left")
)

tab1, tab2, tab3 = st.tabs(["🪖 Know Your Drivers (Compare)", "🏗️ Constructor Wars", "⚡ Qualifying vs Race"])

with tab1:
    simple_guide(
        "Driver vs Driver — In plain words",
        "Each colorful banner below matches a driver's team color! Higher <b>Points</b>, <b>Wins</b>, and <b>Podiums</b> mean stronger seasons. "
        "Lower <b>Avg Finish</b> is better (P1 beats P10!).",
        icon="🏎️",
    )
    top_d_names = res_win.groupby("full_name")["points"].sum().sort_values(ascending=False).head(40).index.tolist()
    sel_drivers = st.multiselect("Pick Drivers to Compare (best with 2–5)", top_d_names, default=top_d_names[:4])

    if sel_drivers:
        d_sub = res_win[res_win["full_name"].isin(sel_drivers)].copy()
        agg_d = (
            d_sub.groupby("full_name", as_index=False)
            .agg(
                Races=("raceId", "nunique"),
                Points=("points", "sum"),
                Wins=("positionOrder", lambda s: int((s == 1).sum())),
                Podiums=("positionOrder", lambda s: int((s <= 3).sum())),
                Avg_Grid=("grid", "mean"),
                Avg_Finish=("positionOrder", "mean"),
                DNFs=("finished", lambda s: int((~s).sum())),
                Main_Team=("constructor", lambda s: s.mode().iloc[0] if not s.mode().empty else "F1"),
            )
            .sort_values("Points", ascending=False)
            .reset_index(drop=True)
        )
        agg_d["Avg_Grid"] = agg_d["Avg_Grid"].round(2)
        agg_d["Avg_Finish"] = agg_d["Avg_Finish"].round(2)

        # Team-color vertical strips (inspired by Know Your Drivers!)
        cols = st.columns(min(len(agg_d), 5))
        for col, (_, row) in zip(cols, agg_d.head(5).iterrows()):
            tc = get_team_color(row["Main_Team"])
            with col:
                st.markdown(
                    f'<div class="f1-driver-strip" style="--tc:{tc}">'
                    f'<div class="ds-team">{row["Main_Team"]}</div>'
                    f'<div class="ds-name">{row["full_name"]}</div>'
                    f'<div class="ds-stats">'
                    f'<span>🏆 {int(row["Wins"])} W</span>'
                    f'<span>🥂 {int(row["Podiums"])} P</span>'
                    f'<span><b>{int(row["Points"])}</b> pts</span>'
                    f'</div></div>',
                    unsafe_allow_html=True,
                )

        st.markdown("")
        d_season = (
            d_sub.groupby(["year", "full_name"], as_index=False)
            .agg(points=("points", "sum"), wins=("positionOrder", lambda s: int((s == 1).sum())))
        )
        color_map = {r["full_name"]: get_team_color(r["Main_Team"]) for _, r in agg_d.iterrows()}

        col1, col2 = st.columns(2)
        with col1:
            fig_p = px.line(
                d_season, x="year", y="points", color="full_name", markers=True,
                color_discrete_map=color_map,
                title=f"Season Points Battle ({start_year}–{end_year})",
            )
            fig_p.update_traces(line=dict(width=3), marker=dict(size=8))
            st.plotly_chart(style_plotly(fig_p, 390), width="stretch")
            chart_story("Read it in 2 seconds", "The highest line won the most points that year. A steep jump means the driver suddenly got a rocket-ship car or hit peak form!")
        with col2:
            fig_b = px.bar(
                agg_d, x="full_name", y=["Wins", "Podiums"], barmode="group",
                color_discrete_sequence=[GOLD, MERC_TEAL],
                title="Total Wins vs Podiums in This Era",
            )
            st.plotly_chart(style_plotly(fig_b, 390), width="stretch")
            chart_story("Read it in 2 seconds", "Gold bars = 1st-place trophies. Teal bars = Top-3 champagne finishes (including wins).")

        st.dataframe(agg_d, width="stretch", hide_index=True)

with tab2:
    simple_guide(
        "Constructor Wars — Which Team Built the Fastest Car?",
        "In Formula 1, <b>two drivers score points for one team</b>. This chart shows which factories ruled each era and how dominance shifts when the rules change!",
        icon="🏭",
    )
    c_season = (
        res_win.groupby(["year", "constructor"], as_index=False)
        .agg(
            points=("points", "sum"),
            wins=("positionOrder", lambda s: int((s == 1).sum())),
            podiums=("positionOrder", lambda s: int((s <= 3).sum())),
        )
    )
    top_teams = c_season.groupby("constructor")["points"].sum().sort_values(ascending=False).head(10).index.tolist()
    sel_teams = st.multiselect("Select Constructors", top_teams, default=top_teams[:5])
    if sel_teams:
        t_sub = c_season[c_season["constructor"].isin(sel_teams)]
        t_colors = {t: get_team_color(t) for t in sel_teams}

        c_l, c_r = st.columns([1.35, 1])
        with c_l:
            fig_t = px.line(
                t_sub, x="year", y="points", color="constructor", markers=True,
                color_discrete_map=t_colors,
                title=f"Team Points Trajectory ({start_year}–{end_year})",
            )
            fig_t.update_traces(line=dict(width=3.2), marker=dict(size=8))
            st.plotly_chart(style_plotly(fig_t, 410), width="stretch")
            chart_story("Read it in 2 seconds", "Watch the colors swap places at the top — whenever new car rules hit, a fresh team often jumps ahead!")
        with c_r:
            t_tot = t_sub.groupby("constructor", as_index=False).agg(wins=("wins", "sum"), podiums=("podiums", "sum"), points=("points", "sum")).sort_values("wins")
            fig_tw = px.bar(
                t_tot, x="wins", y="constructor", orientation="h", color="constructor",
                color_discrete_map=t_colors, text="wins",
                title="Total Wins by Team",
            )
            fig_tw.update_traces(textposition="outside")
            fig_tw.update_layout(showlegend=False, xaxis_title="Race Wins", yaxis_title="")
            st.plotly_chart(style_plotly(fig_tw, 410), width="stretch")
            chart_story("Read it in 2 seconds", "Each horizontal bar adds up every Grand Prix victory the team took in your chosen years.")

with tab3:
    simple_guide(
        "Saturday Speed (Qualifying) vs Sunday Magic (Race)",
        "Some drivers are super fast on <b>one flying lap</b> on Saturday. Others are <b>Sunday sharks</b> who climb way up the order during the full race! "
        "Dots <b>below the dashed line</b> mean the driver usually finishes BETTER than where they started.",
        icon="🚀",
    )
    q_sub = res_win[(res_win["grid"] > 0) & (res_win["positionOrder"] > 0)].copy()
    q_sub["pos_gained"] = q_sub["grid"] - q_sub["positionOrder"]
    agg_q = (
        q_sub.groupby("full_name", as_index=False)
        .agg(
            starts=("raceId", "nunique"),
            avg_grid=("grid", "mean"),
            avg_finish=("positionOrder", "mean"),
            avg_pos_gained=("pos_gained", "mean"),
        )
    )
    agg_q = agg_q[agg_q["starts"] >= 10].sort_values("avg_pos_gained", ascending=False)

    ql, qr = st.columns([1.3, 1])
    with ql:
        fig_q = px.scatter(
            agg_q, x="avg_grid", y="avg_finish", size="starts", color="avg_pos_gained",
            hover_name="full_name", color_continuous_scale="RdYlGn",
            title="Start Position vs Finish Position (10+ Starts)",
        )
        fig_q.add_shape(type="line", x0=1, y0=1, x1=20, y1=20, line=dict(color="rgba(255,255,255,0.45)", dash="dash"))
        fig_q.update_xaxes(title="Avg Starting Grid (lower = faster Saturday)")
        fig_q.update_yaxes(title="Avg Finish Position (lower = better Sunday)")
        st.plotly_chart(style_plotly(fig_q, 440), width="stretch")
        chart_story("Read it in 2 seconds", "Green dots BELOW the dashed line = Sunday climbers who gain spots! Bigger dots = more races started.")

    with qr:
        top_gainers = pd.concat([agg_q.head(6), agg_q.tail(6)]).sort_values("avg_pos_gained")
        colors_g = ["#39B54A" if v >= 0 else "#FF2E2E" for v in top_gainers["avg_pos_gained"]]
        fig_gl = go.Figure(go.Bar(
            x=top_gainers["avg_pos_gained"].round(2),
            y=top_gainers["full_name"],
            orientation="h",
            marker_color=colors_g,
            text=top_gainers["avg_pos_gained"].map(lambda v: f"{v:+.2f}"),
            textposition="outside",
        ))
        fig_gl.add_vline(x=0, line_color="rgba(255,255,255,0.45)", line_dash="dash")
        fig_gl.update_layout(title="Biggest Average Climbers vs Droppers", xaxis_title="Avg Places Gained / Lost", yaxis_title="")
        st.plotly_chart(style_plotly(fig_gl, 440), width="stretch")
        chart_story("Read it in 2 seconds", "Green = passes more cars on Sunday. Red = often starts high and slips back (bad luck, DNFs, or slower race pace).")
