"""Page 7 — ML Model Insights & Plain-English Explainability."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from ui_helpers import (
    ASTON_GREEN,
    DIAG,
    F1_RED,
    GOLD,
    MERC_TEAL,
    PAPAYA,
    RB_BLUE,
    chart_story,
    hero,
    inject_theme,
    kpi_card,
    load_reports,
    module_tile,
    section_header,
    simple_guide,
    style_plotly,
)

st.set_page_config(page_title="ML Model Insights · F1 RaceIQ", page_icon="🧪", layout="wide")
inject_theme("bg_model_insights.jpg", overlay_alpha=0.74)

hero(
    "🧪 ML MODEL INSIGHTS",
    "Look under the hood — Every AI model we built, WHY we picked it, and how accurate it really is (explained in plain English!).",
    badge="EXPLAINABLE AI · ZERO DATA LEAKAGE",
)

simple_guide(
    "How did we test our AI fairly? (Baby-simple explanation!)",
    "Imagine giving a student the <b>exact same exam questions they already studied</b> — they'd cheat and score 100%! "
    "Instead, we <b>NEVER mix past and future laps</b>. Our AI studies older seasons, practices on the middle season, "
    "and takes its <b>REAL final test on a brand-new future season it has never seen!</b>",
    icon="🎓",
)

dq, mm = load_reports()

section_header("Our 5 AI Models — Which One We Chose & Why")

plain_cards = [
    (
        "1. Lap Time Guesser",
        mm["lap_time"]["best_model"],
        f"Off by only ±{mm['lap_time']['models'][mm['lap_time']['best_model']]['test']['mae']:.2f}s/lap on unseen 2024 races!",
        "Instead of guessing the whole 90-second lap from scratch, it guesses the tiny SPEED CHANGE from the last 3 laps. That stopped season-to-season drift and beat Random Forest by 10.7%!",
        F1_RED,
    ),
    (
        "2. Pit Stop Radar",
        mm["pit_stop_next_3_laps"]["best_model"],
        f"ROC-AUC {mm['pit_stop_next_3_laps']['models'][mm['pit_stop_next_3_laps']['best_model']]['test']['roc_auc']:.2f} on 2024",
        "Watches tyre age, track, and lap drop-off to warn if a car will BOX within the next 3 laps. XGBoost won on 2023 validation because it handles rare events (~9% pit rate) well!",
        PAPAYA,
    ),
    (
        "3. Stint Life Guesser",
        mm["stint_length"]["best_model"],
        f"Val ±{mm['stint_length']['models'][mm['stint_length']['best_model']]['val']['mae']:.1f} laps (Test ±{mm['stint_length']['models'][mm['stint_length']['best_model']]['test']['mae']:.1f} L)",
        "Predicts how many laps a tyre set will last before pitting. XGBoost learns compound (Soft/Med/Hard) × circuit patterns best — 2022 dropped slightly because F1 switched to brand-new 18-inch tyres!",
        GOLD,
    ),
    (
        "4. Tyre Wear Estimator",
        mm["tyre_degradation"]["best_model"],
        f"Val ±{mm['tyre_degradation']['models'][mm['tyre_degradation']['best_model']]['val']['mae']:.3f} s/lap",
        "Stint-level wear slopes are super noisy (traffic, track grip, fuel!). Simple Ridge Regression beat fancy trees on validation because it avoids memorizing noise — honesty beats fake accuracy!",
        MERC_TEAL,
    ),
    (
        "5. Derived Stint Wear Check",
        mm["derived_stint_deg_2020_2024"]["best_model"],
        f"Val R² +{mm['derived_stint_deg_2020_2024']['models'][mm['derived_stint_deg_2020_2024']['best_model']]['val']['r2']:.3f} (2020–24)",
        "Cross-checked degradation using our own clean lap times (no third-party slopes!). Random Forest slightly beat guessing the median on 2023 validation.",
        RB_BLUE,
    ),
]

c_row1 = st.columns(3)
for col, (t, m, score, why, acc) in zip(c_row1, plain_cards[:3]):
    with col:
        module_tile(
            f"{t}  ·  <span style='color:{acc}'>{m}</span>",
            f"<b>Score:</b> {score}<br><b>Why we picked it:</b> {why}",
            accent=acc,
        )

st.markdown("")
c_row2 = st.columns(2)
for col, (t, m, score, why, acc) in zip(c_row2, plain_cards[3:]):
    with col:
        module_tile(
            f"{t}  ·  <span style='color:{acc}'>{m}</span>",
            f"<b>Score:</b> {score}<br><b>Why we picked it:</b> {why}",
            accent=acc,
        )

section_header("Deep Dive — Compare Every Algorithm Side-by-Side")

task_labels = {
    "lap_time": "1. Lap Time Prediction (Regression · 2020–2024)",
    "pit_stop_next_3_laps": "2. Pit Stop Prediction — Next 3 Laps (Classification · 2020–2024)",
    "stint_length": "3. Stint Length Prediction (Regression · 2018–2022)",
    "tyre_degradation": "4. Tyre Degradation Prediction (Regression · 2018–2022)",
    "derived_stint_deg_2020_2024": "5. Derived Stint Degradation Cross-Check (Regression · 2020–2024)",
}

sel_key = st.selectbox("Pick an AI Task to Inspect", list(task_labels.keys()), format_func=lambda k: task_labels[k])
info = mm[sel_key]
sp = info["split"]

k1, k2, k3, k4 = st.columns(4)
with k1:
    kpi_card("Winner Model", info["best_model"], f"Saved: {info['model_file']}", icon="🏆", accent=GOLD, sub_color="#ffe97f")
with k2:
    kpi_card("Training Data", f"{sp['train_rows']:,}", f"Years: {sp['train_years']}", icon="📚", accent=RB_BLUE, sub_color="#9ec5ff")
with k3:
    kpi_card("Practice (Val)", f"{sp['val_rows']:,}", f"Year: {sp['val_years']}", icon="🧪", accent=PAPAYA, sub_color="#ffd180")
with k4:
    kpi_card("Final Exam (Test)", f"{sp['test_rows']:,}", f"Unseen year: {sp['test_years']}", icon="🎯", accent=ASTON_GREEN, sub_color="#7ee7a8")

st.markdown("")
rows = []
for mname, mdata in info["models"].items():
    if info["task_type"] == "regression":
        va, te = mdata["val"], mdata["test"]
        rows.append({
            "Model": mname, "Winner": "⭐" if mname == info["best_model"] else "",
            "Val MAE": va["mae"], "Val RMSE": va["rmse"], "Val R²": va["r2"],
            "Test MAE": te["mae"], "Test RMSE": te["rmse"], "Test R²": te["r2"],
            "Train Time (s)": mdata["fit_sec"],
        })
    else:
        va, te = mdata["val"], mdata["test"]
        rows.append({
            "Model": mname, "Winner": "⭐" if mname == info["best_model"] else "",
            "Threshold": mdata["threshold"],
            "Val AUC": va["roc_auc"], "Val F1": va["f1"],
            "Test Acc": te["accuracy"], "Test Prec": te["precision"],
            "Test Rec": te["recall"], "Test F1": te["f1"],
            "Test AUC": te["roc_auc"], "Test PR-AUC": te["pr_auc"],
            "Train Time (s)": mdata["fit_sec"],
        })

st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

col_l, col_r = st.columns(2)
fi_path = DIAG / f"{sel_key}_feature_importance.csv"
pred_path = DIAG / f"{sel_key}_test_predictions.csv"

with col_l:
    if fi_path.exists():
        fi_df = pd.read_csv(fi_path).head(15).sort_values("importance")
        fig_fi = px.bar(
            fi_df, x="importance", y="feature", orientation="h",
            title=f"Biggest Clues the AI Uses ({info['best_model']})",
            color_discrete_sequence=[F1_RED],
        )
        st.plotly_chart(style_plotly(fig_fi, 410), width="stretch")
        chart_story("Read it in 2 seconds", "The longest bars at the top matter most when the AI makes a prediction!")

with col_r:
    if pred_path.exists():
        pdf = pd.read_csv(pred_path)
        if info["task_type"] == "regression":
            fig_sc = px.scatter(
                pdf, x="actual", y="predicted", opacity=0.45,
                title="Final Exam: Real Value vs AI Guess",
                color_discrete_sequence=[MERC_TEAL],
            )
            mn = float(min(pdf["actual"].min(), pdf["predicted"].min()))
            mx = float(max(pdf["actual"].max(), pdf["predicted"].max()))
            fig_sc.add_shape(type="line", x0=mn, y0=mn, x1=mx, y1=mx, line=dict(color=F1_RED, dash="dash", width=2.5))
            st.plotly_chart(style_plotly(fig_sc, 410), width="stretch")
            chart_story("Read it in 2 seconds", "Dots right on the red dashed line mean the AI guessed PERFECTLY!")
        else:
            cm = info["models"][info["best_model"]]["test"]["confusion_matrix"]
            fig_cm = go.Figure(data=go.Heatmap(
                z=cm,
                x=["AI: Stay Out", "AI: Pit ≤3L"],
                y=["Real: Stay Out", "Real: Pit ≤3L"],
                text=cm, texttemplate="%{text:,}", colorscale="Reds",
            ))
            fig_cm.update_layout(title=f"Scoreboard Matrix (2024 Test, cutoff={info['best_threshold']:.2f})")
            st.plotly_chart(style_plotly(fig_cm, 410), width="stretch")
            chart_story("Read it in 2 seconds", "Top-left = stayed out correctly. Bottom-right = caught the real pit stop in advance!")

if info["task_type"] == "regression" and pred_path.exists():
    pdf = pd.read_csv(pred_path)
    fig_res = px.histogram(
        pdf, x="residual", nbins=60,
        title="How Close Were Our Guesses? (Error = Real − Predicted)",
        color_discrete_sequence=[PAPAYA],
    )
    fig_res.add_vline(x=0, line_dash="dash", line_color="white")
    st.plotly_chart(style_plotly(fig_res, 320), width="stretch")
    chart_story("Read it in 2 seconds", "A tall skinny spike right around ZERO means almost all guesses were super close to reality!")
elif info["task_type"] == "classification" and pred_path.exists():
    pdf = pd.read_csv(pred_path)
    fig_prob = px.histogram(
        pdf, x="prob", color=pdf["actual"].map({0: "Real: Stay Out", 1: "Real: Pit Next 3 Laps"}),
        nbins=50, barmode="overlay", opacity=0.68,
        title="AI Confidence Score: Stay Out vs Real Pit Stops (2024)",
        color_discrete_map={"Real: Stay Out": "#58A6FF", "Real: Pit Next 3 Laps": "#FF2E2E"},
    )
    st.plotly_chart(style_plotly(fig_prob, 320), width="stretch")
    chart_story("Read it in 2 seconds", "When real pit stops (red) pile up on the right and stay-outs (blue) pile up on the left, the AI is separating them cleanly!")

section_header("Honest Rules & Real-World Limits")
g1, g2, g3 = st.columns(3)
with g1:
    module_tile("🛡️ Zero Cheating (No Leakage)", "Past laps only, never future laps. Scalers, encoders & circuit averages are learned ONLY on older training years.", accent=ASTON_GREEN)
with g2:
    module_tile("🚫 Mystery Columns Blocked", "We blocked unverified tyre columns (fuel_slope, deg_slope, lag_slope_mean) and final race Position from being used as clues.", accent=PAPAYA)
with g3:
    module_tile("⚠️ What AI Can't Know", "Surprise crashes, sudden rain, Safety Cars, or live rival team radio aren't inside public historical data — no model is 100%!", accent=F1_RED)
