<div align="center">

# 🏎️ F1 RaceIQ

**Formula 1 Analytics · Predictive Machine Learning · Race Strategy Simulation**

*From 75+ years of raw Grand Prix telemetry to race-day pit-wall intelligence.*

[![Live Demo](https://img.shields.io/badge/LAUNCH_F1_RACEIQ-LIVE_APP-E10600?style=for-the-badge&logo=streamlit&logoColor=white)](https://f1-raceiq-mblhovvylrylerhyfsiuhg.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.14-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-ML_Engine-FF6600?style=for-the-badge)](https://xgboost.readthedocs.io/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Pipelines-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Plotly](https://img.shields.io/badge/Plotly-Interactive_Charts-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)](https://plotly.com/)

<br/>

**[🌐 Open Live Dashboard](https://f1-raceiq-mblhovvylrylerhyfsiuhg.streamlit.app/)** · No installation required · Works in any browser

</div>

---

## 🔥 What Is F1 RaceIQ?

**F1 RaceIQ** is an end-to-end **Formula 1 data science and machine learning platform** built to feel like a real team pit-wall screen — backed by strict, interview-grade data engineering.

Instead of stopping at basic plots, it integrates **historical (1950–2024)**, **modern extended (2025 + partial 2026\*)**, **tyre strategy (2018–2022)**, and **weather telemetry (2018–2023)** data into a complete pipeline:

> **Clean Data → Verified ID Mapping → Leakage-Free Features → Chronological ML → Strategy Simulation → Interactive Broadcast UI**

---

## 🚦 How It Works

```text
[Raw F1 Data (1950–2026*)]
          │
          ▼
[Data Cleaning & Verified ID Mapping]
          │
          ▼
[Causal Feature Engineering (Zero Leakage)]
          │
          ▼
[Chronological ML (XGBoost · Random Forest · Ridge)]
          │
          ▼
[Race Strategy Simulator (1-Stop vs 2-Stop)]
          │
          ▼
[7-Page Interactive Streamlit Dashboard]
```

---

## 🖥️ Inside the 7-Page Broadcast Dashboard

Every page features its own **custom F1 atmospheric backdrop**, dark glassmorphic styling, **plain-English explanations**, and **"Read it in 2 seconds"** chart takeaways — accessible to both hardcore F1 fans and technical recruiters.

| Page | What You Can Do |
|---|---|
| **🏠 Home Command Center** | Universe KPIs (1950–2026\*), calendar growth, Hall of Fame winners, AI brain snapshot & simple module guide |
| **🏁 Race Explorer** | Relive any Grand Prix — **P2 · P1 · P3 podium cards**, position-gain bars, overtaking traces, lap pace waves & pit-stop durations |
| **📊 Performance Analytics** | **"Know Your Drivers"** team-color strips, head-to-head points battles, constructor dominance & qualifying vs race climbers |
| **🛞 Tyre & Weather Lab** | Soft/Medium/Hard life distributions, fuel-adjusted wear slopes, track heat impact & rain-affected race telemetry |
| **⛽ Pit Stop Predictor** | Spacious 3-step live race setup → **Team Radio callout** (`BOX! BOX! BOX!` vs `STAY OUT`), probability gauge & key feature clues |
| **🧠 Strategy Simulator** | Optimize **1-stop vs 2-stop** dry strategies respecting F1's 2-compound rule — Trophy Winner banner, Gantt stint timeline & gap charts |
| **🧪 ML Model Insights** | Plain-English breakdown of **all 5 models & why we picked them**, full metric tables, residuals, confusion matrices & leakage audit |

---

## 📊 Data Coverage at a Glance

| Dataset | Coverage | Key Highlights |
|---|---|---|
| **Primary Historical (Ergast)** | 1950–2024 | **14 cleaned tables** · 1,125 races · 589,081 lap times · 11,371 pit stops · 26,759 results |
| **Modern Extension** | 2025 (24 R) + 2026 (3 R\*) | String-to-numeric ID mapping: `861` exact drivers + `18` new · `212` exact teams + `audi`, `cadillac` · `77` circuits + `madring` |
| **Tyre Strategy** | 2018–2022 | **4,611 stints** cleaned (`3,574` valid dry stints across Soft/Medium/Hard tiers) |
| **Weather Telemetry** | 2018–2023 | **17,632 clean observations** across 120 rounds (`582` exact duplicate rows removed) |
| **Alternate Historical** | Subset backup | Kept untouched as reference — **never** concatenated or duplicated into training |

*\*2026 is a partial 3-round snapshot, clearly flagged in the UI and excluded from historical ML training.*

---

## 🧠 Machine Learning Models (Strict Chronological Validation)

No random row splitting — every model trains on **older seasons**, tunes on the **middle season**, and takes its final exam on an **unseen future season**:

| Task | Split (Train / Val / Test) | Best Model | Validation | Final Test (Unseen) |
|---|---|---|---|---|
| **Lap Time Prediction** (`LapTimeSeconds`) | 2020–22 / 2023 / **2024** *(23,361 laps)* | **XGBoost (Residual Delta)** | MAE `0.604s` · RMSE `1.302s` · R² `0.986` | **MAE `0.658s`** · RMSE `1.540s` · R² **`0.977`** |
| **Pit Stop Predictor** *(next 3 laps)* | 2020–22 / 2023 / **2024** *(25,775 laps)* | **XGBoost Classifier** (`t=0.535`) | AUC `0.753` · F1 `0.356` | **AUC `0.754`** · F1 `0.297` |
| **Stint Length Prediction** (`StintLen`) | 2018–20 / 2021 / **2022** *(404 stints)* | **XGBoost Regressor** | MAE `7.22 L` · RMSE `9.07 L` · R² `0.356` | MAE `8.14 L` *(RF: `7.53 L`, R² `0.129`)* |
| **Tyre Degradation** *(2018–22 dry slope)* | 2018–20 / 2021 / **2022** *(370 stints)* | **Ridge Regression** | MAE `0.055 s/L` · RMSE `0.079` | MAE `0.097 s/L` *(high stint noise)* |
| **Derived Stint Wear** *(2020–24 laps)* | 2020–22 / 2023 / **2024** *(1,060 stints)* | **Random Forest Regressor** | MAE `0.073 s/L` · R² `0.046` | MAE `0.098 s/L` |

### 💡 Standout Engineering Highlight
> **Residual Target Learning for Lap Times:** Instead of asking XGBoost to predict raw 90-second lap times from scratch (where tree models struggle to extrapolate when new cars get faster across seasons), we predict the **delta relative to the causal 3-lap rolling average** (`LapTimeSeconds - prev_rolling3_mean`).
>
> **Result:** Eliminated season-to-season pace drift and cut unseen 2024 test MAE by **10.7%** (`0.737s → 0.658s`)!

Full comparisons across Naive Baselines, Ridge/Logistic Regression, Random Forest, and XGBoost live in [`reports/model_metrics.json`](reports/model_metrics.json) and inside **Page 7 (ML Model Insights)**.

---

## 🛡️ Data Hygiene & Zero-Leakage Guarantees

- **Raw data untouched** — cleaning is 100% reproducible via [`src/data_processing.py`](src/data_processing.py).
- **Verified ID crosswalks** — modern string IDs (`liam_lawson`, `audi`, etc.) never merge directly against numeric Ergast IDs.
- **Strict leakage guards** — [`src/feature_engineering.py`](src/feature_engineering.py) raises hard assertions if any forbidden/future column enters features.
- **Unverified columns blocked** — `fuel_slope`, `fuel_bias`, `deg_slope`, `deg_bias`, `lag_slope_mean`, `lag_bias_mean`, and final race `Position` are never used as predictors.
- **Purely causal rolling lags** — rolling averages use shifted past laps only, never peeking at future laps or full-race medians.
- **Train-only fitting** — imputers, scalers, one-hot encoders, and circuit pit-window priors are fitted exclusively on training years.
- **Abnormal laps preserved & isolated** — `639` laps `>180s` and `568` race-wide candidate interruption rows are flagged, preserved in processed tables, and excluded from normal-lap training.

---

## 🗂️ Project Architecture

```text
F1-RaceIQ/
├── assets/                          # 7 custom dark F1 atmospheric page backgrounds
├── data/
│   ├── raw/                         # Untouched source CSVs (git-ignored)
│   ├── processed/                   # Cleaned tables, ID mappings, weather & tyre datasets
│   └── ml_ready/                    # Leakage-safe task datasets (git-ignored, rebuilt via main.py)
├── src/
│   ├── data_processing.py           # Cleaning, ID mapping & ML dataset builder
│   ├── feature_engineering.py       # Leakage assertions, TaskSpecs & chronological splits
│   ├── train_models.py              # Training, validation, residual XGBoost & artifact export
│   ├── prediction.py                # Reproducible inference wrappers for saved pipelines
│   └── strategy_simulator.py        # 1-stop vs 2-stop analytical race strategy optimizer
├── models/                          # Saved joblib pipelines & model_metadata.json
├── reports/                         # Data inventory, quality report & diagnostic CSVs
├── notebooks/                       # 6 documented cleaning, EDA, modeling & strategy notebooks
├── app/
│   ├── Home.py                      # Page 1: Home Command Center
│   ├── ui_helpers.py                # Broadcast glassmorphic theme, background loader & Plotly helpers
│   └── pages/
│       ├── 1_Race_Explorer.py       # Page 2: Race Explorer (1950–2026*)
│       ├── 2_Performance_Analytics.py # Page 3: Driver & Constructor Comparisons
│       ├── 3_Tyre_Analytics.py      # Page 4: Tyre & Weather Lab
│       ├── 4_Pit_Stop_Predictor.py  # Page 5: Live Pit-Stop Predictor
│       ├── 5_Strategy_Simulator.py  # Page 6: 1-Stop vs 2-Stop Strategy Simulator
│       └── 6_ML_Model_Insights.py   # Page 7: Model Evaluation & Explainability
├── .streamlit/config.toml           # Dark racing UI configuration
├── main.py                          # CLI runner (--step data | train | all)
├── requirements.txt
└── README.md
```

---

## ⚙️ Run Locally

```powershell
# 1. Clone the repository
git clone https://github.com/<YOUR-USERNAME>/F1-RaceIQ.git
cd F1-RaceIQ

# 2. Create & activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch the dashboard
streamlit run app/Home.py

# Optional: rebuild processed data & retrain models (requires data/raw/)
python main.py --step all
```

---

## ⚠️ Honest Limitations & Transparency

- **Analytical Strategy Simulator:** Combines trained ML tyre-degradation and stint-length models with explicit F1 physics (~`0.055 s/lap` fuel burn, non-linear cliff penalty past 85% effective life, configurable pit-lane loss, and the mandatory 2-compound dry-race rule). It is **not** a proprietary Formula 1 team real-time strategy supercomputer.
- **Public Ergast lap times** omit live tyre compound, fuel load, and official SC/VSC flags — abnormal laps are cleanly filtered from normal-lap training rather than fabricated.
- **Noisy stint-level degradation:** Real tyre slopes mix rubber wear, traffic, track evolution, and fuel effects; we report honest R² values instead of cherry-picking or leaking targets.
- **Unpredictable race events** (crashes, sudden rain showers, rival undercut reactions) cannot be predicted purely from pre-lap historical telemetry.

---

<div align="center">

### 🏆 Built with Passion for Data & Motorsport

**Data → Analytics → Machine Learning → Race Strategy**

[![Launch F1 RaceIQ](https://img.shields.io/badge/RACE_NOW-OPEN_F1_RACEIQ-E10600?style=for-the-badge&logo=streamlit&logoColor=white)](https://f1-raceiq-mblhovvylrylerhyfsiuhg.streamlit.app/)

*From raw Grand Prix telemetry to race-day intelligence.*

</div>
