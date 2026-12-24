# F1 RaceIQ 🏎️

**Formula 1 Historical & Modern Analytics, Machine Learning Prediction & Race Strategy Simulation Platform.**

An end-to-end data science and ML portfolio project integrating historical (1950–2024), modern extended (2025 + partial 2026), tyre strategy (2018–2022), and weather telemetry (2018–2023) datasets with strict chronological validation, zero-leakage feature engineering, and a 7-page interactive Streamlit dashboard.

---

## Project Architecture

```text
F1-RaceIQ/
├── data/
│   ├── raw/
│   │   ├── historical/              # Primary Ergast F1 dataset (1950–2024, 14 CSVs)
│   │   ├── alternate_historical/    # Backup historical snapshot (not used for training)
│   │   ├── modern/                  # Extended modern dataset (incl. 2025 & partial 2026)
│   │   ├── tyre_strategy/           # 2018–2022 stint & compound dataset
│   │   └── weather/                 # 2018–2023 session weather telemetry
│   ├── processed/                   # 14 cleaned historical tables + ID mappings + weather + tyre
│   └── ml_ready/                    # Separate leakage-safe ML datasets per prediction task
├── src/
│   ├── data_processing.py           # Reproducible cleaning, ID mapping & integration pipeline
│   ├── feature_engineering.py       # Leakage guards, TaskSpecs & chronological splits
│   ├── train_models.py              # Model training, validation, testing & artifact saving
│   ├── prediction.py                # Reproducible inference wrappers for saved joblib models
│   └── strategy_simulator.py        # 1-stop vs 2-stop analytical race strategy optimizer
├── models/                          # Saved sklearn/XGBoost pipelines & metadata JSON
├── reports/
│   ├── dataset_inventory_raw.csv
│   ├── data_quality_report.json
│   ├── model_metrics.json
│   └── model_diagnostics/           # Feature importances & test predictions
├── notebooks/                       # 6 documented EDA, cleaning, modeling & strategy notebooks
├── app/
│   ├── Home.py                      # Page 1: Home Dashboard
│   ├── ui_helpers.py                # Shared F1 dark theme, loaders & Plotly styling
│   └── pages/
│       ├── 1_Race_Explorer.py       # Page 2: Race Explorer (1950–2026*)
│       ├── 2_Performance_Analytics.py # Page 3: Driver & Constructor Comparisons
│       ├── 3_Tyre_Analytics.py      # Page 4: Tyre & Weather Analytics
│       ├── 4_Pit_Stop_Predictor.py  # Page 5: Live Pit-Stop Probability Predictor
│       ├── 5_Strategy_Simulator.py  # Page 6: 1-Stop vs 2-Stop Strategy Simulator
│       └── 6_ML_Model_Insights.py   # Page 7: Evaluation, Residuals & Leakage Audit
├── main.py                          # CLI runner (--step data | train | all)
├── requirements.txt
└── README.md
```

---

## Setup & Execution

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run data processing + ML training pipeline
python main.py --step all

# 4. Launch the interactive Streamlit dashboard
streamlit run app/Home.py
```

---

## Data Hygiene & Leakage Prevention

1. **Raw data preserved**: Nothing under `data/raw/` is modified or overwritten.
2. **Verified ID mappings**: Modern string IDs map to historical numeric IDs (`861` exact drivers + `18` new 2025/2026 entries; `212` exact constructors + `audi`, `cadillac`; `77` exact circuits + `madring`).
3. **2026 incomplete snapshot flagged**: 2026 includes the first 3 completed rounds only and is excluded from historical ML training.
4. **Weather deduplication**: `582` exact duplicate rows removed (`18,214 -> 17,632`).
5. **Unverified columns excluded**: `fuel_slope`, `fuel_bias`, `deg_slope`, `deg_bias`, `lag_slope_mean`, `lag_bias_mean`, and final race `Position` are strictly forbidden as input predictors.
6. **Chronological splitting only**:
   - Lap Time & Pit Stop models: Train `2020–2022` | Val `2023` | Test `2024`
   - Tyre Degradation & Stint Length models: Train `2018–2020` | Val `2021` | Test `2022`
7. **Causal lagged features**: Previous rolling averages use shifted past laps only, computed without peeking at future laps or full-race medians.
8. **Train-only preprocessing**: Imputers, scalers, one-hot encoders, and circuit pit-window priors are fitted on training years only.

---

## Machine Learning Models

## Machine Learning Models (Strict Chronological Validation)

| Task | Split (Train / Val / Test) | Best Model | Val Score | Final Test Score |
|---|---|---|---|---|
| **Lap Time Prediction** (`LapTimeSeconds`) | 2020–22 / 2023 / 2024 (23,361 laps) | **XGBoost (Residual Delta)** | MAE `0.604s` · RMSE `1.302s` · R² `0.986` | MAE `0.658s` · RMSE `1.540s` · R² `0.977` |
| **Pit Stop Prediction** (next 3 laps) | 2020–22 / 2023 / 2024 (25,775 laps) | **XGBoost Classifier** (`t=0.535`) | AUC `0.753` · F1 `0.356` | AUC `0.754` · F1 `0.297` |
| **Stint Length Prediction** (`StintLen`) | 2018–20 / 2021 / 2022 (404 stints) | **XGBoost Regressor** | MAE `7.22 L` · RMSE `9.07 L` · R² `0.356` | MAE `8.14 L` (RF `7.53 L`, R² `0.129`) |
| **Tyre Degradation** (2018–22 dry slope) | 2018–20 / 2021 / 2022 (370 stints) | **Ridge Regression** | MAE `0.055 s/L` · RMSE `0.079` | MAE `0.097 s/L` (high stint noise) |
| **Derived Stint Deg** (2020–24 laps) | 2020–22 / 2023 / 2024 (1,060 stints) | **Random Forest Regressor** | MAE `0.073 s/L` · R² `0.046` | MAE `0.098 s/L` |

> **Engineering Insight:** Switching Lap Time Prediction from raw seconds to **residual learning** (`LapTimeSeconds - prev_rolling3_mean`) eliminated season-to-season pace drift and cut unseen 2024 test MAE by **10.7%** (`0.737s → 0.658s`). Full model comparisons (Naive, Ridge/Logistic, Random Forest, XGBoost) live in [reports/model_metrics.json](reports/model_metrics.json) and Page 7 (**ML Model Insights**).

---

## Limitations & Transparency

- **Analytical Strategy Simulator**: Combines trained ML tyre degradation and stint-length models with explicit F1 physics assumptions (~0.055 s/lap fuel burn, non-linear cliff penalty past 85% effective tyre life, configurable pit-lane time loss, and the mandatory 2-compound dry-race rule). It is **not** a proprietary Formula 1 team real-time strategy engine.
- **Public Ergast lap times** do not include live tyre compound, fuel load, or official SC/VSC flags. Abnormal laps (`>180s`) and race-wide candidate interruptions are flagged, preserved in processed tables, and excluded from normal-lap training.
- **Unexpected race events** (collisions, sudden rain showers, rival undercut responses) cannot be predicted solely from pre-lap historical telemetry.
