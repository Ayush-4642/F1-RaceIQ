"""Generate clean, modular Jupyter notebooks for F1 RaceIQ matching src/ pipelines."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": text.splitlines(keepends=True)}


def write_nb(filename: str, cells: list[dict]) -> None:
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.14"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    NB_DIR.mkdir(parents=True, exist_ok=True)
    with open(NB_DIR / filename, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)
    print(f"Wrote {NB_DIR / filename}")


def main() -> None:
    # 1. data_cleaning.ipynb
    write_nb("data_cleaning.ipynb", [
        md("# F1 RaceIQ — Data Cleaning & Integration Pipeline\n\nReproducible cleaning, validation, modern string-to-numeric ID mapping (2025 + partial 2026), weather deduplication, and leakage-safe ML-ready dataset generation."),
        code("import sys, json\nfrom pathlib import Path\nsys.path.insert(0, str(Path('..') / 'src'))\nimport data_processing\n\ndata_processing.main()\nwith open('../reports/data_quality_report.json') as f:\n    print(json.dumps(json.load(f), indent=2))"),
        md("## Findings & Validation Summary\n- Raw datasets under `data/raw/` remain untouched.\n- All 14 primary historical Ergast tables (1950–2024) are cleaned under `data/processed/*_clean.csv`.\n- Modern IDs map cleanly (`861` exact drivers + `18` new 2025/2026 rookies, `212` exact constructors + `audi`/`cadillac`, `77` exact circuits + `madring`).\n- Weather telemetry removes **582** exact duplicate rows (`18,214 -> 17,632`).\n- Unverified tyre slope columns are strictly excluded from model input features."),
    ])

    # 2. eda.ipynb
    write_nb("eda.ipynb", [
        md("# F1 RaceIQ — Exploratory Data Analysis\n\nExplores historical trends (1950–2025), lap-time distributions (2020–2024), pit-stop duration anomalies, and tyre/weather relationships (2018–2023)."),
        code("import pandas as pd, matplotlib.pyplot as plt, seaborn as sns\nsns.set_theme(style='darkgrid')\n\nraces = pd.read_csv('../data/processed/races_clean.csv')\nresults = pd.read_csv('../data/processed/results_clean.csv')\nlaps = pd.read_csv('../data/processed/modern_laps_enriched_2020_2024.csv')\ntyre = pd.read_csv('../data/processed/tyre_strategy_clean.csv')\nweather = pd.read_csv('../data/processed/weather_race_summary.csv')\n\nprint('Races:', races.shape, '| Modern Laps:', laps.shape, '| Tyre:', tyre.shape, '| Weather:', weather.shape)"),
        md("## Calendar Growth & Lap-Time Outlier Distribution\nWe inspect how many Grands Prix run per season and verify the abnormal >180s lap candidates before modeling."),
        code("fig, axes = plt.subplots(1, 2, figsize=(13, 4))\nraces.groupby('year').size().plot(ax=axes[0], color='#E10600', title='Grands Prix per Season (1950-2024)')\nlaps.loc[laps['is_normal_lap'], 'LapTimeSeconds'].hist(bins=60, ax=axes[1], color='#58A6FF')\naxes[1].set_title('Normal Green-Flag Lap Times (2020-2024)')\naxes[1].set_xlabel('LapTimeSeconds')\nplt.tight_layout(); plt.show()"),
        md("## Dry Tyre Stint Length by Compound Tier (2018–2022)"),
        code("dry = tyre[tyre['is_dry_stint'] & tyre['is_dry_compound'] & tyre['is_valid_stint_len']]\nplt.figure(figsize=(8, 4))\nsns.boxplot(data=dry, x='compound_tier', y='StintLen', order=['SOFT','MEDIUM','HARD'], palette=['#FF2E2E','#FFD400','#E6EDF3'])\nplt.title('Dry Stint Length by Compound Tier (2018-2022)')\nplt.show()"),
        md("## Key Takeaways\n- Modern 2020–2024 lap times show a tight green-flag distribution once abnormal >180s, race-wide candidate interruptions, and pit in/out laps are separated.\n- Dry stint lengths clearly increase from SOFT to MEDIUM to HARD, justifying compound tier as a core feature in tyre & strategy models."),
    ])

    # 3. lap_time_model.ipynb
    write_nb("lap_time_model.ipynb", [
        md("# F1 RaceIQ — Model 1: Lap Time Prediction\n\nPredicts `LapTimeSeconds` on clean green-flag laps (2020–2024) strictly using **pre-lap causal features** and chronological splits (`Train: 2020–2022 | Val: 2023 | Test: 2024`)."),
        code("import json, pandas as pd\nimport matplotlib.pyplot as plt\nwith open('../reports/model_metrics.json') as f:\n    m = json.load(f)['lap_time']\npd.DataFrame({k: {'Val MAE': v['val']['mae'], 'Val RMSE': v['val']['rmse'], 'Val R2': v['val']['r2'], 'Test MAE': v['test']['mae'], 'Test RMSE': v['test']['rmse'], 'Test R2': v['test']['r2']} for k, v in m['models'].items()}).T"),
        md("## Residual Analysis & Feature Importance (Best Model)"),
        code("preds = pd.read_csv('../reports/model_diagnostics/lap_time_test_predictions.csv')\nfi = pd.read_csv('../reports/model_diagnostics/lap_time_feature_importance.csv').head(12)\nfig, ax = plt.subplots(1, 2, figsize=(13, 4.5))\nax[0].scatter(preds['actual'], preds['predicted'], alpha=0.25, s=10)\nax[0].plot([60,130],[60,130],'r--'); ax[0].set_title('2024 Test: Actual vs Predicted (s)')\nax[1].barh(fi['feature'][::-1], fi['importance'][::-1], color='#E10600'); ax[1].set_title('Top 12 Feature Importances')\nplt.tight_layout(); plt.show()"),
        md("## Conclusion\nAll preprocessing and encoders are fit exclusively on 2020–2022 training data. Past rolling averages dominate predictive power, and removing abnormal interruption-affected laps prevents the model from learning red-flag/safety-car spikes as normal racing pace."),
    ])

    # 4. tyre_degradation_model.ipynb
    write_nb("tyre_degradation_model.ipynb", [
        md("# F1 RaceIQ — Model 2 & 4: Tyre Degradation & Stint Length\n\nChronological split on 2018–2022 dry stints (`Train: 2018–2020 | Val: 2021 | Test: 2022`). Unverified pre-computed slope columns are strictly excluded from input predictors."),
        code("import json, pandas as pd\nwith open('../reports/model_metrics.json') as f:\n    all_m = json.load(f)\nfor k in ['tyre_degradation', 'stint_length', 'derived_stint_deg_2020_2024']:\n    print(f'\\n=== {k} (best: {all_m[k][\"best_model\"]}) ===')\n    print(pd.DataFrame({mn: {'Val MAE': mv['val']['mae'], 'Val R2': mv['val']['r2'], 'Test MAE': mv['test']['mae'], 'Test R2': mv['test']['r2']} for mn, mv in all_m[k]['models'].items()}).T)"),
        md("## Conclusion\nStint-level tyre degradation is inherently noisy because real stints reflect traffic, track evolution, and fuel burn. We pair these ML models with transparent physics bounds inside the Race Strategy Simulator."),
    ])

    # 5. pit_stop_model.ipynb
    write_nb("pit_stop_model.ipynb", [
        md("# F1 RaceIQ — Model 3: Pit Stop Prediction (Next 3 Laps)\n\nBinary classification predicting whether a driver will pit in laps `t+1..t+3`, using chronological validation (`Train: 2020–2022 | Val: 2023 | Test: 2024`). Threshold is tuned strictly on the 2023 validation set to maximize F1."),
        code("import json, pandas as pd\nwith open('../reports/model_metrics.json') as f:\n    pm = json.load(f)['pit_stop_next_3_laps']\npd.DataFrame({k: {'Thresh': v['threshold'], 'Val AUC': v['val']['roc_auc'], 'Val F1': v['val']['f1'], 'Test Prec': v['test']['precision'], 'Test Rec': v['test']['recall'], 'Test F1': v['test']['f1'], 'Test AUC': v['test']['roc_auc']} for k, v in pm['models'].items()}).T"),
        md("## Confusion Matrix (2024 Final Test)"),
        code("import numpy as np\nbest = pm['best_model']\ncm = np.array(pm['models'][best]['test']['confusion_matrix'])\nprint(f'Best Model: {best} | Threshold: {pm[\"best_threshold\"]}')\nprint(cm)"),
        md("## Conclusion\nCircuit-specific historical pit windows (computed strictly on train years), current lap, and completed laps in stint drive next-3-lap pit probabilities."),
    ])

    # 6. strategy_analysis.ipynb
    write_nb("strategy_analysis.ipynb", [
        md("# F1 RaceIQ — Race Strategy Simulation & 1-Stop vs 2-Stop Analysis\n\nRuns the analytical strategy optimizer using saved `tyre_model.pkl` and `stint_model.pkl` pipelines while respecting the mandatory 2-compound dry-race rule."),
        code("import sys\nfrom pathlib import Path\nsys.path.insert(0, str(Path('..') / 'src'))\nfrom strategy_simulator import SimulationInputs, optimize_strategies\n\ninp = SimulationInputs(\n    event_name='Bahrain Grand Prix', round_num=1, team='Red Bull Racing', driver='VER',\n    base_race_pace_sec=96.5, best_pre_race_time_sec=90.5, designed_laps=57,\n    circuit_length_km=5.412, air_temp=24.0, track_temp=31.0, humidity=48.0, pit_loss_sec=22.5,\n)\nsummary, sims = optimize_strategies(inp, step_laps=2)\nsummary.head(8)"),
        md("## Conclusion\nThis analytical simulator provides reproducible 1-stop vs 2-stop comparisons backed by trained ML tyre models and explicit F1 physics parameters."),
    ])


if __name__ == "__main__":
    main()
