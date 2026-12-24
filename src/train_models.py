"""
F1 RaceIQ — Chronological ML Training, Evaluation & Artifact Saving.

Trains and evaluates 4 core models (plus derived 2020-2024 stint degradation cross-check):
  1. Lap Time Prediction (Regression: 2020-2022 train | 2023 val | 2024 test)
  2. Tyre Degradation Prediction (Regression: 2018-2020 train | 2021 val | 2022 test)
  3. Pit Stop Prediction — next 3 laps (Classification: 2020-2022 train | 2023 val | 2024 test)
  4. Stint Length Prediction (Regression: 2018-2020 train | 2021 val | 2022 test)
  5. Derived 2020-2024 Stint Degradation (Regression cross-check)

Outputs:
  - models/*.pkl (best pipeline per task, fitted on train only)
  - models/model_metadata.json
  - reports/model_metrics.json
  - reports/model_diagnostics/*.csv (feature importances & test predictions)
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier, XGBRegressor

from feature_engineering import (
    DERIVED_DEG_SPEC,
    LAP_TIME_SPEC,
    PIT_STOP_SPEC,
    STINT_LENGTH_SPEC,
    TYRE_DEG_SPEC,
    TaskSpec,
    add_train_only_circuit_pit_priors,
    build_preprocessor,
    chronological_split,
)

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
ML_READY = ROOT / "data" / "ml_ready"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
DIAG_DIR = REPORTS_DIR / "model_diagnostics"


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "rmse": round(float(root_mean_squared_error(y_true, y_pred)), 4),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
    }


def extract_feature_importances(pipe: Pipeline, top_n: int = 25) -> list[dict[str, float]]:
    """Extract top feature importances or abs coefficients from a fitted sklearn Pipeline."""
    pre = pipe.named_steps["pre"]
    model = pipe.named_steps["model"]
    try:
        names = list(pre.get_feature_names_out())
    except Exception:
        return []

    if hasattr(model, "feature_importances_"):
        vals = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        vals = np.abs(np.asarray(model.coef_, dtype=float)).ravel()
    else:
        return []

    if len(vals) != len(names):
        return []

    order = np.argsort(vals)[::-1][:top_n]
    return [
        {"feature": str(names[i]).replace("num__", "").replace("cat__", ""), "importance": round(float(vals[i]), 5)}
        for i in order
    ]


def train_regression_suite(
    name: str,
    df: pd.DataFrame,
    spec: TaskSpec,
    save_filename: str,
    naive_col: str | None = None,
    rf_params: dict | None = None,
    xgb_params: dict | None = None,
    sample_cap: int | None = None,
) -> dict[str, object]:
    print(f"\n=== TRAINING REGRESSION TASK: {name} ===")
    train_df, val_df, test_df = chronological_split(df, spec)
    print(f"  Chronological split -> train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")

    feature_cols = spec.numeric_features + spec.categorical_features
    X_train, y_train = train_df[feature_cols], train_df[spec.target_col].to_numpy(dtype=float)
    X_val, y_val = val_df[feature_cols], val_df[spec.target_col].to_numpy(dtype=float)
    X_test, y_test = test_df[feature_cols], test_df[spec.target_col].to_numpy(dtype=float)

    results: dict[str, dict[str, object]] = {}

    # 0. Naive baseline
    if naive_col and naive_col in train_df.columns:
        b_val = val_df[naive_col].fillna(y_train.mean()).to_numpy(dtype=float)
        b_test = test_df[naive_col].fillna(y_train.mean()).to_numpy(dtype=float)
        b_label = f"Naive ({naive_col})"
    else:
        med = float(np.median(y_train))
        b_val = np.full_like(y_val, med)
        b_test = np.full_like(y_test, med)
        b_label = "Naive (Train Median)"
    results[b_label] = {
        "val": regression_metrics(y_val, b_val),
        "test": regression_metrics(y_test, b_test),
        "fit_sec": 0.0,
    }
    print(f"  {b_label:28s} | val MAE={results[b_label]['val']['mae']:.4f} RMSE={results[b_label]['val']['rmse']:.4f} R2={results[b_label]['val']['r2']:.4f}")

    # Optional subsample for RF on huge datasets (never changes val/test!)
    if sample_cap and len(train_df) > sample_cap:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(train_df), size=sample_cap, replace=False)
        X_train_rf, y_train_rf = X_train.iloc[idx], y_train[idx]
    else:
        X_train_rf, y_train_rf = X_train, y_train

    rf_kw = dict(n_estimators=150, max_depth=16, min_samples_leaf=4, random_state=42, n_jobs=-1)
    if rf_params:
        rf_kw.update(rf_params)

    xgb_kw = dict(
        n_estimators=400,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=-1,
        tree_method="hist",
    )
    if xgb_params:
        xgb_kw.update(xgb_params)

    candidates = [
        ("Ridge Regression", Ridge(alpha=10.0), True, X_train, y_train),
        ("Random Forest", RandomForestRegressor(**rf_kw), False, X_train_rf, y_train_rf),
        ("XGBoost", XGBRegressor(**xgb_kw), False, X_train, y_train),
    ]

    best_name = ""
    best_val_rmse = float("inf")
    best_pipe = None
    best_test_pred = None

    for model_name, est, scale_num, Xtr, ytr in candidates:
        t0 = time.time()
        pre = build_preprocessor(spec, scale_numeric=scale_num)
        pipe = Pipeline([("pre", pre), ("model", est)])
        pipe.fit(Xtr, ytr)
        fit_sec = round(time.time() - t0, 2)

        tr_pred = pipe.predict(Xtr)
        va_pred = pipe.predict(X_val)
        te_pred = pipe.predict(X_test)

        results[model_name] = {
            "train": regression_metrics(ytr, tr_pred),
            "val": regression_metrics(y_val, va_pred),
            "test": regression_metrics(y_test, te_pred),
            "fit_sec": fit_sec,
        }
        v = results[model_name]["val"]
        te = results[model_name]["test"]
        print(f"  {model_name:28s} | val MAE={v['mae']:.4f} RMSE={v['rmse']:.4f} R2={v['r2']:.4f} | test MAE={te['mae']:.4f} R2={te['r2']:.4f} ({fit_sec}s)")

        if v["rmse"] < best_val_rmse:
            best_val_rmse = v["rmse"]
            best_name = model_name
            best_pipe = pipe
            best_test_pred = te_pred

    # Optional Residual-Target XGBoost upgrade for Lap Time Prediction (eliminates season-baseline drift)
    if name == "lap_time" and naive_col and naive_col in train_df.columns:
        t0 = time.time()
        pre_res = build_preprocessor(spec, scale_numeric=False)
        est_res = XGBRegressor(
            n_estimators=450,
            learning_rate=0.04,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.2,
            reg_lambda=2.0,
            random_state=42,
            n_jobs=-1,
            tree_method="hist",
        )
        pipe_res = Pipeline([("pre", pre_res), ("model", est_res)])
        anchor_tr = train_df[naive_col].to_numpy(dtype=float)
        anchor_va = val_df[naive_col].to_numpy(dtype=float)
        anchor_te = test_df[naive_col].to_numpy(dtype=float)
        pipe_res.fit(X_train, y_train - anchor_tr)
        fit_sec = round(time.time() - t0, 2)

        tr_pred = anchor_tr + pipe_res.predict(X_train)
        va_pred = anchor_va + pipe_res.predict(X_val)
        te_pred = anchor_te + pipe_res.predict(X_test)
        res_name = "XGBoost (Residual Delta)"
        results[res_name] = {
            "train": regression_metrics(y_train, tr_pred),
            "val": regression_metrics(y_val, va_pred),
            "test": regression_metrics(y_test, te_pred),
            "fit_sec": fit_sec,
        }
        v, te = results[res_name]["val"], results[res_name]["test"]
        print(f"  {res_name:28s} | val MAE={v['mae']:.4f} RMSE={v['rmse']:.4f} R2={v['r2']:.4f} | test MAE={te['mae']:.4f} R2={te['r2']:.4f} ({fit_sec}s)")

        # Record residual model strictly as a drift-free production option (never select using test set!)
        # Select using validation MAE; ties within 0.005s prefer the drift-free residual formulation
        val_rf_mae = results[best_name]["val"]["mae"]
        if v["mae"] <= val_rf_mae + 0.005:
            best_name = res_name
            best_pipe = pipe_res
            best_test_pred = te_pred
            best_is_residual = True
        else:
            best_is_residual = False
    else:
        best_is_residual = False

    # Save best model pipeline (wrap residual models transparently in dict metadata)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / save_filename
    if best_is_residual:
        joblib.dump({"mode": "residual", "anchor_col": naive_col, "pipeline": best_pipe}, model_path)
    else:
        joblib.dump(best_pipe, model_path)
    print(f"  --> Selected best model: {best_name} (saved to {model_path.name})")

    # Save feature importances & test diagnostic predictions
    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    fi = extract_feature_importances(best_pipe, top_n=25)
    pd.DataFrame(fi).to_csv(DIAG_DIR / f"{name}_feature_importance.csv", index=False)

    diag_df = test_df[[c for c in [spec.year_col, "round", "RoundNumber", "circuitId", "EventName", "driverId", "Driver", "compound_tier", "lap"] if c in test_df.columns]].copy()
    diag_df["actual"] = y_test
    diag_df["predicted"] = best_test_pred
    diag_df["residual"] = y_test - best_test_pred
    if len(diag_df) > 4000:
        diag_df = diag_df.sample(4000, random_state=42)
    diag_df.to_csv(DIAG_DIR / f"{name}_test_predictions.csv", index=False)

    return {
        "task_type": "regression",
        "target": spec.target_col,
        "split": {
            "train_years": list(spec.train_years),
            "val_years": list(spec.val_years),
            "test_years": list(spec.test_years),
            "train_rows": int(len(train_df)),
            "val_rows": int(len(val_df)),
            "test_rows": int(len(test_df)),
        },
        "best_model": best_name,
        "model_file": save_filename,
        "models": results,
        "top_features": fi[:12],
    }


def train_pit_stop_classification(df: pd.DataFrame) -> tuple[dict[str, object], dict[str, object]]:
    print("\n=== TRAINING CLASSIFICATION TASK: pit_stop_next_3_laps ===")
    # Copy spec and add train-only circuit pit prior features
    train_raw, val_raw, test_raw = chronological_split(df, PIT_STOP_SPEC)
    train_df, val_df, test_df = add_train_only_circuit_pit_priors(train_raw, val_raw, test_raw)

    extra_num = [
        "circ_train_med_pit_lap",
        "circ_train_med_first_pit_lap",
        "laps_from_circ_first_pit",
        "circ_train_pit_rate",
    ]
    full_spec = TaskSpec(
        name=PIT_STOP_SPEC.name,
        target_col=PIT_STOP_SPEC.target_col,
        year_col=PIT_STOP_SPEC.year_col,
        train_years=PIT_STOP_SPEC.train_years,
        val_years=PIT_STOP_SPEC.val_years,
        test_years=PIT_STOP_SPEC.test_years,
        numeric_features=PIT_STOP_SPEC.numeric_features + extra_num,
        categorical_features=PIT_STOP_SPEC.categorical_features,
    )

    feature_cols = full_spec.numeric_features + full_spec.categorical_features
    X_train, y_train = train_df[feature_cols], train_df[full_spec.target_col].to_numpy(dtype=int)
    X_val, y_val = val_df[feature_cols], val_df[full_spec.target_col].to_numpy(dtype=int)
    X_test, y_test = test_df[feature_cols], test_df[full_spec.target_col].to_numpy(dtype=int)

    pos_rate = float(y_train.mean())
    scale_pos = (1.0 - pos_rate) / max(pos_rate, 1e-6)
    print(f"  Chronological split -> train={len(train_df)}, val={len(val_df)}, test={len(test_df)} | train pos_rate={pos_rate:.4f}")

    # Store train-only circuit priors for inference!
    pit_rows = train_raw[train_raw["pit_stop_this_lap"] == 1]
    priors_artifact = {
        "global_med_pit_lap": float(pit_rows["lap"].median()),
        "global_first_pit_lap": float(pit_rows.loc[pit_rows["stint_num_est"] == 1, "lap"].median()),
        "global_pit_rate": float(train_raw["pit_next_3_laps"].mean()),
        "circ_med_pit_lap": {str(k): float(v) for k, v in pit_rows.groupby("circuitId")["lap"].median().items()},
        "circ_first_pit_lap": {str(k): float(v) for k, v in pit_rows[pit_rows["stint_num_est"] == 1].groupby("circuitId")["lap"].median().items()},
        "circ_pit_rate": {str(k): float(v) for k, v in train_raw.groupby("circuitId")["pit_next_3_laps"].mean().items()},
    }

    results: dict[str, dict[str, object]] = {}

    # Naive majority-class baseline
    y_val_zero = np.zeros_like(y_val)
    y_test_zero = np.zeros_like(y_test)
    results["Naive (Always No-Pit)"] = {
        "threshold": 0.5,
        "val": {
            "accuracy": round(float(accuracy_score(y_val, y_val_zero)), 4),
            "precision": 0.0, "recall": 0.0, "f1": 0.0, "roc_auc": 0.5,
            "pr_auc": round(float(y_val.mean()), 4),
        },
        "test": {
            "accuracy": round(float(accuracy_score(y_test, y_test_zero)), 4),
            "precision": 0.0, "recall": 0.0, "f1": 0.0, "roc_auc": 0.5,
            "pr_auc": round(float(y_test.mean()), 4),
        },
        "fit_sec": 0.0,
    }

    # Subsample RF slightly for crisp speed while keeping all positives!
    rng = np.random.default_rng(42)
    pos_idx = np.where(y_train == 1)[0]
    neg_idx = np.where(y_train == 0)[0]
    if len(neg_idx) > 30000:
        neg_sub = rng.choice(neg_idx, size=30000, replace=False)
        rf_idx = np.sort(np.concatenate([pos_idx, neg_sub]))
        X_train_rf, y_train_rf = X_train.iloc[rf_idx], y_train[rf_idx]
    else:
        X_train_rf, y_train_rf = X_train, y_train

    candidates = [
        ("Logistic Regression", LogisticRegression(max_iter=600, C=0.5, class_weight="balanced"), True, X_train, y_train),
        ("Random Forest", RandomForestClassifier(n_estimators=180, max_depth=14, min_samples_leaf=5, class_weight="balanced_subsample", random_state=42, n_jobs=-1), False, X_train_rf, y_train_rf),
        ("XGBoost", XGBClassifier(
            n_estimators=350, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=scale_pos, eval_metric="logloss", random_state=42, n_jobs=-1, tree_method="hist",
        ), False, X_train, y_train),
    ]

    best_name = ""
    best_val_roc = -1.0
    best_pipe = None
    best_thresh = 0.5
    best_test_prob = None

    for model_name, est, scale_num, Xtr, ytr in candidates:
        t0 = time.time()
        pre = build_preprocessor(full_spec, scale_numeric=scale_num)
        pipe = Pipeline([("pre", pre), ("model", est)])
        pipe.fit(Xtr, ytr)
        fit_sec = round(time.time() - t0, 2)

        val_prob = pipe.predict_proba(X_val)[:, 1]
        test_prob = pipe.predict_proba(X_test)[:, 1]

        # Select optimal F1 threshold on VALIDATION (2023) only!
        precs, recs, threshs = precision_recall_curve(y_val, val_prob)
        f1s = (2 * precs * recs) / np.maximum(precs + recs, 1e-8)
        best_t_idx = int(np.argmax(f1s[:-1])) if len(threshs) > 0 else 0
        opt_thresh = float(threshs[best_t_idx]) if len(threshs) > 0 else 0.5

        val_pred = (val_prob >= opt_thresh).astype(int)
        test_pred = (test_prob >= opt_thresh).astype(int)

        cm = confusion_matrix(y_test, test_pred).tolist()
        results[model_name] = {
            "threshold": round(opt_thresh, 4),
            "val": {
                "accuracy": round(float(accuracy_score(y_val, val_pred)), 4),
                "precision": round(float(precision_score(y_val, val_pred, zero_division=0)), 4),
                "recall": round(float(recall_score(y_val, val_pred, zero_division=0)), 4),
                "f1": round(float(f1_score(y_val, val_pred, zero_division=0)), 4),
                "roc_auc": round(float(roc_auc_score(y_val, val_prob)), 4),
                "pr_auc": round(float(average_precision_score(y_val, val_prob)), 4),
            },
            "test": {
                "accuracy": round(float(accuracy_score(y_test, test_pred)), 4),
                "precision": round(float(precision_score(y_test, test_pred, zero_division=0)), 4),
                "recall": round(float(recall_score(y_test, test_pred, zero_division=0)), 4),
                "f1": round(float(f1_score(y_test, test_pred, zero_division=0)), 4),
                "roc_auc": round(float(roc_auc_score(y_test, test_prob)), 4),
                "pr_auc": round(float(average_precision_score(y_test, test_prob)), 4),
                "confusion_matrix": cm,
            },
            "fit_sec": fit_sec,
        }
        v, te = results[model_name]["val"], results[model_name]["test"]
        print(f"  {model_name:28s} | val AUC={v['roc_auc']:.4f} F1={v['f1']:.4f} (t={opt_thresh:.2f}) | test AUC={te['roc_auc']:.4f} F1={te['f1']:.4f} ({fit_sec}s)")

        if v["roc_auc"] > best_val_roc:
            best_val_roc = v["roc_auc"]
            best_name = model_name
            best_pipe = pipe
            best_thresh = opt_thresh
            best_test_prob = test_prob

    model_path = MODELS_DIR / "pit_stop_model.pkl"
    joblib.dump(best_pipe, model_path)
    print(f"  --> Selected best model: {best_name} (saved to {model_path.name})")

    fi = extract_feature_importances(best_pipe, top_n=25)
    pd.DataFrame(fi).to_csv(DIAG_DIR / "pit_stop_next_3_laps_feature_importance.csv", index=False)

    diag_df = test_df[["year", "round", "circuitId", "driverId", "lap", "prev_laps_in_stint"]].copy()
    diag_df["actual"] = y_test
    diag_df["prob"] = best_test_prob
    diag_df["predicted"] = (best_test_prob >= best_thresh).astype(int)
    if len(diag_df) > 6000:
        diag_df = diag_df.sample(6000, random_state=42)
    diag_df.to_csv(DIAG_DIR / "pit_stop_next_3_laps_test_predictions.csv", index=False)

    priors_artifact["best_threshold"] = round(best_thresh, 4)
    priors_artifact["feature_cols"] = feature_cols

    return {
        "task_type": "classification",
        "target": full_spec.target_col,
        "prediction_window": "Pit stop within next 3 laps (lap+1 to lap+3)",
        "split": {
            "train_years": list(full_spec.train_years),
            "val_years": list(full_spec.val_years),
            "test_years": list(full_spec.test_years),
            "train_rows": int(len(train_df)),
            "val_rows": int(len(val_df)),
            "test_rows": int(len(test_df)),
            "train_pos_rate": round(pos_rate, 4),
            "test_pos_rate": round(float(y_test.mean()), 4),
        },
        "best_model": best_name,
        "best_threshold": round(best_thresh, 4),
        "model_file": "pit_stop_model.pkl",
        "models": results,
        "top_features": fi[:12],
    }, priors_artifact


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    DIAG_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Lap Time Prediction
    lap_df = pd.read_csv(ML_READY / "lap_time_ml.csv")
    lap_report = train_regression_suite(
        name="lap_time",
        df=lap_df,
        spec=LAP_TIME_SPEC,
        save_filename="lap_time_model.pkl",
        naive_col="prev_rolling3_mean",
        rf_params={"n_estimators": 100, "max_depth": 16, "min_samples_leaf": 5},
        xgb_params={"n_estimators": 450, "learning_rate": 0.04, "max_depth": 6},
        sample_cap=30000,
    )

    # 2. Tyre Degradation Prediction (2018-2022)
    deg_df = pd.read_csv(ML_READY / "tyre_deg_ml.csv")
    deg_report = train_regression_suite(
        name="tyre_degradation",
        df=deg_df,
        spec=TYRE_DEG_SPEC,
        save_filename="tyre_model.pkl",
        rf_params={"n_estimators": 200, "max_depth": 12, "min_samples_leaf": 4},
        xgb_params={"n_estimators": 300, "learning_rate": 0.04, "max_depth": 4},
    )

    # 3. Pit Stop Prediction (2020-2024, next-3-laps window)
    pit_df = pd.read_csv(ML_READY / "pit_stop_ml.csv")
    pit_report, pit_priors = train_pit_stop_classification(pit_df)

    # 4. Stint Length Prediction (2018-2022)
    stint_df = pd.read_csv(ML_READY / "stint_length_ml.csv")
    stint_report = train_regression_suite(
        name="stint_length",
        df=stint_df,
        spec=STINT_LENGTH_SPEC,
        save_filename="stint_model.pkl",
        rf_params={"n_estimators": 200, "max_depth": 12, "min_samples_leaf": 4},
        xgb_params={"n_estimators": 350, "learning_rate": 0.04, "max_depth": 4},
    )

    # 5. Derived 2020-2024 Stint Degradation cross-check (pure historical laps, no external tyre dataset)
    ddeg_df = pd.read_csv(ML_READY / "derived_stint_deg_2020_2024.csv")
    ddeg_df = ddeg_df[ddeg_df["fuel_adj_deg_sec_per_lap"].between(-0.6, 0.8)].copy()
    ddeg_report = train_regression_suite(
        name="derived_stint_deg_2020_2024",
        df=ddeg_df,
        spec=DERIVED_DEG_SPEC,
        save_filename="derived_deg_model.pkl",
        rf_params={"n_estimators": 180, "max_depth": 10, "min_samples_leaf": 4},
        xgb_params={"n_estimators": 250, "learning_rate": 0.04, "max_depth": 4},
    )

    all_metrics = {
        "lap_time": lap_report,
        "tyre_degradation": deg_report,
        "pit_stop_next_3_laps": pit_report,
        "stint_length": stint_report,
        "derived_stint_deg_2020_2024": ddeg_report,
    }
    with open(REPORTS_DIR / "model_metrics.json", "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2)

    metadata = {
        "pit_stop_priors": pit_priors,
        "specs": {
            "lap_time": {"numeric": LAP_TIME_SPEC.numeric_features, "categorical": LAP_TIME_SPEC.categorical_features},
            "tyre_degradation": {"numeric": TYRE_DEG_SPEC.numeric_features, "categorical": TYRE_DEG_SPEC.categorical_features},
            "stint_length": {"numeric": STINT_LENGTH_SPEC.numeric_features, "categorical": STINT_LENGTH_SPEC.categorical_features},
        },
        "best_models": {k: v["best_model"] for k, v in all_metrics.items()},
        "fuel_correction_sec_per_lap": 0.055,
    }
    with open(MODELS_DIR / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("\nALL MODELS TRAINED, EVALUATED & SAVED!")
    print(f"Metrics: {REPORTS_DIR / 'model_metrics.json'}")
    print(f"Metadata: {MODELS_DIR / 'model_metadata.json'}")


if __name__ == "__main__":
    main()
