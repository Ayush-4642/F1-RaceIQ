"""
F1 RaceIQ — Leakage-Safe Feature Engineering & Chronological Split Module.

Rules enforced:
1. Chronological splits ONLY (never random row splits on time-ordered lap/race data).
   - Modern lap / pit-stop models: Train 2020-2022 | Val 2023 | Test 2024
   - Tyre strategy / stint models (2018-2022): Train 2018-2020 | Val 2021 | Test 2022
   - Derived 2020-2024 stint degradation: Train 2020-2022 | Val 2023 | Test 2024
2. ALL imputers, scalers, encoders, and circuit/team aggregate statistics are fit
   on the TRAINING split only, inside scikit-learn Pipelines / ColumnTransformers
   (or explicit train-only lookup transformers).
3. Forbidden/leaky columns are explicitly guarded by assertions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


FORBIDDEN_FEATURES = {
    # Targets / duplicates of targets
    "LapTimeSeconds", "milliseconds", "time", "duration", "pit_stop_duration_sec",
    "pit_stop_this_lap", "pit_next_3_laps", "StintLen", "deg_slope", "deg_bias",
    "fuel_adj_deg_slope", "raw_pace_slope_sec_per_lap", "fuel_adj_deg_sec_per_lap",
    # Post-race / future / unverified provenance columns
    "points", "position", "position_num", "Position", "raceStintsNums",
    "fastestLapTime", "fastestLapTime_sec", "fastestLapSpeed", "statusId",
    "fuel_slope", "fuel_bias", "lag_slope_mean", "lag_bias_mean",
    "abnormal_lap_flag", "race_wide_candidate", "interruption_flag",
    "is_normal_lap", "is_slow_outlier_lap", "is_pit_in_lap", "is_pit_out_lap",
    "stint_median_lap_sec",
}


def assert_no_leakage(feature_cols: Iterable[str]) -> None:
    leaked = sorted(set(feature_cols) & FORBIDDEN_FEATURES)
    if leaked:
        raise ValueError(f"LEAKAGE GUARD TRIGGERED! Forbidden columns in features: {leaked}")


@dataclass(frozen=True)
class TaskSpec:
    name: str
    target_col: str
    year_col: str
    train_years: tuple[int, ...]
    val_years: tuple[int, ...]
    test_years: tuple[int, ...]
    numeric_features: list[str]
    categorical_features: list[str]


LAP_TIME_SPEC = TaskSpec(
    name="lap_time",
    target_col="LapTimeSeconds",
    year_col="year",
    train_years=(2020, 2021, 2022),
    val_years=(2023,),
    test_years=(2024,),
    numeric_features=[
        "year", "round", "grid", "quali_position", "best_quali_sec",
        "lap", "race_total_laps", "lap_progress",
        "prev_position", "pos_change_from_grid",
        "stint_num_est", "prev_laps_in_stint", "prev_cum_pits",
        "prev_lap_time", "prev2_lap_time", "prev3_lap_time", "prev_lap_was_normal",
        "prev_rolling3_mean", "prev_rolling5_mean", "prev_rolling3_std",
        "prev_lap_delta_vs_roll5", "prev_gap_to_own_best", "prev_lap_time_valid_delta",
        "air_temp_start", "track_temp_start", "humidity_start", "pressure_mean", "wind_speed_mean",
    ],
    categorical_features=["circuitId", "driverId", "constructorId"],
)

PIT_STOP_SPEC = TaskSpec(
    name="pit_stop_next_3_laps",
    target_col="pit_next_3_laps",
    year_col="year",
    train_years=(2020, 2021, 2022),
    val_years=(2023,),
    test_years=(2024,),
    numeric_features=[
        "round", "grid", "lap", "race_total_laps", "lap_progress", "laps_remaining",
        "prev_position", "stint_num_est", "prev_laps_in_stint", "prev_cum_pits",
        "prev_pit_window_norm", "prev_lap_time", "prev_rolling3_mean", "prev_rolling5_mean",
        "prev_lap_delta_vs_roll5", "prev_gap_to_own_best", "prev_lap_time_valid_delta",
        "air_temp_start", "track_temp_start", "humidity_start", "rainfall_ratio",
    ],
    categorical_features=["circuitId", "driverId", "constructorId"],
)

STINT_LENGTH_SPEC = TaskSpec(
    name="stint_length",
    target_col="StintLen",
    year_col="eventYear",
    train_years=(2018, 2019, 2020),
    val_years=(2021,),
    test_years=(2022,),
    numeric_features=[
        "RoundNumber", "Stint", "bestPreRaceTime",
        "meanAirTemp", "meanTrackTemp", "meanHumid",
        "GridPosition", "TyreAge",
        "lapNumberAtBeginingOfStint", "CircuitLength", "designedLaps",
        "stint_start_progress", "laps_left_at_stint_start", "total_race_km",
    ],
    categorical_features=["EventName", "Team", "Driver", "compound_tier"],
)

TYRE_DEG_SPEC = TaskSpec(
    name="tyre_degradation",
    target_col="fuel_adj_deg_slope",
    year_col="eventYear",
    train_years=(2018, 2019, 2020),
    val_years=(2021,),
    test_years=(2022,),
    numeric_features=[
        "RoundNumber", "Stint", "bestPreRaceTime",
        "meanAirTemp", "meanTrackTemp", "meanHumid",
        "GridPosition", "TyreAge",
        "lapNumberAtBeginingOfStint", "CircuitLength", "designedLaps",
        "stint_start_progress",
    ],
    categorical_features=["EventName", "Team", "Driver", "compound_tier"],
)

DERIVED_DEG_SPEC = TaskSpec(
    name="derived_stint_deg_2020_2024",
    target_col="fuel_adj_deg_sec_per_lap",
    year_col="year",
    train_years=(2020, 2021, 2022),
    val_years=(2023,),
    test_years=(2024,),
    numeric_features=[
        "round", "stint_num_est", "start_lap", "race_total_laps", "grid",
        "air_temp_mean", "track_temp_mean", "humidity_mean", "rainfall_ratio",
    ],
    categorical_features=["circuitId", "driverId", "constructorId"],
)


def chronological_split(
    df: pd.DataFrame,
    spec: TaskSpec,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split DataFrame strictly by year into train, validation, and test sets."""
    all_features = spec.numeric_features + spec.categorical_features
    assert_no_leakage(all_features)

    # Ensure categoricals are cast to string consistently to avoid mixed-type errors
    out = df.copy()
    for col in spec.categorical_features:
        out[col] = out[col].astype("string").fillna("UNKNOWN")

    train = out[out[spec.year_col].isin(spec.train_years)].copy().reset_index(drop=True)
    val = out[out[spec.year_col].isin(spec.val_years)].copy().reset_index(drop=True)
    test = out[out[spec.year_col].isin(spec.test_years)].copy().reset_index(drop=True)

    # Remove rows with missing target
    train = train[train[spec.target_col].notna()].reset_index(drop=True)
    val = val[val[spec.target_col].notna()].reset_index(drop=True)
    test = test[test[spec.target_col].notna()].reset_index(drop=True)
    return train, val, test


def build_preprocessor(spec: TaskSpec, scale_numeric: bool = True) -> ColumnTransformer:
    """Build a leakage-safe sklearn ColumnTransformer (fit on train ONLY)."""
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    num_pipe = Pipeline(num_steps)

    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, spec.numeric_features),
            ("cat", cat_pipe, spec.categorical_features),
        ],
        remainder="drop",
    )


def add_train_only_circuit_pit_priors(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute circuit-level median pit lap & mean pit rate strictly on train split."""
    pit_rows = train[train["pit_stop_this_lap"] == 1]
    circ_med_pit_lap = pit_rows.groupby("circuitId")["lap"].median().to_dict()
    global_med_pit_lap = float(pit_rows["lap"].median())

    circ_first_pit = (
        pit_rows[pit_rows["stint_num_est"] == 1]
        .groupby("circuitId")["lap"]
        .median()
        .to_dict()
    )
    global_first_pit = float(pit_rows.loc[pit_rows["stint_num_est"] == 1, "lap"].median())

    circ_pit_rate = train.groupby("circuitId")["pit_next_3_laps"].mean().to_dict()
    global_pit_rate = float(train["pit_next_3_laps"].mean())

    def _apply(d: pd.DataFrame) -> pd.DataFrame:
        out = d.copy()
        out["circ_train_med_pit_lap"] = out["circuitId"].map(circ_med_pit_lap).fillna(global_med_pit_lap)
        out["circ_train_med_first_pit_lap"] = out["circuitId"].map(circ_first_pit).fillna(global_first_pit)
        out["laps_from_circ_first_pit"] = out["lap"] - out["circ_train_med_first_pit_lap"]
        out["circ_train_pit_rate"] = out["circuitId"].map(circ_pit_rate).fillna(global_pit_rate)
        return out

    return _apply(train), _apply(val), _apply(test)
