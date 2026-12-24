"""
F1 RaceIQ — Inference & Prediction Helpers.

Provides clean, reproducible wrappers around the saved joblib pipelines
for lap-time prediction, pit-stop probability prediction, tyre degradation,
and expected stint length.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"


@lru_cache(maxsize=1)
def load_metadata() -> dict[str, Any]:
    with open(MODELS_DIR / "model_metadata.json", "r", encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=8)
def load_model(filename: str):
    return joblib.load(MODELS_DIR / filename)


def predict_pit_stop_probability(
    circuit_id: int | str,
    driver_id: int | str,
    constructor_id: int | str,
    round_num: int,
    grid: int,
    lap: int,
    race_total_laps: int,
    prev_position: int,
    stint_num_est: int,
    prev_laps_in_stint: int,
    prev_cum_pits: int,
    prev_lap_time: float,
    prev_rolling3_mean: float,
    prev_rolling5_mean: float,
    prev_gap_to_own_best: float,
    prev_lap_time_valid_delta: float = 0.1,
    air_temp_start: float = 25.0,
    track_temp_start: float = 38.0,
    humidity_start: float = 48.0,
    rainfall_ratio: float = 0.0,
) -> dict[str, Any]:
    """Predict probability of a pit stop within the next 3 laps."""
    meta = load_metadata()
    priors = meta["pit_stop_priors"]
    cid = str(circuit_id)

    med_pit_lap = priors["circ_med_pit_lap"].get(cid, priors["global_med_pit_lap"])
    first_pit_lap = priors["circ_first_pit_lap"].get(cid, priors["global_first_pit_lap"])
    circ_pit_rate = priors["circ_pit_rate"].get(cid, priors["global_pit_rate"])

    laps_remaining = max(0, race_total_laps - lap)
    lap_progress = (lap - 1) / max(race_total_laps - 1, 1)
    prev_pit_window_norm = prev_laps_in_stint / max(race_total_laps, 1)
    prev_lap_delta_vs_roll5 = prev_lap_time - prev_rolling5_mean

    row = pd.DataFrame([{
        "round": round_num,
        "grid": grid,
        "lap": lap,
        "race_total_laps": race_total_laps,
        "lap_progress": lap_progress,
        "laps_remaining": laps_remaining,
        "prev_position": prev_position,
        "stint_num_est": stint_num_est,
        "prev_laps_in_stint": prev_laps_in_stint,
        "prev_cum_pits": prev_cum_pits,
        "prev_pit_window_norm": prev_pit_window_norm,
        "prev_lap_time": prev_lap_time,
        "prev_rolling3_mean": prev_rolling3_mean,
        "prev_rolling5_mean": prev_rolling5_mean,
        "prev_lap_delta_vs_roll5": prev_lap_delta_vs_roll5,
        "prev_gap_to_own_best": prev_gap_to_own_best,
        "prev_lap_time_valid_delta": prev_lap_time_valid_delta,
        "air_temp_start": air_temp_start,
        "track_temp_start": track_temp_start,
        "humidity_start": humidity_start,
        "rainfall_ratio": rainfall_ratio,
        "circ_train_med_pit_lap": med_pit_lap,
        "circ_train_med_first_pit_lap": first_pit_lap,
        "laps_from_circ_first_pit": lap - first_pit_lap,
        "circ_train_pit_rate": circ_pit_rate,
        "circuitId": str(circuit_id),
        "driverId": str(driver_id),
        "constructorId": str(constructor_id),
    }])

    model = load_model("pit_stop_model.pkl")
    prob = float(model.predict_proba(row)[0, 1])
    thresh = float(priors["best_threshold"])
    return {
        "probability": prob,
        "threshold": thresh,
        "predicted_pit_next_3_laps": prob >= thresh,
        "risk_band": "HIGH" if prob >= max(thresh, 0.45) else ("MEDIUM" if prob >= thresh * 0.65 else "LOW"),
        "circuit_median_first_pit_lap": round(first_pit_lap, 1),
    }


def predict_tyre_degradation(
    event_name: str,
    round_num: int,
    team: str,
    driver: str,
    stint: int,
    compound_tier: str,
    best_pre_race_time: float,
    air_temp: float,
    track_temp: float,
    humidity: float,
    grid_position: int,
    tyre_age: int,
    lap_start: int,
    circuit_length_km: float,
    designed_laps: int,
) -> float:
    """Predict fuel-adjusted tyre degradation slope (seconds slower per lap)."""
    stint_start_progress = (lap_start - 1) / max(designed_laps - 1, 1)
    row = pd.DataFrame([{
        "RoundNumber": round_num,
        "Stint": stint,
        "bestPreRaceTime": best_pre_race_time,
        "meanAirTemp": air_temp,
        "meanTrackTemp": track_temp,
        "meanHumid": humidity,
        "GridPosition": grid_position,
        "TyreAge": tyre_age,
        "lapNumberAtBeginingOfStint": lap_start,
        "CircuitLength": circuit_length_km,
        "designedLaps": designed_laps,
        "stint_start_progress": stint_start_progress,
        "EventName": str(event_name),
        "Team": str(team),
        "Driver": str(driver),
        "compound_tier": str(compound_tier).upper(),
    }])
    model = load_model("tyre_model.pkl")
    pred = float(model.predict(row)[0])
    return float(np.clip(pred, -0.05, 0.35))


def predict_stint_length(
    event_name: str,
    round_num: int,
    team: str,
    driver: str,
    stint: int,
    compound_tier: str,
    best_pre_race_time: float,
    air_temp: float,
    track_temp: float,
    humidity: float,
    grid_position: int,
    tyre_age: int,
    lap_start: int,
    circuit_length_km: float,
    designed_laps: int,
) -> float:
    """Predict expected dry stint length (in laps)."""
    stint_start_progress = (lap_start - 1) / max(designed_laps - 1, 1)
    laps_left = max(1, designed_laps - lap_start + 1)
    row = pd.DataFrame([{
        "RoundNumber": round_num,
        "Stint": stint,
        "bestPreRaceTime": best_pre_race_time,
        "meanAirTemp": air_temp,
        "meanTrackTemp": track_temp,
        "meanHumid": humidity,
        "GridPosition": grid_position,
        "TyreAge": tyre_age,
        "lapNumberAtBeginingOfStint": lap_start,
        "CircuitLength": circuit_length_km,
        "designedLaps": designed_laps,
        "stint_start_progress": stint_start_progress,
        "laps_left_at_stint_start": laps_left,
        "total_race_km": circuit_length_km * designed_laps,
        "EventName": str(event_name),
        "Team": str(team),
        "Driver": str(driver),
        "compound_tier": str(compound_tier).upper(),
    }])
    model = load_model("stint_model.pkl")
    pred = float(model.predict(row)[0])
    return float(np.clip(pred, 5.0, float(designed_laps)))
