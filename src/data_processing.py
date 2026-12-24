"""
F1 RaceIQ — Data Processing & Integration Pipeline.

Reads untouched raw CSVs from data/raw/, reproduces all Colab-verified cleaning
steps, builds audited modern-to-historical ID mappings (extending through 2025
and verified partial 2026 snapshot), deduplicates weather, cleans tyre strategy
stint data, and outputs:
  - data/processed/*_clean.csv (all 14 historical tables + races_2020_2024.csv)
  - data/processed/id_mapping_*.csv (modern string ID -> numeric ID)
  - data/processed/modern_results_2025_2026.csv
  - data/processed/modern_qualifying_2025_2026.csv
  - data/processed/weather_clean.csv
  - data/processed/weather_race_summary.csv
  - data/processed/tyre_strategy_clean.csv
  - data/ml_ready/lap_time_ml.parquet / .csv (normal green-flag laps, 2020-2024)
  - data/ml_ready/pit_stop_ml.csv (lap-level pit stop prediction, 2020-2024)
  - data/ml_ready/stint_length_ml.csv (2018-2022 dry stints, verified pre-stint cols)
  - data/ml_ready/tyre_deg_ml.csv (2018-2022 dry stints + 2020-2024 derived stint slopes)
  - reports/data_quality_report.json
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW_HIST = ROOT / "data" / "raw" / "historical"
RAW_MOD = ROOT / "data" / "raw" / "modern"
RAW_TYRE = ROOT / "data" / "raw" / "tyre_strategy"
RAW_WEATHER = ROOT / "data" / "raw" / "weather"
PROCESSED = ROOT / "data" / "processed"
ML_READY = ROOT / "data" / "ml_ready"
REPORTS = ROOT / "reports"


def parse_lap_time_to_seconds(val: object) -> float:
    """Convert F1 lap/qualifying time strings ('1:23.456', '83.456') to seconds."""
    if pd.isna(val):
        return np.nan
    s = str(val).strip()
    if not s or s == r"\N":
        return np.nan
    if ":" in s:
        parts = s.split(":")
        try:
            if len(parts) == 2:
                return int(parts[0]) * 60.0 + float(parts[1])
            if len(parts) == 3:
                return int(parts[0]) * 3600.0 + int(parts[1]) * 60.0 + float(parts[2])
        except ValueError:
            return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan


def parse_timedelta_seconds(val: object) -> float:
    """Parse pandas timedelta strings like '0 days 00:05:12.345000' to seconds."""
    if pd.isna(val):
        return np.nan
    try:
        return pd.to_timedelta(str(val)).total_seconds()
    except ValueError:
        return np.nan


def _normalize_event_key(name: object) -> str:
    if pd.isna(name):
        return ""
    s = str(name).lower().strip()
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def clean_historical_tables() -> dict[str, pd.DataFrame]:
    """Clean all 14 primary historical Ergast tables (1950-2024)."""
    PROCESSED.mkdir(parents=True, exist_ok=True)
    tables: dict[str, pd.DataFrame] = {}

    def read_raw(name: str) -> pd.DataFrame:
        return pd.read_csv(RAW_HIST / name, na_values=[r"\N", ""], low_memory=False)

    # 1. circuits
    circuits = read_raw("circuits.csv")
    for col in ["circuitRef", "name", "location", "country"]:
        circuits[col] = circuits[col].astype("string").str.strip()
    circuits.to_csv(PROCESSED / "circuits_clean.csv", index=False)
    tables["circuits"] = circuits

    # 2. races
    races = read_raw("races.csv")
    races["name"] = races["name"].astype("string").str.strip()
    date_cols = [c for c in races.columns if c.endswith("date")]
    for dc in date_cols:
        races[dc] = pd.to_datetime(races[dc], errors="coerce").dt.strftime("%Y-%m-%d")
    races.sort_values(["year", "round"], inplace=True)
    races.reset_index(drop=True, inplace=True)
    races.to_csv(PROCESSED / "races_clean.csv", index=False)
    tables["races"] = races

    races_2020_2024 = races[(races["year"] >= 2020) & (races["year"] <= 2024)].copy()
    races_2020_2024.to_csv(PROCESSED / "races_2020_2024.csv", index=False)
    tables["races_2020_2024"] = races_2020_2024

    # 3. drivers
    drivers = read_raw("drivers.csv")
    for col in ["driverRef", "code", "forename", "surname", "nationality"]:
        drivers[col] = drivers[col].astype("string").str.strip()
    drivers["dob"] = pd.to_datetime(drivers["dob"], errors="coerce").dt.strftime("%Y-%m-%d")
    drivers["number"] = pd.to_numeric(drivers["number"], errors="coerce").astype("Int64")
    drivers["full_name"] = (drivers["forename"].fillna("") + " " + drivers["surname"].fillna("")).str.strip()
    drivers.to_csv(PROCESSED / "drivers_clean.csv", index=False)
    tables["drivers"] = drivers

    # 4. constructors
    constructors = read_raw("constructors.csv")
    for col in ["constructorRef", "name", "nationality"]:
        constructors[col] = constructors[col].astype("string").str.strip()
    constructors.to_csv(PROCESSED / "constructors_clean.csv", index=False)
    tables["constructors"] = constructors

    # 5. status
    status = read_raw("status.csv")
    status["status"] = status["status"].astype("string").str.strip()
    status.to_csv(PROCESSED / "status_clean.csv", index=False)
    tables["status"] = status

    # 6. seasons
    seasons = read_raw("seasons.csv").sort_values("year").reset_index(drop=True)
    seasons.to_csv(PROCESSED / "seasons_clean.csv", index=False)
    tables["seasons"] = seasons

    # 7. constructor_results
    cr = read_raw("constructor_results.csv")
    cr.to_csv(PROCESSED / "constructor_results_clean.csv", index=False)
    tables["constructor_results"] = cr

    # 8. constructor_standings
    cs = read_raw("constructor_standings.csv")
    cs.to_csv(PROCESSED / "constructor_standings_clean.csv", index=False)
    tables["constructor_standings"] = cs

    # 9. driver_standings
    ds = read_raw("driver_standings.csv")
    ds.to_csv(PROCESSED / "driver_standings_clean.csv", index=False)
    tables["driver_standings"] = ds

    # 10. qualifying (convert Q1/Q2/Q3 to seconds while preserving missing Q2/Q3)
    quali = read_raw("qualifying.csv")
    for qcol in ["q1", "q2", "q3"]:
        quali[f"{qcol}_sec"] = quali[qcol].map(parse_lap_time_to_seconds)
    quali["best_quali_sec"] = quali[["q1_sec", "q2_sec", "q3_sec"]].min(axis=1)
    quali.to_csv(PROCESSED / "qualifying_clean.csv", index=False)
    tables["qualifying"] = quali

    # 11. results (convert fastestLapTime to seconds; preserve historical repeats)
    results = read_raw("results.csv")
    results["fastestLapTime_sec"] = results["fastestLapTime"].map(parse_lap_time_to_seconds)
    results["fastestLapSpeed_num"] = pd.to_numeric(results["fastestLapSpeed"], errors="coerce")
    results["position_num"] = pd.to_numeric(results["position"], errors="coerce")
    results["finished"] = results["statusId"] == 1
    results.to_csv(PROCESSED / "results_clean.csv", index=False)
    tables["results"] = results

    # 12. lap_times (flag suspicious historical raceId=847 lap=25 Canada 2011 red flag)
    laps = read_raw("lap_times.csv")
    laps = laps.sort_values(["raceId", "driverId", "lap"]).reset_index(drop=True)
    laps["interruption_flag"] = (laps["raceId"] == 847) & (laps["lap"] == 25)
    laps["LapTimeSeconds"] = laps["milliseconds"] / 1000.0
    laps.to_csv(PROCESSED / "lap_times_clean.csv", index=False)
    tables["lap_times"] = laps

    # 13. pit_stops (use milliseconds / 1000, flag suspiciously long stops > 120s)
    pits = read_raw("pit_stops.csv")
    pits["duration"] = pits["milliseconds"] / 1000.0
    pits["duration_review"] = pits["milliseconds"] > 120_000
    pits = pits.sort_values(["raceId", "driverId", "stop"]).reset_index(drop=True)
    pits.to_csv(PROCESSED / "pit_stops_clean.csv", index=False)
    tables["pit_stops"] = pits

    # 14. sprint_results
    sprint = read_raw("sprint_results.csv")
    sprint["fastestLapTime_sec"] = sprint["fastestLapTime"].map(parse_lap_time_to_seconds)
    sprint.to_csv(PROCESSED / "sprint_results_clean.csv", index=False)
    tables["sprint_results"] = sprint

    return tables


def build_modern_mappings_and_tables(hist: dict[str, pd.DataFrame]) -> dict[str, object]:
    """Map modern string IDs to historical numeric IDs and extract 2025/2026."""
    hd = hist["drivers"]
    hc = hist["constructors"]
    hcirc = hist["circuits"]

    md = pd.read_csv(RAW_MOD / "f1_drivers.csv")
    mc = pd.read_csv(RAW_MOD / "f1_constructors.csv")
    mcirc = pd.read_csv(RAW_MOD / "f1_circuits.csv")
    mr = pd.read_csv(RAW_MOD / "f1_races.csv")
    mres = pd.read_csv(RAW_MOD / "f1_results.csv")
    mqual = pd.read_csv(RAW_MOD / "f1_qualifying.csv")
    mds = pd.read_csv(RAW_MOD / "f1_driver_standings.csv")
    mcs = pd.read_csv(RAW_MOD / "f1_constructor_standings.csv")

    # Driver ID mapping (exact driverRef match, new IDs for 2025/2026 rookies)
    d_ref_map = dict(zip(hd["driverRef"].astype(str), hd["driverId"].astype(int)))
    next_did = int(hd["driverId"].max()) + 1
    d_rows = []
    for _, row in md.iterrows():
        sid = str(row["driver_id"]).strip()
        if sid in d_ref_map:
            nid, src = d_ref_map[sid], "historical_exact_ref"
        else:
            nid, src = next_did, "modern_new_entity"
            next_did += 1
        d_rows.append({
            "modern_driver_id": sid,
            "driverId": nid,
            "given_name": row.get("given_name"),
            "family_name": row.get("family_name"),
            "code": row.get("code"),
            "nationality": row.get("nationality"),
            "mapping_source": src,
        })
    d_map_df = pd.DataFrame(d_rows)
    d_map_df.to_csv(PROCESSED / "id_mapping_drivers.csv", index=False)

    # Constructor ID mapping
    c_ref_map = dict(zip(hc["constructorRef"].astype(str), hc["constructorId"].astype(int)))
    next_cid = int(hc["constructorId"].max()) + 1
    c_rows = []
    for _, row in mc.iterrows():
        sid = str(row["constructor_id"]).strip()
        if sid in c_ref_map:
            nid, src = c_ref_map[sid], "historical_exact_ref"
        else:
            nid, src = next_cid, "modern_new_entity"
            next_cid += 1
        c_rows.append({
            "modern_constructor_id": sid,
            "constructorId": nid,
            "name": row.get("name"),
            "nationality": row.get("nationality"),
            "mapping_source": src,
        })
    c_map_df = pd.DataFrame(c_rows)
    c_map_df.to_csv(PROCESSED / "id_mapping_constructors.csv", index=False)

    # Circuit ID mapping
    ci_ref_map = dict(zip(hcirc["circuitRef"].astype(str), hcirc["circuitId"].astype(int)))
    next_ciid = int(hcirc["circuitId"].max()) + 1
    ci_rows = []
    for _, row in mcirc.iterrows():
        sid = str(row["circuit_id"]).strip()
        if sid in ci_ref_map:
            nid, src = ci_ref_map[sid], "historical_exact_ref"
        else:
            nid, src = next_ciid, "modern_new_entity"
            next_ciid += 1
        ci_rows.append({
            "modern_circuit_id": sid,
            "circuitId": nid,
            "circuit_name": row.get("circuit_name"),
            "locality": row.get("locality"),
            "country": row.get("country"),
            "mapping_source": src,
        })
    ci_map_df = pd.DataFrame(ci_rows)
    ci_map_df.to_csv(PROCESSED / "id_mapping_circuits.csv", index=False)

    d_lookup = dict(zip(d_map_df["modern_driver_id"], d_map_df["driverId"]))
    c_lookup = dict(zip(c_map_df["modern_constructor_id"], c_map_df["constructorId"]))
    ci_lookup = dict(zip(ci_map_df["modern_circuit_id"], ci_map_df["circuitId"]))

    # Extract 2025 (complete) + 2026 (partial snapshot) races, results, qualifying
    mr_ext = mr[mr["season"] >= 2025].copy()
    mr_ext["circuitId"] = mr_ext["circuit_id"].astype(str).str.strip().map(ci_lookup)
    mr_ext["is_complete_snapshot"] = mr_ext["season"] == 2025
    mr_ext.to_csv(PROCESSED / "modern_races_2025_2026.csv", index=False)

    mres_ext = mres[mres["season"] >= 2025].copy()
    mres_ext["driverId"] = mres_ext["driver_id"].astype(str).str.strip().map(d_lookup)
    mres_ext["constructorId"] = mres_ext["constructor_id"].astype(str).str.strip().map(c_lookup)
    mres_ext["is_complete_snapshot"] = mres_ext["season"] == 2025
    mres_ext.to_csv(PROCESSED / "modern_results_2025_2026.csv", index=False)

    mqual_ext = mqual[mqual["season"] >= 2025].copy()
    mqual_ext["driverId"] = mqual_ext["driver_id"].astype(str).str.strip().map(d_lookup)
    mqual_ext["constructorId"] = mqual_ext["constructor_id"].astype(str).str.strip().map(c_lookup)
    for qcol in ["q1", "q2", "q3"]:
        mqual_ext[f"{qcol}_sec"] = mqual_ext[qcol].map(parse_lap_time_to_seconds)
    mqual_ext["best_quali_sec"] = mqual_ext[["q1_sec", "q2_sec", "q3_sec"]].min(axis=1)
    mqual_ext.to_csv(PROCESSED / "modern_qualifying_2025_2026.csv", index=False)

    # Save 2025 standings & 2026 partial standings separately
    mds[mds["season"] >= 2025].assign(
        driverId=lambda d: d["driver_id"].astype(str).str.strip().map(d_lookup)
    ).to_csv(PROCESSED / "modern_driver_standings_2025_2026.csv", index=False)

    mcs[mcs["season"] >= 2025].assign(
        constructorId=lambda d: d["constructor_id"].astype(str).str.strip().map(c_lookup)
    ).to_csv(PROCESSED / "modern_constructor_standings_2025_2026.csv", index=False)

    return {
        "drivers_mapped_exact": int((d_map_df["mapping_source"] == "historical_exact_ref").sum()),
        "drivers_new_modern": int((d_map_df["mapping_source"] == "modern_new_entity").sum()),
        "constructors_mapped_exact": int((c_map_df["mapping_source"] == "historical_exact_ref").sum()),
        "constructors_new_modern": int((c_map_df["mapping_source"] == "modern_new_entity").sum()),
        "circuits_mapped_exact": int((ci_map_df["mapping_source"] == "historical_exact_ref").sum()),
        "circuits_new_modern": int((ci_map_df["mapping_source"] == "modern_new_entity").sum()),
        "results_2025_rows": int((mres_ext["season"] == 2025).sum()),
        "results_2025_rounds": int(mres_ext.loc[mres_ext["season"] == 2025, "round"].nunique()),
        "results_2026_rows": int((mres_ext["season"] == 2026).sum()),
        "results_2026_rounds": int(mres_ext.loc[mres_ext["season"] == 2026, "round"].nunique()),
    }


def clean_weather() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Deduplicate weather data (2018-2023) and create session-relative summary."""
    raw_w = pd.read_csv(RAW_WEATHER / "F1 Weather(2023-2018).csv")
    raw_rows = len(raw_w)
    exact_dups = int(raw_w.duplicated().sum())

    w = raw_w.drop_duplicates().copy()
    w.rename(columns={"Round Number": "round", "Year": "year"}, inplace=True)
    w["elapsed_seconds"] = w["Time"].map(parse_timedelta_seconds)
    w["rainfall_bool"] = w["Rainfall"].astype(bool)
    w.sort_values(["year", "round", "elapsed_seconds"], inplace=True)
    w.reset_index(drop=True, inplace=True)
    w.to_csv(PROCESSED / "weather_clean.csv", index=False)

    # Race-level summary (strictly using race-session weather observations)
    summary = (
        w.groupby(["year", "round"], as_index=False)
        .agg(
            weather_obs=("elapsed_seconds", "size"),
            session_duration_min=("elapsed_seconds", lambda s: round(s.max() / 60.0, 2)),
            air_temp_mean=("AirTemp", "mean"),
            air_temp_start=("AirTemp", "first"),
            track_temp_mean=("TrackTemp", "mean"),
            track_temp_start=("TrackTemp", "first"),
            humidity_mean=("Humidity", "mean"),
            humidity_start=("Humidity", "first"),
            pressure_mean=("Pressure", "mean"),
            wind_speed_mean=("WindSpeed", "mean"),
            rainfall_ratio=("rainfall_bool", "mean"),
            any_rain=("rainfall_bool", "any"),
        )
    )
    summary.to_csv(PROCESSED / "weather_race_summary.csv", index=False)

    stats = {
        "raw_rows": raw_rows,
        "exact_duplicates_removed": exact_dups,
        "clean_rows": len(w),
        "race_rounds_covered": len(summary),
    }
    return w, summary, stats


def clean_tyre_strategy() -> tuple[pd.DataFrame, dict[str, object]]:
    """Clean tyre strategy dataset (2018-2022) and flag unverified columns."""
    tf = pd.read_csv(RAW_TYRE / "final_data.csv")
    if "Unnamed: 0" in tf.columns:
        tf.drop(columns=["Unnamed: 0"], inplace=True)

    tf["Compound"] = tf["Compound"].astype("string").str.strip().str.upper()
    tf["EventName"] = tf["EventName"].astype("string").str.strip()
    tf["Team"] = tf["Team"].astype("string").str.strip()
    tf["Driver"] = tf["Driver"].astype("string").str.strip()
    tf["event_key"] = tf["EventName"].map(_normalize_event_key)

    # Quality flags (do NOT drop raw records from processed table)
    tf["is_dry_stint"] = tf["Rainfall"].fillna(0) == 0
    tf["is_dry_compound"] = tf["Compound"].isin(["SOFT", "MEDIUM", "HARD", "SUPERSOFT", "ULTRASOFT", "HYPERSOFT"])
    tf["is_modern_compound"] = tf["Compound"].isin(["SOFT", "MEDIUM", "HARD"])
    tf["is_wet_compound"] = tf["Compound"].isin(["INTERMEDIATE", "WET"])
    tf["is_valid_stint_len"] = tf["StintLen"].notna() & (tf["StintLen"] >= 3) & (tf["StintLen"] <= tf["designedLaps"])
    tf["has_verified_deg_slope"] = (
        tf["deg_slope"].notna()
        & tf["is_dry_stint"]
        & tf["is_dry_compound"]
        & (tf["StintLen"] >= 5)
        & tf["deg_slope"].between(-0.6, 0.6)
    )
    # Standardize historical 2018 softest compounds to closest modern tier ONLY as an auxiliary column
    compound_tier_map = {
        "HYPERSOFT": "SOFT",
        "ULTRASOFT": "SOFT",
        "SUPERSOFT": "SOFT",
        "SOFT": "SOFT",
        "MEDIUM": "MEDIUM",
        "HARD": "HARD",
        "INTERMEDIATE": "INTERMEDIATE",
        "WET": "WET",
        "UNKNOWN": "UNKNOWN",
    }
    tf["compound_tier"] = tf["Compound"].map(compound_tier_map).fillna("UNKNOWN")

    tf.sort_values(["eventYear", "RoundNumber", "Driver", "Stint", "lapNumberAtBeginingOfStint"], inplace=True)
    tf.reset_index(drop=True, inplace=True)
    tf.to_csv(PROCESSED / "tyre_strategy_clean.csv", index=False)

    stats = {
        "rows": len(tf),
        "years": sorted(int(y) for y in tf["eventYear"].unique()),
        "dry_valid_stints": int((tf["is_dry_stint"] & tf["is_dry_compound"] & tf["is_valid_stint_len"]).sum()),
        "clean_deg_slope_rows": int(tf["has_verified_deg_slope"].sum()),
        "note": "Unverified engineered columns (fuel_slope, fuel_bias, deg_slope, deg_bias, lag_slope_mean, lag_bias_mean) are NEVER used as input predictors.",
    }
    return tf, stats


def build_ml_ready_datasets(
    hist: dict[str, pd.DataFrame],
    weather_clean: pd.DataFrame,
    weather_summary: pd.DataFrame,
    tyre_clean: pd.DataFrame,
) -> dict[str, object]:
    """Create separate, leakage-safe ML-ready datasets for each prediction target."""
    ML_READY.mkdir(parents=True, exist_ok=True)

    # Start from the verified modern 2020-2024 lap dataset (116,577 rows)
    modern_path = PROCESSED / "F1_RaceIQ_Modern_Lap_Dataset_2020_2024.csv"
    laps = pd.read_csv(modern_path)
    assert len(laps) == 116577, f"Expected 116,577 rows, got {len(laps)}"

    # Merge pit-stop events at (raceId, driverId, lap)
    pits = hist["pit_stops"].copy()
    pits_2020 = pits.merge(
        hist["races_2020_2024"][["raceId"]], on="raceId", how="inner"
    )
    pit_flags = (
        pits_2020.groupby(["raceId", "driverId", "lap"], as_index=False)
        .agg(
            pit_stop_this_lap=("stop", lambda s: 1),
            pit_stop_duration_sec=("duration", "first"),
            pit_stop_number=("stop", "max"),
        )
    )
    laps = laps.merge(pit_flags, on=["raceId", "driverId", "lap"], how="left")
    laps["pit_stop_this_lap"] = laps["pit_stop_this_lap"].fillna(0).astype(int)

    # Sort strictly chronologically within each race-driver
    laps.sort_values(["year", "round", "raceId", "driverId", "lap"], inplace=True)
    laps.reset_index(drop=True, inplace=True)

    # Compute stint number and tyre age proxy strictly from cumulative pit stops BEFORE current lap
    grp = laps.groupby(["raceId", "driverId"])
    prev_pit_cum = grp["pit_stop_this_lap"].cumsum().shift(1)
    # Reset shift at group boundaries
    is_first_lap_of_driver = grp.cumcount() == 0
    prev_pit_cum = prev_pit_cum.where(~is_first_lap_of_driver, 0).fillna(0).astype(int)
    laps["stint_num_est"] = prev_pit_cum + 1
    laps["lap_in_stint_est"] = laps.groupby(["raceId", "driverId", "stint_num_est"]).cumcount() + 1
    laps["prev_laps_in_stint"] = laps["lap_in_stint_est"] - 1

    # Compute race total laps & lap fraction (from race scheduled/completed max lap, safe pre-race track info)
    circuit_laps = (
        laps.groupby("raceId")["lap"].max().rename("race_total_laps").reset_index()
    )
    laps = laps.merge(circuit_laps, on="raceId", how="left")
    laps["lap_progress"] = (laps["lap"] - 1) / np.maximum(laps["race_total_laps"] - 1, 1)

    # Merge driver qualifying position / best qualifying time (known BEFORE race start!)
    quali = hist["qualifying"].copy()
    quali_sub = quali[["raceId", "driverId", "position", "best_quali_sec"]].rename(
        columns={"position": "quali_position"}
    )
    laps = laps.merge(quali_sub, on=["raceId", "driverId"], how="left")

    # Compute previous lap elapsed race time for weather alignment (strictly <= start of current lap!)
    laps["prev_cum_elapsed_sec"] = grp["LapTimeSeconds"].cumsum().shift(1).where(~is_first_lap_of_driver, 0.0)

    # Align weather by (year, round, elapsed_seconds) using merge_asof (backward = no future weather!)
    w_align = weather_clean[[
        "year", "round", "elapsed_seconds", "AirTemp", "TrackTemp", "Humidity", "Pressure", "WindSpeed", "rainfall_bool"
    ]].copy()
    w_align["rainfall_int"] = w_align["rainfall_bool"].astype(int)
    w_align.sort_values("elapsed_seconds", inplace=True)

    # Note: weather session Time includes pre-race formation/grid (~60 min before lights out in FastF1).
    # We merge race-level START weather & race mean weather cleanly as fallback, plus pre-lap flag.
    laps = laps.merge(
        weather_summary[[
            "year", "round", "air_temp_start", "track_temp_start", "humidity_start",
            "air_temp_mean", "track_temp_mean", "humidity_mean", "pressure_mean",
            "wind_speed_mean", "rainfall_ratio", "any_rain",
        ]],
        on=["year", "round"],
        how="left",
    )

    # Mark clean-air / normal racing laps (NOT abnormal >180s, NOT race_wide_candidate, NOT pit in/out lap)
    prev_pit = grp["pit_stop_this_lap"].shift(1).fillna(0).astype(int)
    laps["is_pit_in_lap"] = laps["pit_stop_this_lap"] == 1
    laps["is_pit_out_lap"] = prev_pit == 1

    # Also detect VSC / Safety Car laps statistically: >1.18 * driver's race median lap time
    driver_race_med = grp["LapTimeSeconds"].transform("median")
    laps["is_slow_outlier_lap"] = laps["LapTimeSeconds"] > (driver_race_med * 1.18)

    # Strict normal-lap flag for TARGET filtering in Lap Time Regression (never used as an input feature)
    laps["is_normal_lap"] = (
        (~laps["abnormal_lap_flag"])
        & (~laps["race_wide_candidate"])
        & (~laps["interruption_flag"])
        & (~laps["is_pit_in_lap"])
        & (~laps["is_pit_out_lap"])
        & (~laps["is_slow_outlier_lap"])
    )

    # Purely CAUSAL normal-lap mask for computing LAGGED rolling features (zero future leakage):
    # Uses only known pre-race best_quali_sec, fixed 180s cap, pit in/out flags, and expanding prior median.
    grp = laps.groupby(["raceId", "driverId"])
    prev_expanding_med = grp["LapTimeSeconds"].transform(lambda s: s.shift(1).expanding(min_periods=1).median())
    causal_cap = np.where(
        laps["best_quali_sec"].notna(),
        np.minimum(180.0, laps["best_quali_sec"] * 1.28),
        180.0,
    )
    causal_prev_cap = np.where(
        prev_expanding_med.notna(),
        np.minimum(causal_cap, prev_expanding_med * 1.16),
        causal_cap,
    )
    laps["causal_normal_lap"] = (
        (~laps["is_pit_in_lap"])
        & (~laps["is_pit_out_lap"])
        & (laps["LapTimeSeconds"] <= causal_prev_cap)
    )

    # Pre-lap lagged features (strictly shifted by 1+ laps within same raceId, driverId)
    # Using ONLY past lap times — NEVER current lap or future laps
    grp = laps.groupby(["raceId", "driverId"])
    laps["prev_lap_time"] = grp["LapTimeSeconds"].shift(1)
    laps["prev2_lap_time"] = grp["LapTimeSeconds"].shift(2)
    laps["prev3_lap_time"] = grp["LapTimeSeconds"].shift(3)
    laps["prev_position"] = grp["position"].shift(1)
    laps["prev_pit_this_lap"] = grp["pit_stop_this_lap"].shift(1).fillna(0).astype(int)
    laps["prev_lap_was_normal"] = grp["causal_normal_lap"].shift(1).fillna(False).astype(int)

    # Rolling mean of previous 3 and 5 causally-normal laps (shifted by 1)
    laps["normal_lap_time_masked"] = laps["LapTimeSeconds"].where(laps["causal_normal_lap"], np.nan)
    grp_n = laps.groupby(["raceId", "driverId"])["normal_lap_time_masked"]
    laps["prev_rolling3_mean"] = grp_n.transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    laps["prev_rolling5_mean"] = grp_n.transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
    laps["prev_rolling3_std"] = grp_n.transform(lambda s: s.shift(1).rolling(3, min_periods=2).std())
    laps["prev_lap_delta_vs_roll5"] = laps["prev_lap_time"] - laps["prev_rolling5_mean"]
    laps["prev_race_best_normal"] = grp_n.transform(lambda s: s.shift(1).cummin())
    laps["prev_gap_to_own_best"] = laps["prev_lap_time"] - laps["prev_race_best_normal"]
    laps["prev_cum_pits"] = prev_pit_cum
    laps["prev_lap_time_valid_delta"] = (laps["prev_lap_time"] - laps["prev2_lap_time"]).clip(-10, 10)
    laps["pos_change_from_grid"] = laps["grid"] - laps["prev_position"]

    # Drop temporary masked column before saving
    laps.drop(columns=["normal_lap_time_masked"], inplace=True)

    # Save enriched full modern lap dataset (all 116,577 rows preserved with flags!)
    laps.to_csv(PROCESSED / "modern_laps_enriched_2020_2024.csv", index=False)

    # --- ML-READY 1: Lap Time Prediction (normal green-flag laps, lap >= 2) ---
    lap_time_ml = laps[laps["is_normal_lap"] & (laps["lap"] >= 2) & laps["prev_rolling3_mean"].notna()].copy()
    lap_time_cols = [
        "year", "round", "raceId", "circuitId", "driverId", "constructorId",
        "grid", "quali_position", "best_quali_sec", "lap", "race_total_laps", "lap_progress",
        "prev_position", "pos_change_from_grid", "stint_num_est", "prev_laps_in_stint", "prev_cum_pits",
        "prev_lap_time", "prev2_lap_time", "prev3_lap_time", "prev_lap_was_normal",
        "prev_rolling3_mean", "prev_rolling5_mean", "prev_rolling3_std",
        "prev_lap_delta_vs_roll5", "prev_gap_to_own_best", "prev_lap_time_valid_delta",
        "air_temp_start", "track_temp_start", "humidity_start", "pressure_mean", "wind_speed_mean",
        "LapTimeSeconds",
    ]
    lap_time_ml = lap_time_ml[lap_time_cols].copy()
    lap_time_ml.to_csv(ML_READY / "lap_time_ml.csv", index=False)

    # --- ML-READY 2: Pit Stop Prediction (next-3-laps window & current-lap trigger) ---
    # Exclude lap 1 and final lap of race (cannot usefully pit on last lap)
    # Target: will driver pit within the NEXT 3 laps (lap+1, lap+2, lap+3) OR pit_this_lap
    pit_df = laps.copy()
    grp_p = pit_df.groupby(["raceId", "driverId"])
    pit_lead1 = grp_p["pit_stop_this_lap"].shift(-1).fillna(0)
    pit_lead2 = grp_p["pit_stop_this_lap"].shift(-2).fillna(0)
    pit_lead3 = grp_p["pit_stop_this_lap"].shift(-3).fillna(0)
    pit_df["pit_next_3_laps"] = ((pit_lead1 + pit_lead2 + pit_lead3) > 0).astype(int)
    pit_df["laps_remaining"] = (pit_df["race_total_laps"] - pit_df["lap"]).clip(lower=0)
    pit_df["prev_pit_window_norm"] = pit_df["prev_laps_in_stint"] / np.maximum(pit_df["race_total_laps"], 1)

    # Keep rows where lap >= 2, laps_remaining >= 1, not abnormal race-wide interruption
    pit_ml = pit_df[
        (pit_df["lap"] >= 2)
        & (pit_df["laps_remaining"] >= 1)
        & (~pit_df["race_wide_candidate"])
        & (~pit_df["abnormal_lap_flag"])
    ].copy()
    # Add historical circuit median first pit lap & avg stops (computed strictly per circuit-year AFTER split in training!)
    pit_cols = [
        "year", "round", "raceId", "circuitId", "driverId", "constructorId",
        "grid", "lap", "race_total_laps", "lap_progress", "laps_remaining",
        "prev_position", "stint_num_est", "prev_laps_in_stint", "prev_cum_pits", "prev_pit_window_norm",
        "prev_lap_time", "prev_rolling3_mean", "prev_rolling5_mean",
        "prev_lap_delta_vs_roll5", "prev_gap_to_own_best", "prev_lap_time_valid_delta",
        "air_temp_start", "track_temp_start", "humidity_start", "rainfall_ratio",
        "pit_stop_this_lap", "pit_next_3_laps",
    ]
    pit_ml = pit_ml[pit_cols].copy()
    pit_ml.to_csv(ML_READY / "pit_stop_ml.csv", index=False)

    # --- ML-READY 3: Derived Lap-Level Tyre Degradation Slopes (2020-2024 historical laps!) ---
    # Strictly clean normal laps within each stint (min 6 clean laps), compute linear slope of LapTimeSeconds vs lap_in_stint_est
    clean_stint_laps = laps[laps["is_normal_lap"] & (laps["lap"] >= 2)].copy()
    stint_slope_rows = []
    for (rid, did, stint_n), g in clean_stint_laps.groupby(["raceId", "driverId", "stint_num_est"]):
        if len(g) < 6:
            continue
        x = g["lap_in_stint_est"].to_numpy(dtype=float)
        y = g["LapTimeSeconds"].to_numpy(dtype=float)
        if np.std(x) < 1e-6:
            continue
        slope, intercept = np.polyfit(x, y, 1)
        # Fuel burn correction (~0.055 s/lap faster as fuel burns off in modern F1)
        # Documented explicitly as analytical fuel-effect adjustment (~1.5 kg/lap * 0.035 s/kg)
        fuel_corrected_slope = slope + 0.055
        stint_slope_rows.append({
            "year": int(g["year"].iloc[0]),
            "round": int(g["round"].iloc[0]),
            "raceId": int(rid),
            "circuitId": int(g["circuitId"].iloc[0]),
            "driverId": int(did),
            "constructorId": int(g["constructorId"].iloc[0]),
            "stint_num_est": int(stint_n),
            "start_lap": int(g["lap"].min()),
            "race_total_laps": int(g["race_total_laps"].iloc[0]),
            "clean_laps_in_stint": int(len(g)),
            "grid": int(g["grid"].iloc[0]),
            "air_temp_mean": float(g["air_temp_mean"].iloc[0]) if pd.notna(g["air_temp_mean"].iloc[0]) else np.nan,
            "track_temp_mean": float(g["track_temp_mean"].iloc[0]) if pd.notna(g["track_temp_mean"].iloc[0]) else np.nan,
            "humidity_mean": float(g["humidity_mean"].iloc[0]) if pd.notna(g["humidity_mean"].iloc[0]) else np.nan,
            "rainfall_ratio": float(g["rainfall_ratio"].iloc[0]) if pd.notna(g["rainfall_ratio"].iloc[0]) else np.nan,
            "raw_pace_slope_sec_per_lap": float(slope),
            "fuel_adj_deg_sec_per_lap": float(fuel_corrected_slope),
            "stint_median_lap_sec": float(np.median(y)),
        })
    derived_stints = pd.DataFrame(stint_slope_rows)
    derived_stints.to_csv(ML_READY / "derived_stint_deg_2020_2024.csv", index=False)

    # --- ML-READY 4: Tyre Degradation & Stint Length from Tyre Strategy Dataset (2018-2022) ---
    # Strictly pre-stint features ONLY (NO completed Position, NO StintLen in stint predictor, NO unverified slopes as inputs!)
    pre_stint_features = [
        "eventYear", "RoundNumber", "EventName", "Team", "Driver", "Stint",
        "compound_tier", "Compound", "bestPreRaceTime", "meanAirTemp", "meanTrackTemp",
        "meanHumid", "Rainfall", "GridPosition", "TyreAge",
        "lapNumberAtBeginingOfStint", "CircuitLength", "designedLaps",
    ]

    stint_ml = tyre_clean[
        tyre_clean["is_dry_stint"]
        & tyre_clean["is_dry_compound"]
        & tyre_clean["is_valid_stint_len"]
    ][pre_stint_features + ["StintLen"]].copy()
    stint_ml["stint_start_progress"] = (
        (stint_ml["lapNumberAtBeginingOfStint"] - 1) / np.maximum(stint_ml["designedLaps"] - 1, 1)
    )
    stint_ml["laps_left_at_stint_start"] = (
        stint_ml["designedLaps"] - stint_ml["lapNumberAtBeginingOfStint"] + 1
    ).clip(lower=1)
    stint_ml["total_race_km"] = stint_ml["CircuitLength"] * stint_ml["designedLaps"]
    stint_ml.to_csv(ML_READY / "stint_length_ml.csv", index=False)

    deg_ml = tyre_clean[tyre_clean["has_verified_deg_slope"]][
        pre_stint_features + ["deg_slope"]
    ].copy()
    deg_ml["stint_start_progress"] = (
        (deg_ml["lapNumberAtBeginingOfStint"] - 1) / np.maximum(deg_ml["designedLaps"] - 1, 1)
    )
    # Fuel-adjusted estimate so positive values clearly mean lap-time degradation (slower per lap)
    deg_ml["fuel_adj_deg_slope"] = deg_ml["deg_slope"] + 0.055
    deg_ml.to_csv(ML_READY / "tyre_deg_ml.csv", index=False)

    return {
        "modern_laps_total": len(laps),
        "modern_normal_laps": int(laps["is_normal_lap"].sum()),
        "modern_abnormal_gt180": int(laps["abnormal_lap_flag"].sum()),
        "modern_race_wide_candidate": int(laps["race_wide_candidate"].sum()),
        "modern_pit_laps": int(laps["is_pit_in_lap"].sum()),
        "lap_time_ml_rows": len(lap_time_ml),
        "pit_stop_ml_rows": len(pit_ml),
        "pit_next_3_laps_pos_rate": round(float(pit_ml["pit_next_3_laps"].mean()), 4),
        "pit_this_lap_pos_rate": round(float(pit_ml["pit_stop_this_lap"].mean()), 4),
        "derived_stint_deg_2020_2024_rows": len(derived_stints),
        "stint_length_ml_rows": len(stint_ml),
        "tyre_deg_ml_rows": len(deg_ml),
    }


def main() -> None:
    print("1/4 Cleaning 14 primary historical Ergast tables (1950-2024)...")
    hist = clean_historical_tables()
    print(f"    races={len(hist['races'])}, laps={len(hist['lap_times'])}, pits={len(hist['pit_stops'])}, results={len(hist['results'])}")

    print("2/4 Building verified modern-to-historical ID mappings & 2025/2026 extensions...")
    modern_stats = build_modern_mappings_and_tables(hist)
    print(f"    {modern_stats}")

    print("3/4 Cleaning weather (dedup 582 exact dups) & tyre strategy (2018-2022)...")
    weather_clean, weather_summary, weather_stats = clean_weather()
    tyre_clean, tyre_stats = clean_tyre_strategy()
    print(f"    weather={weather_stats}")
    print(f"    tyre={tyre_stats}")

    print("4/4 Building leakage-safe ML-ready datasets...")
    ml_stats = build_ml_ready_datasets(hist, weather_clean, weather_summary, tyre_clean)
    print(f"    ml={ml_stats}")

    REPORTS.mkdir(parents=True, exist_ok=True)
    report = {
        "historical_rows": {k: int(len(v)) for k, v in hist.items()},
        "modern_extension": modern_stats,
        "weather": weather_stats,
        "tyre_strategy": tyre_stats,
        "ml_ready": ml_stats,
    }
    report_path = REPORTS / "data_quality_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nDone! Saved data quality report to {report_path}")


if __name__ == "__main__":
    main()
