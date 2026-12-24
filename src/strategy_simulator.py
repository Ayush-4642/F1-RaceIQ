"""
F1 RaceIQ — Analytical Race Strategy Simulator.

Combines trained ML models (tyre degradation & expected stint length) with
realistic, transparent F1 physics parameters (compound pace delta, fuel-burn
effect, tyre cliff penalty beyond expected stint life, pit-lane time loss,
and mandatory 2-compound dry-race rule) to compare 1-stop vs 2-stop strategies.

NOTE: This is an analytical portfolio simulator built on historical public data,
not a proprietary Formula 1 team real-time strategy engine.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from prediction import predict_stint_length, predict_tyre_degradation


# Reference compound pace offsets relative to MEDIUM (seconds/lap, fresh tyre)
# Derived from typical dry Pirelli race-pace separation (analytical priors)
DEFAULT_COMPOUND_PACE_OFFSET = {
    "SOFT": -0.55,
    "MEDIUM": 0.00,
    "HARD": 0.48,
}

# Baseline degradation multiplier if ML prediction is flat/noisy (ensures realistic compound ordering)
COMPOUND_DEG_FLOOR = {
    "SOFT": 0.055,
    "MEDIUM": 0.032,
    "HARD": 0.018,
}

COMPOUND_MAX_LIFE_CAP = {
    "SOFT": 28,
    "MEDIUM": 40,
    "HARD": 52,
}

FUEL_EFFECT_SEC_PER_LAP = 0.055  # ~1.5 kg/lap * ~0.035 s/kg faster over race distance


@dataclass
class SimulationInputs:
    event_name: str
    round_num: int
    team: str
    driver: str
    base_race_pace_sec: float
    best_pre_race_time_sec: float
    designed_laps: int
    circuit_length_km: float
    air_temp: float = 24.0
    track_temp: float = 36.0
    humidity: float = 45.0
    grid_position: int = 5
    pit_loss_sec: float = 22.0
    soft_pace_offset: float = DEFAULT_COMPOUND_PACE_OFFSET["SOFT"]
    medium_pace_offset: float = DEFAULT_COMPOUND_PACE_OFFSET["MEDIUM"]
    hard_pace_offset: float = DEFAULT_COMPOUND_PACE_OFFSET["HARD"]


def simulate_single_strategy(
    inputs: SimulationInputs,
    compounds: list[str],
    stint_lengths: list[int],
    stint_deg_cache: dict[tuple[str, int, int], float] | None = None,
    stint_life_cache: dict[tuple[str, int, int], float] | None = None,
) -> dict[str, Any]:
    """Simulate a single multi-stint dry race strategy lap-by-lap."""
    assert len(compounds) == len(stint_lengths)
    assert sum(stint_lengths) == inputs.designed_laps
    assert len(set(compounds)) >= 2, "Dry F1 rules require at least 2 distinct compounds."

    offsets = {
        "SOFT": inputs.soft_pace_offset,
        "MEDIUM": inputs.medium_pace_offset,
        "HARD": inputs.hard_pace_offset,
    }

    lap_records: list[dict[str, Any]] = []
    stint_summaries: list[dict[str, Any]] = []
    current_lap = 1
    total_time = 0.0
    n_stops = len(compounds) - 1

    for s_idx, (comp, s_len) in enumerate(zip(compounds, stint_lengths), start=1):
        key = (comp, s_idx, current_lap)
        if stint_deg_cache is not None and key in stint_deg_cache:
            ml_deg = stint_deg_cache[key]
        else:
            ml_deg = predict_tyre_degradation(
                event_name=inputs.event_name,
                round_num=inputs.round_num,
                team=inputs.team,
                driver=inputs.driver,
                stint=s_idx,
                compound_tier=comp,
                best_pre_race_time=inputs.best_pre_race_time_sec,
                air_temp=inputs.air_temp,
                track_temp=inputs.track_temp,
                humidity=inputs.humidity,
                grid_position=inputs.grid_position,
                tyre_age=1,
                lap_start=current_lap,
                circuit_length_km=inputs.circuit_length_km,
                designed_laps=inputs.designed_laps,
            )
            if stint_deg_cache is not None:
                stint_deg_cache[key] = ml_deg

        # Blend ML prediction with physics floor so Soft always degrades >= Medium >= Hard realistically
        deg_slope = max(ml_deg, COMPOUND_DEG_FLOOR[comp])

        if stint_life_cache is not None and key in stint_life_cache:
            pred_life = stint_life_cache[key]
        else:
            pred_life = predict_stint_length(
                event_name=inputs.event_name,
                round_num=inputs.round_num,
                team=inputs.team,
                driver=inputs.driver,
                stint=s_idx,
                compound_tier=comp,
                best_pre_race_time=inputs.best_pre_race_time_sec,
                air_temp=inputs.air_temp,
                track_temp=inputs.track_temp,
                humidity=inputs.humidity,
                grid_position=inputs.grid_position,
                tyre_age=1,
                lap_start=current_lap,
                circuit_length_km=inputs.circuit_length_km,
                designed_laps=inputs.designed_laps,
            )
            if stint_life_cache is not None:
                stint_life_cache[key] = pred_life

        eff_life = min(max(pred_life, 10.0), float(COMPOUND_MAX_LIFE_CAP[comp]))

        stint_time = 0.0
        for age in range(1, s_len + 1):
            race_lap = current_lap + age - 1
            # Fuel burn starts heavy (+FUEL * L/2) and finishes light (-FUEL * L/2)
            fuel_delta = FUEL_EFFECT_SEC_PER_LAP * (inputs.designed_laps * 0.5 - (race_lap - 1))
            wear_delta = deg_slope * (age - 1)
            # Non-linear tyre cliff beyond 85% of effective tyre life
            cliff_start = 0.85 * eff_life
            cliff_delta = 0.0
            if age > cliff_start:
                over = age - cliff_start
                cliff_delta = 0.045 * (over ** 1.75)

            pit_delta = inputs.pit_loss_sec if (s_idx > 1 and age == 1) else 0.0
            lap_time = inputs.base_race_pace_sec + offsets[comp] + fuel_delta + wear_delta + cliff_delta + pit_delta
            stint_time += lap_time
            total_time += lap_time

            lap_records.append({
                "lap": race_lap,
                "stint": s_idx,
                "compound": comp,
                "tyre_age": age,
                "lap_time_sec": round(lap_time, 3),
                "cum_time_sec": round(total_time, 3),
                "is_pit_lap": pit_delta > 0,
            })

        stint_summaries.append({
            "stint": s_idx,
            "compound": comp,
            "start_lap": current_lap,
            "end_lap": current_lap + s_len - 1,
            "length_laps": s_len,
            "deg_slope_s_per_lap": round(deg_slope, 4),
            "ml_raw_deg": round(ml_deg, 4),
            "pred_life_laps": round(eff_life, 1),
            "stint_time_sec": round(stint_time, 2),
        })
        current_lap += s_len

    pit_laps = [s["start_lap"] for s in stint_summaries[1:]]
    label = f"{n_stops}-Stop: " + " → ".join(compounds) + f" (Pit L{', L'.join(map(str, pit_laps))})"
    return {
        "strategy_label": label,
        "stops": n_stops,
        "compounds": compounds,
        "stint_lengths": stint_lengths,
        "pit_laps": pit_laps,
        "total_time_sec": round(total_time, 2),
        "avg_lap_sec": round(total_time / inputs.designed_laps, 3),
        "stint_summaries": stint_summaries,
        "laps_df": pd.DataFrame(lap_records),
    }


def optimize_strategies(
    inputs: SimulationInputs,
    candidate_strategies: list[list[str]] | None = None,
    step_laps: int = 2,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Compare optimal pit windows across 1-stop and 2-stop compound combinations."""
    L = inputs.designed_laps
    if candidate_strategies is None:
        candidate_strategies = [
            # 1-stop options
            ["SOFT", "HARD"],
            ["MEDIUM", "HARD"],
            ["SOFT", "MEDIUM"],
            ["HARD", "MEDIUM"],
            ["HARD", "SOFT"],
            # 2-stop options
            ["SOFT", "MEDIUM", "HARD"],
            ["SOFT", "MEDIUM", "MEDIUM"],
            ["SOFT", "HARD", "SOFT"],
            ["MEDIUM", "HARD", "MEDIUM"],
            ["MEDIUM", "MEDIUM", "SOFT"],
            ["SOFT", "HARD", "MEDIUM"],
        ]

    # Cache ML predictions rounded by start lap bin for instant interactive UI response
    deg_cache: dict[tuple[str, int, int], float] = {}
    life_cache: dict[tuple[str, int, int], float] = {}

    best_per_combo: list[dict[str, Any]] = []
    for combo in candidate_strategies:
        n_stops = len(combo) - 1
        best_sim: dict[str, Any] | None = None

        if n_stops == 1:
            min_s1 = max(8, int(L * 0.22))
            max_s1 = min(L - 8, int(L * 0.68))
            for s1 in range(min_s1, max_s1 + 1, step_laps):
                s2 = L - s1
                if s2 < 8 or s1 > COMPOUND_MAX_LIFE_CAP[combo[0]] + 4 or s2 > COMPOUND_MAX_LIFE_CAP[combo[1]] + 4:
                    continue
                sim = simulate_single_strategy(inputs, combo, [s1, s2], deg_cache, life_cache)
                if best_sim is None or sim["total_time_sec"] < best_sim["total_time_sec"]:
                    best_sim = sim
        elif n_stops == 2:
            min_len = max(8, int(L * 0.16))
            for s1 in range(min_len, int(L * 0.45) + 1, max(3, step_laps)):
                for s2 in range(min_len, int(L * 0.45) + 1, max(3, step_laps)):
                    s3 = L - s1 - s2
                    if s3 < min_len:
                        continue
                    if (
                        s1 > COMPOUND_MAX_LIFE_CAP[combo[0]] + 2
                        or s2 > COMPOUND_MAX_LIFE_CAP[combo[1]] + 2
                        or s3 > COMPOUND_MAX_LIFE_CAP[combo[2]] + 2
                    ):
                        continue
                    sim = simulate_single_strategy(inputs, combo, [s1, s2, s3], deg_cache, life_cache)
                    if best_sim is None or sim["total_time_sec"] < best_sim["total_time_sec"]:
                        best_sim = sim

        if best_sim is not None:
            best_per_combo.append(best_sim)

    best_per_combo.sort(key=lambda d: d["total_time_sec"])
    if not best_per_combo:
        return pd.DataFrame(), []

    fastest_time = best_per_combo[0]["total_time_sec"]
    summary_rows = []
    for rank, s in enumerate(best_per_combo, start=1):
        summary_rows.append({
            "rank": rank,
            "stops": f"{s['stops']}-Stop",
            "strategy": " → ".join(s["compounds"]),
            "stint_laps": " / ".join(map(str, s["stint_lengths"])),
            "pit_laps": ", ".join(f"L{p}" for p in s["pit_laps"]),
            "total_time_min": format_race_time(s["total_time_sec"]),
            "total_time_sec": s["total_time_sec"],
            "gap_to_best_sec": round(s["total_time_sec"] - fastest_time, 2),
            "avg_lap_sec": s["avg_lap_sec"],
        })
    return pd.DataFrame(summary_rows), best_per_combo


def format_race_time(total_sec: float) -> str:
    hrs = int(total_sec // 3600)
    mins = int((total_sec % 3600) // 60)
    secs = total_sec % 60
    return f"{hrs}:{mins:02d}:{secs:05.2f}"
