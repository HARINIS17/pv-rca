"""Phase 2 - Step 1: Controlled Fault Injection for Unlabelled Plant 1 Test Data.

Reads data/clean/features.csv and data/clean/events.csv without modifying any
existing files, re-derives training-only P_STC (consistent with 02_features.py),
injects 70 non-overlapping controlled faults (10 per category across 7 fault
types) strictly within the test period (2020-06-04 to 2020-06-17), preserves all
original columns alongside modified measurements and recalculated dependent
physics features, verifies 11 validation checks, and saves:
  - data/injected/injected_test_data.csv
  - data/injected/test_set_labels.csv
  - report/injection_summary.txt
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd


FAULT_CATEGORIES = [
    "soiling",
    "partial_shading",
    "inverter_fault",
    "string_degradation",
    "sensor_fault",
    "grid_curtailment",
    "environmental_transient",
]


@dataclass(frozen=True)
class InjectionConfig:
    """Configurable paths, random seed, physics constants, and injection counts."""

    project_root: Path = Path(__file__).resolve().parent.parent
    random_seed: int = 42
    injections_per_category: int = 10

    # Physics constants (must match 02_features.py)
    gamma_per_c: float = -0.004
    ref_temp_c: float = 25.0
    ref_irradiance: float = 1.0
    daytime_irradiation_threshold: float = 0.02
    step_minutes: float = 15.0

    # Test period boundaries
    test_start_date: str = "2020-06-04"
    test_end_date: str = "2020-06-17"

    @property
    def features_path(self) -> Path:
        return self.project_root / "data" / "clean" / "features.csv"

    @property
    def events_path(self) -> Path:
        return self.project_root / "data" / "clean" / "events.csv"

    @property
    def output_data_path(self) -> Path:
        return self.project_root / "data" / "injected" / "injected_test_data.csv"

    @property
    def output_labels_path(self) -> Path:
        return self.project_root / "data" / "injected" / "test_set_labels.csv"

    @property
    def summary_path(self) -> Path:
        return self.project_root / "report" / "injection_summary.txt"


def estimate_train_p_stc(df: pd.DataFrame, cfg: InjectionConfig) -> float:
    """Estimate P_STC strictly from valid daytime training observations."""
    train = df[df["split"] == "train"].copy()
    factor = (train["irradiation"] / cfg.ref_irradiance) * (
        1.0 + cfg.gamma_per_c * (train["module_temp"] - cfg.ref_temp_c)
    )
    mask = (
        (~train["weather_missing"].astype(bool))
        & train["is_daytime"].astype(bool)
        & factor.notna()
        & (factor > 0.0)
        & train["dc_power_scaled"].notna()
        & (train["dc_power_scaled"] > 0.0)
    )
    if not mask.any():
        raise ValueError("No valid training rows found to estimate P_STC.")
    return float((train.loc[mask, "dc_power_scaled"] / factor.loc[mask]).median())


def build_occupied_intervals(events_df: pd.DataFrame) -> dict[str, list[tuple[pd.Timestamp, pd.Timestamp]]]:
    """Initialize per-inverter occupied intervals from existing test-period events."""
    occupied: dict[str, list[tuple[pd.Timestamp, pd.Timestamp]]] = {}
    test_events = events_df[events_df["split"] == "test"]
    for _, row in test_events.iterrows():
        inv = str(row["inverter_id"])
        occupied.setdefault(inv, []).append((row["start_time"], row["end_time"]))
    return occupied


def overlaps_any(
    occupied: dict[str, list[tuple[pd.Timestamp, pd.Timestamp]]],
    inverter_id: str,
    start_time: pd.Timestamp,
    end_time: pd.Timestamp,
) -> bool:
    """Return True if [start_time, end_time] overlaps any interval on inverter_id."""
    for s, e in occupied.get(inverter_id, []):
        if start_time <= e and end_time >= s:
            return True
    return False


def reserve_interval(
    occupied: dict[str, list[tuple[pd.Timestamp, pd.Timestamp]]],
    inverter_id: str,
    start_time: pd.Timestamp,
    end_time: pd.Timestamp,
) -> None:
    """Mark [start_time, end_time] as occupied for inverter_id."""
    occupied.setdefault(inverter_id, []).append((start_time, end_time))


def find_contiguous_daytime_windows(
    inv_df: pd.DataFrame,
    n_steps: int,
    step_minutes: float,
    occupied: dict[str, list[tuple[pd.Timestamp, pd.Timestamp]]],
    inverter_id: str,
    min_irr: float = 0.20,
    min_ac: float = 100.0,
    allowed_hours: set[int] | None = None,
) -> list[tuple[pd.Timestamp, pd.Timestamp, pd.Index]]:
    """Find contiguous 15-minute valid daytime physics windows of exact length n_steps."""
    candidates: list[tuple[pd.Timestamp, pd.Timestamp, pd.Index]] = []
    sub = inv_df.sort_values("timestamp")
    ts_vals = sub["timestamp"].to_numpy()
    dt_vals = sub["dt_minutes"].to_numpy()
    valid_vals = sub["is_valid_physics"].astype(bool).to_numpy()
    irr_vals = sub["irradiation"].to_numpy()
    ac_vals = sub["ac_power"].to_numpy()
    idx_vals = sub.index.to_numpy()

    if len(sub) < n_steps:
        return candidates

    for i in range(0, len(sub) - n_steps + 1):
        sl = slice(i, i + n_steps)
        if not np.all(valid_vals[sl]):
            continue
        if np.any(np.isnan(irr_vals[sl])) or np.min(irr_vals[sl]) < min_irr:
            continue
        if np.any(np.isnan(ac_vals[sl])) or np.min(ac_vals[sl]) < min_ac:
            continue
        # Ensure steps inside the window are strictly contiguous 15-minute intervals
        if n_steps > 1:
            inner_dts = dt_vals[i + 1 : i + n_steps]
            if np.any(np.isnan(inner_dts)) or np.any(inner_dts != step_minutes):
                continue

        st = pd.Timestamp(ts_vals[i])
        et = pd.Timestamp(ts_vals[i + n_steps - 1])
        if allowed_hours is not None:
            hours = {pd.Timestamp(t).hour for t in ts_vals[sl]}
            if not hours.issubset(allowed_hours):
                continue
        if overlaps_any(occupied, inverter_id, st, et):
            continue
        candidates.append((st, et, pd.Index(idx_vals[sl])))
    return candidates


def find_multiday_windows(
    inv_df: pd.DataFrame,
    n_days: int,
    occupied: dict[str, list[tuple[pd.Timestamp, pd.Timestamp]]],
    inverter_id: str,
) -> list[tuple[pd.Timestamp, pd.Timestamp, pd.Index]]:
    """Find contiguous calendar-day windows of length n_days on inverter_id."""
    candidates: list[tuple[pd.Timestamp, pd.Timestamp, pd.Index]] = []
    dates = sorted(inv_df["timestamp"].dt.date.unique())
    if len(dates) < n_days:
        return candidates

    for i in range(0, len(dates) - n_days + 1):
        d_start = dates[i]
        d_end = dates[i + n_days - 1]
        if (d_end - d_start).days != n_days - 1:
            continue
        mask = (inv_df["timestamp"].dt.date >= d_start) & (
            inv_df["timestamp"].dt.date <= d_end
        )
        win = inv_df.loc[mask]
        if win.empty or int(win["is_valid_physics"].sum()) < n_days * 20:
            continue
        st = win["timestamp"].min()
        et = win["timestamp"].max()
        if overlaps_any(occupied, inverter_id, st, et):
            continue
        candidates.append((st, et, win.index))
    return candidates


def select_and_inject_faults(
    test_df: pd.DataFrame,
    events_df: pd.DataFrame,
    cfg: InjectionConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Inject 10 non-overlapping faults per category into test_df."""
    rng = np.random.default_rng(cfg.random_seed)
    df = test_df.sort_values(["timestamp", "inverter_id"]).reset_index(drop=True)

    # Initialize separate modified measurement columns (preserve originals)
    df["dc_power_injected"] = df["dc_power_scaled"].astype(float)
    df["ac_power_injected"] = df["ac_power"].astype(float)
    df["irradiation_injected"] = df["irradiation"].astype(float)
    df["is_injected"] = False
    df["injected_injection_id"] = pd.Series(pd.NA, index=df.index, dtype="string")
    df["injected_fault_type"] = pd.Series(pd.NA, index=df.index, dtype="string")

    occupied = build_occupied_intervals(events_df)
    inverters = sorted(df["inverter_id"].unique().tolist())
    # Prefer inverters with zero existing test events first for long multi-day faults
    inv_event_counts = {
        inv: len(occupied.get(inv, [])) for inv in inverters
    }
    inverters_clean_first = sorted(
        inverters, key=lambda inv: (inv_event_counts[inv], inv)
    )
    inv_groups = {inv: g.copy() for inv, g in df.groupby("inverter_id")}

    labels: list[dict[str, object]] = []
    inj_counter = 1

    def record_injection(
        fault_type: str,
        inverter_id: str,
        st: pd.Timestamp,
        et: pd.Timestamp,
        win_idx: pd.Index,
        params: dict[str, object],
    ) -> None:
        nonlocal inj_counter
        inj_id = f"INJ_{inj_counter:04d}"
        inj_counter += 1
        reserve_interval(occupied, inverter_id, st, et)

        df.loc[win_idx, "is_injected"] = True
        df.loc[win_idx, "injected_injection_id"] = inj_id
        df.loc[win_idx, "injected_fault_type"] = fault_type

        duration_min = float((et - st).total_seconds() / 60.0 + cfg.step_minutes)
        n_daytime = int(df.loc[win_idx, "is_valid_physics"].sum())
        labels.append(
            {
                "injection_id": inj_id,
                "fault_type": fault_type,
                "inverter_id": inverter_id,
                "start_time": st,
                "end_time": et,
                "duration_minutes": duration_min,
                "n_affected_rows": int(len(win_idx)),
                "n_affected_daytime_rows": n_daytime,
                "injection_parameters": json.dumps(params, sort_keys=True),
            }
        )

    # 1. Soiling (10 injections): gradual 1-15% DC reduction over 7-10 days
    for inv in inverters_clean_first:
        if sum(1 for r in labels if r["fault_type"] == "soiling") >= cfg.injections_per_category:
            break
        n_days = int(rng.integers(7, 11))  # 7..10 days
        cands = find_multiday_windows(inv_groups[inv], n_days, occupied, inv)
        if not cands:
            continue
        st, et, win_idx = cands[int(rng.integers(0, len(cands)))]
        start_loss = float(np.round(rng.uniform(0.01, 0.03), 4))
        end_loss = float(np.round(rng.uniform(0.10, 0.15), 4))

        ts_win = df.loc[win_idx, "timestamp"]
        span_sec = max((et - st).total_seconds(), 1.0)
        progress = (ts_win - st).dt.total_seconds() / span_sec
        loss_curve = start_loss + (end_loss - start_loss) * progress
        scale = 1.0 - loss_curve.to_numpy()

        df.loc[win_idx, "dc_power_injected"] = df.loc[win_idx, "dc_power_scaled"].to_numpy() * scale
        df.loc[win_idx, "ac_power_injected"] = df.loc[win_idx, "ac_power"].to_numpy() * scale

        record_injection(
            "soiling",
            inv,
            st,
            et,
            win_idx,
            {"n_days": n_days, "start_loss_frac": start_loss, "end_loss_frac": end_loss},
        )

    # 2. String/module degradation (10 injections): persistent 10-25% DC drop over >= 1 day
    inv_order = list(inverters_clean_first)
    rng.shuffle(inv_order)
    for inv in inv_order * 2:
        if sum(1 for r in labels if r["fault_type"] == "string_degradation") >= cfg.injections_per_category:
            break
        n_days = int(rng.integers(1, 3))  # 1..2 days
        cands = find_multiday_windows(inv_groups[inv], n_days, occupied, inv)
        if not cands:
            continue
        st, et, win_idx = cands[int(rng.integers(0, len(cands)))]
        loss_frac = float(np.round(rng.uniform(0.10, 0.25), 4))
        scale = 1.0 - loss_frac

        df.loc[win_idx, "dc_power_injected"] = df.loc[win_idx, "dc_power_scaled"].to_numpy() * scale
        df.loc[win_idx, "ac_power_injected"] = df.loc[win_idx, "ac_power"].to_numpy() * scale

        record_injection(
            "string_degradation",
            inv,
            st,
            et,
            win_idx,
            {"n_days": n_days, "dc_loss_frac": loss_frac},
        )

    # Helper for short-window single-event injection categories
    def inject_short_category(
        fault_type: str,
        step_choices: list[int],
        min_irr: float,
        min_ac: float,
        allowed_hours: set[int] | None,
        apply_fn,
    ) -> None:
        placed = 0
        attempts = 0
        while placed < cfg.injections_per_category and attempts < 500:
            attempts += 1
            inv = inverters[int(rng.integers(0, len(inverters)))]
            n_steps = int(step_choices[int(rng.integers(0, len(step_choices)))])
            cands = find_contiguous_daytime_windows(
                inv_groups[inv],
                n_steps=n_steps,
                step_minutes=cfg.step_minutes,
                occupied=occupied,
                inverter_id=inv,
                min_irr=min_irr,
                min_ac=min_ac,
                allowed_hours=allowed_hours,
            )
            if not cands:
                continue
            st, et, win_idx = cands[int(rng.integers(0, len(cands)))]
            params = apply_fn(win_idx)
            record_injection(fault_type, inv, st, et, win_idx, params)
            placed += 1

    # 3. Partial shading (10 injections): 20-50% DC loss, 1-3h, morning/afternoon
    morning_hours = {7, 8, 9, 10}
    afternoon_hours = {14, 15, 16, 17}

    def apply_partial_shading(win_idx: pd.Index) -> dict[str, object]:
        loss_frac = float(np.round(rng.uniform(0.20, 0.50), 4))
        scale = 1.0 - loss_frac
        df.loc[win_idx, "dc_power_injected"] = df.loc[win_idx, "dc_power_scaled"].to_numpy() * scale
        df.loc[win_idx, "ac_power_injected"] = df.loc[win_idx, "ac_power"].to_numpy() * scale
        period = "morning" if df.loc[win_idx, "timestamp"].dt.hour.iloc[0] < 12 else "afternoon"
        return {"dc_loss_frac": loss_frac, "period": period, "n_steps": int(len(win_idx))}

    # Split morning and afternoon preferences cleanly across attempts
    for half_idx in range(cfg.injections_per_category):
        hrs = morning_hours if half_idx < 5 else afternoon_hours
        attempts = 0
        while attempts < 200:
            attempts += 1
            inv = inverters[int(rng.integers(0, len(inverters)))]
            n_steps = int(rng.choice([4, 6, 8, 10, 12]))  # 1h..3h
            cands = find_contiguous_daytime_windows(
                inv_groups[inv],
                n_steps=n_steps,
                step_minutes=cfg.step_minutes,
                occupied=occupied,
                inverter_id=inv,
                min_irr=0.15,
                min_ac=100.0,
                allowed_hours=hrs,
            )
            if not cands:
                continue
            st, et, win_idx = cands[int(rng.integers(0, len(cands)))]
            params = apply_partial_shading(win_idx)
            record_injection("partial_shading", inv, st, et, win_idx, params)
            break

    # 4. Inverter fault (10 injections): AC capped at ~70-80% of normal AC, DC unchanged
    def apply_inverter_fault(win_idx: pd.Index) -> dict[str, object]:
        ac_ratio = float(np.round(rng.uniform(0.70, 0.80), 4))
        df.loc[win_idx, "ac_power_injected"] = df.loc[win_idx, "ac_power"].to_numpy() * ac_ratio
        return {"ac_output_ratio": ac_ratio, "n_steps": int(len(win_idx))}

    inject_short_category(
        "inverter_fault",
        step_choices=[4, 6, 8, 12, 16],  # 1h..4h
        min_irr=0.25,
        min_ac=250.0,
        allowed_hours=None,
        apply_fn=apply_inverter_fault,
    )

    # 5. Sensor fault (10 injections): 5-15% irradiance bias, actual power preserved
    def apply_sensor_fault(win_idx: pd.Index) -> dict[str, object]:
        bias_mag = float(np.round(rng.uniform(0.05, 0.15), 4))
        # Positive irradiance bias causes apparent underperformance without power drop
        bias_frac = bias_mag
        df.loc[win_idx, "irradiation_injected"] = (
            df.loc[win_idx, "irradiation"].to_numpy() * (1.0 + bias_frac)
        )
        return {"irradiation_bias_frac": bias_frac, "n_steps": int(len(win_idx))}

    inject_short_category(
        "sensor_fault",
        step_choices=[8, 12, 16, 20],  # 2h..5h
        min_irr=0.25,
        min_ac=200.0,
        allowed_hours=None,
        apply_fn=apply_sensor_fault,
    )

    # 6. Grid curtailment (10 injections): AC limited to fixed ceiling, DC unchanged
    def apply_grid_curtailment(win_idx: pd.Index) -> dict[str, object]:
        orig_ac = df.loc[win_idx, "ac_power"].to_numpy()
        ceil_frac = float(np.round(rng.uniform(0.55, 0.75), 4))
        ac_ceiling = float(np.round(np.max(orig_ac) * ceil_frac, 2))
        clipped_ac = np.minimum(orig_ac, ac_ceiling)
        df.loc[win_idx, "ac_power_injected"] = clipped_ac
        clipped_pts = int(np.sum(clipped_ac < orig_ac))
        return {
            "ac_ceiling": ac_ceiling,
            "ceiling_frac_of_win_max": ceil_frac,
            "clipped_points": clipped_pts,
            "n_steps": int(len(win_idx)),
        }

    inject_short_category(
        "grid_curtailment",
        step_choices=[4, 6, 8, 12],  # 1h..3h
        min_irr=0.50,
        min_ac=550.0,
        allowed_hours={10, 11, 12, 13, 14},
        apply_fn=apply_grid_curtailment,
    )

    # 7. Environmental transient (10 injections): ~40% irradiance drop, 15-30 min
    def apply_env_transient(win_idx: pd.Index) -> dict[str, object]:
        drop_frac = float(np.round(rng.uniform(0.35, 0.45), 4))
        scale = 1.0 - drop_frac
        df.loc[win_idx, "irradiation_injected"] = df.loc[win_idx, "irradiation"].to_numpy() * scale
        df.loc[win_idx, "dc_power_injected"] = df.loc[win_idx, "dc_power_scaled"].to_numpy() * scale
        df.loc[win_idx, "ac_power_injected"] = df.loc[win_idx, "ac_power"].to_numpy() * scale
        return {"irr_power_drop_frac": drop_frac, "n_steps": int(len(win_idx))}

    inject_short_category(
        "environmental_transient",
        step_choices=[1, 2],  # 15m or 30m
        min_irr=0.40,
        min_ac=400.0,
        allowed_hours=None,
        apply_fn=apply_env_transient,
    )

    labels_df = pd.DataFrame(labels)
    if not labels_df.empty:
        labels_df = labels_df.sort_values(
            ["start_time", "inverter_id"]
        ).reset_index(drop=True)
    return df, labels_df


def recalculate_dependent_features(
    df: pd.DataFrame,
    train_tail_df: pd.DataFrame,
    p_stc_train: float,
    cfg: InjectionConfig,
) -> pd.DataFrame:
    """Recalculate expected_dc, residuals, PR, loss, and ramp rate on injected test data."""
    out = df.copy()
    factor = (out["irradiation_injected"] / cfg.ref_irradiance) * (
        1.0 + cfg.gamma_per_c * (out["module_temp"] - cfg.ref_temp_c)
    )
    valid_factor = (~out["weather_missing"].astype(bool)) & factor.notna() & (factor >= 0.0)

    out["expected_dc_injected"] = np.where(valid_factor, p_stc_train * factor, np.nan)
    out["residual_injected"] = np.where(
        out["expected_dc_injected"].notna() & out["dc_power_injected"].notna(),
        out["dc_power_injected"] - out["expected_dc_injected"],
        np.nan,
    )
    out["power_loss_injected"] = np.where(
        out["expected_dc_injected"].notna() & out["dc_power_injected"].notna(),
        np.maximum(out["expected_dc_injected"] - out["dc_power_injected"], 0.0),
        np.nan,
    )
    is_day_inj = out["irradiation_injected"].notna() & (
        out["irradiation_injected"] > cfg.daytime_irradiation_threshold
    )
    out["is_valid_physics_injected"] = (
        (~out["weather_missing"].astype(bool))
        & is_day_inj
        & out["expected_dc_injected"].notna()
        & (out["expected_dc_injected"] > 0.0)
        & out["dc_power_injected"].notna()
        & out["ac_power_injected"].notna()
    )
    out["residual_pct_injected"] = np.where(
        out["is_valid_physics_injected"],
        (out["residual_injected"] / out["expected_dc_injected"]) * 100.0,
        np.nan,
    )
    out["performance_ratio_injected"] = np.where(
        out["is_valid_physics_injected"],
        out["ac_power_injected"] / out["expected_dc_injected"],
        np.nan,
    )

    # 15-minute-guarded DC ramp rate using last training row per inverter for the split boundary
    tail = train_tail_df[["inverter_id", "timestamp", "dc_power_scaled"]].rename(
        columns={"dc_power_scaled": "dc_power_injected"}
    )
    tail["_is_test_row"] = False
    test_part = out[["inverter_id", "timestamp", "dc_power_injected", "dt_minutes"]].copy()
    test_part["_orig_idx"] = out.index
    test_part["_is_test_row"] = True
    tail["_orig_idx"] = -1
    tail["dt_minutes"] = np.nan

    combined = pd.concat([tail, test_part], ignore_index=True)
    combined = combined.sort_values(["inverter_id", "timestamp"]).reset_index(drop=True)
    prev_dc = combined.groupby("inverter_id")["dc_power_injected"].shift(1)
    valid_step = (
        (combined["dt_minutes"] == cfg.step_minutes)
        & combined["dc_power_injected"].notna()
        & prev_dc.notna()
    )
    combined["dc_ramp_rate_per_hr_injected"] = np.where(
        valid_step,
        (combined["dc_power_injected"] - prev_dc) / (cfg.step_minutes / 60.0),
        np.nan,
    )
    test_ramps = (
        combined[combined["_is_test_row"]]
        .set_index("_orig_idx")["dc_ramp_rate_per_hr_injected"]
    )
    out["dc_ramp_rate_per_hr_injected"] = out.index.map(test_ramps)
    out = out.sort_values(["timestamp", "inverter_id"]).reset_index(drop=True)
    return out


def validate_injections(
    orig_test_df: pd.DataFrame,
    inj_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    events_df: pd.DataFrame,
    cfg: InjectionConfig,
) -> list[tuple[str, bool, str]]:
    """Run all 11 required validation checks and raise on critical failures."""
    results: list[tuple[str, bool, str]] = []

    # 1. Approximately 70 injections generated
    n_inj = len(labels_df)
    c1 = 65 <= n_inj <= 75
    results.append(("1. ~70 injections generated", c1, f"count={n_inj} (7 categories)"))

    # 2. All injections within test period
    t_min = pd.Timestamp(cfg.test_start_date)
    t_max = pd.Timestamp(cfg.test_end_date) + pd.Timedelta(hours=23, minutes=59, seconds=59)
    c2 = bool(
        (labels_df["start_time"] >= t_min).all()
        and (labels_df["end_time"] <= t_max).all()
        and (inj_df["split"] == "test").all()
    )
    results.append(
        ("2. All injections in test period", c2, f"{labels_df['start_time'].min()} -> {labels_df['end_time'].max()}")
    )

    # 3. No overlapping injection windows (and no overlap with existing test events)
    inj_overlap_count = 0
    for _, grp in labels_df.groupby("inverter_id"):
        g = grp.sort_values("start_time").reset_index(drop=True)
        for i in range(1, len(g)):
            if g.loc[i, "start_time"] <= g.loc[i - 1, "end_time"]:
                inj_overlap_count += 1
    ev_overlap_count = 0
    test_ev = events_df[events_df["split"] == "test"]
    for _, row in labels_df.iterrows():
        sub_ev = test_ev[test_ev["inverter_id"] == row["inverter_id"]]
        for _, ev in sub_ev.iterrows():
            if row["start_time"] <= ev["end_time"] and row["end_time"] >= ev["start_time"]:
                ev_overlap_count += 1
    c3 = (inj_overlap_count == 0) and (ev_overlap_count == 0)
    results.append(
        ("3. No overlapping windows", c3, f"inj_overlaps={inj_overlap_count}, existing_event_overlaps={ev_overlap_count}")
    )

    # 4. Every injection has valid ground-truth label matching row markings
    inj_ids_in_data = set(inj_df.loc[inj_df["is_injected"], "injected_injection_id"].dropna())
    inj_ids_in_labels = set(labels_df["injection_id"])
    c4 = (inj_ids_in_data == inj_ids_in_labels) and (len(inj_ids_in_labels) == len(labels_df))
    results.append(("4. Valid 1:1 ground-truth labels", c4, f"data_ids={len(inj_ids_in_data)}, label_ids={len(inj_ids_in_labels)}"))

    # 5. Original columns remain unchanged
    orig_sorted = orig_test_df.sort_values(["timestamp", "inverter_id"]).reset_index(drop=True)
    inj_sorted = inj_df.sort_values(["timestamp", "inverter_id"]).reset_index(drop=True)
    orig_cols = orig_sorted.columns.tolist()
    c5 = orig_sorted[orig_cols].equals(inj_sorted[orig_cols])
    results.append(("5. Original columns unchanged", c5, f"verified {len(orig_cols)} columns"))

    # 6. Unaffected observations remain unchanged
    unaff = inj_sorted[~inj_sorted["is_injected"]]
    c6 = bool(
        np.allclose(unaff["dc_power_injected"], unaff["dc_power_scaled"], equal_nan=True)
        and np.allclose(unaff["ac_power_injected"], unaff["ac_power"], equal_nan=True)
        and np.allclose(unaff["irradiation_injected"], unaff["irradiation"], equal_nan=True)
        and np.allclose(unaff["residual_pct_injected"], unaff["residual_pct"], equal_nan=True)
    )
    results.append(("6. Unaffected rows unchanged", c6, f"unaffected_rows={len(unaff)}"))

    # 7. Intended signal signatures per category
    sig_ok = True
    sig_details = []
    for cat in FAULT_CATEGORIES:
        sub = inj_sorted[(inj_sorted["injected_fault_type"] == cat) & inj_sorted["is_valid_physics_injected"]]
        d_dc = float((sub["dc_power_injected"] - sub["dc_power_scaled"]).mean())
        d_ac = float((sub["ac_power_injected"] - sub["ac_power"]).mean())
        d_irr = float((sub["irradiation_injected"] - sub["irradiation"]).mean())
        sig_details.append(f"{cat}(dDC={d_dc:+.1f}, dAC={d_ac:+.1f}, dIrr={d_irr:+.3f})")
        if cat in {"soiling", "partial_shading", "string_degradation"} and not (d_dc < 0 and abs(d_irr) < 1e-9):
            sig_ok = False
        if cat in {"inverter_fault", "grid_curtailment"} and not (abs(d_dc) < 1e-9 and d_ac < 0 and abs(d_irr) < 1e-9):
            sig_ok = False
        if cat == "sensor_fault" and not (abs(d_dc) < 1e-9 and abs(d_ac) < 1e-9 and d_irr > 0):
            sig_ok = False
        if cat == "environmental_transient" and not (d_dc < 0 and d_ac < 0 and d_irr < 0):
            sig_ok = False
    results.append(("7. Intended category signatures", sig_ok, "; ".join(sig_details)))

    # 8. Sensor faults do not modify actual power
    sf = inj_sorted[inj_sorted["injected_fault_type"] == "sensor_fault"]
    c8 = bool(
        np.allclose(sf["dc_power_injected"], sf["dc_power_scaled"])
        and np.allclose(sf["ac_power_injected"], sf["ac_power"])
    )
    results.append(("8. Sensor fault preserves power", c8, f"sensor_fault_rows={len(sf)}"))

    # 9. Grid curtailment primarily modifies AC power
    gc = inj_sorted[inj_sorted["injected_fault_type"] == "grid_curtailment"]
    c9 = bool(
        np.allclose(gc["dc_power_injected"], gc["dc_power_scaled"])
        and bool((gc["ac_power_injected"] < gc["ac_power"]).any())
    )
    results.append(("9. Grid curtailment modifies AC only", c9, f"clipped_rows={(gc['ac_power_injected'] < gc['ac_power']).sum()}/{len(gc)}"))

    # 10. No accidentally fabricated missing values
    nan_pairs = [
        ("dc", int(inj_sorted["dc_power_injected"].isna().sum()), int(orig_sorted["dc_power_scaled"].isna().sum())),
        ("ac", int(inj_sorted["ac_power_injected"].isna().sum()), int(orig_sorted["ac_power"].isna().sum())),
        ("irr", int(inj_sorted["irradiation_injected"].isna().sum()), int(orig_sorted["irradiation"].isna().sum())),
        ("res_pct", int(inj_sorted["residual_pct_injected"].isna().sum()), int(orig_sorted["residual_pct"].isna().sum())),
        ("ramp", int(inj_sorted["dc_ramp_rate_per_hr_injected"].isna().sum()), int(orig_sorted["dc_ramp_rate_per_hr"].isna().sum())),
    ]
    c10 = all(a == b for _, a, b in nan_pairs)
    nan_detail = ", ".join(f"{k}:{a}/{b}" for k, a, b in nan_pairs)
    results.append(("10. No fabricated missing values", c10, f"NaNs inj/orig -> {nan_detail}"))

    # 11. Irregular timestamp gaps handled safely
    gap_rows = inj_sorted[inj_sorted["dt_minutes"] != cfg.step_minutes]
    c11 = bool(gap_rows["dc_ramp_rate_per_hr_injected"].isna().all())
    results.append(("11. Timestamp gaps handled safely", c11, f"non_15m_rows={len(gap_rows)} have NA ramp"))

    return results


def build_injection_summary(
    inj_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    val_results: list[tuple[str, bool, str]],
    p_stc_train: float,
    cfg: InjectionConfig,
) -> str:
    """Create detailed validation and comparison report for fault injections."""
    cat_counts = labels_df["fault_type"].value_counts().reindex(FAULT_CATEGORIES, fill_value=0).to_dict()
    affected_invs = sorted(labels_df["inverter_id"].unique().tolist())

    lines = [
        "=" * 86,
        "PV-RCA PHASE 2 STEP 1 - CONTROLLED FAULT INJECTION SUMMARY",
        "=" * 86,
        f"Input features:      {cfg.features_path}",
        f"Existing events:     {cfg.events_path}",
        f"Random seed:         {cfg.random_seed}",
        f"Training P_STC used: {p_stc_train:.4f} (gamma={cfg.gamma_per_c})",
        f"Test period rows:    {len(inj_df)} ({inj_df['timestamp'].min()} -> {inj_df['timestamp'].max()})",
        f"Total injections:    {len(labels_df)}",
        f"Injections/category: {cat_counts}",
        f"Affected inverters ({len(affected_invs)}/22): {affected_invs}",
        f"Total injected rows: {int(inj_df['is_injected'].sum())} / {len(inj_df)} "
        f"(daytime valid: {int((inj_df['is_injected'] & inj_df['is_valid_physics_injected']).sum())})",
        "",
        "1. CATEGORY-LEVEL SIGNAL COMPARISON (ORIGINAL VS MODIFIED ON AFFECTED DAYTIME ROWS)",
    ]

    for cat in FAULT_CATEGORIES:
        sub = inj_df[(inj_df["injected_fault_type"] == cat) & inj_df["is_valid_physics_injected"]]
        cat_labels = labels_df[labels_df["fault_type"] == cat]
        lines.append(
            f"\n  [{cat}] injections={len(cat_labels)}, daytime_rows={len(sub)}, "
            f"dur_min=[{cat_labels['duration_minutes'].min():.0f}..{cat_labels['duration_minutes'].max():.0f}]"
        )
        lines.append(
            f"    DC scaled:   orig_mean={sub['dc_power_scaled'].mean():.2f} -> inj_mean={sub['dc_power_injected'].mean():.2f}"
        )
        lines.append(
            f"    AC power:    orig_mean={sub['ac_power'].mean():.2f} -> inj_mean={sub['ac_power_injected'].mean():.2f}"
        )
        lines.append(
            f"    Irradiation: orig_mean={sub['irradiation'].mean():.4f} -> inj_mean={sub['irradiation_injected'].mean():.4f}"
        )
        lines.append(
            f"    Residual %:  orig_mean={sub['residual_pct'].mean():.2f}% -> inj_mean={sub['residual_pct_injected'].mean():.2f}%"
        )
        lines.append(
            f"    Perf Ratio:  orig_mean={sub['performance_ratio'].mean():.3f} -> inj_mean={sub['performance_ratio_injected'].mean():.3f}"
        )

    lines.extend(["", "2. VALIDATION CHECKS"])
    for name, passed, detail in val_results:
        status = "PASS" if passed else "FAIL"
        lines.append(f"  [{status}] {name}: {detail}")

    lines.extend(
        [
            "",
            "3. WARNINGS & LIMITATIONS",
            "  - All injected faults are synthetic perturbations overlaid on Plant 1 test data "
            "and must NOT be reported as real-world measured fault labels.",
            "  - Because Plant 1 raw CSV headers do not confirm W vs kW units, power_loss_injected "
            "remains in dc_power_scaled units (unverified kWh).",
            "  - Sensor faults in this inverter-level simulation perturb irradiation_injected on the "
            "targeted inverter rows so the sensor-vs-power inconsistency is observable at the inverter level.",
            "=" * 86,
        ]
    )
    return "\n".join(lines) + "\n"


def run_injection(cfg: InjectionConfig | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Execute the controlled fault injection pipeline."""
    config = cfg or InjectionConfig()
    if not config.features_path.exists():
        raise FileNotFoundError(f"Features file not found: {config.features_path}")
    if not config.events_path.exists():
        raise FileNotFoundError(f"Events file not found: {config.events_path}")

    features_df = pd.read_csv(config.features_path, parse_dates=["timestamp"])
    events_df = pd.read_csv(config.events_path, parse_dates=["start_time", "end_time"])

    p_stc_train = estimate_train_p_stc(features_df, config)
    train_tail_df = (
        features_df[features_df["split"] == "train"]
        .sort_values(["inverter_id", "timestamp"])
        .groupby("inverter_id", as_index=False)
        .tail(1)
    )
    orig_test_df = features_df[features_df["split"] == "test"].copy()
    if orig_test_df.empty:
        raise ValueError("No test-period rows found in features.csv.")

    inj_df, labels_df = select_and_inject_faults(orig_test_df, events_df, config)
    inj_df = recalculate_dependent_features(inj_df, train_tail_df, p_stc_train, config)

    val_results = validate_injections(orig_test_df, inj_df, labels_df, events_df, config)
    failed = [name for name, ok, _ in val_results if not ok]

    config.output_data_path.parent.mkdir(parents=True, exist_ok=True)
    config.summary_path.parent.mkdir(parents=True, exist_ok=True)

    inj_df.to_csv(config.output_data_path, index=False)
    labels_df.to_csv(config.output_labels_path, index=False)

    summary_text = build_injection_summary(
        inj_df=inj_df,
        labels_df=labels_df,
        val_results=val_results,
        p_stc_train=p_stc_train,
        cfg=config,
    )
    config.summary_path.write_text(summary_text, encoding="utf-8")
    print(summary_text)

    if failed:
        raise RuntimeError(f"Validation failed for: {failed}")
    return inj_df, labels_df


if __name__ == "__main__":
    try:
        run_injection()
    except Exception as exc:
        print(f"[ERROR] Fault injection failed: {exc}", file=sys.stderr)
        sys.exit(1)
