"""Phase 1 - Step 2: Data Preprocessing for Plant 1 Solar PV datasets.

Loads raw generation and weather CSVs without modifying them, standardizes
timestamps, preserves both raw and candidate-scaled DC power columns, performs
a left join on (timestamp, plant_id), computes per-inverter time deltas and
daytime flags, saves inverter-level and timestamp-aggregated clean datasets, and
writes a validation summary to report/preprocessing_summary.txt.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
import pandas as pd


@dataclass(frozen=True)
class PreprocessConfig:
    """Configurable file paths and preprocessing parameters."""

    project_root: Path = Path(__file__).resolve().parent.parent
    daytime_irradiation_threshold: float = 0.02
    dc_scale_divisor: float = 10.0

    @property
    def raw_gen_path(self) -> Path:
        return self.project_root / "data" / "raw" / "Plant_1_Generation_Data.csv"

    @property
    def raw_wx_path(self) -> Path:
        return self.project_root / "data" / "raw" / "Plant_1_Weather_Sensor_Data.csv"

    @property
    def clean_merged_path(self) -> Path:
        return self.project_root / "data" / "clean" / "plant1_merged.csv"

    @property
    def clean_agg_path(self) -> Path:
        return self.project_root / "data" / "clean" / "plant1_aggregated.csv"

    @property
    def summary_path(self) -> Path:
        return self.project_root / "report" / "preprocessing_summary.txt"


def load_csv_checked(path: Path, required_columns: set[str]) -> pd.DataFrame:
    """Load a CSV file and verify that all required columns exist."""
    if not path.exists():
        raise FileNotFoundError(f"Required input file not found: {path}")
    df = pd.read_csv(path)
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"Missing expected columns in {path.name}: {sorted(missing)}")
    return df


def parse_timestamps(series: pd.Series, fmt: str, dataset_name: str) -> pd.Series:
    """Parse timestamps strictly with an explicit format and verify no NaTs."""
    parsed = pd.to_datetime(series, format=fmt, errors="coerce")
    n_failed = int(parsed.isna().sum())
    if n_failed > 0:
        raise ValueError(
            f"{dataset_name}: {n_failed} timestamps failed to parse with format '{fmt}'."
        )
    return parsed


def preprocess_generation(
    gen_raw: pd.DataFrame, dc_scale_divisor: float
) -> tuple[pd.DataFrame, int]:
    """Clean and standardize generation data at the inverter level."""
    df = gen_raw.copy()
    df["timestamp"] = parse_timestamps(
        df["DATE_TIME"], fmt="%d-%m-%Y %H:%M", dataset_name="Generation"
    )
    df = df.rename(
        columns={
            "PLANT_ID": "plant_id",
            "SOURCE_KEY": "inverter_id",
            "DC_POWER": "dc_power_raw",
            "AC_POWER": "ac_power",
            "DAILY_YIELD": "daily_yield",
            "TOTAL_YIELD": "total_yield",
        }
    )
    df["dc_power_scaled"] = df["dc_power_raw"] / dc_scale_divisor

    dup_keys = int(df.duplicated(subset=["timestamp", "inverter_id"]).sum())
    if dup_keys > 0:
        df = df.drop_duplicates(subset=["timestamp", "inverter_id"], keep="first")

    df = df.sort_values(["timestamp", "inverter_id"]).reset_index(drop=True)

    ordered_cols = [
        "timestamp",
        "plant_id",
        "inverter_id",
        "dc_power_raw",
        "dc_power_scaled",
        "ac_power",
        "daily_yield",
        "total_yield",
    ]
    return df[ordered_cols], dup_keys


def preprocess_weather(wx_raw: pd.DataFrame) -> tuple[pd.DataFrame, int, str]:
    """Clean and standardize weather sensor data after verifying single-sensor key."""
    df = wx_raw.copy()
    sensor_keys = df["SOURCE_KEY"].dropna().unique().tolist()
    if len(sensor_keys) != 1:
        raise ValueError(
            f"Expected exactly 1 weather SOURCE_KEY, found {len(sensor_keys)}: {sensor_keys}"
        )
    weather_sensor_id = str(sensor_keys[0])

    df["timestamp"] = parse_timestamps(
        df["DATE_TIME"], fmt="%Y-%m-%d %H:%M:%S", dataset_name="Weather"
    )
    df = df.rename(
        columns={
            "PLANT_ID": "plant_id",
            "AMBIENT_TEMPERATURE": "ambient_temp",
            "MODULE_TEMPERATURE": "module_temp",
            "IRRADIATION": "irradiation",
        }
    )
    df = df.drop(columns=["DATE_TIME", "SOURCE_KEY"])

    dup_keys = int(df.duplicated(subset=["timestamp", "plant_id"]).sum())
    if dup_keys > 0:
        df = df.drop_duplicates(subset=["timestamp", "plant_id"], keep="first")

    df = df.sort_values(["timestamp", "plant_id"]).reset_index(drop=True)
    ordered_cols = [
        "timestamp",
        "plant_id",
        "ambient_temp",
        "module_temp",
        "irradiation",
    ]
    return df[ordered_cols], dup_keys, weather_sensor_id


def merge_and_enrich(
    gen_df: pd.DataFrame,
    wx_df: pd.DataFrame,
    daytime_threshold: float,
) -> pd.DataFrame:
    """Left-join generation with weather on (timestamp, plant_id) and add gap/day flags."""
    merged = pd.merge(
        gen_df,
        wx_df,
        on=["timestamp", "plant_id"],
        how="left",
        validate="many_to_one",
    )

    # Flag rows where weather readings are absent without fabricating values
    merged["weather_missing"] = (
        merged["irradiation"].isna()
        | merged["ambient_temp"].isna()
        | merged["module_temp"].isna()
    )

    # Compute time delta separately per inverter in chronological order
    merged = merged.sort_values(["inverter_id", "timestamp"]).reset_index(drop=True)
    merged["dt_minutes"] = (
        merged.groupby("inverter_id")["timestamp"].diff().dt.total_seconds() / 60.0
    )

    # Safe daytime check: missing irradiation evaluates to False (unknown/not confirmed daytime)
    merged["is_daytime"] = merged["irradiation"].notna() & (
        merged["irradiation"] > daytime_threshold
    )

    merged = merged.sort_values(["timestamp", "inverter_id"]).reset_index(drop=True)
    return merged


def aggregate_plant_level(
    merged_df: pd.DataFrame, daytime_threshold: float
) -> pd.DataFrame:
    """Aggregate inverter power to plant-level per timestamp without altering weather values."""
    agg_df = (
        merged_df.sort_values(["timestamp", "inverter_id"])
        .groupby(["timestamp", "plant_id"], as_index=False)
        .agg(
            n_inverters=("inverter_id", "nunique"),
            dc_power_raw=("dc_power_raw", "sum"),
            dc_power_scaled=("dc_power_scaled", "sum"),
            ac_power=("ac_power", "sum"),
            daily_yield=("daily_yield", "sum"),
            total_yield=("total_yield", "sum"),
            ambient_temp=("ambient_temp", "first"),
            module_temp=("module_temp", "first"),
            irradiation=("irradiation", "first"),
            weather_missing=("weather_missing", "first"),
        )
    )
    agg_df = agg_df.sort_values("timestamp").reset_index(drop=True)
    agg_df["dt_minutes"] = agg_df["timestamp"].diff().dt.total_seconds() / 60.0
    agg_df["is_daytime"] = agg_df["irradiation"].notna() & (
        agg_df["irradiation"] > daytime_threshold
    )
    return agg_df


def compute_dc_ac_stats(df: pd.DataFrame, dc_col: str) -> dict[str, float | int]:
    """Compute min/median/mean/max DC-to-AC ratio where both power readings > 0."""
    mask = (df[dc_col] > 0) & (df["ac_power"] > 0)
    if not mask.any():
        return {"count": 0, "min": float("nan"), "median": float("nan"), "mean": float("nan"), "max": float("nan")}
    ratio = df.loc[mask, dc_col] / df.loc[mask, "ac_power"]
    return {
        "count": int(mask.sum()),
        "min": float(ratio.min()),
        "median": float(ratio.median()),
        "mean": float(ratio.mean()),
        "max": float(ratio.max()),
    }


def format_stats_table(df: pd.DataFrame, cols: list[str]) -> list[str]:
    """Format min, median, max statistics for a list of numeric columns."""
    lines = [f"  {'Column':<20} {'Min':>14} {'Median':>14} {'Max':>14} {'NaNs':>8}"]
    lines.append("  " + "-" * 74)
    for col in cols:
        s = df[col]
        lines.append(
            f"  {col:<20} {s.min():>14.4f} {s.median():>14.4f} {s.max():>14.4f} {int(s.isna().sum()):>8d}"
        )
    return lines


def build_validation_summary(
    gen_raw: pd.DataFrame,
    wx_raw: pd.DataFrame,
    merged_df: pd.DataFrame,
    agg_df: pd.DataFrame,
    gen_dups: int,
    wx_dups: int,
    weather_sensor_id: str,
    config: PreprocessConfig,
) -> str:
    """Create a comprehensive validation report for preprocessing outputs."""
    missing_wx_rows = int(merged_df["weather_missing"].sum())
    missing_wx_ts = (
        merged_df.loc[merged_df["weather_missing"], "timestamp"]
        .drop_duplicates()
        .dt.strftime("%Y-%m-%d %H:%M:%S")
        .tolist()
    )

    inv_gaps = merged_df["dt_minutes"].dropna()
    inv_non15 = inv_gaps[inv_gaps != 15.0]
    agg_gaps = agg_df["dt_minutes"].dropna()
    agg_non15 = agg_gaps[agg_gaps != 15.0]

    raw_ratio_inv = compute_dc_ac_stats(merged_df, "dc_power_raw")
    scaled_ratio_inv = compute_dc_ac_stats(merged_df, "dc_power_scaled")
    raw_ratio_agg = compute_dc_ac_stats(agg_df, "dc_power_raw")
    scaled_ratio_agg = compute_dc_ac_stats(agg_df, "dc_power_scaled")

    important_cols_merged = [
        "dc_power_raw",
        "dc_power_scaled",
        "ac_power",
        "daily_yield",
        "total_yield",
        "ambient_temp",
        "module_temp",
        "irradiation",
        "dt_minutes",
    ]
    important_cols_agg = ["n_inverters"] + important_cols_merged

    lines: list[str] = [
        "=" * 80,
        "PV-RCA PHASE 1 STEP 2 - PREPROCESSING VALIDATION SUMMARY",
        "=" * 80,
        f"Raw Generation path:  {config.raw_gen_path}",
        f"Raw Weather path:     {config.raw_wx_path}",
        f"Verified weather SOURCE_KEY (dropped before merge): {weather_sensor_id}",
        f"Daytime irradiation threshold: > {config.daytime_irradiation_threshold}",
        f"Candidate DC scale divisor:    / {config.dc_scale_divisor}",
        "",
        "1. ROW COUNTS & COVERAGE",
        f"  Input Generation rows:           {len(gen_raw)}",
        f"  Input Weather rows:              {len(wx_raw)}",
        f"  Output merged (inverter) rows:   {len(merged_df)}",
        f"  Output aggregated (plant) rows:  {len(agg_df)}",
        f"  Unique inverters (inverter_id):  {merged_df['inverter_id'].nunique()}",
        f"  Unique timestamps (merged/agg):  {merged_df['timestamp'].nunique()}",
        f"  Timestamp span:                  {merged_df['timestamp'].min()} -> {merged_df['timestamp'].max()}",
        f"  Daytime rows (merged):           {int(merged_df['is_daytime'].sum())} / {len(merged_df)}",
        f"  Daytime timestamps (aggregated): {int(agg_df['is_daytime'].sum())} / {len(agg_df)}",
        "",
        "2. DUPLICATE KEYS",
        f"  Generation duplicate (timestamp, inverter_id): {gen_dups}",
        f"  Weather duplicate (timestamp, plant_id):       {wx_dups}",
        "",
        "3. MISSING WEATHER RECORDS (LEFT JOIN)",
        f"  Merged inverter rows with weather_missing=True: {missing_wx_rows}",
        f"  Unique timestamps with weather_missing=True:    {len(missing_wx_ts)}",
        f"  Missing weather timestamps: {missing_wx_ts}",
        "",
        "4. TIMESTAMP GAPS (dt_minutes != 15.0)",
        f"  Inverter-level non-15m intervals: {len(inv_non15)} / {len(inv_gaps)} "
        f"(min={inv_gaps.min():.1f}m, max={inv_gaps.max():.1f}m)",
        f"  Inverter-level gap distribution (top 5): {inv_non15.value_counts().head(5).to_dict()}",
        f"  Plant-level non-15m intervals:    {len(agg_non15)} / {len(agg_gaps)} "
        f"(min={agg_gaps.min():.1f}m, max={agg_gaps.max():.1f}m)",
        f"  Plant-level gap distribution:     {agg_non15.value_counts().to_dict()}",
        "",
        "5. DC / AC POWER RATIOS (WHERE DC > 0 AND AC > 0)",
        f"  Inverter-level dc_power_raw / ac_power (n={raw_ratio_inv['count']}): "
        f"min={raw_ratio_inv['min']:.4f}, median={raw_ratio_inv['median']:.4f}, "
        f"mean={raw_ratio_inv['mean']:.4f}, max={raw_ratio_inv['max']:.4f}",
        f"  Inverter-level dc_power_scaled / ac_power (n={scaled_ratio_inv['count']}): "
        f"min={scaled_ratio_inv['min']:.4f}, median={scaled_ratio_inv['median']:.4f}, "
        f"mean={scaled_ratio_inv['mean']:.4f}, max={scaled_ratio_inv['max']:.4f}",
        f"  Aggregated dc_power_raw / ac_power (n={raw_ratio_agg['count']}): "
        f"min={raw_ratio_agg['min']:.4f}, median={raw_ratio_agg['median']:.4f}, "
        f"mean={raw_ratio_agg['mean']:.4f}, max={raw_ratio_agg['max']:.4f}",
        f"  Aggregated dc_power_scaled / ac_power (n={scaled_ratio_agg['count']}): "
        f"min={scaled_ratio_agg['min']:.4f}, median={scaled_ratio_agg['median']:.4f}, "
        f"mean={scaled_ratio_agg['mean']:.4f}, max={scaled_ratio_agg['max']:.4f}",
        "",
        "6. NUMERIC SUMMARY - plant1_merged.csv (INVERTER-LEVEL)",
        *format_stats_table(merged_df, important_cols_merged),
        "",
        "7. NUMERIC SUMMARY - plant1_aggregated.csv (PLANT-LEVEL)",
        *format_stats_table(agg_df, important_cols_agg),
        "",
        "8. OUTPUT FILES WRITTEN",
        f"  - {config.clean_merged_path}",
        f"  - {config.clean_agg_path}",
        f"  - {config.summary_path}",
        "=" * 80,
    ]
    return "\n".join(lines) + "\n"


def run_preprocessing(config: PreprocessConfig | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Execute the full Plant 1 preprocessing pipeline."""
    cfg = config or PreprocessConfig()

    gen_required = {
        "DATE_TIME",
        "PLANT_ID",
        "SOURCE_KEY",
        "DC_POWER",
        "AC_POWER",
        "DAILY_YIELD",
        "TOTAL_YIELD",
    }
    wx_required = {
        "DATE_TIME",
        "PLANT_ID",
        "SOURCE_KEY",
        "AMBIENT_TEMPERATURE",
        "MODULE_TEMPERATURE",
        "IRRADIATION",
    }

    gen_raw = load_csv_checked(cfg.raw_gen_path, gen_required)
    wx_raw = load_csv_checked(cfg.raw_wx_path, wx_required)

    gen_clean, gen_dups = preprocess_generation(gen_raw, cfg.dc_scale_divisor)
    wx_clean, wx_dups, weather_sensor_id = preprocess_weather(wx_raw)

    merged_df = merge_and_enrich(
        gen_clean, wx_clean, daytime_threshold=cfg.daytime_irradiation_threshold
    )
    agg_df = aggregate_plant_level(
        merged_df, daytime_threshold=cfg.daytime_irradiation_threshold
    )

    cfg.clean_merged_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.summary_path.parent.mkdir(parents=True, exist_ok=True)

    merged_df.to_csv(cfg.clean_merged_path, index=False)
    agg_df.to_csv(cfg.clean_agg_path, index=False)

    summary_text = build_validation_summary(
        gen_raw=gen_raw,
        wx_raw=wx_raw,
        merged_df=merged_df,
        agg_df=agg_df,
        gen_dups=gen_dups,
        wx_dups=wx_dups,
        weather_sensor_id=weather_sensor_id,
        config=cfg,
    )
    cfg.summary_path.write_text(summary_text, encoding="utf-8")
    print(summary_text)
    return merged_df, agg_df


if __name__ == "__main__":
    try:
        run_preprocessing()
    except Exception as exc:
        print(f"[ERROR] Preprocessing failed: {exc}", file=sys.stderr)
        sys.exit(1)
