"""Phase 1 - Step 3: Physics-Based Feature Engineering for Plant 1 Solar PV data.

Reads data/clean/plant1_merged.csv without modifying raw or preprocessed files,
performs a chronological 60%/40% date-based train/test split, estimates P_STC
exclusively on valid daytime training rows, computes expected DC power, physics
residuals, performance ratio, power loss, validity flags, and 15-minute-guarded
DC ramp rates, and saves data/clean/features.csv and report/feature_summary.txt.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class FeatureConfig:
    """Configurable paths and physics parameters for feature engineering."""

    project_root: Path = Path(__file__).resolve().parent.parent
    gamma_per_c: float = -0.004
    ref_temp_c: float = 25.0
    ref_irradiance: float = 1.0
    train_date_fraction: float = 0.60
    expected_step_minutes: float = 15.0

    @property
    def input_merged_path(self) -> Path:
        return self.project_root / "data" / "clean" / "plant1_merged.csv"

    @property
    def output_features_path(self) -> Path:
        return self.project_root / "data" / "clean" / "features.csv"

    @property
    def summary_path(self) -> Path:
        return self.project_root / "report" / "feature_summary.txt"


def load_merged_data(path: Path) -> pd.DataFrame:
    """Load preprocessed inverter-level dataset and verify required columns."""
    if not path.exists():
        raise FileNotFoundError(f"Preprocessed dataset not found: {path}")

    df = pd.read_csv(path, parse_dates=["timestamp"])
    required = {
        "timestamp",
        "plant_id",
        "inverter_id",
        "dc_power_raw",
        "dc_power_scaled",
        "ac_power",
        "ambient_temp",
        "module_temp",
        "irradiation",
        "weather_missing",
        "dt_minutes",
        "is_daytime",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing expected columns in {path.name}: {sorted(missing)}")
    return df


def assign_chronological_split(
    df: pd.DataFrame, train_fraction: float
) -> tuple[pd.DataFrame, list, list]:
    """Split dataset chronologically using the first 60% of unique calendar dates."""
    out = df.copy()
    dates_series = out["timestamp"].dt.date
    unique_dates = sorted(dates_series.unique())
    if len(unique_dates) < 2:
        raise ValueError("Need at least 2 unique dates to perform train/test split.")

    n_train_dates = max(1, int(len(unique_dates) * train_fraction))
    if n_train_dates >= len(unique_dates):
        n_train_dates = len(unique_dates) - 1

    train_dates = unique_dates[:n_train_dates]
    test_dates = unique_dates[n_train_dates:]

    train_set = set(train_dates)
    out["split"] = np.where(dates_series.isin(train_set), "train", "test")
    return out, train_dates, test_dates


def compute_irradiance_temp_factor(
    df: pd.DataFrame, cfg: FeatureConfig
) -> pd.Series:
    """Compute dimensionless irradiance-temperature factor for expected DC power."""
    return (df["irradiation"] / cfg.ref_irradiance) * (
        1.0 + cfg.gamma_per_c * (df["module_temp"] - cfg.ref_temp_c)
    )


def estimate_p_stc(
    df: pd.DataFrame, factor: pd.Series
) -> tuple[float, float, int]:
    """Estimate P_STC from valid daytime training observations only.

    Uses the robust median of (dc_power_scaled / factor) across valid daytime
    training rows with positive measured DC power, and also computes the OLS
    through-origin estimate for reference.
    """
    train_fit_mask = (
        (df["split"] == "train")
        & (~df["weather_missing"].astype(bool))
        & (df["is_daytime"].astype(bool))
        & factor.notna()
        & (factor > 0.0)
        & df["dc_power_scaled"].notna()
        & (df["dc_power_scaled"] > 0.0)
    )
    n_fit = int(train_fit_mask.sum())
    if n_fit == 0:
        raise ValueError("No valid daytime training rows available to estimate P_STC.")

    y = df.loc[train_fit_mask, "dc_power_scaled"]
    x = factor.loc[train_fit_mask]

    p_stc_median = float((y / x).median())
    p_stc_ols = float((x * y).sum() / (x ** 2).sum())
    return p_stc_median, p_stc_ols, n_fit


def compute_physics_features(
    df: pd.DataFrame, p_stc: float, factor: pd.Series
) -> pd.DataFrame:
    """Compute expected DC power, residuals, performance ratio, and loss."""
    out = df.copy()

    valid_factor = (~out["weather_missing"].astype(bool)) & factor.notna() & (factor >= 0.0)

    out["expected_dc"] = np.where(valid_factor, p_stc * factor, np.nan)
    out["residual"] = np.where(
        out["expected_dc"].notna() & out["dc_power_scaled"].notna(),
        out["dc_power_scaled"] - out["expected_dc"],
        np.nan,
    )
    out["power_loss"] = np.where(
        out["expected_dc"].notna() & out["dc_power_scaled"].notna(),
        np.maximum(out["expected_dc"] - out["dc_power_scaled"], 0.0),
        np.nan,
    )

    out["is_daytime"] = out["is_daytime"].astype(bool)
    out["is_valid_physics"] = (
        (~out["weather_missing"].astype(bool))
        & out["is_daytime"]
        & out["expected_dc"].notna()
        & (out["expected_dc"] > 0.0)
        & out["dc_power_scaled"].notna()
        & out["ac_power"].notna()
    )

    # Guard against division by zero or invalid/nighttime expected power
    out["residual_pct"] = np.where(
        out["is_valid_physics"],
        (out["residual"] / out["expected_dc"]) * 100.0,
        np.nan,
    )
    out["performance_ratio"] = np.where(
        out["is_valid_physics"],
        out["ac_power"] / out["expected_dc"],
        np.nan,
    )
    return out


def compute_dc_ramp_rate(df: pd.DataFrame, step_minutes: float) -> pd.DataFrame:
    """Compute 15-minute-guarded DC power ramp rate (change per hour) per inverter."""
    out = df.sort_values(["inverter_id", "timestamp"]).reset_index(drop=True)

    prev_dc = out.groupby("inverter_id")["dc_power_scaled"].shift(1)
    valid_step = (
        (out["dt_minutes"] == step_minutes)
        & out["dc_power_scaled"].notna()
        & prev_dc.notna()
    )
    step_hours = step_minutes / 60.0
    out["dc_ramp_rate_per_hr"] = np.where(
        valid_step,
        (out["dc_power_scaled"] - prev_dc) / step_hours,
        np.nan,
    )

    out = out.sort_values(["timestamp", "inverter_id"]).reset_index(drop=True)
    return out


def summarize_series(s: pd.Series) -> str:
    """Format basic summary statistics for a numeric series."""
    valid = s.dropna()
    if valid.empty:
        return "count=0 (all NaN)"
    return (
        f"count={len(valid)}, mean={valid.mean():.4f}, std={valid.std():.4f}, "
        f"min={valid.min():.4f}, p05={valid.quantile(0.05):.4f}, "
        f"median={valid.median():.4f}, p95={valid.quantile(0.95):.4f}, max={valid.max():.4f}"
    )


def build_feature_summary(
    df: pd.DataFrame,
    p_stc_median: float,
    p_stc_ols: float,
    n_fit: int,
    train_dates: list,
    test_dates: list,
    cfg: FeatureConfig,
) -> str:
    """Create validation summary string for feature engineering outputs."""
    train_df = df[df["split"] == "train"]
    test_df = df[df["split"] == "test"]

    n_weather_missing = int(df["weather_missing"].astype(bool).sum())
    n_nighttime_all = int((~df["is_daytime"].astype(bool)).sum())
    n_nighttime_valid_wx = int(
        ((~df["is_daytime"].astype(bool)) & (~df["weather_missing"].astype(bool))).sum()
    )
    n_valid_physics = int(df["is_valid_physics"].sum())

    generated_cols = [
        "expected_dc",
        "residual",
        "residual_pct",
        "performance_ratio",
        "power_loss",
        "is_daytime",
        "is_valid_physics",
        "dc_ramp_rate_per_hr",
    ]
    na_lines = [
        f"  {col:<22} {int(df[col].isna().sum()):>8d} / {len(df)}"
        for col in generated_cols
    ]

    valid_phys_df = df[df["is_valid_physics"]]
    train_phys_df = train_df[train_df["is_valid_physics"]]
    test_phys_df = test_df[test_df["is_valid_physics"]]

    lines = [
        "=" * 80,
        "PV-RCA PHASE 1 STEP 3 - FEATURE ENGINEERING VALIDATION SUMMARY",
        "=" * 80,
        f"Input path:  {cfg.input_merged_path}",
        f"Output path: {cfg.output_features_path}",
        f"Physics model: expected_dc = P_STC * (irradiation / {cfg.ref_irradiance}) "
        f"* (1 + {cfg.gamma_per_c} * (module_temp - {cfg.ref_temp_c}))",
        "",
        "1. P_STC ESTIMATION (TRAINING DATA ONLY)",
        f"  Valid positive-power daytime training rows used: {n_fit}",
        f"  Estimated P_STC (median ratio, used):            {p_stc_median:.4f}",
        f"  Reference P_STC (OLS through origin):            {p_stc_ols:.4f}",
        "",
        "2. CHRONOLOGICAL SPLIT (60% / 40% BY CALENDAR DATE)",
        f"  Training dates ({len(train_dates)} days): {train_dates[0]} -> {train_dates[-1]} "
        f"| rows={len(train_df)} (valid_physics={len(train_phys_df)})",
        f"  Testing dates  ({len(test_dates)} days):  {test_dates[0]} -> {test_dates[-1]} "
        f"| rows={len(test_df)} (valid_physics={len(test_phys_df)})",
        "",
        "3. ROW FILTERING & VALIDITY COUNTS",
        f"  Total rows:                           {len(df)}",
        f"  Valid physics rows (is_valid_physics): {n_valid_physics}",
        f"  Excluded weather-missing rows:        {n_weather_missing}",
        f"  Nighttime rows (with valid weather):  {n_nighttime_valid_wx}",
        f"  Total non-daytime rows (~is_daytime): {n_nighttime_all}",
        f"  Daytime valid-weather rows w/ DC<=0:  "
        f"{int((valid_phys_df['dc_power_scaled'] <= 0).sum())}",
        "",
        "4. MISSING VALUES IN GENERATED FEATURES",
        *na_lines,
        "",
        "5. FEATURE STATISTICS (ON VALID PHYSICS ROWS / ALL VALID)",
        f"  expected_dc (all valid):         {summarize_series(df['expected_dc'])}",
        f"  expected_dc (valid_physics):     {summarize_series(valid_phys_df['expected_dc'])}",
        f"  residual_pct (valid_physics):    {summarize_series(valid_phys_df['residual_pct'])}",
        f"  performance_ratio (valid_phys):  {summarize_series(valid_phys_df['performance_ratio'])}",
        f"  power_loss (valid_physics):      {summarize_series(valid_phys_df['power_loss'])}",
        f"  dc_ramp_rate_per_hr (valid 15m): {summarize_series(df['dc_ramp_rate_per_hr'])}",
        "",
        "6. TRAIN VS TEST RESIDUAL / PR CHECK (VALID PHYSICS)",
        f"  Train residual_pct:      {summarize_series(train_phys_df['residual_pct'])}",
        f"  Test residual_pct:       {summarize_series(test_phys_df['residual_pct'])}",
        f"  Train performance_ratio: {summarize_series(train_phys_df['performance_ratio'])}",
        f"  Test performance_ratio:  {summarize_series(test_phys_df['performance_ratio'])}",
        "=" * 80,
    ]
    return "\n".join(lines) + "\n"


def run_feature_engineering(cfg: FeatureConfig | None = None) -> pd.DataFrame:
    """Run the Phase 1 Step 3 feature engineering pipeline."""
    config = cfg or FeatureConfig()

    df = load_merged_data(config.input_merged_path)
    df, train_dates, test_dates = assign_chronological_split(
        df, config.train_date_fraction
    )

    factor = compute_irradiance_temp_factor(df, config)
    p_stc_median, p_stc_ols, n_fit = estimate_p_stc(df, factor)

    df = compute_physics_features(df, p_stc_median, factor)
    df = compute_dc_ramp_rate(df, step_minutes=config.expected_step_minutes)

    config.output_features_path.parent.mkdir(parents=True, exist_ok=True)
    config.summary_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(config.output_features_path, index=False)

    summary_text = build_feature_summary(
        df=df,
        p_stc_median=p_stc_median,
        p_stc_ols=p_stc_ols,
        n_fit=n_fit,
        train_dates=train_dates,
        test_dates=test_dates,
        cfg=config,
    )
    config.summary_path.write_text(summary_text, encoding="utf-8")
    print(summary_text)
    return df


if __name__ == "__main__":
    try:
        run_feature_engineering()
    except Exception as exc:
        print(f"[ERROR] Feature engineering failed: {exc}", file=sys.stderr)
        sys.exit(1)
