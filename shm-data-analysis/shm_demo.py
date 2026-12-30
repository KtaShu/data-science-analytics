"""Synthetic structural monitoring analytics (research demonstration only)."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HORIZON = 15
SENSORS = ("tilt_mrad", "accel_rms_mm_s2")


def generate(days: int = 14, seed: int = 42) -> pd.DataFrame:
    """Generate minute aggregates; labels identify artificial sensor faults."""
    if days < 7:
        raise ValueError("Use at least seven days.")
    rng = np.random.default_rng(seed)
    n = days * 1440
    t = np.arange(n)
    daily = 2 * np.pi * t / 1440
    temperature = 19 + 6 * np.sin(daily - 1.1) + rng.normal(0, .25, n)
    tilt = .11 * np.sin(daily - .5) + .004 * (temperature - 19) + rng.normal(0, .013, n)
    accel = 5 + 1.8 * (1 + np.sin(daily - 1.4)) + rng.normal(0, .35, n)
    df = pd.DataFrame({
        "timestamp": pd.date_range("2026-01-01", periods=n, freq="min", tz="UTC"),
        "temperature_c": temperature,
        "tilt_mrad": tilt,
        "accel_rms_mm_s2": np.maximum(accel, 0),
        "tilt_fault": False,
        "accel_fault": False,
    }).set_index("timestamp")
    # Artificial faults appear only in the final 20% (never in calibration).
    positions = np.linspace(int(n * .82), int(n * .97), 6, dtype=int)
    for i, p in enumerate(positions):
        col, label, shift = ("tilt_mrad", "tilt_fault", .29) if i % 2 == 0 else (
            "accel_rms_mm_s2", "accel_fault", 8.)
        idx = df.index[p:p + 12]
        df.loc[idx, col] += shift
        df.loc[idx, label] = True
    return df


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """At each origin t, only use values at or before t."""
    x = df[list(SENSORS) + ["temperature_c"]].copy()
    minute = df.index.hour * 60 + df.index.minute
    x["daily_sin"] = np.sin(2 * np.pi * minute / 1440)
    x["daily_cos"] = np.cos(2 * np.pi * minute / 1440)
    for name in SENSORS:
        for lag in (1, 5, 15, 60):
            x[f"{name}_lag{lag}"] = df[name].shift(lag)
        x[f"{name}_mean60"] = df[name].rolling(60).mean()
        x[f"{name}_std60"] = df[name].rolling(60).std()
    return x


def forecast(df: pd.DataFrame, sensor: str, split: int, horizon: int = HORIZON):
    """Fit pre-boundary targets only; evaluate rolling-origin test forecasts."""
    x = make_features(df)
    y = df[sensor].shift(-horizon)
    pos = np.arange(len(df))
    valid = x.notna().all(axis=1) & y.notna()
    train = valid & (pos + horizon < split)
    test = valid & (pos >= split)
    model = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    model.fit(x.loc[train], y.loc[train])
    actual = y.loc[test]
    persistence = df.loc[test, sensor]
    prediction = model.predict(x.loc[test])
    result = pd.DataFrame({"actual": actual, "persistence": persistence, "ridge": prediction})
    result.index = result.index + pd.Timedelta(minutes=horizon)
    result.index.name = "target_timestamp"
    metrics = {}
    for name in ("persistence", "ridge"):
        metrics[name] = {
            "MAE": float(mean_absolute_error(result.actual, result[name])),
            "RMSE": float(root_mean_squared_error(result.actual, result[name])),
        }
    return result, metrics, int(train.sum()), int(test.sum())


def flag_faults(df: pd.DataFrame, split: int, sensor: str, label: str):
    """Trailing median absolute residual; threshold from train-only quantile."""
    values = df[sensor]
    residual = (values - values.shift(1).rolling(60, min_periods=60).median()).abs()
    threshold = float(residual.iloc[:split].quantile(.995))
    flag = residual > threshold
    actual = df[label].iloc[split:]
    predicted = flag.iloc[split:]
    tp = int((actual & predicted).sum())
    fp = int((~actual & predicted).sum())
    fn = int((actual & ~predicted).sum())
    report = {
        "threshold": threshold, "flags": int(predicted.sum()), "true_positives": tp,
        "false_positives": fp, "false_negatives": fn,
        "precision": tp / (tp + fp) if tp + fp else 0.,
        "recall": tp / (tp + fn) if tp + fn else 0.,
    }
    return flag, report


def run(days: int, seed: int, output: Path):
    """Generate reproducible CSVs, metrics and a visual report."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output.mkdir(parents=True, exist_ok=True)
    df = generate(days, seed)
    split = int(len(df) * .8)
    report = {"synthetic": True, "seed": seed, "days": days, "rows": len(df),
              "test_start": df.index[split].isoformat(), "horizon_minutes": HORIZON,
              "forecast": {}, "fault_flags": {}}
    fig, axes = plt.subplots(2, 2, figsize=(13, 7), constrained_layout=True)
    for i, (sensor, label) in enumerate(zip(SENSORS, ("tilt_fault", "accel_fault"))):
        results, metrics, train_n, test_n = forecast(df, sensor, split)
        results.to_csv(output / f"{sensor}_forecast.csv")
        report["forecast"][sensor] = {"train_rows": train_n, "test_rows": test_n, **metrics}
        flags, flag_metrics = flag_faults(df, split, sensor, label)
        report["fault_flags"][sensor] = flag_metrics
        df[f"{sensor}_flag"] = flags
        # Last 24 hours show forecasts; entire test period shows flags.
        recent = results.iloc[-1440:]
        ax = axes[i, 0]
        ax.plot(recent.index, recent.actual, label="Observed", lw=.8, color="#27364b")
        ax.plot(recent.index, recent.ridge, label="Ridge forecast", lw=1, color="#087f8c")
        ax.set_title(f"{sensor}: final 24 h, 15 min ahead")
        ax.legend(loc="upper right", fontsize=8)
        ax = axes[i, 1]
        heldout = df.iloc[split:]
        ax.plot(heldout.index, heldout[sensor], color="#27364b", lw=.65)
        flagged = heldout[heldout[f"{sensor}_flag"]]
        ax.scatter(flagged.index, flagged[sensor], s=9, color="#e4572e", label="Illustrative flag")
        ax.set_title(f"{sensor}: held-out period")
        ax.legend(loc="upper right", fontsize=8)
        for a in axes[i]:
            a.grid(alpha=.18)
            a.tick_params(axis="x", rotation=15, labelsize=8)
    fig.suptitle("Synthetic SHM time series · forecast & sensor fault illustration", fontweight="bold")
    fig.savefig(output / "monitoring.png", dpi=145)
    plt.close(fig)
    df.to_csv(output / "synthetic_monitoring.csv")
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", type=int, default=14)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    print(json.dumps(run(args.days, args.seed, args.output), indent=2))


if __name__ == "__main__":
    main()
