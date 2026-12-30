# SHM Monitoring Data Analysis

> **Initial demonstration.** The expanded [SHM Analytics Lab](https://github.com/KtaShu/structural-health-monitoring) is now maintained in its own repository. The original code and results below are preserved for reference.

**Reproducible structural health monitoring (SHM) time-series analytics on synthetic data.**

A compact engineering-focused demonstration of minute-resolution inclinometer and accelerometer data analysis, 15-minute-ahead forecasts and sensor-quality flagging. All data and fault events are simulated; no customer records or real structural thresholds are used.

![Synthetic monitoring forecast and fault-flag examples](examples/monitoring.png)

## Quick start

Tested with Python 3.12. Create a virtual environment and install the pinned dependencies:

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python shm_demo.py --days 14 --seed 42 --output outputs
python -m unittest discover -s tests -v
```

## Method

1. Generate 14 days of UTC observations at a one-minute interval (20,160 rows). The synthetic environmental response contains a daily cycle, temperature-dependent tilt, time-varying acceleration RMS and Gaussian noise. Six 12-minute fault intervals are injected into the held-out period only, evenly divided between sensors.
2. Construct calendar, latest-reading, lagged (1, 5, 15, 60 min) and rolling 60-minute mean/standard deviation features. Forecast each channel independently 15 minutes ahead.
3. Train on the first 80% of the series. Exclude training origins whose targets cross the split. Test on the final 20% without refitting. Rolling-origin inference assumes current and historical observations are available; no future readings enter the features.
4. Compare a persistence forecast (latest reading) against standardized ridge regression. Report MAE and RMSE in the sensor's original units.
5. Illustrate a separate fault flagger using absolute deviation from the preceding 60-minute median, with a threshold calibrated to the training-only 99.5th percentile. Compare flags with injected labels using precision and recall.

The accelerometer signal represents an illustrative **minute RMS aggregate**, not raw vibration waveforms. Its units and magnitude are arbitrary synthetic parameters.

## Example results

Default seed 42; 16,053 fit rows and 4,017 test forecasts for each channel. These values are specific to the synthetic generator and its simulated conditions.

| Channel | Unit | Persistence MAE | Ridge MAE | Persistence RMSE | Ridge RMSE |
| --- | --- | ---: | ---: | ---: | ---: |
| Tilt | mrad | 0.02054 | 0.01374 | 0.04316 | 0.03070 |
| Acceleration RMS | mm/s² | 0.54325 | 0.35913 | 1.18644 | 0.84021 |

| Synthetic fault flagger | Precision | Recall | True positives | False positives |
| --- | ---: | ---: | ---: | ---: |
| Tilt | 64.3% | 100% | 36 | 20 |
| Acceleration RMS | 55.4% | 100% | 36 | 29 |

See [machine-readable example metrics](examples/metrics.json). High synthetic recall is not evidence of performance on a real asset; false positives remain substantial.

## Generated files

- `synthetic_monitoring.csv` — complete time-stamped input, injected fault labels and flags (labels are used only for evaluation).
- `tilt_mrad_forecast.csv`, `accel_rms_mm_s2_forecast.csv` — held-out forecasts indexed by target time, with actual values and naive / ridge predictions.
- `metrics.json` — exact settings, split, row counts, errors and flagging results.
- `monitoring.png` — forecast/flag illustration.

## Limitations and next steps

This is an educational prototype, **not a safety-critical monitoring system** or a structural condition assessment. The flags represent statistical deviations, not damage, serviceability limits, or alarms. Real deployment requires verified sensor calibration, engineering review, missing/out-of-order data handling, independent site-specific validation, operational threshold definition, audit trails and integration testing. The fixed generator is intentionally simple; future work can compare multiple seasons, noise/drift models and walk-forward cross-validation. No model tuning or claims of field performance are made.
