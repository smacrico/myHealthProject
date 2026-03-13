"""Generate synthetic health datasets for testing and performance experiments.

Creates CSV files for: garmin, run, hrv, and general health metrics.

Usage:
  python utilities/generate_synthetic_data.py --size 1000

This will write files to data/raw/:
  - garmin_1k.csv
  - run_1k.csv
  - hrv_1k.csv
  - health_1k.csv
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from datetime import datetime, timedelta


def generate_timestamps(start: datetime, n: int, freq_minutes: int = 60):
    return [start + i * timedelta(minutes=freq_minutes) for i in range(n)]


def generate_garmin(n: int, out_path: Path):
    start = datetime(2025, 1, 1, 0, 0)
    timestamps = generate_timestamps(start, n, freq_minutes=60)

    rng = np.random.default_rng(42)
    heart_rate = rng.normal(72, 8, size=n).clip(40, 200)
    daily_steps = (rng.integers(0, 15000, size=n)).cumsum() % 50000
    calories = (rng.normal(1800, 300, size=n)).clip(800, 8000)
    distance = (daily_steps / 1300).round(2)
    elevation = rng.integers(0, 200, size=n)
    energy_level = rng.integers(1, 11, size=n)
    stress_score = rng.integers(0, 100, size=n)
    body_temp = rng.normal(98.6, 0.6, size=n).round(2)

    df = pd.DataFrame({
        'timestamp': timestamps,
        'heart_rate': heart_rate,
        'daily_steps': daily_steps,
        'calories_burned': calories.round(1),
        'distance': distance,
        'elevation': elevation,
        'energy_level': energy_level,
        'stress_score': stress_score,
        'body_temperature': body_temp
    })

    out_file = out_path / f'garmin_{n}.csv'
    df.to_csv(out_file, index=False)
    print(f'Wrote {out_file} ({len(df)} rows)')


def generate_hrv(n: int, out_path: Path):
    start = datetime(2025, 1, 1, 0, 5)
    timestamps = generate_timestamps(start, n, freq_minutes=60)
    rng = np.random.default_rng(1)
    rmssd = rng.normal(35, 10, size=n).clip(5, 150).round(2)
    sdnn = rng.normal(45, 12, size=n).clip(10, 200).round(2)
    quality = rng.uniform(0.6, 1.0, size=n).round(2)

    df = pd.DataFrame({
        'timestamp': timestamps,
        'hrv_rmssd': rmssd,
        'hrv_sdnn': sdnn,
        'quality_score': quality
    })

    out_file = out_path / f'hrv_{n}.csv'
    df.to_csv(out_file, index=False)
    print(f'Wrote {out_file} ({len(df)} rows)')


def generate_run(n: int, out_path: Path):
    # Runs are less frequent; we'll create n rows but timestamps can be irregular
    start = datetime(2025, 1, 1, 6, 0)
    rng = np.random.default_rng(7)
    timestamps = [start + timedelta(minutes=int(rng.integers(30, 72*60))) + timedelta(days=i//10) for i in range(n)]
    distance = rng.normal(6.0, 3.0, size=n).clip(0.5, 50).round(2)
    time_min = (distance * rng.normal(8.5, 1.5, size=n)).round(1)
    elevation_gain = rng.integers(0, 800, size=n)
    avg_hr = rng.normal(150, 8, size=n).clip(80, 200).round(1)
    calories = (distance * 60).round(0)

    df = pd.DataFrame({
        'timestamp': timestamps,
        'distance_km': distance,
        'time_min': time_min,
        'elevation_gain': elevation_gain,
        'avg_heart_rate': avg_hr,
        'calories_burned': calories
    })

    out_file = out_path / f'run_{n}.csv'
    df.to_csv(out_file, index=False)
    print(f'Wrote {out_file} ({len(df)} rows)')


def generate_health(n: int, out_path: Path):
    start = datetime(2025, 1, 1, 5, 30)
    timestamps = [start + timedelta(days=i) for i in range(n)]
    rng = np.random.default_rng(99)
    weight = rng.normal(72.5, 0.6, size=n).round(1)
    bp_sys = rng.integers(110, 140, size=n)
    bp_dia = rng.integers(70, 90, size=n)
    sleep_dur = rng.normal(7.0, 1.2, size=n).clip(0, 24).round(2)
    sleep_quality = rng.integers(1, 11, size=n)
    # Flare risk as binary with low prevalence
    flare = rng.choice([0, 1], size=n, p=[0.92, 0.08])

    df = pd.DataFrame({
        'timestamp': timestamps,
        'weight': weight,
        'blood_pressure_systolic': bp_sys,
        'blood_pressure_diastolic': bp_dia,
        'sleep_duration': sleep_dur,
        'sleep_quality': sleep_quality,
        'flare_risk': flare
    })

    out_file = out_path / f'health_{n}.csv'
    df.to_csv(out_file, index=False)
    print(f'Wrote {out_file} ({len(df)} rows)')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--size', '-s', type=int, default=1000, help='Number of rows to generate (per file)')
    parser.add_argument('--out-dir', '-o', type=str, default='data/raw', help='Output directory')
    args = parser.parse_args()

    out_path = Path(args.out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    n = args.size

    generate_garmin(n, out_path)
    generate_hrv(n, out_path)
    generate_run(n, out_path)
    generate_health(n, out_path)


if __name__ == '__main__':
    main()
