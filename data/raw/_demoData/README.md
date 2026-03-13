
# Demo & synthetic data

This folder contains demo and synthetic CSV datasets used for development, testing, and performance experiments for the MS Health Analytics project.

Files included

- `garmin_sample.csv` — small Garmin-like sample (~30 rows) for quick demos
- `run_sample.csv` — small sample of running activities
- `hrv_sample.csv` — small HRV sample with `hrv_rmssd`, `hrv_sdnn`, and `quality_score`
- `health_sample.csv` — small general health sample with sleep, blood pressure, weight and `flare_risk`

- `garmin_1000.csv` — synthetic Garmin-like dataset (1,000 rows)
- `hrv_1000.csv` — synthetic HRV dataset (1,000 rows)
- `run_1000.csv` — synthetic runs dataset (1,000 rows)
- `health_1000.csv` — synthetic general health dataset (1,000 rows)

Utility scripts

- `utilities/generate_synthetic_data.py` — generate synthetic CSVs at any size. Example:

```powershell
# create 1k rows (already included in repo)
python utilities/generate_synthetic_data.py --size 1000

# create 10k rows
python utilities/generate_synthetic_data.py --size 10000
```

- `utilities/verify_generated_files.py` — quick verification that loads the generated CSVs using the project's `DataLoader` and prints short summaries.

How the project reads these files

- The project's `DataLoader` (in `src/ms_health_analytics/data/__init__.py`) reads CSVs and automatically converts any column with `time`, `date` or `timestamp` in the name to datetime. Files in this folder use `timestamp` for that purpose.
- On load the DataLoader adds `data_source` and `file_source` columns automatically.

Quick workflow

1. Generate datasets (if needed):

```powershell
python utilities/generate_synthetic_data.py --size 1000
```

2. Verify the generated files load with the project's loader:

```powershell
python utilities/verify_generated_files.py
```

3. Run the demo script (writes outputs to `demo_output/`):

```powershell
python demo.py
```

Notes and tips

- Column names were chosen to match expected fields referenced by tests and CLI (for example `heart_rate`, `hrv_rmssd`, `sleep_quality`, `flare_risk`).
- Timestamps are ISO-compatible and parsed by the loader.
- If you need different column names or additional synthetic variables, edit `utilities/generate_synthetic_data.py`.
- For very large files (100k+ rows), generate them on a machine with sufficient disk and memory; the generator uses pandas and writes CSVs directly.

Options I can do next

- add 10k/50k generated files now
- add a short test that uses the 1k files as part of CI
- add a short pointer to this README in the project root README

If you'd like I can make any of those changes — tell me which and I'll proceed.
