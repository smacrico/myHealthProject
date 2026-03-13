"""Verify generated CSVs load correctly using ms_health_analytics.DataLoader

Prints a short summary for each generated file and exits with code 0 on success.
"""
import sys
from pathlib import Path
import importlib.util

# Load DataLoader directly from the data package file to avoid importing
# the top-level package __init__ (which may import optional modules).
SRC = Path(__file__).resolve().parents[1] / 'src' / 'ms_health_analytics' / 'data' / '__init__.py'
spec = importlib.util.spec_from_file_location('ms_health_analytics.data', str(SRC))
data_mod = importlib.util.module_from_spec(spec)
sys.modules['ms_health_analytics.data'] = data_mod
spec.loader.exec_module(data_mod)
DataLoader = data_mod.DataLoader


def summarize(df):
    return f"rows={len(df)}, cols={len(df.columns)}, cols_sample={list(df.columns)[:6]}"


def main():
    out = Path('data/raw')
    files = {
        'garmin': out / 'garmin_1000.csv',
        'hrv': out / 'hrv_1000.csv',
        'run': out / 'run_1000.csv',
        'health': out / 'health_1000.csv'
    }

    loader = DataLoader()
    success = True

    try:
        g = loader.load_garmin_data(files['garmin'])
        print('garmin:', summarize(g))
    except Exception as e:
        print('garmin: ERROR -', e)
        success = False

    try:
        h = loader.load_hrv_data(files['hrv'])
        print('hrv:   ', summarize(h))
    except Exception as e:
        print('hrv:   ERROR -', e)
        success = False

    try:
        r = loader.load_run_data(files['run'])
        print('run:   ', summarize(r))
    except Exception as e:
        print('run:   ERROR -', e)
        success = False

    try:
        he = loader.load_health_data(files['health'])
        print('health:', summarize(he))
    except Exception as e:
        print('health: ERROR -', e)
        success = False

    if not success:
        print('\nOne or more loads failed')
        sys.exit(2)
    else:
        print('\nAll files loaded successfully')
        sys.exit(0)


if __name__ == '__main__':
    main()
