import importlib.util
import sys
from pathlib import Path


def load_data_module():
    """Load the data module directly from src to avoid importing package __init__.
    """
    src_path = Path(__file__).resolve().parents[1] / 'src' / 'ms_health_analytics' / 'data' / '__init__.py'
    spec = importlib.util.spec_from_file_location('ms_health_analytics.data', str(src_path))
    data_mod = importlib.util.module_from_spec(spec)
    sys.modules['ms_health_analytics.data'] = data_mod
    spec.loader.exec_module(data_mod)
    return data_mod


def test_generated_files_exist():
    base = Path(__file__).resolve().parents[1] / 'data' / 'raw'
    files = ['garmin_1000.csv', 'hrv_1000.csv', 'run_1000.csv', 'health_1000.csv']
    missing = [f for f in files if not (base / f).exists()]
    assert not missing, f"Missing generated files in data/raw/: {missing}. Run utilities/generate_synthetic_data.py --size 1000"


def test_load_generated_files():
    data_mod = load_data_module()
    loader = data_mod.DataLoader()

    base = Path(__file__).resolve().parents[1] / 'data' / 'raw'

    # Load each file type using the loader
    garmin = loader.load_garmin_data(base / 'garmin_1000.csv')
    assert len(garmin) > 0 and 'timestamp' in garmin.columns

    hrv = loader.load_hrv_data(base / 'hrv_1000.csv')
    assert len(hrv) > 0 and 'hrv_rmssd' in hrv.columns

    run = loader.load_run_data(base / 'run_1000.csv')
    assert len(run) > 0 and 'distance_km' in run.columns

    health = loader.load_health_data(base / 'health_1000.csv')
    assert len(health) > 0 and 'flare_risk' in health.columns
