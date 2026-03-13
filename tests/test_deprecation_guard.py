import warnings
import pandas as pd


def test_preprocessing_no_future_warnings():
    """Run a minimal preprocessing pipeline while treating FutureWarning/DeprecationWarning as errors.

    This ensures future pandas deprecations in preprocessing are caught by CI.
    """
    from ms_health_analytics.data import DataPreprocessor

    dp = DataPreprocessor()

    # Minimal dataframe with typical timestamp and numeric columns used by preprocessors
    df = pd.DataFrame({
        "time": pd.date_range("2020-01-01", periods=5, freq="D"),
        "heart_rate": [70, None, 75, 80, None],
        "distance": [1.2, 1.5, None, 2.0, 2.3],
        "elevation": [100, None, 105, 110, 115],
    })

    # Run inside a warnings.catch_warnings context and make the relevant warnings errors
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        warnings.simplefilter("error", DeprecationWarning)
        # This should not raise FutureWarning/DeprecationWarning
        processed = dp.preprocess_garmin_data(df)

    # Basic sanity checks
    assert isinstance(processed, pd.DataFrame)
    assert "hr_zone" in processed.columns or "heart_rate" in processed.columns
