"""
MS Health Analytics Package

A comprehensive package for analyzing Garmin, run, health and HRV data 
to predict multiple sclerosis flare-ups using machine learning models.
"""

__version__ = "0.1.0"
__author__ = "MS Health Analytics Team"

from .data import DataLoader, DataPreprocessor

# Optional / heavy components are imported lazily. Tests and small scripts
# that only need data utilities should not fail when optional dependencies
# or modules are unavailable at import time.
try:
    from .models import MSFlarePredictor  # may require heavy ML deps
except Exception:
    MSFlarePredictor = None

try:
    from .visualizations import HealthDataVisualizer
except Exception:
    HealthDataVisualizer = None

try:
    from .analysis import StatisticalAnalyzer
except Exception:
    StatisticalAnalyzer = None

__all__ = [
    "DataLoader",
    "DataPreprocessor",
]

# Export optional symbols only if they were successfully imported
if MSFlarePredictor is not None:
    __all__.append("MSFlarePredictor")
if HealthDataVisualizer is not None:
    __all__.append("HealthDataVisualizer")
if StatisticalAnalyzer is not None:
    __all__.append("StatisticalAnalyzer")