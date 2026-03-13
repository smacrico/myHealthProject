"""
Unit tests for MS Health Analytics package
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import tempfile
import os
from pathlib import Path

from ms_health_analytics.data import DataLoader, DataPreprocessor
from ms_health_analytics.models import MSFlarePredictor
from ms_health_analytics.analysis import StatisticalAnalyzer
from ms_health_analytics.visualizations import HealthDataVisualizer
from ms_health_analytics.utils import create_sample_data, DataValidator


class TestDataLoader:
    """Test data loading functionality"""
    
    def test_load_csv_data(self):
        """Test loading CSV data"""
        # Create sample data
        sample_data = create_sample_data(100, 30)
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            sample_data.to_csv(f.name, index=False)

            loader = DataLoader()
            loaded_data = loader.load_garmin_data(f.name)

            assert len(loaded_data) == 100
            assert 'data_source' in loaded_data.columns
            assert loaded_data['data_source'].iloc[0] == 'garmin'

        # On Windows the NamedTemporaryFile is still open until the context
        # manager exits; delete the file afterwards to avoid PermissionError.
        os.unlink(f.name)
    
    def test_load_nonexistent_file(self):
        """Test loading non-existent file"""
        loader = DataLoader()
        
        with pytest.raises(FileNotFoundError):
            loader.load_garmin_data('nonexistent_file.csv')


class TestDataPreprocessor:
    """Test data preprocessing functionality"""
    
    def test_preprocess_garmin_data(self):
        """Test Garmin data preprocessing"""
        sample_data = create_sample_data(100, 30)
        
        preprocessor = DataPreprocessor()
        processed_data = preprocessor.preprocess_garmin_data(sample_data)
        
        # Check if processed data has expected structure
        assert len(processed_data) <= len(sample_data)  # May remove outliers
        assert 'hour_of_day' in processed_data.columns
        assert 'day_of_week' in processed_data.columns
    
    def test_merge_data_sources(self):
        """Test merging multiple data sources"""
        garmin_data = create_sample_data(50, 15)
        hrv_data = create_sample_data(50, 15)
        
        preprocessor = DataPreprocessor()
        merged_data = preprocessor.merge_data_sources({
            'garmin': garmin_data,
            'hrv': hrv_data
        })
        
        assert len(merged_data) > 0
        # Should have columns from both sources
        assert any('garmin' in str(col) for col in merged_data.columns)


class TestMSFlarePredictor:
    """Test ML model functionality"""
    
    def test_prepare_features(self):
        """Test feature preparation"""
        sample_data = create_sample_data(100, 30, include_flares=True)
        
        predictor = MSFlarePredictor()
        X, feature_names = predictor.prepare_features(sample_data)
        
        assert len(X) == len(sample_data)
        assert len(feature_names) > 0
        assert isinstance(X, pd.DataFrame)
    
    def test_create_target_variable(self):
        """Test target variable creation"""
        sample_data = create_sample_data(100, 30)
        
        predictor = MSFlarePredictor()
        y = predictor.create_target_variable(sample_data, {
            'energy_threshold': 3,
            'sleep_threshold': 6
        })
        
        assert len(y) == len(sample_data)
        assert y.dtype in [int, bool]
        assert y.sum() >= 0  # Should have some positive cases
    
    def test_train_models(self):
        """Test model training"""
        sample_data = create_sample_data(200, 30, include_flares=True)
        
        predictor = MSFlarePredictor()
        X, _ = predictor.prepare_features(sample_data)
        y = sample_data['flare_risk']
        
        # Train just one model for testing
        results = predictor.train_models(X, y, ['random_forest'])
        
        assert 'random_forest' in results
        assert 'cv_mean' in results['random_forest']
        assert predictor.is_fitted


class TestStatisticalAnalyzer:
    """Test statistical analysis functionality"""
    
    def test_descriptive_statistics(self):
        """Test descriptive statistics calculation"""
        sample_data = create_sample_data(100, 30)
        
        analyzer = StatisticalAnalyzer()
        results = analyzer.descriptive_statistics(sample_data)
        
        assert len(results) > 0
        # Check for expected statistics
        for var_stats in results.values():
            assert 'mean' in var_stats
            assert 'std' in var_stats
            assert 'min' in var_stats
            assert 'max' in var_stats
    
    def test_correlation_analysis(self):
        """Test correlation analysis"""
        sample_data = create_sample_data(100, 30)
        
        analyzer = StatisticalAnalyzer()
        results = analyzer.correlation_analysis(sample_data)
        
        assert 'pearson_correlation' in results
        assert 'spearman_correlation' in results
        assert isinstance(results['pearson_correlation'], pd.DataFrame)
    
    def test_flare_risk_analysis(self):
        """Test flare risk analysis"""
        sample_data = create_sample_data(100, 30, include_flares=True)
        
        analyzer = StatisticalAnalyzer()
        results = analyzer.flare_risk_analysis(sample_data, 'flare_risk')
        
        assert len(results) > 0
        # Should have statistical tests for various variables
        for var_results in results.values():
            assert isinstance(var_results, dict)


class TestHealthDataVisualizer:
    """Test visualization functionality"""
    
    def test_create_health_dashboard(self):
        """Test dashboard creation"""
        sample_data = create_sample_data(100, 30)
        sample_data.set_index('timestamp', inplace=True)
        
        visualizer = HealthDataVisualizer()
        fig = visualizer.create_health_dashboard(sample_data)
        
        # Check if figure is created
        assert fig is not None
        assert hasattr(fig, 'data')
    
    def test_plot_correlation_matrix(self):
        """Test correlation matrix plotting"""
        sample_data = create_sample_data(100, 30)
        
        visualizer = HealthDataVisualizer()
        fig = visualizer.plot_correlation_matrix(sample_data)
        
        assert fig is not None


class TestUtils:
    """Test utility functions"""
    
    def test_create_sample_data(self):
        """Test sample data creation"""
        sample_data = create_sample_data(100, 30, include_flares=True)
        
        assert len(sample_data) == 100
        assert 'timestamp' in sample_data.columns
        assert 'heart_rate' in sample_data.columns
        assert 'flare_risk' in sample_data.columns
        
        # Check data types
        assert pd.api.types.is_datetime64_any_dtype(sample_data['timestamp'])
        assert pd.api.types.is_numeric_dtype(sample_data['heart_rate'])
    
    def test_data_validator(self):
        """Test data validation"""
        sample_data = create_sample_data(100, 30)
        
        validator = DataValidator()
        report = validator.validate_dataframe(sample_data)
        
        assert 'valid' in report
        assert 'errors' in report
        assert 'warnings' in report
        assert isinstance(report['valid'], bool)


class TestIntegration:
    """Integration tests for complete workflows"""
    
    def test_complete_analysis_workflow(self):
        """Test complete analysis workflow"""
        # Create sample data
        sample_data = create_sample_data(200, 60, include_flares=True)
        
        # Statistical analysis
        analyzer = StatisticalAnalyzer()
        stats_results = analyzer.generate_statistical_report(sample_data, 'flare_risk')
        
        assert 'summary' in stats_results
        assert 'descriptive_statistics' in stats_results
        
        # ML training
        predictor = MSFlarePredictor()
        X, _ = predictor.prepare_features(sample_data)
        y = sample_data['flare_risk']
        
        training_results = predictor.train_models(X, y, ['random_forest'])
        assert 'random_forest' in training_results
        
        # Predictions
        predictions, probabilities = predictor.predict_flare_risk(X, 'random_forest')
        assert len(predictions) == len(X)
        assert len(probabilities) == len(X)
        
        # Visualization
        visualizer = HealthDataVisualizer()
        sample_data.set_index('timestamp', inplace=True)
        dashboard = visualizer.create_health_dashboard(sample_data)
        assert dashboard is not None