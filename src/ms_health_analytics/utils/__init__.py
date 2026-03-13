"""
Utility Functions for MS Health Analytics

Common utilities, configuration management, and helper functions.
"""

import os
import json
import yaml
import logging
from pathlib import Path
from typing import Dict, Any, Optional, Union
from datetime import datetime
import pandas as pd
import numpy as np


def setup_logging(log_level: str = "INFO", log_file: Optional[str] = None) -> logging.Logger:
    """Setup logging configuration"""
    
    log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format=log_format,
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_file) if log_file else logging.NullHandler()
        ]
    )
    
    return logging.getLogger(__name__)


def load_config(config_path: Union[str, Path]) -> Dict[str, Any]:
    """Load configuration from YAML or JSON file"""
    
    config_path = Path(config_path)
    
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    with open(config_path, 'r', encoding='utf-8') as f:
        if config_path.suffix.lower() in ['.yaml', '.yml']:
            config = yaml.safe_load(f)
        elif config_path.suffix.lower() == '.json':
            config = json.load(f)
        else:
            raise ValueError(f"Unsupported configuration file format: {config_path.suffix}")
    
    return config


def save_config(config: Dict[str, Any], config_path: Union[str, Path]):
    """Save configuration to YAML or JSON file"""
    
    config_path = Path(config_path)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(config_path, 'w', encoding='utf-8') as f:
        if config_path.suffix.lower() in ['.yaml', '.yml']:
            yaml.dump(config, f, default_flow_style=False)
        elif config_path.suffix.lower() == '.json':
            json.dump(config, f, indent=2)
        else:
            raise ValueError(f"Unsupported configuration file format: {config_path.suffix}")


def validate_data_quality(df: pd.DataFrame) -> Dict[str, Any]:
    """Validate data quality and return quality metrics"""
    
    quality_report = {
        'total_rows': len(df),
        'total_columns': len(df.columns),
        'missing_data': {},
        'data_types': {},
        'duplicates': df.duplicated().sum(),
        'quality_score': 0.0
    }
    
    # Missing data analysis
    for column in df.columns:
        missing_count = df[column].isnull().sum()
        missing_percent = (missing_count / len(df)) * 100
        quality_report['missing_data'][column] = {
            'count': missing_count,
            'percentage': missing_percent
        }
    
    # Data types
    quality_report['data_types'] = df.dtypes.astype(str).to_dict()
    
    # Calculate overall quality score
    avg_missing_percent = np.mean([info['percentage'] for info in quality_report['missing_data'].values()])
    duplicate_percent = (quality_report['duplicates'] / len(df)) * 100
    
    quality_score = max(0, 100 - avg_missing_percent - duplicate_percent)
    quality_report['quality_score'] = quality_score
    
    return quality_report


def create_sample_data(n_samples: int = 1000, 
                      date_range: int = 365,
                      include_flares: bool = True) -> pd.DataFrame:
    """Create sample health data for testing and demonstration"""
    
    np.random.seed(42)
    
    # Date range
    start_date = datetime.now() - pd.Timedelta(days=date_range)
    dates = pd.date_range(start_date, periods=n_samples, freq='h')
    
    # Base health metrics
    data = {
        'timestamp': dates,
        'heart_rate': np.random.normal(75, 12, n_samples).clip(50, 120),
        'hrv_rmssd': np.random.normal(35, 8, n_samples).clip(15, 80),
        'hrv_sdnn': np.random.normal(45, 10, n_samples).clip(20, 100),
        'stress_score': np.random.normal(30, 15, n_samples).clip(0, 100),
        'energy_level': np.random.normal(7, 2, n_samples).clip(1, 10),
        'sleep_duration': np.random.normal(7.5, 1.2, n_samples).clip(4, 12),
        'sleep_quality': np.random.normal(7, 1.5, n_samples).clip(1, 10),
        'daily_steps': np.random.normal(8000, 2500, n_samples).clip(1000, 20000),
        'calories_burned': np.random.normal(2200, 400, n_samples).clip(1200, 4000),
        'body_temperature': np.random.normal(98.6, 0.8, n_samples).clip(96, 102),
    }
    
    df = pd.DataFrame(data)
    
    # Add some realistic correlations
    # Stressed people tend to have higher heart rate
    stress_effect = (df['stress_score'] - 30) / 100
    df['heart_rate'] += stress_effect * 10
    
    # Better sleep quality correlates with better HRV
    sleep_effect = (df['sleep_quality'] - 7) / 3
    df['hrv_rmssd'] += sleep_effect * 5
    
    # More steps correlate with better energy
    activity_effect = (df['daily_steps'] - 8000) / 5000
    df['energy_level'] += activity_effect * 1.5
    
    # Ensure values stay within realistic bounds
    df['heart_rate'] = df['heart_rate'].clip(50, 120)
    df['hrv_rmssd'] = df['hrv_rmssd'].clip(15, 80)
    df['energy_level'] = df['energy_level'].clip(1, 10)
    
    if include_flares:
        # Create flare indicators based on multiple factors
        flare_risk = np.zeros(n_samples)
        
        # High stress increases flare risk
        flare_risk += (df['stress_score'] > 60).astype(int) * 0.3
        
        # Low energy increases flare risk
        flare_risk += (df['energy_level'] < 4).astype(int) * 0.3
        
        # Poor sleep increases flare risk
        flare_risk += (df['sleep_quality'] < 5).astype(int) * 0.2
        
        # Low HRV increases flare risk
        flare_risk += (df['hrv_rmssd'] < 25).astype(int) * 0.2
        
        # Convert to binary with some randomness
        flare_probability = flare_risk + np.random.normal(0, 0.1, n_samples)
        df['flare_risk'] = (flare_probability > 0.4).astype(int)
        
        # Add some noise to make it more realistic
        random_flares = np.random.random(n_samples) < 0.05  # 5% random flares
        df['flare_risk'] = (df['flare_risk'] | random_flares).astype(int)
    
    return df


def format_analysis_results(results: Dict[str, Any]) -> str:
    """Format analysis results for human-readable output"""
    
    formatted_output = []
    formatted_output.append("=== MS Health Analytics Results ===\n")
    
    # Summary statistics
    if 'summary' in results:
        formatted_output.append("SUMMARY STATISTICS:")
        summary = results['summary']
        for key, value in summary.items():
            formatted_output.append(f"  {key.replace('_', ' ').title()}: {value}")
        formatted_output.append("")
    
    # Descriptive statistics
    if 'descriptive_statistics' in results:
        formatted_output.append("DESCRIPTIVE STATISTICS:")
        for variable, stats in results['descriptive_statistics'].items():
            formatted_output.append(f"  {variable}:")
            formatted_output.append(f"    Mean: {stats['mean']:.2f}")
            formatted_output.append(f"    Std Dev: {stats['std']:.2f}")
            formatted_output.append(f"    Min: {stats['min']:.2f}, Max: {stats['max']:.2f}")
            if 'shapiro_wilk_test' in stats:
                normal = "Yes" if stats['shapiro_wilk_test']['is_normal'] else "No"
                formatted_output.append(f"    Normal Distribution: {normal}")
        formatted_output.append("")
    
    # Correlation analysis
    if 'correlation_analysis' in results and 'pearson_correlation' in results['correlation_analysis']:
        formatted_output.append("SIGNIFICANT CORRELATIONS:")
        pearson_corr = results['correlation_analysis']['pearson_correlation']
        pearson_p = results['correlation_analysis']['pearson_p_values']
        
        significant_pairs = []
        for i, col1 in enumerate(pearson_corr.columns):
            for j, col2 in enumerate(pearson_corr.columns):
                if i < j and pearson_p.iloc[i, j] < 0.05:
                    corr_value = pearson_corr.iloc[i, j]
                    significant_pairs.append((col1, col2, corr_value))
        
        # Sort by absolute correlation value
        significant_pairs.sort(key=lambda x: abs(x[2]), reverse=True)
        
        for col1, col2, corr in significant_pairs[:10]:  # Top 10
            formatted_output.append(f"  {col1} ↔ {col2}: {corr:.3f}")
        formatted_output.append("")
    
    # Flare risk analysis
    if 'flare_risk_analysis' in results:
        formatted_output.append("FLARE RISK FACTORS:")
        for variable, analysis in results['flare_risk_analysis'].items():
            if 'mann_whitney_u' in analysis:
                mw_test = analysis['mann_whitney_u']
                if mw_test['significant']:
                    effect = "Higher" if mw_test['flare_median'] > mw_test['no_flare_median'] else "Lower"
                    formatted_output.append(f"  {variable}: {effect} during flares (p={mw_test['p_value']:.3f})")
        formatted_output.append("")
    
    return "\n".join(formatted_output)


def export_results(results: Dict[str, Any], 
                  output_path: Union[str, Path],
                  format: str = 'json'):
    """Export analysis results to file"""
    
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    if format.lower() == 'json':
        # Convert numpy types to Python types for JSON serialization
        def convert_numpy(obj):
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, pd.DataFrame):
                return obj.to_dict()
            elif isinstance(obj, pd.Series):
                return obj.to_dict()
            elif isinstance(obj, (np.bool_, bool)):
                return bool(obj)
            elif isinstance(obj, (pd.Timestamp, np.datetime64)):
                return str(obj)
            elif hasattr(obj, 'isoformat'):  # datetime objects
                return obj.isoformat()
            # Catch any remaining numpy types
            elif hasattr(obj, 'item'):  # numpy scalars
                return obj.item()
            return obj
        
        # Recursively convert numpy types
        def recursive_convert(obj):
            if isinstance(obj, dict):
                # Convert keys first, then values
                new_dict = {}
                for key, value in obj.items():
                    # Convert keys
                    if isinstance(key, (pd.Timestamp, np.datetime64)):
                        new_key = str(key)
                    elif hasattr(key, 'isoformat'):
                        new_key = key.isoformat()
                    else:
                        new_key = convert_numpy(key)
                    
                    # Convert values
                    new_dict[new_key] = recursive_convert(value)
                return new_dict
            elif isinstance(obj, list):
                return [recursive_convert(item) for item in obj]
            else:
                return convert_numpy(obj)
        
        converted_results = recursive_convert(results)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(converted_results, f, indent=2, default=str)
    
    elif format.lower() == 'yaml':
        with open(output_path, 'w', encoding='utf-8') as f:
            yaml.dump(results, f, default_flow_style=False)
    
    elif format.lower() == 'txt':
        formatted_text = format_analysis_results(results)
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(formatted_text)
    
    else:
        raise ValueError(f"Unsupported export format: {format}")


class DataValidator:
    """Validate health data for quality and consistency"""
    
    def __init__(self):
        self.validation_rules = {
            'heart_rate': {'min': 30, 'max': 220},
            'hrv_rmssd': {'min': 5, 'max': 150},
            'hrv_sdnn': {'min': 10, 'max': 200},
            'stress_score': {'min': 0, 'max': 100},
            'energy_level': {'min': 1, 'max': 10},
            'sleep_duration': {'min': 0, 'max': 24},
            'sleep_quality': {'min': 1, 'max': 10},
            'daily_steps': {'min': 0, 'max': 50000},
            'calories_burned': {'min': 800, 'max': 8000},
            'body_temperature': {'min': 95, 'max': 106},
        }
    
    def validate_dataframe(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Validate entire dataframe"""
        
        validation_report = {
            'valid': True,
            'errors': [],
            'warnings': [],
            'statistics': {}
        }
        
        for column in df.columns:
            if column in self.validation_rules:
                column_validation = self.validate_column(df[column], column)
                
                if not column_validation['valid']:
                    validation_report['valid'] = False
                
                validation_report['errors'].extend(column_validation['errors'])
                validation_report['warnings'].extend(column_validation['warnings'])
                validation_report['statistics'][column] = column_validation['statistics']
        
        return validation_report
    
    def validate_column(self, series: pd.Series, column_name: str) -> Dict[str, Any]:
        """Validate individual column"""
        
        validation_result = {
            'valid': True,
            'errors': [],
            'warnings': [],
            'statistics': {}
        }
        
        if column_name not in self.validation_rules:
            return validation_result
        
        rules = self.validation_rules[column_name]
        
        # Check for missing values
        missing_count = series.isnull().sum()
        missing_percent = (missing_count / len(series)) * 100
        
        validation_result['statistics']['missing_count'] = missing_count
        validation_result['statistics']['missing_percent'] = missing_percent
        
        if missing_percent > 50:
            validation_result['errors'].append(f"{column_name}: >50% missing values ({missing_percent:.1f}%)")
            validation_result['valid'] = False
        elif missing_percent > 20:
            validation_result['warnings'].append(f"{column_name}: >20% missing values ({missing_percent:.1f}%)")
        
        # Check value ranges
        valid_data = series.dropna()
        if len(valid_data) > 0:
            min_val = valid_data.min()
            max_val = valid_data.max()
            
            validation_result['statistics']['min_value'] = min_val
            validation_result['statistics']['max_value'] = max_val
            
            # Check minimum bound
            if 'min' in rules and min_val < rules['min']:
                validation_result['errors'].append(
                    f"{column_name}: Values below minimum ({min_val} < {rules['min']})"
                )
                validation_result['valid'] = False
            
            # Check maximum bound
            if 'max' in rules and max_val > rules['max']:
                validation_result['errors'].append(
                    f"{column_name}: Values above maximum ({max_val} > {rules['max']})"
                )
                validation_result['valid'] = False
        
        return validation_result