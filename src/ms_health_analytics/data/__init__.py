"""
Data Loading and Preprocessing Module

Handles ingestion and preprocessing of Garmin, run, health and HRV data
for multiple sclerosis flare-up prediction analysis.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Union, Tuple
import logging
from datetime import datetime, timedelta
import json
from pathlib import Path

logger = logging.getLogger(__name__)


class DataLoader:
    """Load health data from various sources (Garmin, run trackers, HRV devices)"""
    
    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}
        self.supported_formats = ['csv', 'json', 'fit', 'tcx', 'gpx']
        
    def load_garmin_data(self, file_path: Union[str, Path]) -> pd.DataFrame:
        """Load Garmin activity and health data"""
        file_path = Path(file_path)
        
        if file_path.suffix.lower() == '.csv':
            return self._load_csv_data(file_path, 'garmin')
        elif file_path.suffix.lower() == '.fit':
            return self._load_fit_data(file_path)
        else:
            raise ValueError(f"Unsupported file format: {file_path.suffix}")
    
    def load_run_data(self, file_path: Union[str, Path]) -> pd.DataFrame:
        """Load running activity data"""
        file_path = Path(file_path)
        return self._load_csv_data(file_path, 'running')
    
    def load_hrv_data(self, file_path: Union[str, Path]) -> pd.DataFrame:
        """Load Heart Rate Variability data"""
        file_path = Path(file_path)
        return self._load_csv_data(file_path, 'hrv')
    
    def load_health_data(self, file_path: Union[str, Path]) -> pd.DataFrame:
        """Load general health metrics data"""
        file_path = Path(file_path)
        return self._load_csv_data(file_path, 'health')
    
    def _load_csv_data(self, file_path: Path, data_type: str) -> pd.DataFrame:
        """Load CSV data with appropriate parsing"""
        try:
            df = pd.read_csv(file_path)
            
            # Convert timestamp columns to datetime
            timestamp_cols = [col for col in df.columns if 'time' in col.lower() or 'date' in col.lower()]
            for col in timestamp_cols:
                df[col] = pd.to_datetime(df[col], errors='coerce')
            
            # Add data source metadata
            df['data_source'] = data_type
            df['file_source'] = str(file_path)
            
            logger.info(f"Loaded {len(df)} records from {file_path}")
            return df
            
        except Exception as e:
            logger.error(f"Error loading {file_path}: {str(e)}")
            raise
    
    def _load_fit_data(self, file_path: Path) -> pd.DataFrame:
        """Load Garmin FIT file data"""
        try:
            from fitparse import FitFile
            
            fitfile = FitFile(str(file_path))
            records = []
            
            for record in fitfile.get_messages('record'):
                record_data = {}
                for field in record:
                    record_data[field.name] = field.value
                records.append(record_data)
            
            df = pd.DataFrame(records)
            df['data_source'] = 'garmin_fit'
            df['file_source'] = str(file_path)
            
            logger.info(f"Loaded {len(df)} records from FIT file {file_path}")
            return df
            
        except ImportError:
            logger.error("fitparse library not available for FIT file parsing")
            raise
        except Exception as e:
            logger.error(f"Error loading FIT file {file_path}: {str(e)}")
            raise


class DataPreprocessor:
    """Preprocess and clean health data for analysis"""
    
    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}
        
    def preprocess_garmin_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Preprocess Garmin activity data"""
        processed_df = df.copy()
        
        # Standard preprocessing steps
        processed_df = self._handle_missing_values(processed_df)
        processed_df = self._normalize_timestamps(processed_df)
        processed_df = self._calculate_derived_metrics(processed_df, 'garmin')
        processed_df = self._remove_outliers(processed_df)
        
        return processed_df
    
    def preprocess_hrv_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Preprocess HRV data with specific HRV metrics"""
        processed_df = df.copy()
        
        # HRV-specific preprocessing
        processed_df = self._handle_missing_values(processed_df)
        processed_df = self._calculate_hrv_metrics(processed_df)
        processed_df = self._filter_hrv_quality(processed_df)
        
        return processed_df
    
    def preprocess_running_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Preprocess running activity data"""
        processed_df = df.copy()
        
        # Running-specific preprocessing
        processed_df = self._handle_missing_values(processed_df)
        processed_df = self._calculate_running_metrics(processed_df)
        processed_df = self._remove_outliers(processed_df)
        
        return processed_df
    
    def merge_data_sources(self, data_dict: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """Merge multiple data sources on timestamp"""
        if not data_dict:
            raise ValueError("No data sources provided")
        
        # Find common timestamp column
        timestamp_col = self._find_timestamp_column(list(data_dict.values())[0])
        
        merged_df = None
        for source_name, df in data_dict.items():
            df_copy = df.copy()
            df_copy[f'{source_name}_timestamp'] = df_copy[timestamp_col]
            
            if merged_df is None:
                merged_df = df_copy
            else:
                merged_df = pd.merge_asof(
                    merged_df.sort_values(timestamp_col),
                    df_copy.sort_values(timestamp_col),
                    on=timestamp_col,
                    direction='nearest',
                    suffixes=('', f'_{source_name}')
                )
        
        return merged_df
    
    def _handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Handle missing values using appropriate strategies"""
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        # Forward fill for time series data
        for col in numeric_cols:
            # Use the explicit forward/backward fill methods to avoid FutureWarning
            # Series.fillna(method=...) is deprecated; prefer .ffill()/.bfill()
            df[col] = df[col].ffill().bfill()
        
        return df
    
    def _normalize_timestamps(self, df: pd.DataFrame) -> pd.DataFrame:
        """Normalize timestamp formats"""
        timestamp_col = self._find_timestamp_column(df)
        if timestamp_col:
            df[timestamp_col] = pd.to_datetime(df[timestamp_col])
            df['hour_of_day'] = df[timestamp_col].dt.hour
            df['day_of_week'] = df[timestamp_col].dt.dayofweek
        
        return df
    
    def _calculate_derived_metrics(self, df: pd.DataFrame, data_type: str) -> pd.DataFrame:
        """Calculate derived metrics based on data type"""
        if data_type == 'garmin' and 'heart_rate' in df.columns:
            # Calculate heart rate zones
            df['hr_zone'] = pd.cut(df['heart_rate'], 
                                 bins=[0, 120, 140, 160, 180, 220],
                                 labels=['Rest', 'Light', 'Moderate', 'Vigorous', 'Maximum'])
        
        return df
    
    def _calculate_hrv_metrics(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate HRV-specific metrics"""
        # Add HRV-specific calculations if R-R intervals are available
        if 'rr_intervals' in df.columns:
            df['rmssd'] = df['rr_intervals'].rolling(window=5).apply(
                lambda x: np.sqrt(np.mean(np.diff(x) ** 2))
            )
        
        return df
    
    def _calculate_running_metrics(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate running-specific metrics"""
        if 'distance' in df.columns and 'time' in df.columns:
            df['pace'] = df['time'] / df['distance']
        
        if 'elevation' in df.columns:
            df['elevation_gain'] = df['elevation'].diff().clip(lower=0).cumsum()
        
        return df
    
    def _filter_hrv_quality(self, df: pd.DataFrame) -> pd.DataFrame:
        """Filter HRV data based on quality metrics"""
        if 'quality_score' in df.columns:
            df = df[df['quality_score'] >= 0.7]  # Keep only high quality recordings
        
        return df
    
    def _remove_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove outliers using IQR method"""
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            df = df[(df[col] >= lower_bound) & (df[col] <= upper_bound)]
        
        return df
    
    def _find_timestamp_column(self, df: pd.DataFrame) -> Optional[str]:
        """Find the main timestamp column in dataframe"""
        timestamp_candidates = [col for col in df.columns 
                              if any(keyword in col.lower() 
                                   for keyword in ['time', 'date', 'timestamp'])]
        
        if timestamp_candidates:
            return timestamp_candidates[0]
        return None