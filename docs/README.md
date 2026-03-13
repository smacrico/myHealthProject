# MS Health Analytics Documentation

## Overview

MS Health Analytics is a comprehensive Python package designed to analyze health data from multiple sources (Garmin devices, HRV monitors, running trackers) to predict multiple sclerosis (MS) flare-ups using machine learning.

## Architecture

```
ms_health_analytics/
├── data/           # Data loading and preprocessing
├── models/         # Machine learning models
├── analysis/       # Statistical analysis
├── visualizations/ # Plotting and dashboards
├── utils/          # Utilities and configuration
└── cli.py          # Command-line interface
```

## Core Components

### Data Module (`data/`)
- **DataLoader**: Handles loading data from various file formats (CSV, FIT, JSON)
- **DataPreprocessor**: Cleans, normalizes, and merges data from multiple sources

### Models Module (`models/`)
- **MSFlarePredictor**: Main class for training and using ML models
- Supports multiple algorithms: Random Forest, XGBoost, LightGBM, SVM, etc.
- Automated feature engineering for health data

### Analysis Module (`analysis/`)
- **StatisticalAnalyzer**: Comprehensive statistical analysis
- Correlation analysis, trend detection, risk factor identification
- Hypothesis testing and effect size calculations

### Visualizations Module (`visualizations/`)
- **HealthDataVisualizer**: Creates interactive dashboards and plots
- Health trends, correlation matrices, HRV analysis, activity patterns
- Both static (Matplotlib) and interactive (Plotly) visualizations

### Utils Module (`utils/`)
- Configuration management
- Data validation and quality assessment
- Sample data generation for testing
- Results export and formatting

## Data Pipeline

1. **Data Loading**: Import data from multiple sources
2. **Preprocessing**: Clean, normalize, and merge data
3. **Feature Engineering**: Create derived metrics and time-based features
4. **Statistical Analysis**: Analyze patterns and relationships
5. **Model Training**: Train ML models for flare prediction
6. **Visualization**: Create dashboards and reports
7. **Prediction**: Make predictions on new data

## Machine Learning Approach

### Feature Engineering
- Health metrics (heart rate, HRV, sleep, energy)
- Activity patterns (steps, distance, calories)
- Temporal features (time of day, day of week)
- Rolling statistics (7-day averages, trends)
- Derived metrics (heart rate zones, activity changes)

### Target Variable Creation
Flare risk is determined by multiple factors:
- Low energy levels (< 3/10)
- Poor sleep quality (< 6/10)
- Elevated stress scores (> 60/100)
- Reduced HRV (< 20th percentile)
- Decreased activity levels (< 70% of baseline)

### Model Selection
Multiple algorithms are trained and compared:
- **Random Forest**: Good baseline, feature importance
- **XGBoost**: High performance, handles missing data
- **LightGBM**: Fast training, good for large datasets
- **Logistic Regression**: Interpretable, fast
- **SVM**: Good for non-linear patterns

### Evaluation Metrics
- Cross-validation accuracy
- AUC-ROC score
- Precision, recall, F1-score
- Feature importance analysis

## Configuration

The system uses YAML configuration files for customization:

```yaml
flare_prediction:
  risk_thresholds:
    energy_level: 3
    sleep_quality: 6
    stress_score: 60
    
model_training:
  test_size: 0.2
  cross_validation_folds: 5
  
visualization:
  figure_size: [12, 8]
  color_palette: 'viridis'
```

## CLI Usage

### Complete Pipeline
```bash
ms-analytics full-pipeline --input-dir data/raw --output-dir results
```

### Individual Steps
```bash
# Load and preprocess data
ms-analytics load-data --garmin-data garmin.csv --hrv-data hrv.csv --output processed.csv
ms-analytics load-data --garmin-data '.\data\raw\garmin.csv' --hrv-data '.\data\raw\hrv.csv' --output '.\results\processed.csv'

# Statistical analysis
ms-analytics analyze --data processed.csv --flare-column flare_risk

# Train models
ms-analytics train --data processed.csv --models random_forest xgboost

# Create visualizations
ms-analytics visualize --data processed.csv --dashboard --correlations
```

## API Usage

### Basic Analysis
```python
from ms_health_analytics import DataLoader, MSFlarePredictor, HealthDataVisualizer

# Load data
loader = DataLoader()
data = loader.load_garmin_data('data.csv')

# Train model
predictor = MSFlarePredictor()
X, features = predictor.prepare_features(data)
y = predictor.create_target_variable(data, {'energy_threshold': 3})
results = predictor.train_models(X, y)

# Create visualizations
visualizer = HealthDataVisualizer()
dashboard = visualizer.create_health_dashboard(data)
```

## Data Requirements

### Minimum Required Fields
- **Timestamp**: Date and time of measurements
- **Heart Rate**: Beats per minute
- **Activity**: Steps, distance, or activity minutes
- **Sleep**: Duration or quality metrics

### Recommended Additional Fields
- HRV metrics (RMSSD, SDNN)
- Stress scores
- Energy/fatigue levels
- Sleep quality ratings
- Body temperature
- Blood pressure

### Data Quality Standards
- At least 30 days of data for meaningful analysis
- Maximum 50% missing values per variable
- Consistent timestamp formats
- Realistic value ranges (validated automatically)

## Performance Considerations

### Data Volume
- Designed for 1000s to 100,000s of observations
- Memory-efficient processing with chunking
- Scalable to multiple years of data

### Model Training
- Cross-validation ensures robust performance
- Automated hyperparameter selection
- Support for incremental learning

### Visualization
- Interactive plots for exploration
- Static plots for reports
- Configurable detail levels

## Limitations and Considerations

### Medical Disclaimer
- For research and educational purposes only
- Not intended for clinical diagnosis
- Always consult healthcare professionals

### Data Privacy
- All processing is local (no cloud uploads)
- No personal data is transmitted
- Secure handling of health information

### Model Accuracy
- Predictions are probabilistic, not definitive
- Performance depends on data quality
- Regular model retraining recommended

## Future Enhancements

- Real-time data streaming
- Mobile app integration
- Advanced deep learning models
- Personalized model adaptation
- Clinical validation studies
