# MS Health Analytics

A comprehensive Python package for analyzing Garmin, run, health and HRV data to create visualizations, statistics and deploy machine learning models to predict multiple sclerosis (MS) flare-ups.

## Features

- **Multi-source Data Integration**: Load and process data from Garmin devices, running trackers, HRV monitors, and general health metrics
- **Advanced Analytics**: Comprehensive statistical analysis including correlation analysis, trend detection, and risk factor identification
- **Machine Learning Models**: Multiple ML algorithms (Random Forest, XGBoost, LightGBM, etc.) for predicting MS flare-ups
- **Interactive Visualizations**: Rich dashboards and plots using Plotly and Matplotlib
- **CLI Interface**: Easy-to-use command-line tools for complete analysis pipelines
- **Data Quality Validation**: Built-in data validation and quality assessment tools

## Installation

```bash
# Clone the repository
git clone https://github.com/20230131439_EYGS/myHealthProject.git
cd myHealthProject

# Install dependencies
pip install -r requirements.txt

# Install the package
pip install -e .
```

## Quick Start

### 1. Generate Sample Data
```bash
ms-analytics generate-sample-data --samples 1000 --days 365 --include-flares
```

### 2. Run Complete Analysis Pipeline
```bash
ms-analytics full-pipeline --input-dir data/raw --output-dir results
```

### 3. Train ML Models
```bash
ms-analytics train --data processed_data.csv --models random_forest xgboost
```

### 4. Create Visualizations
```bash
ms-analytics visualize --data processed_data.csv --dashboard --correlations --hrv-analysis
```
ν
## Usage Examples

### Loading and Preprocessing Data
```python
from ms_health_analytics import DataLoader, DataPreprocessor

# Load data from multiple sources
loader = DataLoader()
garmin_data = loader.load_garmin_data('garmin_activities.csv')
hrv_data = loader.load_hrv_data('hrv_measurements.csv')

# Preprocess data
preprocessor = DataPreprocessor()
processed_garmin = preprocessor.preprocess_garmin_data(garmin_data)
processed_hrv = preprocessor.preprocess_hrv_data(hrv_data)

# Merge data sources
merged_data = preprocessor.merge_data_sources({
    'garmin': processed_garmin,
    'hrv': processed_hrv
})
```

### Training ML Models
```python
from ms_health_analytics import MSFlarePredictor

# Initialize predictor
predictor = MSFlarePredictor()

# Prepare features and target
X, feature_names = predictor.prepare_features(data)
y = predictor.create_target_variable(data, {
    'energy_threshold': 3,
    'sleep_threshold': 6
})

# Train models
results = predictor.train_models(X, y)

# Make predictions
predictions, probabilities = predictor.predict_flare_risk(X, 'random_forest')
```

### Creating Visualizations
```python
from ms_health_analytics import HealthDataVisualizer

# Initialize visualizer
visualizer = HealthDataVisualizer()

# Create health dashboard
dashboard = visualizer.create_health_dashboard(data)

# Plot correlations
correlation_fig = visualizer.plot_correlation_matrix(data)

# HRV analysis
hrv_fig = visualizer.plot_hrv_trends(data)
```

### Statistical Analysis
```python
from ms_health_analytics import StatisticalAnalyzer

# Initialize analyzer
analyzer = StatisticalAnalyzer()

# Generate comprehensive report
results = analyzer.generate_statistical_report(data, flare_column='flare_risk')

# Analyze risk factors
risk_analysis = analyzer.flare_risk_analysis(data, 'flare_risk')
```

## Data Sources Supported

- **Garmin Data**: Activity files (.fit, .csv), health metrics, heart rate data
- **HRV Data**: Heart rate variability measurements from various devices
- **Running Data**: GPS tracks, pace, distance, elevation data
- **Health Metrics**: Sleep data, stress levels, energy ratings, body metrics

## Machine Learning Models

- Random Forest Classifier
- Gradient Boosting Classifier  
- XGBoost Classifier
- LightGBM Classifier
- Logistic Regression
- Support Vector Machine (SVM)

## Key Metrics for MS Flare Prediction

- Heart Rate Variability (HRV) metrics (RMSSD, SDNN)
- Activity levels and patterns
- Sleep quality and duration
- Stress indicators
- Energy and fatigue levels
- Heart rate patterns
- Temperature and other physiological markers

## Configuration

The package uses YAML configuration files for customizing analysis parameters:

```yaml
# config/default_config.yaml
flare_prediction:
  risk_thresholds:
    energy_level: 3
    sleep_quality: 6
    stress_score: 60
    
model_training:
  test_size: 0.2
  cross_validation_folds: 5
```

## CLI Commands

| Command | Description |
|---------|-------------|
| `load-data` | Load and preprocess data from multiple sources |
| `analyze` | Perform statistical analysis |
| `train` | Train machine learning models |
| `predict` | Make predictions with trained models |
| `visualize` | Create visualizations and dashboards |
| `generate-sample-data` | Generate sample data for testing |
| `full-pipeline` | Run complete analysis pipeline |

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add some amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Disclaimer

This software is for research and educational purposes only. It is not intended for clinical diagnosis or treatment decisions. Always consult with healthcare professionals for medical advice.

## Data samples

Example and synthetic datasets for demos and experiments live in `data/raw/`.
See `data/raw/README.md` for file descriptions, generation and verification instructions.
