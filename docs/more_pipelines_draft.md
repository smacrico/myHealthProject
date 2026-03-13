Pipelines in the Repository
1. Full Analysis Pipeline (Main End-to-End Pipeline)
Location: cli.py - full_pipeline command

Flow:


Data Loading → Preprocessing → Statistical Analysis → ML Training → Visualization
Steps:

Load & Preprocess Data - Discovers CSV files (Garmin, HRV, Running, Health) and loads them via DataLoader
Merge Data Sources - Combines multiple data sources via DataPreprocessor.merge_data_sources()
Statistical Analysis - Runs comprehensive analysis via StatisticalAnalyzer.generate_statistical_report()
Train ML Models - Trains models via MSFlarePredictor.train_models()
Create Visualizations - Generates charts via HealthDataVisualizer.create_report_visualizations()
Outputs: Processed data CSV, analysis JSON/TXT, trained models, visualizations

2. Data Loading & Preprocessing Pipeline
Location: __init__.py

Components:

DataLoader: Loads CSV/FIT/TCX/GPX files from multiple sources

load_garmin_data()
load_hrv_data()
load_run_data()
load_health_data()
DataPreprocessor: Cleans and transforms data

preprocess_garmin_data() → Handle missing values → Normalize timestamps → Calculate derived metrics → Remove outliers
preprocess_hrv_data() → Handle missing values → Calculate HRV metrics → Filter quality
preprocess_running_data() → Handle missing values → Calculate running metrics → Remove outliers
merge_data_sources() → Merge multiple dataframes on timestamp
Flow per data type:


Raw CSV/FIT → Load → Handle Missing Values → Normalize Timestamps → Calculate Derived Metrics → Remove Outliers → Merged DataFrame
3. Machine Learning Training Pipeline
Location: models.py - MSFlarePredictor

Flow:


Raw DataFrame → prepare_features() → create_target_variable() → train_models() → save_models()
Steps:

Feature Preparation: Drop non-feature columns, select numeric, impute missing
Target Creation: Generate binary flare risk from thresholds or existing column
Model Training:
Create sklearn Pipeline (StandardScaler → Classifier)
Cross-validation (ROC-AUC scoring)
Fit models (RandomForest, XGBoost if available)
Model Persistence: Save models via joblib
Supported Models: RandomForest (default), XGBoost (optional)

4. Statistical Analysis Pipeline
Location: __init__.py - StatisticalAnalyzer

Flow:


DataFrame → descriptive_statistics() → correlation_analysis() → trend_analysis() → flare_risk_analysis() → feature_selection_analysis() → generate_statistical_report()
Sub-pipelines (as detailed in the diagram):

Descriptive stats → Basic stats + Distribution stats + Normality tests
Correlation → Pearson + Spearman + p-values + significance flags
Trend → Mann-Kendall + Seasonal decomposition + Autocorrelation
Flare risk → Mann-Whitney U / t-test (numeric) + Chi-square (categorical)
Feature selection → ANOVA F-test + Mutual information
5. Visualization Pipeline
Location: visualizations.py - HealthDataVisualizer

Flow:


DataFrame → create_health_dashboard() / plot_correlation_matrix() / plot_hrv_trends() / plot_activity_patterns() → HTML/PNG files
Outputs: Interactive Plotly HTML files or static images

6. CLI Command Pipelines
Location: cli.py

Individual command pipelines accessible via CLI:

load_data: Load → Validate → Merge → Save CSV
analyze: Load CSV → Statistical analysis → Export results
train: Load CSV → Prepare features → Train models → Save models
predict: Load models + data → Predict → Save predictions
visualize: Load CSV → Create visualizations → Save files
generate_sample_data: Generate synthetic data → Save CSV
full_pipeline: Complete end-to-end (all steps combined)
7. CI/CD Pipeline
Location: ci.yml

Flow:


GitHub Push/PR → Checkout → Setup Python (3.9, 3.10) → Install dependencies → Install package → Run pytest
Purpose: Automated testing on every push/PR to main branch

8. Test Workflow Pipeline
Location: test_ms_health_analytics.py

Test pipelines covering:

Data loading workflow
Preprocessing workflow
Model training workflow
Statistical analysis workflow
Visualization workflow
Complete analysis workflow (integration test)
Summary of Pipeline Types
Pipeline	Entry Point	Purpose
Full Analysis	CLI full-pipeline	End-to-end data → insights
Data Loading	DataLoader + DataPreprocessor	Raw data → clean DataFrame
ML Training	MSFlarePredictor.train_models()	Features → trained models
Statistical	StatisticalAnalyzer.generate_statistical_report()	Data → statistical insights
Visualization	HealthDataVisualizer methods	Data → charts/dashboards
CLI Commands	Individual CLI commands	Modular pipeline steps
CI/CD	GitHub Actions	Code → tested & validated
Testing	pytest suite	Code → test coverage
Each pipeline can be run independently or as part of the full analysis pipeline!