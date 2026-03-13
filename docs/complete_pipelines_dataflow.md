# Complete Pipelines Data Flow Diagram
## MS Health Analytics - All Pipeline Architectures

---

## 1. Full Analysis Pipeline (End-to-End)

### Overview
The main orchestration pipeline that combines all sub-pipelines into a complete analysis workflow.

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    FULL ANALYSIS PIPELINE                               │
│                   (cli.py - full_pipeline command)                      │
└─────────────────────────────────────────────────────────────────────────┘
                                  │
                                  ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  STEP 1: DATA LOADING & PREPROCESSING                                  │
├─────────────────────────────────────────────────────────────────────────┤
│  Input Directory (*.csv files)                                         │
│    │                                                                    │
│    ├──► garmin*.csv ──► DataLoader.load_garmin_data()                 │
│    │                    └──► DataPreprocessor.preprocess_garmin_data() │
│    │                                                                    │
│    ├──► hrv*.csv ──────► DataLoader.load_hrv_data()                   │
│    │                    └──► DataPreprocessor.preprocess_hrv_data()    │
│    │                                                                    │
│    ├──► run*.csv ──────► DataLoader.load_run_data()                   │
│    │                    └──► DataPreprocessor.preprocess_running_data()│
│    │                                                                    │
│    └──► health*.csv ───► DataLoader.load_health_data()                │
│                                                                         │
│    All sources ──► DataPreprocessor.merge_data_sources()              │
│                    └──► merged_data (DataFrame)                        │
│                         └──► SAVE: processed_data.csv                  │
└────────────────┬────────────────────────────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  STEP 2: STATISTICAL ANALYSIS                                          │
├─────────────────────────────────────────────────────────────────────────┤
│  merged_data (DataFrame)                                               │
│         │                                                               │
│         ▼                                                               │
│  StatisticalAnalyzer.generate_statistical_report()                     │
│         │                                                               │
│         ├──► descriptive_statistics()                                  │
│         ├──► correlation_analysis()                                    │
│         ├──► trend_analysis()                                          │
│         ├──► flare_risk_analysis()                                     │
│         └──► feature_selection_analysis()                              │
│                │                                                        │
│                └──► analysis_results (Dict)                            │
│                     ├──► SAVE: analysis_results.json                   │
│                     └──► SAVE: analysis_summary.txt                    │
└────────────────┬────────────────────────────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  STEP 3: MACHINE LEARNING MODEL TRAINING                               │
├─────────────────────────────────────────────────────────────────────────┤
│  merged_data (DataFrame)                                               │
│         │                                                               │
│         ▼                                                               │
│  MSFlarePredictor.prepare_features()                                   │
│         │                                                               │
│         ├──► X (feature matrix)                                        │
│         └──► feature_names (list)                                      │
│                                                                         │
│  MSFlarePredictor.create_target_variable()                             │
│         │                                                               │
│         └──► y (target vector)                                         │
│                                                                         │
│  MSFlarePredictor.train_models(X, y)                                   │
│         │                                                               │
│         ├──► Train: RandomForest                                       │
│         ├──► Train: XGBoost (if available)                             │
│         │                                                               │
│         └──► training_results (Dict)                                   │
│              ├──► SAVE: models/*.joblib                                │
│              └──► SAVE: training_results.json                          │
└────────────────┬────────────────────────────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  STEP 4: VISUALIZATION GENERATION                                      │
├─────────────────────────────────────────────────────────────────────────┤
│  merged_data + training_results                                        │
│         │                                                               │
│         ▼                                                               │
│  HealthDataVisualizer.create_report_visualizations()                   │
│         │                                                               │
│         ├──► create_health_dashboard() → health_dashboard.html         │
│         ├──► plot_correlation_matrix() → correlation_matrix.html       │
│         ├──► plot_hrv_trends() → hrv_analysis.html                     │
│         └──► plot_activity_patterns() → activity_patterns.html         │
│                │                                                        │
│                └──► SAVE: visualizations/*.html                        │
└─────────────────────────────────────────────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  PIPELINE OUTPUT SUMMARY                                               │
├─────────────────────────────────────────────────────────────────────────┤
│  output_dir/                                                           │
│    ├── processed_data.csv                                              │
│    ├── analysis_results.json                                           │
│    ├── analysis_summary.txt                                            │
│    ├── training_results.json                                           │
│    ├── models/                                                         │
│    │   ├── random_forest.joblib                                        │
│    │   └── xgboost.joblib                                              │
│    └── visualizations/                                                 │
│        ├── health_dashboard.html                                       │
│        ├── correlation_matrix.html                                     │
│        ├── hrv_analysis.html                                           │
│        └── activity_patterns.html                                      │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Data Loading & Preprocessing Pipeline

### Architecture
```
┌─────────────────────────────────────────────────────────────────────────┐
│               DATA LOADING & PREPROCESSING PIPELINE                     │
│                    (data/__init__.py)                                   │
└─────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────┐
│  RAW DATA SOURCES                                                       │
├─────────────────────────────────────────────────────────────────────────┤
│  • Garmin CSV/FIT files    • Running Activity CSV                      │
│  • HRV Data CSV            • General Health CSV                        │
└────────────────┬────────────────────────────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  DATA LOADER (Ingestion Layer)                                         │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  ┌───────────────────────────────────────────────────────────┐        │
│  │ load_garmin_data(file_path)                               │        │
│  │   │                                                         │        │
│  │   ├──► .csv → _load_csv_data()                            │        │
│  │   │          └──► Parse timestamps                         │        │
│  │   │          └──► Add metadata: data_source='garmin'       │        │
│  │   │                                                         │        │
│  │   └──► .fit → _load_fit_data()                            │        │
│  │              └──► Parse FIT records (fitparse)             │        │
│  │              └──► Add metadata: data_source='garmin_fit'   │        │
│  └───────────────────────────────────────────────────────────┘        │
│                                                                         │
│  ┌───────────────────────────────────────────────────────────┐        │
│  │ load_hrv_data(file_path)                                  │        │
│  │   └──► _load_csv_data() → data_source='hrv'              │        │
│  └───────────────────────────────────────────────────────────┘        │
│                                                                         │
│  ┌───────────────────────────────────────────────────────────┐        │
│  │ load_run_data(file_path)                                  │        │
│  │   └──► _load_csv_data() → data_source='running'          │        │
│  └───────────────────────────────────────────────────────────┘        │
│                                                                         │
│  ┌───────────────────────────────────────────────────────────┐        │
│  │ load_health_data(file_path)                               │        │
│  │   └──► _load_csv_data() → data_source='health'           │        │
│  └───────────────────────────────────────────────────────────┘        │
│                                                                         │
│  Output: Raw DataFrames with metadata                                  │
└────────────────┬────────────────────────────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  DATA PREPROCESSOR (Transformation Layer)                              │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  ┌─────────────────────────────────────────────────────────────┐      │
│  │ preprocess_garmin_data(df)                                  │      │
│  │   │                                                          │      │
│  │   ├──► _handle_missing_values()                            │      │
│  │   │     └──► Forward fill → Backward fill                   │      │
│  │   │                                                          │      │
│  │   ├──► _normalize_timestamps()                             │      │
│  │   │     ├──► Convert to datetime                            │      │
│  │   │     ├──► Extract: hour_of_day                          │      │
│  │   │     └──► Extract: day_of_week                          │      │
│  │   │                                                          │      │
│  │   ├──► _calculate_derived_metrics()                        │      │
│  │   │     └──► Calculate heart rate zones                     │      │
│  │   │                                                          │      │
│  │   └──► _remove_outliers()                                  │      │
│  │         └──► IQR method (Q1 - 1.5*IQR, Q3 + 1.5*IQR)      │      │
│  └─────────────────────────────────────────────────────────────┘      │
│                                                                         │
│  ┌─────────────────────────────────────────────────────────────┐      │
│  │ preprocess_hrv_data(df)                                     │      │
│  │   │                                                          │      │
│  │   ├──► _handle_missing_values()                            │      │
│  │   │                                                          │      │
│  │   ├──► _calculate_hrv_metrics()                            │      │
│  │   │     └──► Calculate RMSSD from R-R intervals             │      │
│  │   │          (rolling window, root mean square)             │      │
│  │   │                                                          │      │
│  │   └──► _filter_hrv_quality()                               │      │
│  │         └──► Keep only quality_score >= 0.7                 │      │
│  └─────────────────────────────────────────────────────────────┘      │
│                                                                         │
│  ┌─────────────────────────────────────────────────────────────┐      │
│  │ preprocess_running_data(df)                                 │      │
│  │   │                                                          │      │
│  │   ├──► _handle_missing_values()                            │      │
│  │   │                                                          │      │
│  │   ├──► _calculate_running_metrics()                        │      │
│  │   │     ├──► pace = time / distance                         │      │
│  │   │     └──► elevation_gain (cumulative positive diff)      │      │
│  │   │                                                          │      │
│  │   └──► _remove_outliers()                                  │      │
│  └─────────────────────────────────────────────────────────────┘      │
│                                                                         │
│  Output: Clean, preprocessed DataFrames                                │
└────────────────┬────────────────────────────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  DATA MERGER                                                            │
├─────────────────────────────────────────────────────────────────────────┤
│  merge_data_sources(data_dict)                                         │
│    │                                                                    │
│    ├──► Find common timestamp column                                  │
│    ├──► Sort all DataFrames by timestamp                              │
│    ├──► pd.merge_asof() - nearest timestamp matching                  │
│    │    (handles different sampling rates)                             │
│    │                                                                    │
│    └──► Output: Unified DataFrame                                     │
│         • All sources merged on timestamp                              │
│         • Columns suffixed by source name                              │
│         • Ready for analysis                                           │
└─────────────────────────────────────────────────────────────────────────┘
```

### Preprocessing Methods Detail
```
_handle_missing_values(df)
    └──► Numeric columns → ffill() → bfill()

_normalize_timestamps(df)
    ├──► Convert to datetime
    ├──► Extract hour_of_day (0-23)
    └──► Extract day_of_week (0-6)

_calculate_derived_metrics(df, data_type)
    └──► Garmin: Heart rate zones (Rest/Light/Moderate/Vigorous/Maximum)

_calculate_hrv_metrics(df)
    └──► RMSSD = sqrt(mean(diff(rr_intervals)^2)) over rolling window

_calculate_running_metrics(df)
    ├──► Pace = time / distance
    └──► Elevation gain = cumsum(positive elevation diffs)

_remove_outliers(df)
    └──► IQR method for each numeric column
         • Lower bound = Q1 - 1.5 * IQR
         • Upper bound = Q3 + 1.5 * IQR
         • Filter rows within bounds
```

---

## 3. Machine Learning Training Pipeline

### Architecture
```
┌─────────────────────────────────────────────────────────────────────────┐
│            MACHINE LEARNING TRAINING PIPELINE                           │
│                  (models.py - MSFlarePredictor)                         │
└─────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────┐
│  INPUT: Merged Health DataFrame                                        │
└────────────────┬────────────────────────────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  STEP 1: FEATURE PREPARATION                                           │
├─────────────────────────────────────────────────────────────────────────┤
│  prepare_features(df)                                                   │
│    │                                                                    │
│    ├──► Drop non-feature columns                                      │
│    │    • 'timestamp' (temporal index, not a feature)                  │
│    │    • 'flare_risk' (target variable)                              │
│    │                                                                    │
│    ├──► Select numeric columns only                                   │
│    │    • select_dtypes(include=[np.number])                          │
│    │                                                                    │
│    ├──► Handle missing values                                         │
│    │    • fillna(column.mean()) for each column                       │
│    │                                                                    │
│    └──► Output:                                                        │
│         • X: Feature matrix (DataFrame)                                │
│         • feature_names: List of feature column names                  │
└────────────────┬────────────────────────────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  STEP 2: TARGET VARIABLE CREATION                                      │
├─────────────────────────────────────────────────────────────────────────┤
│  create_target_variable(df, params)                                    │
│    │                                                                    │
│    ├──► If 'flare_risk' exists in df:                                 │
│    │    └──► Use existing column (as int)                             │
│    │                                                                    │
│    └──► Otherwise, create synthetic target:                           │
│         │                                                               │
│         ├──► Initialize score = 0                                     │
│         │                                                               │
│         ├──► Add risk factors:                                        │
│         │    • stress_score > threshold → +1                          │
│         │    • energy_level < threshold → +1                          │
│         │    • sleep_quality < threshold → +1                         │
│         │    • hrv_rmssd < threshold → +1                             │
│         │                                                               │
│         ├──► Add random noise (controlled by random_state)            │
│         │    • ~5% random flare probability                           │
│         │                                                               │
│         └──► Output: y = (score > 0).astype(int)                      │
│              • Binary target: 0 = no flare, 1 = flare risk            │
└────────────────┬────────────────────────────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  STEP 3: MODEL TRAINING                                                │
├─────────────────────────────────────────────────────────────────────────┤
│  train_models(X, y, model_list)                                        │
│    │                                                                    │
│    ├──► Default model_list: ['random_forest', 'xgboost']             │
│    │                                                                    │
│    └──► For each model in model_list:                                 │
│         │                                                               │
│         ├──► _train_single(X, y, model_name)                          │
│         │    │                                                         │
│         │    ├──► Build sklearn Pipeline:                             │
│         │    │    ┌────────────────────────────────────┐             │
│         │    │    │ 1. StandardScaler                  │             │
│         │    │    │    • Normalize features (μ=0, σ=1) │             │
│         │    │    │                                     │             │
│         │    │    │ 2. Classifier                      │             │
│         │    │    │    • RandomForestClassifier  OR    │             │
│         │    │    │    • XGBClassifier                 │             │
│         │    │    └────────────────────────────────────┘             │
│         │    │                                                         │
│         │    ├──► Cross-Validation:                                   │
│         │    │    • cross_val_score(cv=3, scoring='roc_auc')         │
│         │    │    • Calculate mean & std of CV scores                │
│         │    │                                                         │
│         │    ├──► Final Training:                                     │
│         │    │    • clf.fit(X, y) on full dataset                    │
│         │    │                                                         │
│         │    └──► Store in self.models[model_name]                   │
│         │                                                               │
│         └──► Return training results:                                 │
│              {                                                         │
│                'model_name': {                                         │
│                  'cv_mean': float,  # Mean CV ROC-AUC                │
│                  'cv_std': float,   # Std CV ROC-AUC                 │
│                  'test_auc': float  # Test set AUC                   │
│                }                                                       │
│              }                                                         │
└────────────────┬────────────────────────────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  STEP 4: MODEL PERSISTENCE                                             │
├─────────────────────────────────────────────────────────────────────────┤
│  save_models(output_dir)                                               │
│    │                                                                    │
│    └──► For each trained model:                                       │
│         • joblib.dump(model, f'{output_dir}/{model_name}.joblib')    │
│                                                                         │
│  Output Files:                                                         │
│    • random_forest.joblib                                              │
│    • xgboost.joblib                                                    │
└─────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────┐
│  STEP 5: PREDICTION (Optional)                                         │
├─────────────────────────────────────────────────────────────────────────┤
│  predict_flare_risk(X, model_name)                                     │
│    │                                                                    │
│    ├──► Load model: self.models[model_name]                           │
│    │                                                                    │
│    ├──► predictions = model.predict(X)                                │
│    │    • Binary: 0 or 1                                              │
│    │                                                                    │
│    ├──► probabilities = model.predict_proba(X)[:, 1]                  │
│    │    • Probability of flare risk (0.0 to 1.0)                      │
│    │                                                                    │
│    └──► Return: (predictions, probabilities)                          │
└─────────────────────────────────────────────────────────────────────────┘
```

### Pipeline Configuration
```python
config = {
    'random_state': 42,           # Reproducibility
    'cv_folds': 3,                # Cross-validation folds
    'rf_params': {                # RandomForest hyperparameters
        'n_estimators': 100,
        'max_depth': 10,
        # ... additional params
    }
}
```

---

## 4. CLI Command Pipelines

### Individual Command Flows

```
┌─────────────────────────────────────────────────────────────────────────┐
│                      CLI COMMAND PIPELINES                              │
│                        (cli.py - commands)                              │
└─────────────────────────────────────────────────────────────────────────┘

┌───────────────────────────────────────────────────────────────────────┐
│ 1. load_data command                                                  │
├───────────────────────────────────────────────────────────────────────┤
│                                                                       │
│  CLI: ms-analytics load-data \                                       │
│        --garmin-data data.csv \                                      │
│        --hrv-data hrv.csv \                                          │
│        --validate \                                                  │
│        --output processed.csv                                        │
│                                                                       │
│  Flow:                                                                │
│    ├──► Load each data source (DataLoader)                          │
│    ├──► Preprocess each source (DataPreprocessor)                   │
│    ├──► Merge sources (merge_data_sources)                          │
│    ├──► Optional: Validate (DataValidator)                          │
│    └──► Save: processed.csv                                         │
└───────────────────────────────────────────────────────────────────────┘

┌───────────────────────────────────────────────────────────────────────┐
│ 2. analyze command                                                    │
├───────────────────────────────────────────────────────────────────────┤
│                                                                       │
│  CLI: ms-analytics analyze \                                         │
│        --data processed.csv \                                        │
│        --flare-column flare_risk \                                   │
│        --output results.json \                                       │
│        --format json                                                 │
│                                                                       │
│  Flow:                                                                │
│    ├──► Load CSV data                                               │
│    ├──► StatisticalAnalyzer.generate_statistical_report()           │
│    ├──► Export results (json/yaml/txt)                              │
│    └──► Print summary                                               │
└───────────────────────────────────────────────────────────────────────┘

┌───────────────────────────────────────────────────────────────────────┐
│ 3. train command                                                      │
├───────────────────────────────────────────────────────────────────────┤
│                                                                       │
│  CLI: ms-analytics train \                                           │
│        --data processed.csv \                                        │
│        --models random_forest xgboost \                              │
│        --output-dir models/                                          │
│                                                                       │
│  Flow:                                                                │
│    ├──► Load CSV data                                               │
│    ├──► MSFlarePredictor.prepare_features()                         │
│    ├──► Create/extract target variable                              │
│    ├──► MSFlarePredictor.train_models()                             │
│    ├──► Save models (joblib)                                        │
│    └──► Save training_results.json                                  │
└───────────────────────────────────────────────────────────────────────┘

┌───────────────────────────────────────────────────────────────────────┐
│ 4. predict command                                                    │
├───────────────────────────────────────────────────────────────────────┤
│                                                                       │
│  CLI: ms-analytics predict \                                         │
│        --data new_data.csv \                                         │
│        --models-dir models/ \                                        │
│        --model-name random_forest \                                  │
│        --output predictions.csv                                      │
│                                                                       │
│  Flow:                                                                │
│    ├──► Load trained models (joblib)                                │
│    ├──► Load new data                                               │
│    ├──► Prepare features                                            │
│    ├──► Predict flare risk                                          │
│    ├──► Add predictions + probabilities to DataFrame                │
│    └──► Save: predictions.csv                                       │
└───────────────────────────────────────────────────────────────────────┘

┌───────────────────────────────────────────────────────────────────────┐
│ 5. visualize command                                                  │
├───────────────────────────────────────────────────────────────────────┤
│                                                                       │
│  CLI: ms-analytics visualize \                                       │
│        --data processed.csv \                                        │
│        --dashboard \                                                 │
│        --correlations \                                              │
│        --hrv-analysis \                                              │
│        --output-dir viz/                                             │
│                                                                       │
│  Flow:                                                                │
│    ├──► Load CSV data                                               │
│    ├──► Convert timestamp to datetime index                         │
│    ├──► Create requested visualizations:                            │
│    │    ├──► --dashboard → health_dashboard.html                    │
│    │    ├──► --correlations → correlation_matrix.html               │
│    │    ├──► --hrv-analysis → hrv_analysis.html                     │
│    │    └──► --activity-patterns → activity_patterns.html           │
│    └──► Save all to output directory                                │
└───────────────────────────────────────────────────────────────────────┘

┌───────────────────────────────────────────────────────────────────────┐
│ 6. generate_sample_data command                                       │
├───────────────────────────────────────────────────────────────────────┤
│                                                                       │
│  CLI: ms-analytics generate-sample-data \                            │
│        --samples 1000 \                                              │
│        --days 365 \                                                  │
│        --include-flares \                                            │
│        --output sample.csv                                           │
│                                                                       │
│  Flow:                                                                │
│    ├──► create_sample_data(samples, days, include_flares)           │
│    │    • Generate synthetic health metrics                         │
│    │    • Realistic distributions                                   │
│    │    • Optional flare indicators                                 │
│    └──► Save: sample.csv                                            │
└───────────────────────────────────────────────────────────────────────┘
```

---

## 5. CI/CD Pipeline

### GitHub Actions Workflow

```
┌─────────────────────────────────────────────────────────────────────────┐
│                      CI/CD PIPELINE                                     │
│                  (.github/workflows/ci.yml)                             │
└─────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────┐
│  TRIGGER EVENTS                                                         │
├─────────────────────────────────────────────────────────────────────────┤
│  • Push to 'main' branch                                               │
│  • Pull Request to 'main' branch                                       │
└────────────────┬────────────────────────────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  JOB: test                                                              │
│  Strategy: Matrix Build                                                │
│    • Python 3.9                                                         │
│    • Python 3.10                                                        │
│  OS: ubuntu-latest                                                      │
└─────────────────────────────────────────────────────────────────────────┘
                 │
                 ├──────────────┬──────────────┬──────────────┬───────────
                 ▼              ▼              ▼              ▼
┌──────────────────┐ ┌───────────────┐ ┌──────────────┐ ┌────────────────┐
│ STEP 1:          │ │ STEP 2:       │ │ STEP 3:      │ │ STEP 4:        │
│ Checkout Code    │ │ Setup Python  │ │ Install Deps │ │ Run Tests      │
├──────────────────┤ ├───────────────┤ ├──────────────┤ ├────────────────┤
│                  │ │               │ │              │ │                │
│ actions/         │ │ actions/      │ │ pip install  │ │ pytest         │
│ checkout@v4      │ │ setup-python  │ │   --upgrade  │ │                │
│                  │ │   @v4         │ │   pip        │ │ Runs all tests │
│ Fetches repo     │ │               │ │              │ │ in tests/      │
│ with full        │ │ Install:      │ │ Install:     │ │                │
│ history          │ │ • Python 3.9  │ │ • requirements│ │ Exit code 0:  │
│                  │ │   or          │ │   .txt       │ │   ✓ Pass       │
│                  │ │ • Python 3.10 │ │ • tests/     │ │ Exit code ≠0:  │
│                  │ │               │ │   requirements│ │   ✗ Fail       │
│                  │ │               │ │   .txt       │ │                │
│                  │ │               │ │ • pip install│ │                │
│                  │ │               │ │   -e .       │ │                │
│                  │ │               │ │ • pytest     │ │                │
└──────────────────┘ └───────────────┘ └──────────────┘ └────────────────┘
                 │              │              │              │
                 └──────────────┴──────────────┴──────────────┘
                                 │
                                 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  RESULTS                                                                │
├─────────────────────────────────────────────────────────────────────────┤
│  • All tests pass → ✓ Build successful                                │
│  • Any test fails → ✗ Build failed                                    │
│  • GitHub status check updated                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

### Test Coverage
```
pytest discovers and runs:
  • tests/test_ms_health_analytics.py
    ├── TestDataLoader
    ├── TestDataPreprocessor
    ├── TestMSFlarePredictor
    ├── TestStatisticalAnalyzer
    ├── TestHealthDataVisualizer
    └── TestCompleteWorkflows
  
  • tests/test_deprecation_guard.py
    └── Checks for FutureWarnings/DeprecationWarnings
  
  • tests/test_generated_data_ci.py
    └── Validates synthetic data generation
```

---

## 6. Testing Pipeline

### Test Workflow Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                      TESTING PIPELINE                                   │
│              (tests/test_ms_health_analytics.py)                        │
└─────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────┐
│  TEST EXECUTION: pytest                                                 │
└─────────────────────────────────────────────────────────────────────────┘
                 │
                 ├──────────┬──────────┬──────────┬──────────┬────────────
                 ▼          ▼          ▼          ▼          ▼
┌──────────────────────────────────────────────────────────────────────────┐
│ Unit Tests                                                               │
├──────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│  TestDataLoader                                                          │
│    ├── test_load_csv_data()                                            │
│    │   └── Create sample → Load → Verify structure                     │
│    └── test_load_nonexistent_file()                                    │
│        └── Expect FileNotFoundError                                    │
│                                                                          │
│  TestDataPreprocessor                                                    │
│    ├── test_preprocess_garmin_data()                                   │
│    │   └── Verify: hour_of_day, day_of_week added                     │
│    └── test_merge_data_sources()                                       │
│        └── Merge garmin + hrv → Verify columns                         │
│                                                                          │
│  TestMSFlarePredictor                                                    │
│    ├── test_prepare_features()                                         │
│    │   └── Verify: X shape, feature names                              │
│    ├── test_create_target_variable()                                   │
│    │   └── Verify: binary, positive cases exist                        │
│    └── test_train_models()                                             │
│        └── Train RandomForest → Verify cv_mean in results              │
│                                                                          │
│  TestStatisticalAnalyzer                                                 │
│    ├── test_descriptive_statistics()                                   │
│    │   └── Verify: mean, std, min, max present                         │
│    └── test_correlation_analysis()                                     │
│        └── Verify: pearson_correlation in results                      │
│                                                                          │
│  TestHealthDataVisualizer                                                │
│    └── test_visualization_creation()                                   │
│        └── Verify: figure objects created                              │
└──────────────────────────────────────────────────────────────────────────┘
                 │
                 ▼
┌──────────────────────────────────────────────────────────────────────────┐
│ Integration Tests                                                        │
├──────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│  TestCompleteWorkflows                                                   │
│    └── test_complete_analysis_workflow()                               │
│        │                                                                 │
│        ├──► Generate sample data                                       │
│        ├──► Load & preprocess                                          │
│        ├──► Statistical analysis                                       │
│        ├──► Train models                                               │
│        ├──► Make predictions                                           │
│        ├──► Create visualizations                                      │
│        └──► Verify: All steps completed successfully                   │
└──────────────────────────────────────────────────────────────────────────┘
                 │
                 ▼
┌──────────────────────────────────────────────────────────────────────────┐
│ Deprecation & Quality Tests                                             │
├──────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│  test_deprecation_guard.py                                               │
│    └── Runs preprocessing with warnings.filterwarnings('error')        │
│        • Fails on FutureWarning or DeprecationWarning                  │
│        • Ensures future pandas/sklearn compatibility                   │
│                                                                          │
│  test_generated_data_ci.py                                               │
│    └── Validates synthetic data generation                             │
│        • Correct column structure                                      │
│        • Expected distributions                                        │
│        • Data quality checks                                           │
└──────────────────────────────────────────────────────────────────────────┘
```

---

## 7. Visualization Pipeline

### Detailed Flow

```
┌─────────────────────────────────────────────────────────────────────────┐
│                   VISUALIZATION PIPELINE                                │
│              (visualizations.py - HealthDataVisualizer)                 │
└─────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────┐
│  INPUT: Health DataFrame (with timestamp index)                         │
└────────────────┬────────────────────────────────────────────────────────┘
                 │
                 ├──────────┬──────────┬──────────┬──────────
                 ▼          ▼          ▼          ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  VISUALIZATION METHODS                                                  │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  ┌───────────────────────────────────────────────────────┐            │
│  │ create_health_dashboard(df)                           │            │
│  │   │                                                     │            │
│  │   ├──► Ensure timestamp index                         │            │
│  │   ├──► Select series: heart_rate, hrv_rmssd,         │            │
│  │   │                    energy_level, sleep_quality    │            │
│  │   │                                                     │            │
│  │   ├──► Plotly Figure:                                 │            │
│  │   │    • go.Scatter for each series                   │            │
│  │   │    • Time on x-axis                               │            │
│  │   │    • Interactive legend                           │            │
│  │   │                                                     │            │
│  │   └──► Output: Plotly Figure                          │            │
│  │        (or FallbackFigure if plotly unavailable)      │            │
│  └───────────────────────────────────────────────────────┘            │
│                                                                         │
│  ┌───────────────────────────────────────────────────────┐            │
│  │ plot_correlation_matrix(df)                           │            │
│  │   │                                                     │            │
│  │   ├──► Select numeric columns                         │            │
│  │   ├──► Compute correlation: df.corr()                 │            │
│  │   │                                                     │            │
│  │   ├──► Plotly Heatmap:                                │            │
│  │   │    • go.Heatmap(z=corr.values)                    │            │
│  │   │    • Viridis colorscale                           │            │
│  │   │    • Show correlation coefficients                │            │
│  │   │                                                     │            │
│  │   └──► Output: Plotly Figure                          │            │
│  └───────────────────────────────────────────────────────┘            │
│                                                                         │
│  ┌───────────────────────────────────────────────────────┐            │
│  │ plot_hrv_trends(df, output_path)                      │            │
│  │   │                                                     │            │
│  │   ├──► Select HRV series: hrv_rmssd, hrv_sdnn        │            │
│  │   │                                                     │            │
│  │   ├──► Plotly Line Chart:                             │            │
│  │   │    • Time series of HRV metrics                   │            │
│  │   │    • Trend visualization                          │            │
│  │   │                                                     │            │
│  │   ├──► Save to HTML (if output_path provided)         │            │
│  │   └──► Output: Plotly Figure + HTML file              │            │
│  └───────────────────────────────────────────────────────┘            │
│                                                                         │
│  ┌───────────────────────────────────────────────────────┐            │
│  │ plot_activity_patterns(df, output_path)               │            │
│  │   │                                                     │            │
│  │   ├──► Select activity series: daily_steps,           │            │
│  │   │                             distance, pace         │            │
│  │   │                                                     │            │
│  │   ├──► Plotly Line Chart:                             │            │
│  │   │    • Activity metrics over time                   │            │
│  │   │    • Pattern detection                            │            │
│  │   │                                                     │            │
│  │   ├──► Save to HTML (if output_path provided)         │            │
│  │   └──► Output: Plotly Figure + HTML file              │            │
│  └───────────────────────────────────────────────────────┘            │
│                                                                         │
│  ┌───────────────────────────────────────────────────────┐            │
│  │ create_report_visualizations(df, training_results,    │            │
│  │                              output_dir)               │            │
│  │   │                                                     │            │
│  │   ├──► Call all visualization methods:                │            │
│  │   │    • create_health_dashboard()                    │            │
│  │   │    • plot_correlation_matrix()                    │            │
│  │   │    • plot_hrv_trends()                            │            │
│  │   │    • plot_activity_patterns()                     │            │
│  │   │                                                     │            │
│  │   ├──► Save all to output_dir/*.html                  │            │
│  │   │                                                     │            │
│  │   └──► Return: List of created file paths             │            │
│  └───────────────────────────────────────────────────────┘            │
└─────────────────────────────────────────────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  OUTPUT FILES                                                           │
├─────────────────────────────────────────────────────────────────────────┤
│  • health_dashboard.html - Multi-metric time series dashboard          │
│  • correlation_matrix.html - Interactive heatmap of correlations       │
│  • hrv_analysis.html - HRV trends and patterns                         │
│  • activity_patterns.html - Activity metrics visualization             │
└─────────────────────────────────────────────────────────────────────────┘
```

### Plotly vs Fallback Handling
```
Try:
    import plotly.graph_objs as go
    _HAS_PLOTLY = True
Except:
    _HAS_PLOTLY = False
    Use _FallbackFigure (minimal object with .data attribute)

This ensures compatibility even without Plotly installed.
```

---

## 8. Complete Pipeline Interaction Map

### How All Pipelines Connect

```
┌─────────────────────────────────────────────────────────────────────────┐
│                  COMPLETE SYSTEM ARCHITECTURE                           │
└─────────────────────────────────────────────────────────────────────────┘

                        User Interaction Layer
                                  │
            ┌─────────────────────┼─────────────────────┐
            │                     │                     │
            ▼                     ▼                     ▼
    ┌──────────────┐    ┌──────────────┐    ┌──────────────┐
    │   CLI        │    │  Python API  │    │  Tests       │
    │   Commands   │    │  Direct Use  │    │  (pytest)    │
    └──────┬───────┘    └──────┬───────┘    └──────┬───────┘
           │                   │                   │
           └───────────────────┼───────────────────┘
                               │
                ┌──────────────┼──────────────┐
                │              │              │
                ▼              ▼              ▼
    ┌────────────────┐ ┌────────────┐ ┌────────────────┐
    │  Data Pipeline │ │ Statistical│ │   ML Pipeline  │
    │                │ │  Analysis  │ │                │
    │ DataLoader     │ │  Pipeline  │ │ MSFlarePredictor
    │ Preprocessor   │ │            │ │                │
    └───────┬────────┘ └─────┬──────┘ └───────┬────────┘
            │                │                │
            │                ▼                │
            │         ┌────────────┐          │
            │         │Visualization│         │
            │         │  Pipeline  │          │
            │         └─────┬──────┘          │
            │               │                 │
            └───────────────┼─────────────────┘
                            │
                            ▼
                    ┌──────────────┐
                    │   Outputs    │
                    │              │
                    │ • CSV Files  │
                    │ • JSON       │
                    │ • Models     │
                    │ • HTML/PNG   │
                    └──────────────┘

Automated Quality Assurance:
    ┌──────────────┐
    │  CI/CD       │──► GitHub Actions
    │  Pipeline    │    • Auto-test on push
    └──────────────┘    • Python 3.9 & 3.10
```

---

## 9. Data Flow Between Pipelines

### Sequential Pipeline Execution

```
1. DATA COLLECTION
   └──► Raw CSV/FIT files
        └──► Data Loading Pipeline
             └──► Raw DataFrames

2. DATA PREPARATION
   └──► Raw DataFrames
        └──► Preprocessing Pipeline
             └──► Clean, Merged DataFrame

3. ANALYSIS BRANCHING
   └──► Clean DataFrame
        ├──► Statistical Analysis Pipeline
        │    └──► Analysis Results (JSON)
        │
        ├──► ML Training Pipeline
        │    └──► Trained Models (.joblib)
        │
        └──► Visualization Pipeline
             └──► Interactive Charts (HTML)

4. PREDICTION (Optional)
   └──► New Data + Trained Models
        └──► ML Prediction Pipeline
             └──► Predictions CSV

5. QUALITY ASSURANCE (Continuous)
   └──► Code Changes
        └──► CI/CD Pipeline
             └──► Test Results
```

---

## 10. Pipeline Execution Examples

### Command Line Workflows

```bash
# Workflow 1: Complete Analysis (Recommended)
ms-analytics full-pipeline \
    --input-dir data/raw \
    --output-dir results \
    --flare-column flare_risk

# Workflow 2: Step-by-Step Analysis
# Step 1: Load and merge data
ms-analytics load-data \
    --garmin-data data/garmin.csv \
    --hrv-data data/hrv.csv \
    --validate \
    --output processed.csv

# Step 2: Statistical analysis
ms-analytics analyze \
    --data processed.csv \
    --flare-column flare_risk \
    --output analysis.json

# Step 3: Train models
ms-analytics train \
    --data processed.csv \
    --models random_forest xgboost \
    --output-dir models/

# Step 4: Create visualizations
ms-analytics visualize \
    --data processed.csv \
    --dashboard --correlations \
    --output-dir viz/

# Workflow 3: Prediction on New Data
ms-analytics predict \
    --data new_data.csv \
    --models-dir models/ \
    --model-name random_forest \
    --output predictions.csv
```

### Python API Workflows

```python
# Complete programmatic workflow
from ms_health_analytics import (
    DataLoader, DataPreprocessor,
    StatisticalAnalyzer, MSFlarePredictor,
    HealthDataVisualizer
)

# 1. Load & Preprocess
loader = DataLoader()
preprocessor = DataPreprocessor()

garmin = loader.load_garmin_data('garmin.csv')
hrv = loader.load_hrv_data('hrv.csv')

data = preprocessor.merge_data_sources({
    'garmin': preprocessor.preprocess_garmin_data(garmin),
    'hrv': preprocessor.preprocess_hrv_data(hrv)
})

# 2. Statistical Analysis
analyzer = StatisticalAnalyzer()
stats = analyzer.generate_statistical_report(data, 'flare_risk')

# 3. Train ML Models
predictor = MSFlarePredictor()
X, features = predictor.prepare_features(data)
y = data['flare_risk']
results = predictor.train_models(X, y)

# 4. Visualize
visualizer = HealthDataVisualizer()
visualizer.create_report_visualizations(data, results, 'viz/')
```

---

## Summary: Pipeline Dependencies

| Pipeline | Depends On | Outputs | Used By |
|----------|-----------|---------|---------|
| **Data Loading** | Raw files | Raw DataFrames | Preprocessing |
| **Preprocessing** | Raw DataFrames | Clean DataFrame | Analysis, ML, Viz |
| **Statistical** | Clean DataFrame | Analysis JSON | Reporting |
| **ML Training** | Clean DataFrame | Models + Results | Prediction |
| **Visualization** | Clean DataFrame | HTML/PNG charts | Reporting |
| **Prediction** | Models + New Data | Predictions CSV | Decision making |
| **CI/CD** | Code changes | Test results | Quality assurance |
| **Full Pipeline** | Raw files | All outputs | Complete solution |

---

*Generated: November 3, 2025*  
*Project: MS Health Analytics - Complete Pipeline Documentation*  
*All pipelines are modular, reusable, and can be executed independently or as part of the full analysis workflow*
