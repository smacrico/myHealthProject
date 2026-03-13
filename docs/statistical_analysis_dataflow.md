# Statistical Analysis Data Flow Diagram

## Overview
This diagram illustrates how health data flows through the MS Health Analytics statistical analysis pipeline.

---

## Complete Data Flow Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         DATA SOURCES                                    │
├─────────────────────────────────────────────────────────────────────────┤
│  • Garmin Data (CSV)    • HRV Data (CSV)                               │
│  • Running Data (CSV)   • Health Data (CSV)                            │
└────────────────┬────────────────────────────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                    DATA LOADING & PREPROCESSING                         │
│                    (DataLoader + DataPreprocessor)                      │
├─────────────────────────────────────────────────────────────────────────┤
│  • load_garmin_data()     • preprocess_garmin_data()                   │
│  • load_hrv_data()        • preprocess_hrv_data()                      │
│  • load_run_data()        • preprocess_running_data()                  │
│  • load_health_data()     • merge_data_sources()                       │
└────────────────┬────────────────────────────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                    MERGED HEALTH DATAFRAME                              │
│         (Unified DataFrame with timestamp index)                        │
└────────────────┬────────────────────────────────────────────────────────┘
                 │
                 ├──────────────────────────────────────────┐
                 │                                          │
                 ▼                                          ▼
┌────────────────────────────────────────┐   ┌─────────────────────────────┐
│   STATISTICAL ANALYZER                 │   │   VISUALIZATION             │
│   (analysis/__init__.py)               │   │   (visualizations.py)       │
└────────────────┬───────────────────────┘   └──────────┬──────────────────┘
                 │                                       │
                 │                                       ▼
                 │                           ┌───────────────────────────┐
                 │                           │ plot_correlation_matrix() │
                 │                           │  • numeric.corr()         │
                 │                           │  • Plotly heatmap         │
                 │                           └───────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│              STATISTICAL ANALYZER METHODS                                │
│           (StatisticalAnalyzer class in analysis/__init__.py)           │
└─────────────────────────────────────────────────────────────────────────┘
                 │
                 ├──────────────┬──────────────┬──────────────┬────────────┐
                 ▼              ▼              ▼              ▼            ▼
┌──────────────────────┐ ┌────────────┐ ┌────────────┐ ┌──────────┐ ┌──────────┐
│ DESCRIPTIVE          │ │CORRELATION │ │   TREND    │ │  FLARE   │ │ FEATURE  │
│ STATISTICS           │ │ ANALYSIS   │ │  ANALYSIS  │ │   RISK   │ │SELECTION │
└──────────────────────┘ └────────────┘ └────────────┘ └──────────┘ └──────────┘
```

---

## Detailed Method Breakdown

### 1. Descriptive Statistics Flow
```
descriptive_statistics(data: DataFrame)
    │
    ├─► Select numeric columns
    │
    ├─► For each column:
    │   │
    │   ├─► Basic Stats:
    │   │   • count, mean, median, std
    │   │   • min, max, q25, q75
    │   │
    │   ├─► Distribution Stats:
    │   │   • skewness (scipy.stats.skew)
    │   │   • kurtosis (scipy.stats.kurtosis)
    │   │   • coefficient_of_variation
    │   │
    │   └─► Normality Test:
    │       • Shapiro-Wilk test (scipy.stats.shapiro)
    │       • Returns: statistic, p_value, is_normal
    │
    └─► Output: Dict[column_name, Dict[stat_name, value]]
```

### 2. Correlation Analysis Flow
```
correlation_analysis(data: DataFrame)
    │
    ├─► Select numeric columns
    │
    ├─► Pearson Correlation:
    │   • numeric_data.corr(method='pearson')
    │   • Compute p-values (pearsonr for each pair)
    │   • Flag significant correlations (p < alpha)
    │
    ├─► Spearman Correlation:
    │   • numeric_data.corr(method='spearman')
    │   • Compute p-values (spearmanr for each pair)
    │   • Flag significant correlations (p < alpha)
    │
    └─► Output: {
            'pearson_correlation': DataFrame,
            'pearson_p_values': DataFrame,
            'spearman_correlation': DataFrame,
            'spearman_p_values': DataFrame,
            'significant_pearson': DataFrame (boolean),
            'significant_spearman': DataFrame (boolean)
        }
```

### 3. Trend Analysis Flow
```
trend_analysis(data: DataFrame, time_column: str)
    │
    ├─► Set timestamp index
    │
    ├─► For each numeric column:
    │   │
    │   ├─► Mann-Kendall Trend Test:
    │   │   • kendalltau(range, values)
    │   │   • Returns: tau, p_value, direction, significant
    │   │
    │   ├─► Seasonal Decomposition (if >= 24 points):
    │   │   • seasonal_decompose(series, period=7)
    │   │   • Extract: trend, seasonal, residual
    │   │   • Calculate strength ratios (variance-based)
    │   │
    │   └─► Autocorrelation Test:
    │       • acorr_ljungbox(series, lags=10)
    │       • Returns: p_value, has_autocorrelation
    │
    └─► Output: Dict[column_name, Dict[test_name, results]]
```

### 4. Flare Risk Analysis Flow
```
flare_risk_analysis(data: DataFrame, flare_column: str)
    │
    ├─► Extract flare indicator column
    │
    ├─► For each potential risk factor:
    │   │
    │   ├─► NUMERIC PREDICTORS:
    │   │   │
    │   │   ├─► Split by flare status:
    │   │   │   • flare_values (where flare=1)
    │   │   │   • no_flare_values (where flare=0)
    │   │   │
    │   │   ├─► Mann-Whitney U Test (non-parametric):
    │   │   │   • mannwhitneyu(flare_values, no_flare_values)
    │   │   │   • Returns: statistic, p_value, significant
    │   │   │   • Compute: medians, effect_size
    │   │   │
    │   │   └─► Independent T-Test (parametric):
    │   │       • ttest_ind(flare_values, no_flare_values)
    │   │       • Returns: statistic, p_value, means
    │   │
    │   └─► CATEGORICAL PREDICTORS:
    │       │
    │       ├─► Create contingency table:
    │       │   • pd.crosstab(predictor, flare)
    │       │
    │       ├─► Chi-Square Test:
    │       │   • chi2_contingency(contingency_table)
    │       │   • Returns: chi2, p_value, dof, expected
    │       │
    │       └─► Effect Size:
    │           • Cramer's V calculation
    │
    └─► Output: Dict[predictor_name, Dict[test_name, results]]
```

### 5. Feature Selection Analysis Flow
```
feature_selection_analysis(data: DataFrame, target_column: str)
    │
    ├─► Prepare X (features) and y (target)
    │
    ├─► Select numeric features only
    │
    ├─► Handle missing values (mean imputation)
    │
    ├─► ANOVA F-Test:
    │   • f_classif(X, y)
    │   • Returns: f_scores, f_p_values for each feature
    │
    ├─► Mutual Information:
    │   • mutual_info_classif(X, y, random_state=42)
    │   • Returns: mi_scores for each feature
    │
    └─► Output: Dict[feature_name + '_score_type', value]
```

### 6. Comprehensive Report Generation
```
generate_statistical_report(data: DataFrame, flare_column: str)
    │
    ├─► descriptive_statistics(data)
    │   └─► report['descriptive_statistics']
    │
    ├─► correlation_analysis(data)
    │   └─► report['correlation_analysis']
    │
    ├─► trend_analysis(data)
    │   └─► report['trend_analysis']
    │
    ├─► IF flare_column provided:
    │   │
    │   ├─► flare_risk_analysis(data, flare_column)
    │   │   └─► report['flare_risk_analysis']
    │   │
    │   └─► feature_selection_analysis(data, flare_column)
    │       └─► report['feature_selection']
    │
    ├─► Calculate summary statistics:
    │   • total_observations
    │   • total_variables
    │   • numeric/categorical counts
    │   • missing_data_percentage
    │   • flare_rate_percentage (if applicable)
    │   └─► report['summary']
    │
    └─► Output: Complete statistical report dictionary
```

---

## CLI Integration Flow

```
Command Line Interface (cli.py)
    │
    ├─► analyze command:
    │   │
    │   ├─► Load CSV data
    │   ├─► Create StatisticalAnalyzer
    │   ├─► Call generate_statistical_report()
    │   ├─► Export results (JSON/YAML/TXT)
    │   └─► Display summary
    │
    ├─► train command:
    │   │
    │   ├─► Load data
    │   ├─► Create MSFlarePredictor
    │   ├─► prepare_features() → uses statistical preprocessing
    │   ├─► train_models() → uses features from analysis
    │   └─► Save models + results
    │
    ├─► visualize command:
    │   │
    │   ├─► Load data
    │   ├─► Create HealthDataVisualizer
    │   ├─► plot_correlation_matrix() → uses corr()
    │   ├─► create_health_dashboard()
    │   ├─► plot_hrv_trends()
    │   └─► plot_activity_patterns()
    │
    └─► full_pipeline command:
        │
        ├─► Load & preprocess (DataLoader)
        ├─► Analyze (StatisticalAnalyzer)
        ├─► Train models (MSFlarePredictor)
        ├─► Visualize (HealthDataVisualizer)
        └─► Generate report
```

---

## Statistical Libraries Used

| Library | Purpose | Key Functions |
|---------|---------|---------------|
| **scipy.stats** | Statistical tests | `skew`, `kurtosis`, `shapiro`, `pearsonr`, `spearmanr`, `kendalltau`, `mannwhitneyu`, `ttest_ind`, `chi2_contingency` |
| **statsmodels.tsa.seasonal** | Time series decomposition | `seasonal_decompose` |
| **statsmodels.stats.diagnostic** | Autocorrelation testing | `acorr_ljungbox` |
| **sklearn.feature_selection** | Feature importance | `f_classif`, `mutual_info_classif` |
| **pandas** | Data manipulation & basic stats | `mean`, `median`, `std`, `corr`, `quantile`, `crosstab` |
| **numpy** | Numerical operations | Array operations, variance calculations |

---

## Output Formats

### Analysis Results Structure
```python
{
    'descriptive_statistics': {
        'column_name': {
            'count': int,
            'mean': float,
            'median': float,
            'std': float,
            'min': float,
            'max': float,
            'q25': float,
            'q75': float,
            'skewness': float,
            'kurtosis': float,
            'coefficient_of_variation': float,
            'shapiro_wilk_test': {
                'statistic': float,
                'p_value': float,
                'is_normal': bool
            }
        }
    },
    'correlation_analysis': {
        'pearson_correlation': DataFrame,
        'pearson_p_values': DataFrame,
        'spearman_correlation': DataFrame,
        'spearman_p_values': DataFrame,
        'significant_pearson': DataFrame,
        'significant_spearman': DataFrame
    },
    'trend_analysis': {
        'column_name': {
            'mann_kendall': {...},
            'seasonal_decomposition': {...},
            'autocorrelation': {...}
        }
    },
    'flare_risk_analysis': {
        'predictor_name': {
            'mann_whitney_u': {...},
            't_test': {...},
            'chi_square': {...}
        }
    },
    'feature_selection': {
        'feature_name_f_score': float,
        'feature_name_f_p_value': float,
        'feature_name_mutual_info': float
    },
    'summary': {
        'total_observations': int,
        'total_variables': int,
        'numeric_variables': int,
        'categorical_variables': int,
        'missing_data_percentage': float,
        'flare_rate_percentage': float
    }
}
```

---

## Key Design Patterns

1. **Modular Analysis**: Each statistical method is independent and reusable
2. **Comprehensive Testing**: Multiple test types (parametric & non-parametric)
3. **Effect Size Reporting**: Not just significance, but practical importance
4. **Robust Error Handling**: Try-except blocks with logging for failed tests
5. **Configurable Parameters**: Alpha level, test options via config dict
6. **Multi-format Export**: JSON, YAML, TXT output support

---

## Usage Example

```python
from ms_health_analytics.analysis import StatisticalAnalyzer
import pandas as pd

# Load data
df = pd.read_csv('health_data.csv')

# Initialize analyzer
analyzer = StatisticalAnalyzer(config={'alpha': 0.05})

# Run comprehensive analysis
report = analyzer.generate_statistical_report(
    data=df, 
    flare_column='flare_risk'
)

# Access specific results
descriptive = report['descriptive_statistics']
correlations = report['correlation_analysis']
flare_analysis = report['flare_risk_analysis']
```

---

## CLI Usage Example

```bash
# Analyze health data
ms-health-analytics analyze \
    --data processed_data.csv \
    --flare-column flare_risk \
    --output analysis_results.json \
    --format json

# Run full pipeline
ms-health-analytics full-pipeline \
    --input-dir ./data/raw \
    --output-dir ./results \
    --flare-column flare_risk
```

---

*Generated: November 1, 2025*  
*Project: MS Health Analytics - Statistical Analysis Module*
