"""
Statistical Analysis Module

Provides comprehensive statistical analysis capabilities for health data
to support MS flare-up research and prediction.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Union
import logging
from scipy import stats
from scipy.stats import chi2_contingency, fisher_exact, mannwhitneyu
from scipy.stats import pearsonr, spearmanr, kendalltau
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.stats.diagnostic import acorr_ljungbox
import warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)


class StatisticalAnalyzer:
    """Main class for statistical analysis of health data"""
    
    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}
        self.alpha = self.config.get('alpha', 0.05)  # Significance level
        
    def descriptive_statistics(self, data: pd.DataFrame) -> Dict[str, Dict]:
        """Calculate comprehensive descriptive statistics"""
        
        results = {}
        numeric_columns = data.select_dtypes(include=[np.number]).columns
        
        for column in numeric_columns:
            series = data[column].dropna()
            
            if len(series) == 0:
                continue
                
            results[column] = {
                'count': len(series),
                'mean': series.mean(),
                'median': series.median(),
                'std': series.std(),
                'min': series.min(),
                'max': series.max(),
                'q25': series.quantile(0.25),
                'q75': series.quantile(0.75),
                'skewness': stats.skew(series),
                'kurtosis': stats.kurtosis(series),
                'coefficient_of_variation': series.std() / series.mean() if series.mean() != 0 else np.nan
            }
            
            # Normality test
            if len(series) >= 8:  # Minimum for Shapiro-Wilk
                shapiro_stat, shapiro_p = stats.shapiro(series)
                results[column]['shapiro_wilk_test'] = {
                    'statistic': shapiro_stat,
                    'p_value': shapiro_p,
                    'is_normal': shapiro_p > self.alpha
                }
        
        logger.info(f"Calculated descriptive statistics for {len(results)} variables")
        return results
    
    def correlation_analysis(self, data: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        """Perform comprehensive correlation analysis"""
        
        numeric_data = data.select_dtypes(include=[np.number])
        
        if numeric_data.empty:
            logger.warning("No numeric data found for correlation analysis")
            return {}
        
        results = {}
        
        # Pearson correlation
        pearson_corr = numeric_data.corr(method='pearson')
        results['pearson_correlation'] = pearson_corr
        
        # Spearman correlation
        spearman_corr = numeric_data.corr(method='spearman')
        results['spearman_correlation'] = spearman_corr
        
        # Calculate p-values for correlations
        pearson_p_values = pd.DataFrame(index=pearson_corr.index, columns=pearson_corr.columns)
        spearman_p_values = pd.DataFrame(index=spearman_corr.index, columns=spearman_corr.columns)
        
        for col1 in numeric_data.columns:
            for col2 in numeric_data.columns:
                if col1 != col2:
                    # Pearson p-value
                    try:
                        _, p_val = pearsonr(numeric_data[col1].dropna(), numeric_data[col2].dropna())
                        pearson_p_values.loc[col1, col2] = p_val
                    except:
                        pearson_p_values.loc[col1, col2] = np.nan
                    
                    # Spearman p-value
                    try:
                        _, p_val = spearmanr(numeric_data[col1].dropna(), numeric_data[col2].dropna())
                        spearman_p_values.loc[col1, col2] = p_val
                    except:
                        spearman_p_values.loc[col1, col2] = np.nan
                else:
                    pearson_p_values.loc[col1, col2] = 0.0
                    spearman_p_values.loc[col1, col2] = 0.0
        
        results['pearson_p_values'] = pearson_p_values.astype(float)
        results['spearman_p_values'] = spearman_p_values.astype(float)
        
        # Identify significant correlations
        significant_pearson = (pearson_p_values < self.alpha) & (pearson_p_values > 0)
        significant_spearman = (spearman_p_values < self.alpha) & (spearman_p_values > 0)
        
        results['significant_pearson'] = significant_pearson
        results['significant_spearman'] = significant_spearman
        
        logger.info("Completed correlation analysis")
        return results
    
    def trend_analysis(self, data: pd.DataFrame, 
                      time_column: Optional[str] = None) -> Dict[str, Dict]:
        """Analyze trends in time series health data"""
        
        results = {}
        
        # If no time column specified, use index if it's datetime
        if time_column is None and hasattr(data.index, 'to_pydatetime'):
            time_data = data
        elif time_column and time_column in data.columns:
            time_data = data.set_index(time_column)
        else:
            logger.warning("No valid time column found for trend analysis")
            return results
        
        numeric_columns = time_data.select_dtypes(include=[np.number]).columns
        
        for column in numeric_columns:
            series = time_data[column].dropna()
            
            if len(series) < 10:  # Need minimum data points for trend analysis
                continue
            
            results[column] = {}
            
            # Linear trend (Mann-Kendall test)
            try:
                tau, p_value = kendalltau(range(len(series)), series.values)
                results[column]['mann_kendall'] = {
                    'tau': tau,
                    'p_value': p_value,
                    'trend_direction': 'increasing' if tau > 0 else 'decreasing' if tau < 0 else 'no_trend',
                    'significant': p_value < self.alpha
                }
            except Exception as e:
                logger.warning(f"Mann-Kendall test failed for {column}: {str(e)}")
            
            # Seasonal decomposition (if enough data)
            if len(series) >= 24:  # Need at least 2 seasons
                try:
                    decomposition = seasonal_decompose(series, model='additive', period=7)  # Weekly seasonality
                    
                    results[column]['seasonal_decomposition'] = {
                        'trend_strength': np.var(decomposition.trend.dropna()) / np.var(series),
                        'seasonal_strength': np.var(decomposition.seasonal.dropna()) / np.var(series),
                        'residual_strength': np.var(decomposition.resid.dropna()) / np.var(series)
                    }
                except Exception as e:
                    logger.warning(f"Seasonal decomposition failed for {column}: {str(e)}")
            
            # Autocorrelation test
            try:
                ljung_box = acorr_ljungbox(series, lags=min(10, len(series)//4), return_df=True)
                results[column]['autocorrelation'] = {
                    'ljung_box_p_value': ljung_box['lb_pvalue'].iloc[0],
                    'has_autocorrelation': ljung_box['lb_pvalue'].iloc[0] < self.alpha
                }
            except Exception as e:
                logger.warning(f"Autocorrelation test failed for {column}: {str(e)}")
        
        logger.info(f"Completed trend analysis for {len(results)} variables")
        return results
    
    def flare_risk_analysis(self, data: pd.DataFrame, 
                           flare_column: str) -> Dict[str, Dict]:
        """Analyze factors associated with MS flare risk"""
        
        if flare_column not in data.columns:
            raise ValueError(f"Flare column '{flare_column}' not found in data")
        
        results = {}
        flare_data = data[flare_column].dropna()
        
        if flare_data.nunique() < 2:
            logger.warning("Insufficient variation in flare data for analysis")
            return results
        
        # Analyze each potential risk factor
        other_columns = [col for col in data.columns if col != flare_column]
        
        for column in other_columns:
            column_data = data[column].dropna()
            
            if len(column_data) == 0:
                continue
            
            # Align data
            aligned_data = data[[flare_column, column]].dropna()
            
            if len(aligned_data) < 10:
                continue
            
            results[column] = {}
            
            # For numeric variables
            if pd.api.types.is_numeric_dtype(column_data):
                # Compare means between flare and non-flare groups
                flare_values = aligned_data[aligned_data[flare_column] == 1][column]
                no_flare_values = aligned_data[aligned_data[flare_column] == 0][column]
                
                if len(flare_values) > 0 and len(no_flare_values) > 0:
                    # Mann-Whitney U test (non-parametric)
                    try:
                        statistic, p_value = mannwhitneyu(flare_values, no_flare_values, alternative='two-sided')
                        
                        results[column]['mann_whitney_u'] = {
                            'statistic': statistic,
                            'p_value': p_value,
                            'significant': p_value < self.alpha,
                            'flare_median': flare_values.median(),
                            'no_flare_median': no_flare_values.median(),
                            'effect_size': (flare_values.median() - no_flare_values.median()) / column_data.std()
                        }
                    except Exception as e:
                        logger.warning(f"Mann-Whitney U test failed for {column}: {str(e)}")
                    
                    # T-test (parametric, for comparison)
                    try:
                        statistic, p_value = stats.ttest_ind(flare_values, no_flare_values)
                        
                        results[column]['t_test'] = {
                            'statistic': statistic,
                            'p_value': p_value,
                            'significant': p_value < self.alpha,
                            'flare_mean': flare_values.mean(),
                            'no_flare_mean': no_flare_values.mean()
                        }
                    except Exception as e:
                        logger.warning(f"T-test failed for {column}: {str(e)}")
            
            # For categorical variables
            else:
                # Chi-square test
                try:
                    contingency_table = pd.crosstab(aligned_data[column], aligned_data[flare_column])
                    
                    if contingency_table.shape[0] > 1 and contingency_table.shape[1] > 1:
                        chi2, p_value, dof, expected = chi2_contingency(contingency_table)
                        
                        results[column]['chi_square'] = {
                            'statistic': chi2,
                            'p_value': p_value,
                            'degrees_of_freedom': dof,
                            'significant': p_value < self.alpha,
                            'contingency_table': contingency_table.to_dict()
                        }
                        
                        # Cramer's V (effect size)
                        n = contingency_table.sum().sum()
                        cramers_v = np.sqrt(chi2 / (n * (min(contingency_table.shape) - 1)))
                        results[column]['chi_square']['cramers_v'] = cramers_v
                        
                except Exception as e:
                    logger.warning(f"Chi-square test failed for {column}: {str(e)}")
        
        logger.info(f"Completed flare risk analysis for {len(results)} variables")
        return results
    
    def feature_selection_analysis(self, data: pd.DataFrame, 
                                 target_column: str) -> Dict[str, float]:
        """Perform statistical feature selection analysis"""
        
        from sklearn.feature_selection import f_classif, mutual_info_classif, chi2
        from sklearn.preprocessing import LabelEncoder
        
        if target_column not in data.columns:
            raise ValueError(f"Target column '{target_column}' not found in data")
        
        # Prepare data
        X = data.drop(columns=[target_column])
        y = data[target_column]
        
        # Remove non-numeric columns for now
        numeric_X = X.select_dtypes(include=[np.number])
        
        if numeric_X.empty:
            logger.warning("No numeric features found for feature selection")
            return {}
        
        # Handle missing values
        numeric_X = numeric_X.fillna(numeric_X.mean())
        y = y.fillna(y.mode()[0] if not y.mode().empty else 0)
        
        results = {}
        
        try:
            # F-statistic
            f_scores, f_p_values = f_classif(numeric_X, y)
            for i, column in enumerate(numeric_X.columns):
                results[f'{column}_f_score'] = f_scores[i]
                results[f'{column}_f_p_value'] = f_p_values[i]
            
            # Mutual information
            mi_scores = mutual_info_classif(numeric_X, y, random_state=42)
            for i, column in enumerate(numeric_X.columns):
                results[f'{column}_mutual_info'] = mi_scores[i]
            
            logger.info("Completed feature selection analysis")
            
        except Exception as e:
            logger.error(f"Feature selection analysis failed: {str(e)}")
        
        return results
    
    def generate_statistical_report(self, data: pd.DataFrame, 
                                  flare_column: Optional[str] = None) -> Dict[str, Dict]:
        """Generate comprehensive statistical report"""
        
        report = {}
        
        # Descriptive statistics
        report['descriptive_statistics'] = self.descriptive_statistics(data)
        
        # Correlation analysis
        report['correlation_analysis'] = self.correlation_analysis(data)
        
        # Trend analysis
        report['trend_analysis'] = self.trend_analysis(data)
        
        # Flare risk analysis (if flare column provided)
        if flare_column and flare_column in data.columns:
            report['flare_risk_analysis'] = self.flare_risk_analysis(data, flare_column)
            report['feature_selection'] = self.feature_selection_analysis(data, flare_column)
        
        # Summary statistics
        report['summary'] = {
            'total_observations': len(data),
            'total_variables': len(data.columns),
            'numeric_variables': len(data.select_dtypes(include=[np.number]).columns),
            'categorical_variables': len(data.select_dtypes(exclude=[np.number]).columns),
            'missing_data_percentage': (data.isnull().sum().sum() / (len(data) * len(data.columns))) * 100
        }
        
        if flare_column and flare_column in data.columns:
            flare_rate = data[flare_column].mean() * 100
            report['summary']['flare_rate_percentage'] = flare_rate
        
        logger.info("Generated comprehensive statistical report")
        return report