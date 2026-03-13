from ms_health_analytics.analysis import StatisticalAnalyzer
import pandas as pd

# Load data
df = pd.read_csv('C:\\smakryko\\myHealthProject\\data\\raw\\garmin.csv')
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