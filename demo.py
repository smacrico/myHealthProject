#!/usr/bin/env python3
"""
Demonstration script for MS Health Analytics package

This script demonstrates the core functionality of the MS Health Analytics package
including data generation, analysis, model training, and visualization creation.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import os
import sys

# Add the src directory to Python path
src_path = Path(__file__).parent / "src"
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

from ms_health_analytics import DataLoader, DataPreprocessor, MSFlarePredictor, HealthDataVisualizer, StatisticalAnalyzer
from ms_health_analytics.utils import create_sample_data, DataValidator, format_analysis_results

def main():
    print("🏥 MS Health Analytics Package Demonstration")
    print("=" * 50)
    
    # Create demo output directory
    demo_dir = Path("demo_output")
    demo_dir.mkdir(exist_ok=True)
    
    # 1. Generate sample data
    print("\n1. Generating sample health data...")
    sample_data = create_sample_data(n_samples=300, date_range=90, include_flares=True)
    print(f"   Generated {len(sample_data)} records over 90 days")
    print(f"   Columns: {list(sample_data.columns)}")
    print(f"   Flare rate: {sample_data['flare_risk'].mean()*100:.1f}%")
    
    # Save sample data
    sample_file = demo_dir / "sample_health_data.csv"
    sample_data.to_csv(sample_file, index=False)
    print(f"   Saved to: {sample_file}")
    
    # 2. Data validation
    print("\n2. Validating data quality...")
    validator = DataValidator()
    validation_report = validator.validate_dataframe(sample_data)
    print(f"   Data quality score: {validation_report.get('quality_score', 'N/A')}")
    if validation_report['valid']:
        print("   ✓ Data validation passed")
    else:
        print("   ⚠ Data validation issues found")
    
    # 3. Statistical analysis
    print("\n3. Performing statistical analysis...")
    analyzer = StatisticalAnalyzer()
    analysis_results = analyzer.generate_statistical_report(sample_data, 'flare_risk')
    
    print(f"   Analyzed {len(analysis_results['descriptive_statistics'])} variables")
    print(f"   Found {len([v for v in analysis_results['flare_risk_analysis'].values() if 'mann_whitney_u' in v and v['mann_whitney_u'].get('significant', False)])} significant risk factors")
    
    # Save analysis results  
    analysis_file = demo_dir / "analysis_results.txt"
    formatted_results = format_analysis_results(analysis_results)
    with open(analysis_file, 'w') as f:
        f.write(formatted_results)
    print(f"   Analysis report saved to: {analysis_file}")
    
    # 4. Machine learning model training
    print("\n4. Training machine learning models...")
    predictor = MSFlarePredictor()
    
    # Prepare features
    X, feature_names = predictor.prepare_features(sample_data)
    y = sample_data['flare_risk']
    print(f"   Prepared {len(feature_names)} features")
    
    # Train models
    models_to_train = ['random_forest', 'xgboost', 'logistic_regression']
    training_results = predictor.train_models(X, y, models_to_train)
    
    print("   Model performance:")
    for model_name, results in training_results.items():
        if 'cv_mean' in results:
            print(f"     {model_name}: CV={results['cv_mean']:.3f}, AUC={results['test_auc']:.3f}")
    
    # Feature importance
    if 'random_forest' in training_results:
        top_features = predictor.get_feature_importance('random_forest', top_n=5)
        print(f"   Top 5 important features:")
        for feature, importance in top_features.items():
            print(f"     {feature}: {importance:.3f}")
    
    # Save models
    models_dir = demo_dir / "models"
    predictor.save_models(models_dir)
    print(f"   Models saved to: {models_dir}")
    
    # 5. Make predictions
    print("\n5. Making predictions on new data...")
    predictions, probabilities = predictor.predict_flare_risk(X, 'random_forest')
    high_risk_count = (probabilities > 0.5).sum()
    print(f"   Predicted {high_risk_count} high-risk cases out of {len(predictions)}")
    print(f"   Average risk probability: {probabilities.mean():.3f}")
    
    # 6. Create visualizations
    print("\n6. Creating visualizations...")
    visualizer = HealthDataVisualizer()
    
    # Set timestamp as index for time series plots
    sample_data_indexed = sample_data.set_index('timestamp')
    
    try:
        # Correlation matrix
        corr_fig = visualizer.plot_correlation_matrix(sample_data)
        corr_file = demo_dir / "correlation_matrix.png"
        corr_fig.savefig(corr_file, dpi=300, bbox_inches='tight')
        print(f"   ✓ Correlation matrix: {corr_file}")
        
        # Health dashboard
        dashboard = visualizer.create_health_dashboard(sample_data_indexed)
        dashboard_file = demo_dir / "health_dashboard.html"
        dashboard.write_html(str(dashboard_file))
        print(f"   ✓ Health dashboard: {dashboard_file}")
        
        # Feature importance plot
        if top_features:
            importance_fig = visualizer.plot_feature_importance(top_features)
            importance_file = demo_dir / "feature_importance.png"
            importance_fig.savefig(importance_file, dpi=300, bbox_inches='tight')
            print(f"   ✓ Feature importance: {importance_file}")
        
    except Exception as e:
        print(f"   ⚠ Some visualizations failed: {str(e)}")
    
    # 7. Summary
    print("\n7. Demo Summary")
    print("=" * 30)
    print(f"✓ Generated and analyzed {len(sample_data)} health records")
    print(f"✓ Trained {len([r for r in training_results.values() if 'cv_mean' in r])} ML models")
    print(f"✓ Created visualizations and reports")
    print(f"✓ All outputs saved to: {demo_dir.absolute()}")
    
    print(f"\n🎉 MS Health Analytics demonstration completed successfully!")
    print(f"\nNext steps:")
    print(f"  - View the health dashboard: {demo_dir / 'health_dashboard.html'}")
    print(f"  - Read the analysis report: {demo_dir / 'analysis_results.txt'}")
    print(f"  - Use the trained models for predictions")

if __name__ == "__main__":
    main()