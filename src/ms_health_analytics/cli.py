"""
Command Line Interface for MS Health Analytics

Provides easy-to-use CLI commands for health data analysis and ML model training.
"""

import click
import pandas as pd
import numpy as np
from pathlib import Path
import logging
import json
from typing import Optional, List

from ms_health_analytics.data import DataLoader, DataPreprocessor
from ms_health_analytics.models import MSFlarePredictor
from ms_health_analytics.visualizations import HealthDataVisualizer
from ms_health_analytics.analysis import StatisticalAnalyzer
from ms_health_analytics.utils import (
    setup_logging, load_config, save_config, 
    create_sample_data, format_analysis_results,
    export_results, DataValidator
)


@click.group()
@click.option('--config', '-c', type=click.Path(), help='Configuration file path')
@click.option('--log-level', default='INFO', help='Logging level')
@click.option('--log-file', type=click.Path(), help='Log file path')
@click.pass_context
def main(ctx, config, log_level, log_file):
    """MS Health Analytics - Analyze health data to predict MS flare-ups"""
    
    # Setup logging
    setup_logging(log_level, log_file)
    
    # Load configuration
    if config and Path(config).exists():
        ctx.obj = load_config(config)
    else:
        ctx.obj = {}
    
    click.echo("MS Health Analytics CLI - Ready for analysis!")


@main.command()
@click.option('--garmin-data', type=click.Path(exists=True), help='Garmin data file')
@click.option('--run-data', type=click.Path(exists=True), help='Run data file')
@click.option('--hrv-data', type=click.Path(exists=True), help='HRV data file')
@click.option('--health-data', type=click.Path(exists=True), help='General health data file')
@click.option('--output', '-o', type=click.Path(), default='processed_data.csv', help='Output file path')
@click.option('--validate', is_flag=True, help='Validate data quality')
@click.pass_context
def load_data(ctx, garmin_data, run_data, hrv_data, health_data, output, validate):
    """Load and preprocess health data from various sources"""
    
    config = ctx.obj
    loader = DataLoader(config)
    preprocessor = DataPreprocessor(config)
    
    data_sources = {}
    
    try:
        # Load data from each source
        if garmin_data:
            click.echo(f"Loading Garmin data from {garmin_data}")
            garmin_df = loader.load_garmin_data(garmin_data)
            data_sources['garmin'] = preprocessor.preprocess_garmin_data(garmin_df)
            click.echo(f"Loaded {len(garmin_df)} Garmin records")
        
        if run_data:
            click.echo(f"Loading run data from {run_data}")
            run_df = loader.load_run_data(run_data)
            data_sources['running'] = preprocessor.preprocess_running_data(run_df)
            click.echo(f"Loaded {len(run_df)} running records")
        
        if hrv_data:
            click.echo(f"Loading HRV data from {hrv_data}")
            hrv_df = loader.load_hrv_data(hrv_data)
            data_sources['hrv'] = preprocessor.preprocess_hrv_data(hrv_df)
            click.echo(f"Loaded {len(hrv_df)} HRV records")
        
        if health_data:
            click.echo(f"Loading health data from {health_data}")
            health_df = loader.load_health_data(health_data)
            data_sources['health'] = health_df
            click.echo(f"Loaded {len(health_df)} health records")
        
        if not data_sources:
            click.echo("No data sources provided. Use --help for usage information.")
            return
        
        # Merge data sources
        if len(data_sources) > 1:
            click.echo("Merging data sources...")
            merged_data = preprocessor.merge_data_sources(data_sources)
        else:
            merged_data = list(data_sources.values())[0]
        
        # Validate data if requested
        if validate:
            click.echo("Validating data quality...")
            validator = DataValidator()
            validation_report = validator.validate_dataframe(merged_data)
            
            if validation_report['valid']:
                click.echo("✓ Data validation passed")
            else:
                click.echo("⚠ Data validation issues found:")
                for error in validation_report['errors']:
                    click.echo(f"  ERROR: {error}")
                for warning in validation_report['warnings']:
                    click.echo(f"  WARNING: {warning}")
        
        # Save processed data (explicit UTF-8 encoding)
        merged_data.to_csv(output, index=False, encoding='utf-8')
        click.echo(f"Processed data saved to {output}")
        click.echo(f"Final dataset: {len(merged_data)} rows, {len(merged_data.columns)} columns")
        
    except Exception as e:
        click.echo(f"Error loading data: {str(e)}", err=True)
        raise click.Abort()


@main.command()
@click.option('--data', '-d', type=click.Path(exists=True), required=True, help='Input data file')
@click.option('--output', '-o', type=click.Path(), default='analysis_results.json', help='Output results file')
@click.option('--flare-column', help='Column name containing flare indicators')
@click.option('--format', type=click.Choice(['json', 'yaml', 'txt']), default='json', help='Output format')
@click.pass_context
def analyze(ctx, data, output, flare_column, format):
    """Perform comprehensive statistical analysis of health data"""
    
    config = ctx.obj
    analyzer = StatisticalAnalyzer(config)
    
    try:
        # Load data
        click.echo(f"Loading data from {data}")
        df = pd.read_csv(data)
        click.echo(f"Loaded {len(df)} rows, {len(df.columns)} columns")
        
        # Perform analysis
        click.echo("Performing statistical analysis...")
        results = analyzer.generate_statistical_report(df, flare_column)
        
        # Export results
        export_results(results, output, format)
        click.echo(f"Analysis results saved to {output}")
        
        # Print summary
        if format == 'txt':
            summary = format_analysis_results(results)
            click.echo("\n" + summary)
        else:
            if 'summary' in results:
                click.echo("\nAnalysis Summary:")
                for key, value in results['summary'].items():
                    click.echo(f"  {key.replace('_', ' ').title()}: {value}")
        
    except Exception as e:
        click.echo(f"Error during analysis: {str(e)}", err=True)
        raise click.Abort()


@main.command()
@click.option('--data', '-d', type=click.Path(exists=True), required=True, help='Input data file')
@click.option('--flare-column', default='flare_risk', help='Column name for flare target variable')
@click.option('--models', multiple=True, help='Models to train (can specify multiple)')
@click.option('--output-dir', '-o', type=click.Path(), default='models', help='Output directory for models')
@click.option('--test-size', default=0.2, help='Test set size (0.0-1.0)')
@click.pass_context
def train(ctx, data, flare_column, models, output_dir, test_size):
    """Train machine learning models for MS flare prediction"""
    
    config = ctx.obj
    predictor = MSFlarePredictor(config)
    
    try:
        # Load data
        click.echo(f"Loading data from {data}")
        df = pd.read_csv(data)
        click.echo(f"Loaded {len(df)} rows, {len(df.columns)} columns")
        
        # Prepare features
        click.echo("Preparing features...")
        X, feature_names = predictor.prepare_features(df)
        click.echo(f"Prepared {len(feature_names)} features")
        
        # Create target variable if it doesn't exist
        if flare_column not in df.columns:
            click.echo(f"Creating target variable '{flare_column}'...")
            flare_indicators = {
                'energy_threshold': 3,
                'sleep_threshold': 6
            }
            y = predictor.create_target_variable(df, flare_indicators)
        else:
            y = df[flare_column]
        
        click.echo(f"Target variable: {y.sum()} positive cases out of {len(y)} total")
        
        # Select models to train
        models_to_train = list(models) if models else None
        
        # Train models
        click.echo("Training machine learning models...")
        results = predictor.train_models(X, y, models_to_train)
        
        # Display results
        click.echo("\nModel Training Results:")
        for model_name, result in results.items():
            if 'error' in result:
                click.echo(f"  {model_name}: ERROR - {result['error']}")
            else:
                cv_score = result['cv_mean']
                auc_score = result['test_auc']
                click.echo(f"  {model_name}: CV Score = {cv_score:.3f}, Test AUC = {auc_score:.3f}")
        
        # Save models
        output_path = Path(output_dir)
        predictor.save_models(output_path)
        click.echo(f"Models saved to {output_path}")
        
        # Save training results
        results_file = output_path / 'training_results.json'
        export_results(results, results_file, 'json')
        click.echo(f"Training results saved to {results_file}")
        
    except Exception as e:
        click.echo(f"Error during training: {str(e)}", err=True)
        raise click.Abort()


@main.command()
@click.option('--data', '-d', type=click.Path(exists=True), required=True, help='Input data file')
@click.option('--models-dir', type=click.Path(exists=True), required=True, help='Directory containing trained models')
@click.option('--model-name', default='random_forest', help='Model to use for prediction')
@click.option('--output', '-o', type=click.Path(), default='predictions.csv', help='Output predictions file')
@click.pass_context
def predict(ctx, data, models_dir, model_name, output):
    """Make predictions using trained ML models"""
    
    config = ctx.obj
    predictor = MSFlarePredictor(config)
    
    try:
        # Load trained models
        click.echo(f"Loading models from {models_dir}")
        predictor.load_models(models_dir)
        
        # Load data
        click.echo(f"Loading data from {data}")
        df = pd.read_csv(data)
        
        # Prepare features
        X, feature_names = predictor.prepare_features(df)
        
        # Make predictions
        click.echo(f"Making predictions using {model_name} model...")
        predictions, probabilities = predictor.predict_flare_risk(X, model_name)
        
        # Prepare output
        output_df = df.copy()
        output_df['predicted_flare_risk'] = predictions
        output_df['flare_probability'] = probabilities
        
        # Save predictions (UTF-8)
        output_df.to_csv(output, index=False, encoding='utf-8')
        click.echo(f"Predictions saved to {output}")
        
        # Summary statistics
        high_risk_count = (probabilities > 0.5).sum()
        click.echo(f"\nPrediction Summary:")
        click.echo(f"  Total predictions: {len(predictions)}")
        click.echo(f"  High risk predictions (>50%): {high_risk_count}")
        click.echo(f"  Average risk probability: {probabilities.mean():.3f}")
        
    except Exception as e:
        click.echo(f"Error during prediction: {str(e)}", err=True)
        raise click.Abort()


@main.command()
@click.option('--data', '-d', type=click.Path(exists=True), required=True, help='Input data file')
@click.option('--output-dir', '-o', type=click.Path(), default='visualizations', help='Output directory for visualizations')
@click.option('--dashboard', is_flag=True, help='Create interactive dashboard')
@click.option('--correlations', is_flag=True, help='Create correlation matrix')
@click.option('--hrv-analysis', is_flag=True, help='Create HRV analysis plots')
@click.option('--activity-patterns', is_flag=True, help='Create activity pattern plots')
@click.pass_context
def visualize(ctx, data, output_dir, dashboard, correlations, hrv_analysis, activity_patterns):
    """Create visualizations for health data analysis"""
    
    config = ctx.obj
    visualizer = HealthDataVisualizer(config)
    
    try:
        # Load data
        click.echo(f"Loading data from {data}")
        df = pd.read_csv(data)
        
        # Convert timestamp column if exists
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            df.set_index('timestamp', inplace=True)
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        created_files = []
        
        # Create requested visualizations
        if dashboard:
            click.echo("Creating health dashboard...")
            dashboard_file = output_path / "health_dashboard.html"
            fig = visualizer.create_health_dashboard(df, str(dashboard_file))
            created_files.append(str(dashboard_file))
        
        if correlations:
            click.echo("Creating correlation matrix...")
            corr_file = output_path / "correlation_matrix.png"
            fig = visualizer.plot_correlation_matrix(df, str(corr_file))
            created_files.append(str(corr_file))
        
        if hrv_analysis:
            click.echo("Creating HRV analysis...")
            hrv_file = output_path / "hrv_analysis.html"
            fig = visualizer.plot_hrv_trends(df, str(hrv_file))
            created_files.append(str(hrv_file))
        
        if activity_patterns:
            click.echo("Creating activity patterns...")
            activity_file = output_path / "activity_patterns.html"
            fig = visualizer.plot_activity_patterns(df, str(activity_file))
            created_files.append(str(activity_file))
        
        if not any([dashboard, correlations, hrv_analysis, activity_patterns]):
            # Create all visualizations by default
            click.echo("Creating all visualizations...")
            created_files = visualizer.create_report_visualizations(df, {}, str(output_path))
        
        click.echo(f"\nCreated {len(created_files)} visualizations:")
        for file_path in created_files:
            click.echo(f"  {file_path}")
        
    except Exception as e:
        click.echo(f"Error creating visualizations: {str(e)}", err=True)
        raise click.Abort()


@main.command()
@click.option('--output', '-o', type=click.Path(), default='sample_data.csv', help='Output file path')
@click.option('--samples', '-n', default=1000, help='Number of samples to generate')
@click.option('--days', default=365, help='Number of days to span')
@click.option('--include-flares/--no-include-flares', default=True, help='Include flare indicators')
def generate_sample_data(output, samples, days, include_flares):
    """Generate sample health data for testing and demonstration"""
    
    try:
        click.echo(f"Generating {samples} samples over {days} days...")
        df = create_sample_data(samples, days, include_flares)
        
        # Save to file (UTF-8)
        df.to_csv(output, index=False, encoding='utf-8')
        click.echo(f"Sample data saved to {output}")
        
        # Display summary
        click.echo(f"\nDataset Summary:")
        click.echo(f"  Total records: {len(df)}")
        click.echo(f"  Columns: {len(df.columns)}")
        click.echo(f"  Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
        
        if include_flares and 'flare_risk' in df.columns:
            flare_rate = df['flare_risk'].mean() * 100
            click.echo(f"  Flare rate: {flare_rate:.1f}%")
        
    except Exception as e:
        click.echo(f"Error generating sample data: {str(e)}", err=True)
        raise click.Abort()


@main.command()
@click.option('--input-dir', type=click.Path(exists=True), required=True, help='Directory containing data files')
@click.option('--output-dir', '-o', type=click.Path(), default='complete_analysis', help='Output directory')
@click.option('--flare-column', default='flare_risk', help='Column name for flare indicators')
@click.pass_context
def full_pipeline(ctx, input_dir, output_dir, flare_column):
    """Run complete analysis pipeline from data loading to model training and visualization"""
    
    config = ctx.obj
    
    try:
        input_path = Path(input_dir)
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        click.echo("Starting complete MS health analytics pipeline...")
        
        # Step 1: Load and preprocess data
        click.echo("\n1. Loading and preprocessing data...")
        loader = DataLoader(config)
        preprocessor = DataPreprocessor(config)
        
        data_sources = {}
        
        # Look for data files
        for file_path in input_path.glob("*.csv"):
            file_name = file_path.stem.lower()
            
            if 'garmin' in file_name:
                data_sources['garmin'] = preprocessor.preprocess_garmin_data(
                    loader.load_garmin_data(file_path)
                )
            elif 'hrv' in file_name:
                data_sources['hrv'] = preprocessor.preprocess_hrv_data(
                    loader.load_hrv_data(file_path)
                )
            elif 'run' in file_name or 'activity' in file_name:
                data_sources['running'] = preprocessor.preprocess_running_data(
                    loader.load_run_data(file_path)
                )
            else:
                data_sources['health'] = loader.load_health_data(file_path)
        
        if not data_sources:
            click.echo("No data files found. Please ensure CSV files are in the input directory.")
            raise click.Abort()
        
        # Merge data
        if len(data_sources) > 1:
            merged_data = preprocessor.merge_data_sources(data_sources)
        else:
            merged_data = list(data_sources.values())[0]
        
        processed_data_file = output_path / "processed_data.csv"
        merged_data.to_csv(processed_data_file, index=False, encoding='utf-8')
        click.echo(f"Processed data saved to {processed_data_file}")
        
        # Step 2: Statistical analysis
        click.echo("\n2. Performing statistical analysis...")
        analyzer = StatisticalAnalyzer(config)
        analysis_results = analyzer.generate_statistical_report(merged_data, flare_column)
        
        analysis_file = output_path / "analysis_results.json"
        export_results(analysis_results, analysis_file, 'json')
        
        analysis_text_file = output_path / "analysis_summary.txt"
        export_results(analysis_results, analysis_text_file, 'txt')
        
        # Step 3: Train ML models
        click.echo("\n3. Training machine learning models...")
        predictor = MSFlarePredictor(config)
        
        X, feature_names = predictor.prepare_features(merged_data)
        
        if flare_column not in merged_data.columns:
            y = predictor.create_target_variable(merged_data, {'energy_threshold': 3, 'sleep_threshold': 6})
        else:
            y = merged_data[flare_column]
        
        training_results = predictor.train_models(X, y)
        
        models_dir = output_path / "models"
        predictor.save_models(models_dir)
        
        training_file = output_path / "training_results.json"
        export_results(training_results, training_file, 'json')
        
        # Step 4: Create visualizations
        click.echo("\n4. Creating visualizations...")
        visualizer = HealthDataVisualizer(config)
        
        viz_dir = output_path / "visualizations"
        visualization_files = visualizer.create_report_visualizations(
            merged_data, training_results, str(viz_dir)
        )
        
        click.echo(f"\n✓ Pipeline completed successfully!")
        click.echo(f"Results saved to: {output_path}")
        click.echo(f"  - Processed data: {processed_data_file}")
        click.echo(f"  - Analysis results: {analysis_file}")
        click.echo(f"  - Trained models: {models_dir}")
        click.echo(f"  - Visualizations: {viz_dir}")
        
    except Exception as e:
        click.echo(f"Error in pipeline: {str(e)}", err=True)
        raise click.Abort()


if __name__ == '__main__':
    main()