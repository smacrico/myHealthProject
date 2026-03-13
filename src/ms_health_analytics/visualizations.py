"""
Visualization utilities for MS Health Analytics.

This module provides a `HealthDataVisualizer` implemented with Plotly
when available. The objects returned are Plotly Figures (which have a
.data attribute) so tests and demos can inspect or render them.
If Plotly is not installed, a minimal fallback figure-like object is
returned that exposes a `.data` attribute for compatibility.
"""
from typing import Optional, List
import pandas as pd
from pathlib import Path

try:
    import plotly.graph_objs as go
    _HAS_PLOTLY = True
except Exception:
    _HAS_PLOTLY = False


class _FallbackFigure:
    def __init__(self, data):
        self.data = data


class HealthDataVisualizer:
    """Health data visualizer using Plotly (fallback if unavailable).

    Methods
    - create_health_dashboard(df): returns a figure-like object summarizing
      key timeseries (heart rate, hrv_rmssd, energy_level, sleep_quality)
    - plot_correlation_matrix(df): returns a correlation matrix figure-like
      object computed from numeric columns.
    """

    def __init__(self, config: Optional[dict] = None):
        self.config = config or {}

    def create_health_dashboard(self, df: pd.DataFrame):
        # Work with a copy and ensure timestamp index
        data = df.copy()
        if 'timestamp' in data.columns and not data.index.equals(data['timestamp']):
            try:
                data = data.set_index('timestamp')
            except Exception:
                pass

        # Select some default series if they exist
        series_names = [c for c in ['heart_rate', 'hrv_rmssd', 'energy_level', 'sleep_quality'] if c in data.columns]

        if _HAS_PLOTLY:
            fig = go.Figure()
            for name in series_names:
                fig.add_trace(go.Scatter(x=data.index, y=data[name], name=name, mode='lines'))
            fig.update_layout(title='Health Dashboard', xaxis_title='Time')
            return fig
        else:
            # Return fallback figure-like object containing a simple summary
            summary = {name: {'n_points': int(data[name].dropna().shape[0])} for name in series_names}
            return _FallbackFigure(summary)

    def plot_correlation_matrix(self, df: pd.DataFrame):
        numeric = df.select_dtypes(include=['number']).copy()
        if numeric.empty:
            if _HAS_PLOTLY:
                return go.Figure()
            return _FallbackFigure({'corr': None})

        corr = numeric.corr()

        if _HAS_PLOTLY:
            heatmap = go.Heatmap(z=corr.values, x=corr.columns.tolist(), y=corr.index.tolist(), colorscale='Viridis')
            fig = go.Figure(data=[heatmap])
            fig.update_layout(title='Correlation Matrix')
            return fig
        else:
            return _FallbackFigure({'corr': corr})

    def plot_hrv_trends(self, df: pd.DataFrame, output_path: Optional[str] = None):
        """Create HRV trends visualization and optionally save to HTML file."""
        # Reuse dashboard construction but focus on HRV
        data = df.copy()
        if 'timestamp' in data.columns and not data.index.equals(data['timestamp']):
            try:
                data = data.set_index('timestamp')
            except Exception:
                pass

        series_names = [c for c in ['hrv_rmssd', 'hrv_sdnn'] if c in data.columns]

        if _HAS_PLOTLY:
            fig = go.Figure()
            for name in series_names:
                fig.add_trace(go.Scatter(x=data.index, y=data[name], name=name, mode='lines'))
            fig.update_layout(title='HRV Trends', xaxis_title='Time')
            if output_path:
                Path(output_path).parent.mkdir(parents=True, exist_ok=True)
                fig.write_html(output_path)
            return fig
        else:
            summary = {name: int(data[name].dropna().shape[0]) for name in series_names}
            if output_path:
                Path(output_path).parent.mkdir(parents=True, exist_ok=True)
                with open(output_path, 'w', encoding='utf-8') as f:
                    f.write(str(summary))
            return _FallbackFigure(summary)

    def plot_activity_patterns(self, df: pd.DataFrame, output_path: Optional[str] = None):
        """Create activity pattern visualizations (steps/distance) and optionally save."""
        data = df.copy()
        if 'timestamp' in data.columns and not data.index.equals(data['timestamp']):
            try:
                data = data.set_index('timestamp')
            except Exception:
                pass

        series_names = [c for c in ['daily_steps', 'distance', 'pace'] if c in data.columns]

        if _HAS_PLOTLY:
            fig = go.Figure()
            for name in series_names:
                fig.add_trace(go.Scatter(x=data.index, y=data[name], name=name, mode='lines'))
            fig.update_layout(title='Activity Patterns', xaxis_title='Time')
            if output_path:
                Path(output_path).parent.mkdir(parents=True, exist_ok=True)
                fig.write_html(output_path)
            return fig
        else:
            summary = {name: int(data[name].dropna().shape[0]) for name in series_names}
            if output_path:
                Path(output_path).parent.mkdir(parents=True, exist_ok=True)
                with open(output_path, 'w', encoding='utf-8') as f:
                    f.write(str(summary))
            return _FallbackFigure(summary)

    def create_report_visualizations(self, df: pd.DataFrame, training_results: dict, output_dir: str) -> List[str]:
        """Create a set of report visualizations and save them into output_dir.

        Returns a list of created file paths.
        """
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        created = []

        # Health dashboard
        dashboard_file = out / 'health_dashboard.html'
        fig = self.create_health_dashboard(df)
        if _HAS_PLOTLY and hasattr(fig, 'write_html'):
            fig.write_html(str(dashboard_file))
        else:
            with open(dashboard_file, 'w', encoding='utf-8') as f:
                f.write(str(getattr(fig, 'data', fig)))
        created.append(str(dashboard_file))

        # Correlation matrix
        corr_file = out / 'correlation_matrix.html'
        corr_fig = self.plot_correlation_matrix(df)
        if _HAS_PLOTLY and hasattr(corr_fig, 'write_html'):
            corr_fig.write_html(str(corr_file))
        else:
            with open(corr_file, 'w', encoding='utf-8') as f:
                f.write(str(getattr(corr_fig, 'data', corr_fig)))
        created.append(str(corr_file))

        # HRV trends
        hrv_file = out / 'hrv_analysis.html'
        self.plot_hrv_trends(df, str(hrv_file))
        created.append(str(hrv_file))

        # Activity patterns
        activity_file = out / 'activity_patterns.html'
        self.plot_activity_patterns(df, str(activity_file))
        created.append(str(activity_file))

        return created
