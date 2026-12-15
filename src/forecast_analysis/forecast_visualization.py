"""Interactive Plotly visualizations for Module 6: Medium-Range Forecast Analysis."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

RISK_COLORS: dict[str, str] = {
    "Normal": "#16a34a",
    "Low Risk": "#2563eb",
    "Moderate Risk": "#f59e0b",
    "High Risk": "#ea580c",
    "Extreme Risk": "#dc2626",
}


class ForecastVisualizer:
    """Generates all 7 interactive Plotly forecast analysis charts."""

    def __init__(self, logger: logging.Logger | None = None) -> None:
        self.logger = logger or logging.getLogger(__name__)

    def generate_all(
        self,
        assessed_df: pd.DataFrame,
        daily_df: pd.DataFrame,
        comparison_df: pd.DataFrame,
        summary_df: pd.DataFrame,
        viz_dir: str | Path,
    ) -> dict[str, Path]:
        """Save all 7 interactive HTML charts under ``visualizations/``."""
        out_dir = Path(viz_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        plots = {
            "temp_forecast_7day": self._plot_temp_forecast(
                assessed_df, out_dir / "temp_forecast_7day.html"
            ),
            "rainfall_forecast": self._plot_rainfall_forecast(
                daily_df, out_dir / "rainfall_forecast.html"
            ),
            "wind_speed_trends": self._plot_wind_pressure_trends(
                assessed_df, out_dir / "wind_speed_trends.html"
            ),
            "forecast_anomaly_timeline": self._plot_anomaly_timeline(
                assessed_df, out_dir / "forecast_anomaly_timeline.html"
            ),
            "historical_vs_forecast_comparison": self._plot_hist_vs_forecast(
                comparison_df, out_dir / "historical_vs_forecast_comparison.html"
            ),
            "location_risk_visualization": self._plot_location_risk(
                assessed_df, summary_df, out_dir / "location_risk_visualization.html"
            ),
            "forecast_anomaly_map": self._plot_forecast_map(
                summary_df, out_dir / "forecast_anomaly_map.html"
            ),
        }

        self.logger.info(
            "Generated %d interactive Plotly forecast visualization(s) in %s",
            len(plots),
            out_dir,
        )
        return plots

    @staticmethod
    def _plot_temp_forecast(df: pd.DataFrame, output_path: Path) -> Path:
        plot_df = df.sort_values("timestamp").copy()
        plot_df["timestamp_str"] = pd.to_datetime(plot_df["timestamp"], utc=True).dt.strftime(
            "%Y-%m-%d %H:%M"
        )
        fig = px.line(
            plot_df,
            x="timestamp_str",
            y="temperature_2m",
            color="location_name",
            hover_data=["temperature_2m_max", "temperature_2m_min", "risk_classification"],
            title="Medium-Range 2m Temperature Forecast (°C)",
            labels={"timestamp_str": "UTC Forecast Timestamp", "temperature_2m": "Temperature (°C)"},
        )
        fig.write_html(str(output_path))
        return output_path

    @staticmethod
    def _plot_rainfall_forecast(daily_df: pd.DataFrame, output_path: Path) -> Path:
        fig = px.bar(
            daily_df,
            x="forecast_date",
            y="daily_precip_mm",
            color="location_name",
            barmode="group",
            title="Daily Forecast Accumulated Rainfall (mm)",
            labels={"forecast_date": "Forecast Date (UTC)", "daily_precip_mm": "Daily Rainfall (mm)"},
        )
        fig.write_html(str(output_path))
        return output_path

    @staticmethod
    def _plot_wind_pressure_trends(df: pd.DataFrame, output_path: Path) -> Path:
        plot_df = df.sort_values("timestamp").copy()
        plot_df["timestamp_str"] = pd.to_datetime(plot_df["timestamp"], utc=True).dt.strftime(
            "%Y-%m-%d %H:%M"
        )
        fig = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            subplot_titles=("10m Wind Speed Forecast (km/h)", "Surface Pressure Forecast (hPa)"),
        )
        for loc, grp in plot_df.groupby("location_name"):
            fig.add_trace(
                go.Scatter(
                    x=grp["timestamp_str"],
                    y=grp["wind_speed_10m"],
                    mode="lines",
                    name=str(loc),
                ),
                row=1,
                col=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=grp["timestamp_str"],
                    y=grp["surface_pressure"],
                    mode="lines",
                    name=str(loc),
                    showlegend=False,
                ),
                row=2,
                col=1,
            )
        fig.update_layout(title="Medium-Range Wind Speed & Surface Pressure Trends", height=650)
        fig.write_html(str(output_path))
        return output_path

    @staticmethod
    def _plot_anomaly_timeline(df: pd.DataFrame, output_path: Path) -> Path:
        plot_df = df.sort_values("timestamp").copy()
        plot_df["timestamp_str"] = pd.to_datetime(plot_df["timestamp"], utc=True).dt.strftime(
            "%Y-%m-%d %H:%M"
        )
        fig = px.scatter(
            plot_df,
            x="timestamp_str",
            y="anomaly_score",
            color="risk_classification",
            symbol="location_name",
            color_discrete_map=RISK_COLORS,
            hover_data=["anomaly_prediction", "anomaly_drivers", "track_id"],
            title="Forecast Anomaly Score & Risk Timeline",
            labels={"timestamp_str": "UTC Forecast Timestamp", "anomaly_score": "IForest Anomaly Score [0, 1]"},
        )
        fig.write_html(str(output_path))
        return output_path

    @staticmethod
    def _plot_hist_vs_forecast(comparison_df: pd.DataFrame, output_path: Path) -> Path:
        melted = comparison_df.melt(
            id_vars="location_name",
            value_vars=["historical_temp_mean_c", "forecast_temp_mean_c"],
            var_name="Series",
            value_name="Mean Temperature (°C)",
        )
        fig = px.bar(
            melted,
            x="location_name",
            y="Mean Temperature (°C)",
            color="Series",
            barmode="group",
            title="Historical Baseline vs Forecast Mean Temperature Comparison",
            labels={"location_name": "Location"},
        )
        fig.write_html(str(output_path))
        return output_path

    @staticmethod
    def _plot_location_risk(
        assessed_df: pd.DataFrame, summary_df: pd.DataFrame, output_path: Path
    ) -> Path:
        counts = (
            assessed_df.groupby(["location_name", "risk_classification"], as_index=False)
            .size()
            .rename(columns={"size": "Hours"})
        )
        fig = px.bar(
            counts,
            x="location_name",
            y="Hours",
            color="risk_classification",
            color_discrete_map=RISK_COLORS,
            barmode="stack",
            title="Location-Wise Forecast Risk Hours Breakdown",
            labels={"location_name": "Location"},
        )
        fig.write_html(str(output_path))
        return output_path

    @staticmethod
    def _plot_forecast_map(summary_df: pd.DataFrame, output_path: Path) -> Path:
        fig = px.scatter_geo(
            summary_df,
            lat="latitude",
            lon="longitude",
            color="highest_risk_level",
            size="max_anomaly_score",
            hover_name="location_name",
            hover_data=[
                "forecast_anomalies_detected",
                "potential_hazards_count",
                "temp_mean_c",
                "total_precip_mm",
                "module5_active_tracks",
            ],
            color_discrete_map=RISK_COLORS,
            title="Geographical Forecast Anomaly & Risk Map (Advisory Only)",
            scope="asia",
        )
        fig.update_geos(
            showcountries=True,
            showcoastlines=True,
            lataxis_range=[6, 34],
            lonaxis_range=[68, 90],
        )
        fig.write_html(str(output_path))
        return output_path
