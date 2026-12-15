"""Interactive Plotly visualizations for Module 7 risk assessment and alerts."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

RISK_COLORS: dict[str, str] = {
    "Normal": "#16a34a",
    "Low": "#2563eb",
    "Moderate": "#f59e0b",
    "High": "#ea580c",
    "Extreme": "#dc2626",
}


class RiskVisualizer:
    """Generates all 6 interactive Plotly visualizations in ``reports/``."""

    def __init__(self, logger: logging.Logger | None = None) -> None:
        self.logger = logger or logging.getLogger(__name__)

    def generate_all(
        self,
        assessed_df: pd.DataFrame,
        alerts_df: pd.DataFrame,
        history_df: pd.DataFrame,
        reports_dir: str | Path,
    ) -> dict[str, Path]:
        out_dir = Path(reports_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        plots = {
            "active_weather_alerts": self._plot_active_alerts(
                alerts_df, out_dir / "active_weather_alerts.html"
            ),
            "location_wise_risk_map": self._plot_location_risk_map(
                assessed_df, alerts_df, out_dir / "location_wise_risk_map.html"
            ),
            "risk_severity_distribution": self._plot_risk_distribution(
                assessed_df, out_dir / "risk_severity_distribution.html"
            ),
            "weather_event_category_distribution": self._plot_event_categories(
                alerts_df, assessed_df, out_dir / "weather_event_category_distribution.html"
            ),
            "alert_history_timeline": self._plot_alert_timeline(
                alerts_df, history_df, out_dir / "alert_history_timeline.html"
            ),
            "risk_score_trends": self._plot_risk_score_trends(
                assessed_df, out_dir / "risk_score_trends.html"
            ),
        }

        self.logger.info(
            "Generated %d interactive Module 7 visualization(s) in %s",
            len(plots),
            out_dir,
        )
        return plots

    @staticmethod
    def _plot_active_alerts(alerts_df: pd.DataFrame, output_path: Path) -> Path:
        if alerts_df.empty:
            fig = go.Figure()
            fig.update_layout(title="Active Weather Risk Alerts (None Active)")
            fig.write_html(str(output_path))
            return output_path

        active = alerts_df[alerts_df["status"].isin(["Active", "Updated"])].copy()
        if active.empty:
            active = alerts_df.copy()

        fig = px.bar(
            active,
            x="location_name",
            y="risk_score",
            color="risk_category",
            hover_data=["alert_id", "weather_event_type", "expected_duration_hours", "status"],
            color_discrete_map=RISK_COLORS,
            title="Active Weather Risk Alerts by Location (Advisory Score 0-100)",
            labels={"location_name": "Location", "risk_score": "Risk Score (0-100)"},
        )
        fig.write_html(str(output_path))
        return output_path

    @staticmethod
    def _plot_location_risk_map(
        assessed_df: pd.DataFrame, alerts_df: pd.DataFrame, output_path: Path
    ) -> Path:
        geo = assessed_df.groupby("location_name", as_index=False).agg(
            latitude=("latitude", "first"),
            longitude=("longitude", "first"),
            max_risk_score=("risk_score", "max"),
            mean_risk_score=("risk_score", "mean"),
        )
        if not alerts_df.empty:
            al_cnt = (
                alerts_df[alerts_df["status"].isin(["Active", "Updated"])]
                .groupby("location_name", as_index=False)
                .agg(active_alerts=("alert_id", "count"))
            )
            geo = geo.merge(al_cnt, on="location_name", how="left").fillna({"active_alerts": 0})
        else:
            geo["active_alerts"] = 0

        geo["highest_category"] = geo["max_risk_score"].map(
            lambda s: (
                "Extreme"
                if s >= 80
                else ("High" if s >= 60 else ("Moderate" if s >= 40 else ("Low" if s >= 20 else "Normal")))
            )
        )
        fig = px.scatter_geo(
            geo,
            lat="latitude",
            lon="longitude",
            color="highest_category",
            size="max_risk_score",
            hover_name="location_name",
            hover_data=["max_risk_score", "mean_risk_score", "active_alerts"],
            color_discrete_map=RISK_COLORS,
            title="Location-Wise Weather Risk Map (Advisory Score Bands)",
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

    @staticmethod
    def _plot_risk_distribution(assessed_df: pd.DataFrame, output_path: Path) -> Path:
        counts = (
            assessed_df["risk_category"]
            .value_counts()
            .rename_axis("Risk Category")
            .reset_index(name="Count")
        )
        fig = px.bar(
            counts,
            x="Risk Category",
            y="Count",
            color="Risk Category",
            color_discrete_map=RISK_COLORS,
            title="Weather Risk Severity Category Distribution (0-100 Scoring Bands)",
        )
        fig.write_html(str(output_path))
        return output_path

    @staticmethod
    def _plot_event_categories(
        alerts_df: pd.DataFrame, assessed_df: pd.DataFrame, output_path: Path
    ) -> Path:
        src = alerts_df if not alerts_df.empty else assessed_df
        col = "weather_event_type" if "weather_event_type" in src.columns else "dominant_event_type"
        counts = (
            src[col]
            .value_counts()
            .rename_axis("Weather Event Type")
            .reset_index(name="Count")
        )
        fig = px.bar(
            counts,
            x="Weather Event Type",
            y="Count",
            title="Weather Event Category Distribution",
        )
        fig.write_html(str(output_path))
        return output_path

    @staticmethod
    def _plot_alert_timeline(
        alerts_df: pd.DataFrame, history_df: pd.DataFrame, output_path: Path
    ) -> Path:
        if alerts_df.empty:
            fig = go.Figure()
            fig.update_layout(title="Alert History Timeline (No Alerts)")
            fig.write_html(str(output_path))
            return output_path

        plot_df = alerts_df.sort_values("forecast_timestamp").copy()
        plot_df["forecast_ts_str"] = pd.to_datetime(
            plot_df["forecast_timestamp"], utc=True
        ).dt.strftime("%Y-%m-%d %H:%M")
        fig = px.scatter(
            plot_df,
            x="forecast_ts_str",
            y="risk_score",
            color="location_name",
            symbol="status",
            size="expected_duration_hours",
            hover_data=["alert_id", "weather_event_type", "risk_category"],
            title="Weather Alert Timeline by Location, Status & Risk Score",
            labels={"forecast_ts_str": "Forecast Onset (UTC)", "risk_score": "Risk Score (0-100)"},
        )
        fig.write_html(str(output_path))
        return output_path

    @staticmethod
    def _plot_risk_score_trends(assessed_df: pd.DataFrame, output_path: Path) -> Path:
        plot_df = assessed_df.sort_values("timestamp").copy()
        if "dataset_type" in plot_df.columns and (plot_df["dataset_type"] == "forecast").any():
            plot_df = plot_df[plot_df["dataset_type"] == "forecast"].copy()
        plot_df["timestamp_str"] = pd.to_datetime(plot_df["timestamp"], utc=True).dt.strftime(
            "%Y-%m-%d %H:%M"
        )
        fig = px.line(
            plot_df,
            x="timestamp_str",
            y="risk_score",
            color="location_name",
            title="Forecast Risk Score Trends (0-100 Scale)",
            labels={"timestamp_str": "UTC Timestamp", "risk_score": "Risk Score (0-100)"},
        )
        fig.write_html(str(output_path))
        return output_path
