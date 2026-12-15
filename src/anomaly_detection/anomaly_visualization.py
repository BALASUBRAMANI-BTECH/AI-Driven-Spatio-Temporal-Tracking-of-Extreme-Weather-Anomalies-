"""Visualizations for Module 4: AI-Based Weather Anomaly Detection."""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib
import pandas as pd
import seaborn as sns

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


class AnomalyVisualizer:
    """Generates all 7 diagnostic charts in ``data/processed/anomaly_reports/``."""

    def __init__(self, logger: logging.Logger | None = None) -> None:
        self.logger = logger or logging.getLogger(__name__)
        sns.set_theme(style="whitegrid", context="notebook")

    def generate_all(
        self,
        df: pd.DataFrame,
        comparison_df: pd.DataFrame,
        reports_dir: str | Path,
    ) -> dict[str, Path]:
        """Create and save all 7 anomaly visualizations."""
        out_dir = Path(reports_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        plots = {
            "normal_vs_anomaly_distribution": self._plot_normal_vs_anomaly(
                df, out_dir / "normal_vs_anomaly_distribution.png"
            ),
            "temperature_anomaly_graph": self._plot_temperature_anomalies(
                df, out_dir / "temperature_anomaly_graph.png"
            ),
            "rainfall_anomaly_graph": self._plot_rainfall_anomalies(
                df, out_dir / "rainfall_anomaly_graph.png"
            ),
            "wind_speed_anomaly_graph": self._plot_wind_anomalies(
                df, out_dir / "wind_speed_anomaly_graph.png"
            ),
            "anomaly_score_distribution": self._plot_score_distributions(
                df, out_dir / "anomaly_score_distribution.png"
            ),
            "model_comparison_chart": self._plot_model_comparison(
                comparison_df, out_dir / "model_comparison_chart.png"
            ),
            "geographical_anomaly_distribution": self._plot_geographical_anomalies(
                df, out_dir / "geographical_anomaly_distribution.png"
            ),
        }

        self.logger.info(
            "Generated %d Module 4 anomaly visualization(s) in %s",
            len(plots),
            out_dir,
        )
        return plots

    @staticmethod
    def _plot_normal_vs_anomaly(df: pd.DataFrame, output_path: Path) -> Path:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
        counts = df["anomaly_prediction"].map({0: "Normal (0)", 1: "Anomaly (1)"})
        sns.countplot(x=counts, ax=axes[0], color="#2563eb")
        axes[0].set_title("Normal vs Detected ML Anomalies (Isolation Forest)")
        axes[0].set_xlabel("Prediction Class")
        axes[0].set_ylabel("Observation Count")

        sev_order = [
            s
            for s in ("Normal", "Moderate", "Severe", "Extreme")
            if s in df["severity_level"].unique()
        ]
        sns.countplot(
            data=df, x="severity_level", order=sev_order, ax=axes[1], color="#0d9488"
        )
        axes[1].set_title("Weather Severity Classification Distribution")
        axes[1].set_xlabel("Severity Level")
        axes[1].set_ylabel("Observation Count")

        fig.tight_layout()
        fig.savefig(output_path, dpi=150)
        plt.close(fig)
        return output_path

    @staticmethod
    def _plot_temperature_anomalies(df: pd.DataFrame, output_path: Path) -> Path:
        fig, ax = plt.subplots(figsize=(12, 5))
        plot_df = df.copy()
        plot_df["timestamp"] = pd.to_datetime(plot_df["timestamp"], utc=True)

        normal = plot_df[plot_df["anomaly_prediction"] == 0]
        anom = plot_df[plot_df["anomaly_prediction"] == 1]

        ax.scatter(
            normal["timestamp"],
            normal["temperature_2m"],
            s=8,
            alpha=0.35,
            color="#64748b",
            label="Normal",
        )
        if not anom.empty:
            ax.scatter(
                anom["timestamp"],
                anom["temperature_2m"],
                s=28,
                alpha=0.9,
                color="#dc2626",
                label="Detected Anomaly",
            )
        ax.set_title("2m Temperature Observations: Normal vs Detected Anomalies")
        ax.set_xlabel("UTC Timestamp")
        ax.set_ylabel("Temperature (°C)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_path, dpi=150)
        plt.close(fig)
        return output_path

    @staticmethod
    def _plot_rainfall_anomalies(df: pd.DataFrame, output_path: Path) -> Path:
        fig, ax = plt.subplots(figsize=(10, 5))
        plot_df = df.copy()
        plot_df["Label"] = plot_df["anomaly_prediction"].map(
            {0: "Normal", 1: "Anomaly"}
        )
        x_col = (
            "precipitation_accum_24h"
            if "precipitation_accum_24h" in plot_df.columns
            else "precipitation"
        )
        sns.scatterplot(
            data=plot_df,
            x=x_col,
            y="precipitation",
            hue="Label",
            palette={"Normal": "#3b82f6", "Anomaly": "#dc2626"},
            alpha=0.75,
            s=30,
            ax=ax,
        )
        ax.set_title("Rainfall Anomaly Pattern (Hourly vs 24h Accumulation)")
        ax.set_xlabel("24h Accumulated Rainfall (mm)")
        ax.set_ylabel("Hourly Precipitation (mm/h)")
        fig.tight_layout()
        fig.savefig(output_path, dpi=150)
        plt.close(fig)
        return output_path

    @staticmethod
    def _plot_wind_anomalies(df: pd.DataFrame, output_path: Path) -> Path:
        fig, ax = plt.subplots(figsize=(11, 5))
        plot_df = df.copy()
        plot_df["Label"] = plot_df["anomaly_prediction"].map(
            {0: "Normal", 1: "Anomaly"}
        )
        sns.stripplot(
            data=plot_df,
            x="location_name",
            y="wind_speed_10m",
            hue="Label",
            palette={"Normal": "#64748b", "Anomaly": "#ea580c"},
            alpha=0.55,
            size=4,
            jitter=0.25,
            ax=ax,
        )
        ax.set_title("10m Wind Speed Anomalies by Location (km/h)")
        ax.set_xlabel("Location")
        ax.set_ylabel("Wind Speed (km/h)")
        ax.tick_params(axis="x", rotation=20)
        fig.tight_layout()
        fig.savefig(output_path, dpi=150)
        plt.close(fig)
        return output_path

    @staticmethod
    def _plot_score_distributions(df: pd.DataFrame, output_path: Path) -> Path:
        score_cols = {
            "IsolationForest": "iforest_anomaly_score",
            "LocalOutlierFactor": "lof_anomaly_score",
            "OneClassSVM": "ocsvm_anomaly_score",
        }
        available = {k: v for k, v in score_cols.items() if v in df.columns}
        melted = df[list(available.values())].rename(
            columns={v: k for k, v in available.items()}
        ).melt(var_name="Model", value_name="Normalized Anomaly Score")

        fig, ax = plt.subplots(figsize=(10, 5))
        sns.histplot(
            data=melted,
            x="Normalized Anomaly Score",
            hue="Model",
            bins=30,
            element="step",
            stat="density",
            common_norm=False,
            ax=ax,
        )
        ax.set_title("Normalized Anomaly Score Distributions Across Models")
        ax.set_xlabel("Normalized Anomaly Score [0, 1] (Higher = More Anomalous)")
        fig.tight_layout()
        fig.savefig(output_path, dpi=150)
        plt.close(fig)
        return output_path

    @staticmethod
    def _plot_model_comparison(
        comparison_df: pd.DataFrame, output_path: Path
    ) -> Path:
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))

        sns.barplot(
            data=comparison_df,
            x="model_name",
            y="detected_anomalies",
            ax=axes[0],
            color="#2563eb",
        )
        axes[0].set_title("Detected Anomalies Count")
        axes[0].set_xlabel("Model")
        axes[0].set_ylabel("Count")
        axes[0].tick_params(axis="x", rotation=15)

        sns.barplot(
            data=comparison_df,
            x="model_name",
            y="agreement_with_iforest_pct",
            ax=axes[1],
            color="#16a34a",
        )
        axes[1].set_title("Agreement vs Isolation Forest (%)")
        axes[1].set_xlabel("Model")
        axes[1].set_ylabel("Agreement (%)")
        axes[1].set_ylim(0, 105)
        axes[1].tick_params(axis="x", rotation=15)

        sns.barplot(
            data=comparison_df,
            x="model_name",
            y="training_time_seconds",
            ax=axes[2],
            color="#9333ea",
        )
        axes[2].set_title("Training Time (seconds)")
        axes[2].set_xlabel("Model")
        axes[2].set_ylabel("Seconds")
        axes[2].tick_params(axis="x", rotation=15)

        fig.tight_layout()
        fig.savefig(output_path, dpi=150)
        plt.close(fig)
        return output_path

    @staticmethod
    def _plot_geographical_anomalies(df: pd.DataFrame, output_path: Path) -> Path:
        geo = df.groupby("location_name", as_index=False).agg(
            latitude=("latitude", "first"),
            longitude=("longitude", "first"),
            anomaly_count=("anomaly_prediction", "sum"),
            hazard_count=("is_meteorological_hazard", "sum"),
            mean_score=("anomaly_score", "mean"),
        )

        fig, ax = plt.subplots(figsize=(8.5, 6))
        scatter = ax.scatter(
            geo["longitude"],
            geo["latitude"],
            c=geo["mean_score"],
            s=100 + geo["anomaly_count"] * 8,
            cmap="Reds",
            edgecolors="#0f172a",
            linewidth=1.2,
            alpha=0.9,
        )
        for _, row in geo.iterrows():
            ax.annotate(
                f"{row['location_name']}\n(anom={int(row['anomaly_count'])}, haz={int(row['hazard_count'])})",
                (row["longitude"], row["latitude"]),
                textcoords="offset points",
                xytext=(8, 4),
                fontsize=8.5,
            )
        cbar = fig.colorbar(scatter, ax=ax)
        cbar.set_label("Mean Anomaly Score")
        ax.set_title("Geographical Distribution of Detected Weather Anomalies")
        ax.set_xlabel("Longitude (°E)")
        ax.set_ylabel("Latitude (°N)")
        fig.tight_layout()
        fig.savefig(output_path, dpi=150)
        plt.close(fig)
        return output_path
