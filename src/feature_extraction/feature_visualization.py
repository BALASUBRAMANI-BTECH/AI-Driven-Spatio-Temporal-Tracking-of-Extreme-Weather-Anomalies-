"""Visualization and feature analysis reporting for Module 3."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
import pandas as pd
import seaborn as sns

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.feature_extraction.feature_validation import FeatureValidationResult  # noqa: E402


class FeatureVisualizer:
    """Generates Module 3 feature distribution plots and analysis reports."""

    def __init__(self, logger: logging.Logger | None = None) -> None:
        self.logger = logger or logging.getLogger(__name__)
        sns.set_theme(style="whitegrid", context="notebook")

    def generate_all(
        self,
        df: pd.DataFrame,
        validation_result: FeatureValidationResult,
        statistical_summary_df: pd.DataFrame,
        spatial_metadata: dict[str, Any],
        meteorological_baseline: dict[str, Any],
        reports_dir: str | Path,
    ) -> dict[str, Any]:
        """Generate all 6 required feature visualizations and analysis reports."""
        out_dir = Path(reports_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        plots = {
            "temperature_feature_distribution": self._plot_temperature_features(
                df, out_dir / "temperature_feature_distribution.png"
            ),
            "rainfall_feature_distribution": self._plot_rainfall_features(
                df, out_dir / "rainfall_feature_distribution.png"
            ),
            "wind_variation_graphs": self._plot_wind_features(
                df, out_dir / "wind_variation_graphs.png"
            ),
            "temporal_trend_graphs": self._plot_temporal_trends(
                df, out_dir / "temporal_trend_graphs.png"
            ),
            "feature_correlation_heatmap": self._plot_correlation_heatmap(
                df, out_dir / "feature_correlation_heatmap.png"
            ),
            "spatial_distribution_visualization": self._plot_spatial_distribution(
                df, out_dir / "spatial_distribution_visualization.png"
            ),
        }

        stats_csv = out_dir / "statistical_summary.csv"
        statistical_summary_df.to_csv(stats_csv, index=False, encoding="utf-8")

        analysis_payload: dict[str, Any] = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "records_count": int(len(df)),
            "feature_count": int(df.shape[1]),
            "locations": sorted(df["location_name"].astype(str).unique().tolist()),
            "dataset_types": sorted(df["dataset_type"].astype(str).unique().tolist()),
            "spatial_metadata": spatial_metadata,
            "meteorological_baseline": meteorological_baseline,
            "validation": validation_result.to_dict(),
            "plots": {k: str(v) for k, v in plots.items()},
        }

        json_path = out_dir / "feature_analysis_report.json"
        with json_path.open("w", encoding="utf-8") as fh:
            json.dump(analysis_payload, fh, indent=2)

        md_path = out_dir / "feature_analysis_report.md"
        md_path.write_text(
            self._build_markdown_report(analysis_payload), encoding="utf-8"
        )

        self.logger.info(
            "Generated Module 3 feature analysis reports and %d plot(s) in %s",
            len(plots),
            out_dir,
        )
        return {
            "report_json": json_path,
            "report_markdown": md_path,
            "statistical_summary_csv": stats_csv,
            "plots": plots,
        }

    @staticmethod
    def _plot_temperature_features(df: pd.DataFrame, output_path: Path) -> Path:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
        has_variance = (
            df["temperature_anomaly_baseline"].nunique() > 1
            and float(df["temperature_anomaly_baseline"].std()) > 1e-9
        )
        sns.histplot(
            data=df,
            x="temperature_anomaly_baseline",
            hue="dataset_type" if df["dataset_type"].nunique() > 1 and has_variance else None,
            kde=has_variance,
            bins=30,
            ax=axes[0],
        )
        axes[0].axvline(0.0, color="#0f172a", linestyle="--", linewidth=1)
        axes[0].set_title("Temperature Anomaly vs Historical Baseline (°C)")
        axes[0].set_xlabel("Temperature Anomaly (°C)")

        sns.boxplot(
            data=df,
            x="location_name",
            y="daily_temperature_range",
            ax=axes[1],
        )
        axes[1].set_title("Diurnal Temperature Range by Location (°C)")
        axes[1].set_xlabel("Location")
        axes[1].set_ylabel("Daily Temp Range (°C)")
        axes[1].tick_params(axis="x", rotation=20)

        fig.tight_layout()
        fig.savefig(output_path, dpi=150)
        plt.close(fig)
        return output_path

    @staticmethod
    def _plot_rainfall_features(df: pd.DataFrame, output_path: Path) -> Path:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
        sns.histplot(
            data=df, x="precipitation_accum_24h", bins=30, ax=axes[0], color="#0284c7"
        )
        axes[0].set_title("24-Hour Accumulated Precipitation (mm)")
        axes[0].set_xlabel("24h Accumulated Rainfall (mm)")

        sns.countplot(
            data=df, x="rainfall_intensity_level", ax=axes[1], color="#0d9488"
        )
        axes[1].set_title("Rainfall Intensity Tier Distribution (0=Dry..4=Extreme)")
        axes[1].set_xlabel("Intensity Level")
        axes[1].set_ylabel("Observation Count")

        fig.tight_layout()
        fig.savefig(output_path, dpi=150)
        plt.close(fig)
        return output_path

    @staticmethod
    def _plot_wind_features(df: pd.DataFrame, output_path: Path) -> Path:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
        wind_has_var = (
            df["wind_speed_variation"].nunique() > 1
            and float(df["wind_speed_variation"].std()) > 1e-9
        )
        sns.histplot(
            data=df, x="wind_speed_variation", kde=wind_has_var, bins=30, ax=axes[0], color="#7c3aed"
        )
        axes[0].set_title("Hourly Wind Speed Variation (km/h)")
        axes[0].set_xlabel("ΔWind Speed (km/h)")

        sample_df = df if len(df) <= 1500 else df.sample(1500, random_state=42)
        sns.scatterplot(
            data=sample_df,
            x="wind_u_component",
            y="wind_v_component",
            hue="location_name" if sample_df["location_name"].nunique() <= 8 else None,
            alpha=0.6,
            s=22,
            ax=axes[1],
        )
        axes[1].axhline(0, color="#94a3b8", linewidth=0.8)
        axes[1].axvline(0, color="#94a3b8", linewidth=0.8)
        axes[1].set_title("Wind Vector Components (U vs V, km/h)")
        axes[1].set_xlabel("Zonal U Component (km/h)")
        axes[1].set_ylabel("Meridional V Component (km/h)")

        fig.tight_layout()
        fig.savefig(output_path, dpi=150)
        plt.close(fig)
        return output_path

    @staticmethod
    def _plot_temporal_trends(df: pd.DataFrame, output_path: Path) -> Path:
        fig, axes = plt.subplots(2, 1, figsize=(12, 7.2), sharex=True)
        plot_df = df.copy()
        plot_df["timestamp"] = pd.to_datetime(plot_df["timestamp"], utc=True)

        sns.lineplot(
            data=plot_df,
            x="timestamp",
            y="temp_rolling_mean_24h",
            hue="location_name",
            ax=axes[0],
        )
        axes[0].set_title("24-Hour Causal Rolling Mean Temperature Trends (°C)")
        axes[0].set_ylabel("24h Rolling Mean Temp (°C)")

        sns.lineplot(
            data=plot_df,
            x="timestamp",
            y="pressure_rolling_mean_24h",
            hue="location_name",
            legend=False,
            ax=axes[1],
        )
        axes[1].set_title("24-Hour Causal Rolling Mean Surface Pressure Trends (hPa)")
        axes[1].set_xlabel("UTC Timestamp")
        axes[1].set_ylabel("24h Rolling Mean Pressure (hPa)")

        fig.tight_layout()
        fig.savefig(output_path, dpi=150)
        plt.close(fig)
        return output_path

    @staticmethod
    def _plot_correlation_heatmap(df: pd.DataFrame, output_path: Path) -> Path:
        selected = [
            "temperature_2m",
            "daily_temperature_range",
            "temperature_anomaly_baseline",
            "precipitation",
            "precipitation_accum_24h",
            "wind_speed_10m",
            "wind_u_component",
            "wind_v_component",
            "surface_pressure",
            "pressure_tendency_3h",
            "relative_humidity_2m",
            "cloud_cover",
            "temp_zscore",
            "composite_anomaly_zscore",
        ]
        cols = [c for c in selected if c in df.columns]
        corr = df[cols].corr(numeric_only=True).fillna(0.0)

        fig, ax = plt.subplots(figsize=(12, 9.5))
        sns.heatmap(
            corr,
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            center=0.0,
            square=True,
            linewidths=0.4,
            annot_kws={"size": 7},
            ax=ax,
        )
        ax.set_title("Module 3 Extracted Features Correlation Heatmap")
        fig.tight_layout()
        fig.savefig(output_path, dpi=150)
        plt.close(fig)
        return output_path

    @staticmethod
    def _plot_spatial_distribution(df: pd.DataFrame, output_path: Path) -> Path:
        station_summary = (
            df.groupby("location_name", as_index=False)
            .agg(
                latitude=("latitude", "first"),
                longitude=("longitude", "first"),
                mean_temp=("temperature_2m", "mean"),
                max_z=("composite_anomaly_zscore", "max"),
            )
        )

        fig, ax = plt.subplots(figsize=(8.5, 6))
        scatter = ax.scatter(
            station_summary["longitude"],
            station_summary["latitude"],
            c=station_summary["mean_temp"],
            s=120 + station_summary["max_z"].clip(lower=0) * 60,
            cmap="YlOrRd",
            edgecolors="#1e293b",
            linewidth=1.2,
            alpha=0.9,
        )
        for _, row in station_summary.iterrows():
            ax.annotate(
                f"{row['location_name']}\n({row['mean_temp']:.1f}°C)",
                (row["longitude"], row["latitude"]),
                textcoords="offset points",
                xytext=(8, 4),
                fontsize=8.5,
            )
        cbar = fig.colorbar(scatter, ax=ax)
        cbar.set_label("Mean 2m Temperature (°C)")
        ax.set_title("Spatial Distribution of Isolated City Stations (Size = Max |Z-Score|)")
        ax.set_xlabel("Longitude (°E)")
        ax.set_ylabel("Latitude (°N)")
        fig.tight_layout()
        fig.savefig(output_path, dpi=150)
        plt.close(fig)
        return output_path

    @staticmethod
    def _build_markdown_report(payload: dict[str, Any]) -> str:
        val = payload["validation"]
        pruned_lines = (
            "\n".join(
                f"- Removed `{item['removed_column']}` (retained `{item['retained_column']}`): {item['reason']}"
                for item in val["removed_redundant_features"]
            )
            or "- None"
        )
        corr_lines = (
            "\n".join(
                f"- `{p['feature_a']}` vs `{p['feature_b']}`: |r|={p['abs_correlation']} ({p['decision']} — {p['rationale']})"
                for p in val["high_correlation_pairs"][:20]
            )
            or "- None exceeding threshold"
        )
        return f"""# Module 3: Weather Feature Extraction Analysis Report

Generated at (UTC): `{payload['generated_at']}`

## Dataset Summary

- **Records**: {payload['records_count']}
- **Extracted Feature Columns**: {payload['feature_count']}
- **Locations ({len(payload['locations'])})**: {', '.join(payload['locations'])}
- **Dataset Types**: {', '.join(payload['dataset_types'])}
- **Spatial Topology**: `{payload['spatial_metadata']['spatial_topology']}` ({payload['spatial_metadata']['note']})

## Validation & Feature Selection

- **Leakage Checks Passed**: {val['leakage_checks_passed']}
- **Constant Features Identified**: {', '.join(val['constant_features_detected']) or 'None'}

### Redundant Alias Features Pruned

{pruned_lines}

### High Correlation Pairs Documented (Top 20)

{corr_lines}
"""
