"""Data quality analysis report and exploratory visualizations for Module 2."""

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

from config.settings import ALL_WEATHER_PARAMETERS  # noqa: E402
from src.data_preprocessing.data_cleaner import CleaningSummary  # noqa: E402
from src.data_preprocessing.data_validator import ValidationResult  # noqa: E402


class PreprocessingReporter:
    """Generates data quality reports (JSON & Markdown) and diagnostic plots."""

    def __init__(self, logger: logging.Logger | None = None) -> None:
        self.logger = logger or logging.getLogger(__name__)
        sns.set_theme(style="whitegrid", context="notebook")

    def generate_reports(
        self,
        raw_df: pd.DataFrame,
        cleaned_df: pd.DataFrame,
        validation_result: ValidationResult,
        cleaning_summary: CleaningSummary,
        reports_dir: str | Path,
        loaded_files: list[Path] | None = None,
    ) -> dict[str, Any]:
        """Write JSON + Markdown quality reports and all 5 required visualizations."""
        out_dir = Path(reports_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        report_payload: dict[str, Any] = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "input_files": [str(p) for p in (loaded_files or [])],
            "total_records": cleaning_summary.total_input_records,
            "missing_values": {
                "total_before_cleaning": cleaning_summary.total_missing_before,
                "total_after_cleaning": cleaning_summary.total_missing_after,
                "total_imputed": cleaning_summary.missing_values_imputed,
                "before_by_column": cleaning_summary.missing_values_before,
                "after_by_column": cleaning_summary.missing_values_after,
            },
            "duplicate_records": cleaning_summary.duplicate_records_removed,
            "invalid_records": {
                "total_rejected": cleaning_summary.records_rejected,
                "rejection_reasons": cleaning_summary.rejection_reasons,
                "invalid_measurements_nullified": cleaning_summary.invalid_measurements_nullified,
            },
            "outliers": {
                "preserved_in_cleaned_dataset": True,
                "total_outlier_flags": cleaning_summary.total_outlier_flags,
                "extreme_weather_records": cleaning_summary.extreme_weather_records,
                "counts_by_parameter": cleaning_summary.outlier_counts_by_parameter,
            },
            "records_processed_successfully": cleaning_summary.records_processed,
            "validation_summary": validation_result.to_dict(),
        }

        json_path = out_dir / "data_quality_report.json"
        with json_path.open("w", encoding="utf-8") as fh:
            json.dump(report_payload, fh, indent=2)

        md_path = out_dir / "data_quality_report.md"
        md_path.write_text(
            self._build_markdown_report(report_payload), encoding="utf-8"
        )

        plots = {
            "missing_values_distribution": self._plot_missing_values(
                cleaning_summary, out_dir / "missing_values_distribution.png"
            ),
            "temperature_distribution": self._plot_temperature_distribution(
                cleaned_df, out_dir / "temperature_distribution.png"
            ),
            "rainfall_distribution": self._plot_rainfall_distribution(
                cleaned_df, out_dir / "rainfall_distribution.png"
            ),
            "wind_speed_distribution": self._plot_wind_speed_distribution(
                cleaned_df, out_dir / "wind_speed_distribution.png"
            ),
            "correlation_heatmap": self._plot_correlation_heatmap(
                cleaned_df, out_dir / "correlation_heatmap.png"
            ),
        }

        self.logger.info(
            "Generated data quality reports and %d visualization(s) in %s",
            len(plots),
            out_dir,
        )
        return {
            "report_json": json_path,
            "report_markdown": md_path,
            "plots": plots,
            "payload": report_payload,
        }

    @staticmethod
    def _build_markdown_report(payload: dict[str, Any]) -> str:
        """Render human-readable Markdown summary of Module 2 data quality."""
        reasons = payload["invalid_records"]["rejection_reasons"]
        reason_lines = "\n".join(
            f"- **{k}**: {v}" for k, v in reasons.items()
        )
        outlier_lines = "\n".join(
            f"- **{k}**: {v}"
            for k, v in payload["outliers"]["counts_by_parameter"].items()
        )
        missing_lines = "\n".join(
            f"| `{col}` | {cnt} | {payload['missing_values']['after_by_column'].get(col, 0)} |"
            for col, cnt in payload["missing_values"]["before_by_column"].items()
        )

        return f"""# Module 2: Weather Data Quality Report

Generated at (UTC): `{payload['generated_at']}`

## Summary Metrics

| Metric | Value |
| --- | ---: |
| Total Input Records | {payload['total_records']} |
| Records Processed Successfully | {payload['records_processed_successfully']} |
| Records Rejected | {payload['invalid_records']['total_rejected']} |
| Duplicate Records Removed | {payload['duplicate_records']} |
| Missing Values Before Cleaning | {payload['missing_values']['total_before_cleaning']} |
| Missing Values Imputed | {payload['missing_values']['total_imputed']} |
| Missing Values After Cleaning | {payload['missing_values']['total_after_cleaning']} |
| Extreme Weather Records Flagged (Preserved) | {payload['outliers']['extreme_weather_records']} |

## Rejection Reasons Breakdown

{reason_lines}

## Outlier Counts by Parameter (Preserved for Anomaly Tracking)

{outlier_lines}

## Missing Values by Parameter

| Parameter | Before Cleaning | After Cleaning |
| --- | ---: | ---: |
{missing_lines}
"""

    @staticmethod
    def _plot_missing_values(
        cleaning_summary: CleaningSummary, output_path: Path
    ) -> Path:
        """Plot missing & nullified invalid counts across weather parameters."""
        params = list(ALL_WEATHER_PARAMETERS)
        missing_before = [
            cleaning_summary.missing_values_before.get(p, 0) for p in params
        ]
        invalid_nullified = [
            cleaning_summary.invalid_measurements_nullified.get(p, 0) for p in params
        ]
        missing_after = [
            cleaning_summary.missing_values_after.get(p, 0) for p in params
        ]

        plot_df = pd.DataFrame(
            {
                "Parameter": params,
                "Missing Before": missing_before,
                "Invalid Nullified": invalid_nullified,
                "Missing After": missing_after,
            }
        ).melt(id_vars="Parameter", var_name="Stage", value_name="Count")

        fig, ax = plt.subplots(figsize=(11, 5))
        sns.barplot(data=plot_df, x="Parameter", y="Count", hue="Stage", ax=ax)
        ax.set_title("Missing & Invalid Weather Measurements Distribution")
        ax.set_xlabel("Weather Parameter")
        ax.set_ylabel("Record Count")
        ax.tick_params(axis="x", rotation=30)
        fig.tight_layout()
        fig.savefig(output_path, dpi=150)
        plt.close(fig)
        return output_path

    @staticmethod
    def _plot_temperature_distribution(df: pd.DataFrame, output_path: Path) -> Path:
        """Plot 2m temperature distribution across dataset types."""
        fig, ax = plt.subplots(figsize=(10, 5))
        if "dataset_type" in df.columns and df["dataset_type"].nunique() > 1:
            sns.histplot(
                data=df,
                x="temperature_2m",
                hue="dataset_type",
                kde=True,
                bins=30,
                element="step",
                ax=ax,
            )
        else:
            sns.histplot(data=df, x="temperature_2m", kde=True, bins=30, ax=ax)
        ax.set_title("2m Temperature Distribution (°C)")
        ax.set_xlabel("Temperature (°C)")
        ax.set_ylabel("Frequency")
        fig.tight_layout()
        fig.savefig(output_path, dpi=150)
        plt.close(fig)
        return output_path

    @staticmethod
    def _plot_rainfall_distribution(df: pd.DataFrame, output_path: Path) -> Path:
        """Plot hourly precipitation distribution (including wet-hour focus)."""
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

        sns.histplot(data=df, x="precipitation", bins=30, ax=axes[0], color="#2563eb")
        axes[0].set_title("All Hours Precipitation Distribution (mm)")
        axes[0].set_xlabel("Precipitation (mm)")
        axes[0].set_ylabel("Count")

        wet_df = df[df["precipitation"] > 0]
        if not wet_df.empty:
            sns.histplot(
                data=wet_df, x="precipitation", bins=25, kde=True, ax=axes[1], color="#0d9488"
            )
            axes[1].set_title("Wet Hours (> 0 mm) Rainfall Distribution")
        else:
            axes[1].text(
                0.5, 0.5, "No precipitation > 0 mm in dataset", ha="center", va="center"
            )
            axes[1].set_title("Wet Hours (> 0 mm) Rainfall Distribution")
        axes[1].set_xlabel("Precipitation (mm)")
        axes[1].set_ylabel("Count")

        fig.tight_layout()
        fig.savefig(output_path, dpi=150)
        plt.close(fig)
        return output_path

    @staticmethod
    def _plot_wind_speed_distribution(df: pd.DataFrame, output_path: Path) -> Path:
        """Plot wind speed distribution by location."""
        fig, ax = plt.subplots(figsize=(10, 5))
        if "location_name" in df.columns and df["location_name"].nunique() > 1:
            sns.boxplot(data=df, x="location_name", y="wind_speed_10m", ax=ax)
            ax.tick_params(axis="x", rotation=20)
            ax.set_xlabel("Location")
        else:
            sns.histplot(data=df, x="wind_speed_10m", kde=True, bins=25, ax=ax)
            ax.set_xlabel("Wind Speed (km/h)")
        ax.set_title("10m Wind Speed Distribution Across Locations (km/h)")
        ax.set_ylabel("Wind Speed (km/h)")
        fig.tight_layout()
        fig.savefig(output_path, dpi=150)
        plt.close(fig)
        return output_path

    @staticmethod
    def _plot_correlation_heatmap(df: pd.DataFrame, output_path: Path) -> Path:
        """Plot Pearson correlation heatmap across weather and engineered features."""
        candidate_cols = [
            *ALL_WEATHER_PARAMETERS,
            "temperature_difference",
            "daily_temperature_variation",
            "wind_speed_variation",
            "humidity_variation",
            "pressure_variation",
        ]
        cols = [c for c in candidate_cols if c in df.columns]
        corr = df[cols].corr(numeric_only=True).fillna(0.0)

        fig, ax = plt.subplots(figsize=(11, 8.5))
        sns.heatmap(
            corr,
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            center=0.0,
            square=True,
            linewidths=0.5,
            annot_kws={"size": 7},
            ax=ax,
        )
        ax.set_title("Weather & Engineered Features Correlation Heatmap")
        fig.tight_layout()
        fig.savefig(output_path, dpi=150)
        plt.close(fig)
        return output_path
