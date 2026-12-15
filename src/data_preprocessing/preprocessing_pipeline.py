"""End-to-end orchestration pipeline for Module 2: Weather Data Preprocessing."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from config.settings import Settings, get_settings
from src.data_collection.logger import get_logger
from src.data_preprocessing.data_cleaner import WeatherDataCleaner
from src.data_preprocessing.data_loader import WeatherDataLoader
from src.data_preprocessing.data_transformer import WeatherDataTransformer
from src.data_preprocessing.data_validator import WeatherDataValidator
from src.data_preprocessing.feature_engineering import WeatherFeatureEngineer
from src.data_preprocessing.preprocessing_report import PreprocessingReporter


class WeatherPreprocessingPipeline:
    """Connects Module 1 weather outputs to Module 2 cleaning, features, scaling & reports."""

    def __init__(
        self,
        settings: Settings | None = None,
        loader: WeatherDataLoader | None = None,
        validator: WeatherDataValidator | None = None,
        cleaner: WeatherDataCleaner | None = None,
        feature_engineer: WeatherFeatureEngineer | None = None,
        transformer: WeatherDataTransformer | None = None,
        reporter: PreprocessingReporter | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.logger = logger or get_logger(
            name="weather_data_preprocessing",
            logs_dir=self.settings.logs_dir,
            log_level=self.settings.log_level,
        )
        self.loader = loader or WeatherDataLoader(
            raw_dir=self.settings.data_raw_dir,
            processed_dir=self.settings.data_processed_dir,
            logger=self.logger,
        )
        self.validator = validator or WeatherDataValidator(logger=self.logger)
        self.cleaner = cleaner or WeatherDataCleaner(logger=self.logger)
        self.feature_engineer = feature_engineer or WeatherFeatureEngineer(
            logger=self.logger
        )
        self.transformer = transformer or WeatherDataTransformer(logger=self.logger)
        self.reporter = reporter or PreprocessingReporter(logger=self.logger)

    def run(
        self,
        source_mode: str = "auto",
        explicit_files: list[str | Path] | None = None,
    ) -> dict[str, Any]:
        """Execute Module 2 preprocessing end-to-end without altering Module 1 inputs."""
        self.logger.info("Starting Module 2: Weather Data Preprocessing (mode=%s)", source_mode)

        # 1. Load Module 1 outputs
        raw_df, loaded_files = self.loader.load_weather_data(
            source_mode=source_mode,
            explicit_files=explicit_files,
        )

        # 2. Validate incoming weather dataset
        validation_result = self.validator.validate(raw_df)

        # 3. Clean data (impute missing values, remove duplicates/invalid rows, flag outliers)
        cleaned_base_df, cleaning_summary = self.cleaner.clean(raw_df)

        # 4. Engineer temporal & meteorological features
        cleaned_featured_df = self.feature_engineer.engineer_features(cleaned_base_df)

        # 5. Save cleaned dataset
        cleaned_csv_path = self.settings.data_processed_dir / "cleaned_weather_data.csv"
        self._save_dataframe_csv(cleaned_featured_df, cleaned_csv_path)

        # 6. Fit & transform (historical-only fit when available) + save ML-ready dataset & artifacts
        ml_ready_df = self.transformer.fit_transform(cleaned_featured_df)
        ml_csv_path = self.settings.data_processed_dir / "ml_ready_weather_data.csv"
        self._save_dataframe_csv(ml_ready_df, ml_csv_path)

        artifacts_dir = self.settings.data_processed_dir / "preprocessing_artifacts"
        saved_artifacts = self.transformer.save_artifacts(artifacts_dir)

        # 7. Generate data quality report and visualizations
        reports_dir = self.settings.data_processed_dir / "reports"
        report_outputs = self.reporter.generate_reports(
            raw_df=raw_df,
            cleaned_df=cleaned_featured_df,
            validation_result=validation_result,
            cleaning_summary=cleaning_summary,
            reports_dir=reports_dir,
            loaded_files=loaded_files,
        )

        cli_summary = self._format_cli_summary(
            cleaning_summary=cleaning_summary.to_dict(),
            cleaned_csv_path=cleaned_csv_path,
            ml_csv_path=ml_csv_path,
            artifacts_dir=artifacts_dir,
            report_outputs=report_outputs,
            fitted_on_historical_only=self.transformer.fitted_on_historical_only,
            ml_shape=ml_ready_df.shape,
        )

        return {
            "loaded_files": [str(p) for p in loaded_files],
            "validation": validation_result.to_dict(),
            "cleaning": cleaning_summary.to_dict(),
            "cleaned_csv": str(cleaned_csv_path),
            "ml_ready_csv": str(ml_csv_path),
            "artifacts": {k: str(v) for k, v in saved_artifacts.items()},
            "reports": {
                "json": str(report_outputs["report_json"]),
                "markdown": str(report_outputs["report_markdown"]),
                "plots": {k: str(v) for k, v in report_outputs["plots"].items()},
            },
            "cli_summary": cli_summary,
        }

    def _save_dataframe_csv(self, df: pd.DataFrame, path: Path) -> None:
        """Persist DataFrame with standardized UTC ISO-8601 timestamp formatting."""
        path.parent.mkdir(parents=True, exist_ok=True)
        serializable = df.copy()
        for dt_col in ("timestamp", "collected_at"):
            if dt_col in serializable.columns:
                serializable[dt_col] = pd.to_datetime(
                    serializable[dt_col], utc=True
                ).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        serializable.to_csv(path, index=False, encoding="utf-8")
        self.logger.info("Saved %s (%d rows, %d cols)", path, len(serializable), serializable.shape[1])

    @staticmethod
    def _format_cli_summary(
        cleaning_summary: dict[str, Any],
        cleaned_csv_path: Path,
        ml_csv_path: Path,
        artifacts_dir: Path,
        report_outputs: dict[str, Any],
        fitted_on_historical_only: bool,
        ml_shape: tuple[int, int],
    ) -> str:
        lines = [
            "=" * 74,
            "MODULE 2: WEATHER DATA PREPROCESSING - SUMMARY REPORT",
            "=" * 74,
            f"Total Input Records          : {cleaning_summary['total_input_records']}",
            f"Records Processed            : {cleaning_summary['records_processed']}",
            f"Records Rejected             : {cleaning_summary['records_rejected']}",
            f"Duplicates Removed           : {cleaning_summary['duplicate_records_removed']}",
            f"Missing Values (Before/After): {cleaning_summary['total_missing_before']} -> {cleaning_summary['total_missing_after']} (Imputed: {cleaning_summary['missing_values_imputed']})",
            f"Extreme Weather Events Flagged: {cleaning_summary['extreme_weather_records']} (preserved)",
            f"Scaler Fit Scope             : {'Historical Only (leakage-free)' if fitted_on_historical_only else 'All Available Records'}",
            f"ML-Ready Dataset Shape       : {ml_shape[0]} rows x {ml_shape[1]} columns",
            "-" * 74,
            f"Cleaned CSV                  : {cleaned_csv_path}",
            f"ML-Ready CSV                 : {ml_csv_path}",
            f"Preprocessing Artifacts      : {artifacts_dir}",
            f"Quality Report (JSON)        : {report_outputs['report_json']}",
            f"Quality Report (Markdown)    : {report_outputs['report_markdown']}",
            f"Visualizations Generated     : {len(report_outputs['plots'])} PNG files",
            "=" * 74,
        ]
        return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for Module 2 preprocessing pipeline."""
    parser = argparse.ArgumentParser(
        description="Module 2: Preprocess Module 1 weather datasets for ML & Module 3."
    )
    parser.add_argument(
        "--source",
        choices=("auto", "csv", "json", "both"),
        default="auto",
        help="Input discovery mode for Module 1 data (default: auto).",
    )
    args = parser.parse_args(argv)

    pipeline = WeatherPreprocessingPipeline()
    result = pipeline.run(source_mode=args.source)
    print(result["cli_summary"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
