"""End-to-end orchestration pipeline for Module 3: Weather Feature Extraction."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from config.settings import Settings, get_settings
from src.data_collection.logger import get_logger
from src.data_preprocessing.data_transformer import WeatherDataTransformer
from src.feature_extraction.exceptions import FeatureInputValidationError
from src.feature_extraction.feature_validation import FeatureValidator
from src.feature_extraction.feature_visualization import FeatureVisualizer
from src.feature_extraction.meteorological_features import (
    REQUIRED_METEOROLOGICAL_COLUMNS,
    MeteorologicalFeatureExtractor,
)
from src.feature_extraction.spatial_features import SpatialFeatureExtractor
from src.feature_extraction.statistical_features import StatisticalFeatureExtractor
from src.feature_extraction.temporal_features import TemporalFeatureExtractor

REQUIRED_INPUT_COLUMNS: tuple[str, ...] = (
    *REQUIRED_METEOROLOGICAL_COLUMNS,
    "latitude",
    "longitude",
)


class WeatherFeatureExtractionPipeline:
    """Connects Module 2 outputs to meteorological, temporal, spatial & statistical extraction."""

    def __init__(
        self,
        settings: Settings | None = None,
        meteorological_extractor: MeteorologicalFeatureExtractor | None = None,
        temporal_extractor: TemporalFeatureExtractor | None = None,
        spatial_extractor: SpatialFeatureExtractor | None = None,
        statistical_extractor: StatisticalFeatureExtractor | None = None,
        validator: FeatureValidator | None = None,
        visualizer: FeatureVisualizer | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.logger = logger or get_logger(
            name="weather_feature_extraction",
            logs_dir=self.settings.logs_dir,
            log_level=self.settings.log_level,
        )
        self.meteorological_extractor = (
            meteorological_extractor or MeteorologicalFeatureExtractor(logger=self.logger)
        )
        self.temporal_extractor = temporal_extractor or TemporalFeatureExtractor(
            logger=self.logger
        )
        self.spatial_extractor = spatial_extractor or SpatialFeatureExtractor(
            logger=self.logger
        )
        self.statistical_extractor = (
            statistical_extractor or StatisticalFeatureExtractor(logger=self.logger)
        )
        self.validator = validator or FeatureValidator(logger=self.logger)
        self.visualizer = visualizer or FeatureVisualizer(logger=self.logger)

    def run(
        self,
        input_csv_path: str | Path | None = None,
        artifacts_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """Execute Module 3 feature extraction pipeline on Module 2 output."""
        source_path = (
            Path(input_csv_path)
            if input_csv_path
            else (self.settings.data_processed_dir / "ml_ready_weather_data.csv")
        )
        if not source_path.is_file():
            raise FeatureInputValidationError(
                f"Module 2 input dataset not found: {source_path}"
            )

        self.logger.info("Starting Module 3: Weather Feature Extraction from %s", source_path)
        raw_df = pd.read_csv(source_path, encoding="utf-8")
        self._validate_input_columns(raw_df)

        # Recover physical units if Module 2 input was scaled via preprocessing_artifacts
        resolved_artifacts = (
            Path(artifacts_dir)
            if artifacts_dir
            else (self.settings.data_processed_dir / "preprocessing_artifacts")
        )
        physical_df, recovered_physical_units = self._recover_physical_units_if_scaled(
            raw_df, resolved_artifacts
        )

        # Extract features across all four scientific dimensions
        df_meteo = self.meteorological_extractor.extract(physical_df)
        df_temporal = self.temporal_extractor.extract(df_meteo)
        df_spatial = self.spatial_extractor.extract(df_temporal)
        df_stats, summary_stats_df = self.statistical_extractor.extract(df_spatial)

        # Validate, prune redundant exact aliases, and build feature dictionary
        final_df, validation_result, feature_dict_df = (
            self.validator.validate_and_select(
                df_stats,
                statistical_historical_only=self.statistical_extractor.fitted_on_historical_only,
            )
        )

        # Save primary Module 3 CSV outputs
        features_csv_path = (
            self.settings.data_processed_dir / "extracted_weather_features.csv"
        )
        self._save_dataframe_csv(final_df, features_csv_path)

        dict_csv_path = self.settings.data_processed_dir / "feature_dictionary.csv"
        feature_dict_df.to_csv(dict_csv_path, index=False, encoding="utf-8")
        self.logger.info("Saved feature dictionary (%d features) to %s", len(feature_dict_df), dict_csv_path)

        # Save reports, statistical summary, and visualizations
        reports_dir = self.settings.data_processed_dir / "feature_reports"
        report_outputs = self.visualizer.generate_all(
            df=final_df,
            validation_result=validation_result,
            statistical_summary_df=summary_stats_df,
            spatial_metadata=self.spatial_extractor.get_metadata(),
            meteorological_baseline=self.meteorological_extractor.get_baseline_summary(),
            reports_dir=reports_dir,
        )

        # Save reusable feature extraction configuration for Module 4
        config_path = reports_dir / "feature_extraction_config.json"
        config_payload = {
            "source_input": str(source_path),
            "recovered_physical_units_from_module2_scalers": recovered_physical_units,
            "feature_columns": final_df.columns.tolist(),
            "spatial_metadata": self.spatial_extractor.get_metadata(),
            "meteorological_baseline": self.meteorological_extractor.get_baseline_summary(),
            "statistical_historical_only": self.statistical_extractor.fitted_on_historical_only,
        }
        with config_path.open("w", encoding="utf-8") as fh:
            json.dump(config_payload, fh, indent=2)

        cli_summary = self._format_cli_summary(
            final_df=final_df,
            features_csv_path=features_csv_path,
            dict_csv_path=dict_csv_path,
            report_outputs=report_outputs,
            config_path=config_path,
            recovered_units=recovered_physical_units,
            pruned_count=len(validation_result.removed_redundant_features),
        )

        return {
            "input_csv": str(source_path),
            "recovered_physical_units": recovered_physical_units,
            "extracted_features_csv": str(features_csv_path),
            "feature_dictionary_csv": str(dict_csv_path),
            "feature_config_json": str(config_path),
            "reports": {
                "json": str(report_outputs["report_json"]),
                "markdown": str(report_outputs["report_markdown"]),
                "statistical_summary_csv": str(report_outputs["statistical_summary_csv"]),
                "plots": {k: str(v) for k, v in report_outputs["plots"].items()},
            },
            "validation": validation_result.to_dict(),
            "cli_summary": cli_summary,
        }

    @staticmethod
    def _validate_input_columns(df: pd.DataFrame) -> None:
        if df.empty:
            raise FeatureInputValidationError("Input weather dataset is empty.")
        missing = [c for c in REQUIRED_INPUT_COLUMNS if c not in df.columns]
        if missing:
            raise FeatureInputValidationError(
                f"Module 2 input missing required columns: {missing}"
            )

    def _recover_physical_units_if_scaled(
        self, df: pd.DataFrame, artifacts_dir: Path
    ) -> tuple[pd.DataFrame, bool]:
        """Inverse-transform Module 2 scaled columns back to physical units if needed."""
        working = df.copy()
        config_path = artifacts_dir / "preprocessing_config.json"
        if not config_path.is_file():
            return working, False

        # Detect scaled values (Module 2 StandardScaler sets surface_pressure near 0,
        # whereas physical surface pressure is ~500-1100 hPa; MinMax scales wind_direction to [0,1]).
        is_scaled = (
            float(working["surface_pressure"].abs().mean()) < 100.0
            or float(working["wind_direction_10m"].max()) <= 1.05
        )
        if not is_scaled:
            return working, False

        transformer = WeatherDataTransformer.load(artifacts_dir, logger=self.logger)
        if (
            transformer.standard_scaler is not None
            and transformer.standard_features
            and all(c in working.columns for c in transformer.standard_features)
        ):
            working[transformer.standard_features] = (
                transformer.standard_scaler.inverse_transform(
                    working[transformer.standard_features].astype(float)
                )
            )
        if (
            transformer.minmax_scaler is not None
            and transformer.minmax_features
            and all(c in working.columns for c in transformer.minmax_features)
        ):
            working[transformer.minmax_features] = (
                transformer.minmax_scaler.inverse_transform(
                    working[transformer.minmax_features].astype(float)
                )
            )

        self.logger.info(
            "Recovered physical weather units using Module 2 artifacts in %s",
            artifacts_dir,
        )
        return working, True

    def _save_dataframe_csv(self, df: pd.DataFrame, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        serializable = df.copy()
        for dt_col in ("timestamp", "collected_at"):
            if dt_col in serializable.columns:
                serializable[dt_col] = pd.to_datetime(
                    serializable[dt_col], utc=True
                ).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        serializable.to_csv(path, index=False, encoding="utf-8")
        self.logger.info(
            "Saved %s (%d rows, %d cols)", path, len(serializable), serializable.shape[1]
        )

    @staticmethod
    def _format_cli_summary(
        final_df: pd.DataFrame,
        features_csv_path: Path,
        dict_csv_path: Path,
        report_outputs: dict[str, Any],
        config_path: Path,
        recovered_units: bool,
        pruned_count: int,
    ) -> str:
        lines = [
            "=" * 74,
            "MODULE 3: WEATHER FEATURE EXTRACTION - SUMMARY REPORT",
            "=" * 74,
            f"Records Processed            : {len(final_df)}",
            f"Final Feature Count          : {final_df.shape[1]} columns",
            f"Redundant Aliases Pruned     : {pruned_count}",
            f"Physical Units Recovered     : {recovered_units}",
            f"Locations                    : {final_df['location_name'].nunique()}",
            "-" * 74,
            f"Extracted Features CSV       : {features_csv_path}",
            f"Feature Dictionary CSV       : {dict_csv_path}",
            f"Feature Config JSON          : {config_path}",
            f"Analysis Report (JSON)       : {report_outputs['report_json']}",
            f"Analysis Report (Markdown)   : {report_outputs['report_markdown']}",
            f"Statistical Summary CSV      : {report_outputs['statistical_summary_csv']}",
            f"Visualizations Generated     : {len(report_outputs['plots'])} PNG files",
            "=" * 74,
        ]
        return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for Module 3 feature extraction."""
    parser = argparse.ArgumentParser(
        description="Module 3: Extract meteorological, temporal, spatial & statistical features."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Optional path to Module 2 ml_ready_weather_data.csv.",
    )
    args = parser.parse_args(argv)

    pipeline = WeatherFeatureExtractionPipeline()
    result = pipeline.run(input_csv_path=args.input)
    print(result["cli_summary"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
