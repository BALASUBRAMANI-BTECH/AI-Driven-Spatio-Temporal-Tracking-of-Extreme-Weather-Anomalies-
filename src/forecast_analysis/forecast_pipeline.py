"""End-to-end orchestration pipeline for Module 6: Medium-Range Forecast Analysis."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from config.settings import Settings, get_settings
from src.data_collection.logger import get_logger
from src.forecast_analysis.forecast_anomaly_detection import ForecastAnomalyDetector
from src.forecast_analysis.forecast_feature_engineering import ForecastFeatureBuilder
from src.forecast_analysis.forecast_loader import ForecastDataLoader
from src.forecast_analysis.forecast_risk_assessment import (
    ForecastRiskAssessor,
    RiskThresholds,
)
from src.forecast_analysis.forecast_trend_analysis import ForecastTrendAnalyzer
from src.forecast_analysis.forecast_visualization import ForecastVisualizer
from src.forecast_analysis.historical_comparison import HistoricalBaselineComparator


class MediumRangeForecastPipeline:
    """Integrates Modules 1-5 for medium-range forecast anomaly & risk analysis."""

    def __init__(
        self,
        settings: Settings | None = None,
        thresholds: RiskThresholds | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.logger = logger or get_logger(
            name="forecast_analysis",
            logs_dir=self.settings.logs_dir,
            log_level=self.settings.log_level,
        )
        self.loader = ForecastDataLoader(
            processed_dir=self.settings.data_processed_dir,
            logger=self.logger,
        )
        self.comparator = HistoricalBaselineComparator(logger=self.logger)
        self.feature_builder = ForecastFeatureBuilder(logger=self.logger)
        self.trend_analyzer = ForecastTrendAnalyzer(logger=self.logger)
        self.risk_assessor = ForecastRiskAssessor(
            thresholds=thresholds, logger=self.logger
        )
        self.visualizer = ForecastVisualizer(logger=self.logger)

    def run(
        self,
        forecast_csv_path: str | Path | None = None,
        historical_csv_path: str | Path | None = None,
        tracks_csv_path: str | Path | None = None,
        models_dir: str | Path | None = None,
        output_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """Execute Module 6 medium-range forecast analysis end-to-end."""
        resolved_models_dir = (
            Path(models_dir)
            if models_dir
            else (self.settings.project_root / "models" / "anomaly_detection")
        )
        out_dir = (
            Path(output_dir)
            if output_dir
            else (self.settings.data_processed_dir / "forecast_analysis")
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        viz_dir = out_dir / "visualizations"

        self.logger.info("Starting Module 6: Medium-Range Weather Forecast Analysis")

        # 1. Load & validate separated forecast, historical & Module 5 tracking data
        bundle = self.loader.load(
            forecast_csv_path=forecast_csv_path,
            historical_csv_path=historical_csv_path,
            tracks_csv_path=tracks_csv_path,
        )

        # 2. Historical baseline comparison (zero forecast leakage into baselines)
        forecast_with_hist_df, comparison_df = self.comparator.fit_and_compare(
            bundle.forecast_df, bundle.historical_df
        )

        # 3. Engineer forecast features aligned with Module 4's trained schema
        forecast_features_df = self.feature_builder.build_features(
            forecast_with_hist_df, self.comparator
        )

        # 4. Load & apply Module 4's pre-trained Isolation Forest (no retraining)
        detector = ForecastAnomalyDetector(
            models_dir=resolved_models_dir, logger=self.logger
        )
        detector.load_models()
        scored_df = detector.detect(forecast_features_df)

        # 5. Forecast trend analysis
        daily_df, trends_df = self.trend_analyzer.analyze(scored_df)

        # 6. Configurable 5-tier risk classification + Module 5 track linkage
        assessed_df = self.risk_assessor.assess(scored_df, tracks_df=bundle.tracks_df)
        summary_df = self.risk_assessor.build_location_summary(
            assessed_df=assessed_df,
            trends_df=trends_df,
            comparison_df=comparison_df,
        )

        # 7. Save structured Module 6 CSV & JSON outputs
        anomalies_csv_path = out_dir / "forecast_anomalies.csv"
        self._save_dataframe_csv(assessed_df, anomalies_csv_path)

        summary_csv_path = out_dir / "forecast_summary.csv"
        summary_df.to_csv(summary_csv_path, index=False, encoding="utf-8")

        comparison_csv_path = out_dir / "historical_comparison.csv"
        comparison_df.to_csv(comparison_csv_path, index=False, encoding="utf-8")

        # 8. Generate interactive Plotly visualizations
        plots = self.visualizer.generate_all(
            assessed_df=assessed_df,
            daily_df=daily_df,
            comparison_df=comparison_df,
            summary_df=summary_df,
            viz_dir=viz_dir,
        )

        # 9. Save forecast_risk_report.json
        report_json_path = out_dir / "forecast_risk_report.json"
        report_payload = self._build_report_payload(
            bundle_metadata=bundle.metadata,
            assessed_df=assessed_df,
            summary_df=summary_df,
            trends_df=trends_df,
            comparison_df=comparison_df,
            plots=plots,
        )
        with report_json_path.open("w", encoding="utf-8") as fh:
            json.dump(report_payload, fh, indent=2)

        cli_summary = self._format_cli_summary(
            bundle_metadata=bundle.metadata,
            assessed_df=assessed_df,
            anomalies_csv=anomalies_csv_path,
            summary_csv=summary_csv_path,
            comparison_csv=comparison_csv_path,
            report_json=report_json_path,
            plots_count=len(plots),
        )

        return {
            "forecast_anomalies_csv": str(anomalies_csv_path),
            "forecast_summary_csv": str(summary_csv_path),
            "historical_comparison_csv": str(comparison_csv_path),
            "forecast_risk_report_json": str(report_json_path),
            "visualizations": {k: str(v) for k, v in plots.items()},
            "report": report_payload,
            "cli_summary": cli_summary,
        }

    def _build_report_payload(
        self,
        bundle_metadata: dict[str, Any],
        assessed_df: pd.DataFrame,
        summary_df: pd.DataFrame,
        trends_df: pd.DataFrame,
        comparison_df: pd.DataFrame,
        plots: dict[str, Path],
    ) -> dict[str, Any]:
        risk_dist = {
            str(k): int(v)
            for k, v in assessed_df["risk_classification"].value_counts().items()
        }
        return {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "forecast_metadata": bundle_metadata,
            "historical_comparison_sufficiency": self.comparator.sufficiency_summary,
            "model_used": "IsolationForest (pre-trained Module 4)",
            "total_forecast_records": int(len(assessed_df)),
            "potential_anomalies_detected": int(assessed_df["anomaly_prediction"].sum()),
            "potential_meteorological_hazards": int(
                assessed_df["is_potential_meteorological_hazard"].sum()
            ),
            "official_weather_warnings_issued": False,
            "risk_distribution": risk_dist,
            "risk_configuration": self.risk_assessor.get_config(),
            "location_summary": summary_df.to_dict(orient="records"),
            "location_trends": trends_df.to_dict(orient="records"),
            "historical_comparison": comparison_df.to_dict(orient="records"),
            "visualizations": {k: str(v) for k, v in plots.items()},
            "scientific_notes": [
                "Forecast records represent model predictions rather than observed weather.",
                "No unverified forecast accuracy metrics are claimed.",
                "Experimental AI risk classifications are advisory and not official weather warnings.",
            ],
        }

    def _save_dataframe_csv(self, df: pd.DataFrame, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        serializable = df.copy()
        for dt_col in ("timestamp", "collected_at"):
            if dt_col in serializable.columns:
                serializable[dt_col] = pd.to_datetime(
                    serializable[dt_col], utc=True, errors="coerce"
                ).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        serializable.to_csv(path, index=False, encoding="utf-8")
        self.logger.info(
            "Saved %s (%d rows, %d cols)", path, len(serializable), serializable.shape[1]
        )

    def _format_cli_summary(
        self,
        bundle_metadata: dict[str, Any],
        assessed_df: pd.DataFrame,
        anomalies_csv: Path,
        summary_csv: Path,
        comparison_csv: Path,
        report_json: Path,
        plots_count: int,
    ) -> str:
        risk_counts = assessed_df["risk_classification"].value_counts().to_dict()
        lines = [
            "=" * 78,
            "MODULE 6: MEDIUM-RANGE WEATHER FORECAST ANALYSIS - SUMMARY REPORT",
            "=" * 78,
            f"Forecast Horizon             : {bundle_metadata['forecast_horizon_days']} days "
            f"({bundle_metadata['forecast_start_utc']} -> {bundle_metadata['forecast_end_utc']})",
            f"Forecast Records Analysed    : {len(assessed_df)} across {bundle_metadata['forecast_locations']} locations",
            f"Historical Baseline Status   : {self.comparator.sufficiency_summary.get('status')}",
            f"Potential Anomalies (IForest): {int(assessed_df['anomaly_prediction'].sum())} "
            f"({100.0 * assessed_df['anomaly_prediction'].mean():.2f}%)",
            f"Potential Met. Hazards       : {int(assessed_df['is_potential_meteorological_hazard'].sum())}",
            f"Risk Breakdown (Advisory)    : {risk_counts}",
            "-" * 78,
            f"Forecast Anomalies CSV       : {anomalies_csv}",
            f"Forecast Summary CSV         : {summary_csv}",
            f"Historical Comparison CSV    : {comparison_csv}",
            f"Forecast Risk Report JSON    : {report_json}",
            f"Interactive Plots (Plotly)   : {plots_count} HTML files",
            "=" * 78,
        ]
        return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for Module 6 medium-range forecast analysis."""
    parser = argparse.ArgumentParser(
        description="Module 6: Medium-range forecast anomaly & risk analysis."
    )
    parser.add_argument(
        "--forecast-csv",
        type=Path,
        default=None,
        help="Optional path to forecast CSV dataset.",
    )
    parser.add_argument(
        "--historical-csv",
        type=Path,
        default=None,
        help="Optional path to historical reference CSV dataset.",
    )
    args = parser.parse_args(argv)

    pipeline = MediumRangeForecastPipeline()
    result = pipeline.run(
        forecast_csv_path=args.forecast_csv,
        historical_csv_path=args.historical_csv,
    )
    print(result["cli_summary"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
