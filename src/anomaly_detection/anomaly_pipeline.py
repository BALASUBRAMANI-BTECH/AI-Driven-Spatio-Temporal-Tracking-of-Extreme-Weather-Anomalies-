"""End-to-end orchestration pipeline for Module 4: AI-Based Weather Anomaly Detection."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config.settings import Settings, get_settings
from src.data_collection.logger import get_logger
from src.anomaly_detection.exceptions import AnomalyInputValidationError
from src.anomaly_detection.model_evaluation import ModelEvaluator
from src.anomaly_detection.model_training import AnomalyModelTrainer
from src.anomaly_detection.severity_classification import (
    SeverityThresholds,
    WeatherSeverityClassifier,
)
from src.anomaly_detection.anomaly_visualization import AnomalyVisualizer


class WeatherAnomalyDetectionPipeline:
    """Connects Module 3 features to ML anomaly training, scoring, severity & reporting."""

    def __init__(
        self,
        settings: Settings | None = None,
        contamination: float = 0.05,
        train_ratio: float = 0.8,
        thresholds: SeverityThresholds | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.logger = logger or get_logger(
            name="weather_anomaly_detection",
            logs_dir=self.settings.logs_dir,
            log_level=self.settings.log_level,
        )
        self.trainer = AnomalyModelTrainer(
            contamination=contamination,
            train_ratio=train_ratio,
            logger=self.logger,
        )
        self.severity_classifier = WeatherSeverityClassifier(thresholds=thresholds)
        self.evaluator = ModelEvaluator(logger=self.logger)
        self.visualizer = AnomalyVisualizer(logger=self.logger)

    def run(
        self,
        input_csv_path: str | Path | None = None,
        models_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """Execute Module 4 anomaly detection pipeline on Module 3 features."""
        source_path = (
            Path(input_csv_path)
            if input_csv_path
            else (self.settings.data_processed_dir / "extracted_weather_features.csv")
        )
        if not source_path.is_file():
            raise AnomalyInputValidationError(
                f"Module 3 input dataset not found: {source_path}"
            )

        resolved_models_dir = (
            Path(models_dir)
            if models_dir
            else (self.settings.project_root / "models" / "anomaly_detection")
        )

        self.logger.info(
            "Starting Module 4: AI-Based Weather Anomaly Detection from %s",
            source_path,
        )

        # 1. Read and validate Module 3 extracted features
        raw_df = pd.read_csv(source_path, encoding="utf-8")
        prepared_df = self.trainer.validate_and_prepare_dataframe(raw_df)

        # 2. Train models strictly on chronological training split
        bundle = self.trainer.train(prepared_df)

        # 3. Persist trained models, preprocessor, scorer, and configuration
        saved_models = self.trainer.save_bundle(
            bundle=bundle,
            models_dir=resolved_models_dir,
            severity_classifier=self.severity_classifier,
        )

        # 4. Score all records (raw + normalized scores & predictions from all 3 models)
        X_all_raw = (
            prepared_df[bundle.feature_columns]
            .replace([np.inf, -np.inf], np.nan)
            .to_numpy(dtype=float)
        )
        X_all_scaled = bundle.preprocessor.transform(X_all_raw)

        raw_scores = {
            name: model.raw_scores(X_all_scaled) for name, model in bundle.models.items()
        }
        preds = {
            name: model.predict(X_all_scaled) for name, model in bundle.models.items()
        }
        scored_df = bundle.scorer.score_dataframe(prepared_df, raw_scores, preds)

        # 5. Classify weather severity (distinguishing statistical vs meteorological hazards)
        classified_df = self.severity_classifier.classify(scored_df)

        # 6. Compare models using unsupervised metrics
        comparison_df = self.evaluator.compare_models(classified_df, bundle)

        # 7. Save primary outputs
        anomalies_csv_path = (
            self.settings.data_processed_dir / "detected_weather_anomalies.csv"
        )
        self._save_dataframe_csv(classified_df, anomalies_csv_path)

        comparison_csv_path = (
            self.settings.data_processed_dir / "anomaly_model_comparison.csv"
        )
        comparison_df.to_csv(comparison_csv_path, index=False, encoding="utf-8")

        # 8. Generate visualizations & JSON report
        reports_dir = self.settings.data_processed_dir / "anomaly_reports"
        plots = self.visualizer.generate_all(
            df=classified_df,
            comparison_df=comparison_df,
            reports_dir=reports_dir,
        )

        report_json_path = (
            self.settings.data_processed_dir / "anomaly_detection_report.json"
        )
        report_payload = self._build_report_payload(
            source_path=source_path,
            classified_df=classified_df,
            comparison_df=comparison_df,
            bundle=bundle,
            saved_models=saved_models,
            plots=plots,
        )
        with report_json_path.open("w", encoding="utf-8") as fh:
            json.dump(report_payload, fh, indent=2)

        cli_summary = self._format_cli_summary(
            classified_df=classified_df,
            comparison_df=comparison_df,
            anomalies_csv=anomalies_csv_path,
            comparison_csv=comparison_csv_path,
            report_json=report_json_path,
            models_dir=resolved_models_dir,
            plots_count=len(plots),
        )

        return {
            "input_csv": str(source_path),
            "detected_anomalies_csv": str(anomalies_csv_path),
            "model_comparison_csv": str(comparison_csv_path),
            "report_json": str(report_json_path),
            "models": {k: str(v) for k, v in saved_models.items()},
            "plots": {k: str(v) for k, v in plots.items()},
            "report": report_payload,
            "cli_summary": cli_summary,
        }

    def _build_report_payload(
        self,
        source_path: Path,
        classified_df: pd.DataFrame,
        comparison_df: pd.DataFrame,
        bundle: Any,
        saved_models: dict[str, Path],
        plots: dict[str, Path],
    ) -> dict[str, Any]:
        total_records = int(len(classified_df))
        iforest_anomalies = int(classified_df["anomaly_prediction"].sum())
        hazard_count = int(classified_df["is_meteorological_hazard"].sum())
        sev_counts = {
            str(k): int(v)
            for k, v in classified_df["severity_level"].value_counts().items()
        }
        cat_counts = {
            str(k): int(v)
            for k, v in classified_df["anomaly_category"].value_counts().items()
        }
        by_location = (
            classified_df.groupby("location_name")
            .agg(
                total_records=("anomaly_prediction", "count"),
                ml_anomalies=("anomaly_prediction", "sum"),
                meteorological_hazards=("is_meteorological_hazard", "sum"),
                max_anomaly_score=("anomaly_score", "max"),
            )
            .reset_index()
            .to_dict(orient="records")
        )
        by_dataset = (
            classified_df.groupby("dataset_type")
            .agg(
                total_records=("anomaly_prediction", "count"),
                ml_anomalies=("anomaly_prediction", "sum"),
                meteorological_hazards=("is_meteorological_hazard", "sum"),
            )
            .reset_index()
            .to_dict(orient="records")
        )

        return {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "source_input": str(source_path),
            "primary_model": "IsolationForest",
            "split_strategy": bundle.split_strategy,
            "train_samples": int(len(bundle.train_indices)),
            "eval_samples": int(len(bundle.eval_indices)),
            "forecast_samples": int(len(bundle.forecast_indices)),
            "feature_count": len(bundle.feature_columns),
            "total_records": total_records,
            "detected_anomalies_iforest": iforest_anomalies,
            "anomaly_rate_pct": round(100.0 * iforest_anomalies / max(1, total_records), 2),
            "meteorological_hazards_count": hazard_count,
            "severity_distribution": sev_counts,
            "anomaly_category_distribution": cat_counts,
            "by_location": by_location,
            "by_dataset_type": by_dataset,
            "model_comparison": comparison_df.to_dict(orient="records"),
            "severity_configuration": self.severity_classifier.get_config(),
            "saved_models": {k: str(v) for k, v in saved_models.items()},
            "visualizations": {k: str(v) for k, v in plots.items()},
            "evaluation_note": (
                "No supervised ground-truth accuracy is claimed because unlabeled "
                "meteorological observations are evaluated via unsupervised score "
                "distributions, inter-model agreement, and split-rate stability."
            ),
        }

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
        classified_df: pd.DataFrame,
        comparison_df: pd.DataFrame,
        anomalies_csv: Path,
        comparison_csv: Path,
        report_json: Path,
        models_dir: Path,
        plots_count: int,
    ) -> str:
        sev = classified_df["severity_level"].value_counts().to_dict()
        lines = [
            "=" * 76,
            "MODULE 4: AI-BASED WEATHER ANOMALY DETECTION - SUMMARY REPORT",
            "=" * 76,
            f"Total Records Evaluated      : {len(classified_df)}",
            f"Primary Anomalies (IForest)  : {int(classified_df['anomaly_prediction'].sum())} ({100.0 * classified_df['anomaly_prediction'].mean():.2f}%)",
            f"Meteorological Hazards       : {int(classified_df['is_meteorological_hazard'].sum())}",
            f"Severity Breakdown           : {sev}",
            "-" * 76,
            "Model Comparison:",
        ]
        for _, row in comparison_df.iterrows():
            lines.append(
                f"  - {row['model_name']:<18} | anomalies={int(row['detected_anomalies']):<4} "
                f"({row['anomaly_rate_pct']:>5.2f}%) | agree_IF={row['agreement_with_iforest_pct']:>5.2f}% "
                f"| train_s={row['training_time_seconds']:.4f}"
            )
        lines.extend(
            [
                "-" * 76,
                f"Detected Anomalies CSV       : {anomalies_csv}",
                f"Model Comparison CSV         : {comparison_csv}",
                f"Detection Report JSON        : {report_json}",
                f"Saved Models Directory       : {models_dir}",
                f"Visualizations Generated     : {plots_count} PNG files",
                "=" * 76,
            ]
        )
        return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for Module 4 anomaly detection."""
    parser = argparse.ArgumentParser(
        description="Module 4: Train and run ML weather anomaly detection."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Optional path to Module 3 extracted_weather_features.csv.",
    )
    parser.add_argument(
        "--contamination",
        type=float,
        default=0.05,
        help="Expected anomaly contamination rate in (0, 0.5] (default: 0.05).",
    )
    args = parser.parse_args(argv)

    pipeline = WeatherAnomalyDetectionPipeline(contamination=args.contamination)
    result = pipeline.run(input_csv_path=args.input)
    print(result["cli_summary"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
