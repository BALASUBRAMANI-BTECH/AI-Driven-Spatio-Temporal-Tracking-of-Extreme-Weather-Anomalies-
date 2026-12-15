"""End-to-end orchestration pipeline for Module 7: Risk Assessment & Alert Generation."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import select
from sqlalchemy.engine import Engine

from config.locations import load_locations
from config.settings import Settings, get_settings
from src.data_collection.logger import get_logger
from src.risk_assessment.alert_generator import AlertGenerator
from src.risk_assessment.alert_manager import AlertManager
from src.risk_assessment.database import create_db_engine, get_session_factory, init_db
from src.risk_assessment.exceptions import RiskInputValidationError
from src.risk_assessment.models import (
    AlertHistoryRecord,
    LocationRecord,
    RiskAssessmentRecord,
    WeatherAlertRecord,
)
from src.risk_assessment.notification_service import NotificationService
from src.risk_assessment.risk_engine import WeatherRiskEngine
from src.risk_assessment.risk_visualization import RiskVisualizer


class WeatherRiskPipeline:
    """Connects Modules 4, 5 & 6 into risk scoring, DB persistence, alerts & reports."""

    def __init__(
        self,
        settings: Settings | None = None,
        database_url: str | None = None,
        min_alert_score: float = 20.0,
        logger: logging.Logger | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.min_alert_score = float(min_alert_score)
        self.logger = logger or get_logger(
            name="weather_risk_assessment",
            logs_dir=self.settings.logs_dir,
            log_level=self.settings.log_level,
        )
        self.engine: Engine = create_db_engine(database_url)
        init_db(self.engine)
        self.SessionLocal = get_session_factory(self.engine)
        self.risk_engine = WeatherRiskEngine(logger=self.logger)
        self.notification_service = NotificationService(logger=self.logger)
        self.alert_generator = AlertGenerator(
            min_alert_score=self.min_alert_score,
            notification_service=self.notification_service,
            logger=self.logger,
        )
        self.alert_manager = AlertManager()
        self.visualizer = RiskVisualizer(logger=self.logger)

    def run(
        self,
        anomalies_csv_path: str | Path | None = None,
        tracks_csv_path: str | Path | None = None,
        forecast_csv_path: str | Path | None = None,
        output_dir: str | Path | None = None,
        dataset_filter: str = "forecast",
    ) -> dict[str, Any]:
        """Execute Module 7 workflow steps 1-10."""
        anom_path = (
            Path(anomalies_csv_path)
            if anomalies_csv_path
            else (self.settings.data_processed_dir / "detected_weather_anomalies.csv")
        )
        if not anom_path.is_file():
            raise RiskInputValidationError(
                f"Module 4 detected anomalies CSV not found: {anom_path}"
            )

        trk_path = (
            Path(tracks_csv_path)
            if tracks_csv_path
            else (self.settings.data_processed_dir / "spatiotemporal" / "anomaly_tracks.csv")
        )
        fc_path = (
            Path(forecast_csv_path)
            if forecast_csv_path
            else (
                self.settings.data_processed_dir
                / "forecast_analysis"
                / "forecast_anomalies.csv"
            )
        )

        out_dir = (
            Path(output_dir)
            if output_dir
            else (self.settings.data_processed_dir / "risk_assessment")
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        reports_dir = out_dir / "reports"

        self.logger.info("Starting Module 7: Weather Risk Assessment & Alert Generation")

        # 1-3. Read Modules 4, 5, 6 datasets
        anomalies_df = pd.read_csv(anom_path, encoding="utf-8")
        tracks_df = pd.read_csv(trk_path, encoding="utf-8") if trk_path.is_file() else None
        forecast_df = pd.read_csv(fc_path, encoding="utf-8") if fc_path.is_file() else None

        # 4-6. Evaluate risks & calculate 0-100 risk scores + categories
        assessed_df = self.risk_engine.evaluate_dataset(
            anomalies_df=anomalies_df,
            tracks_df=tracks_df,
            forecast_df=forecast_df,
        )

        # 7-9. Store locations, risk assessments, alerts & history in SQLAlchemy DB
        with self.SessionLocal() as session:
            self._sync_locations(session, assessed_df)
            self._persist_risk_assessments(session, assessed_df)
            alert_stats = self.alert_generator.generate_and_persist(
                session=session,
                assessed_df=assessed_df,
                dataset_filter=dataset_filter,
            )
            db_summary = self.alert_manager.get_risk_summary(session)
            all_alerts = list(
                session.execute(select(WeatherAlertRecord)).scalars().all()
            )
            all_history = list(
                session.execute(select(AlertHistoryRecord)).scalars().all()
            )

        alerts_df = self._alerts_to_dataframe(all_alerts)
        history_df = self._history_to_dataframe(all_history)

        # Save CSV outputs
        risk_csv_path = out_dir / "risk_assessment_results.csv"
        self._save_dataframe_csv(assessed_df, risk_csv_path)

        alerts_csv_path = out_dir / "generated_alerts.csv"
        alerts_df.to_csv(alerts_csv_path, index=False, encoding="utf-8")

        # Generate Plotly visualizations
        plots = self.visualizer.generate_all(
            assessed_df=assessed_df,
            alerts_df=alerts_df,
            history_df=history_df,
            reports_dir=reports_dir,
        )

        # Save risk_summary.json
        summary_json_path = out_dir / "risk_summary.json"
        summary_payload = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "inputs": {
                "module4_anomalies": str(anom_path),
                "module5_tracks": str(trk_path) if trk_path.is_file() else None,
                "module6_forecast": str(fc_path) if fc_path.is_file() else None,
            },
            "alert_generation_stats": alert_stats,
            "database_summary": db_summary,
            "methodology": self.risk_engine.get_methodology_config(),
            "visualizations": {k: str(v) for k, v in plots.items()},
        }
        with summary_json_path.open("w", encoding="utf-8") as fh:
            json.dump(summary_payload, fh, indent=2)

        cli_summary = self._format_cli_summary(
            assessed_df=assessed_df,
            alerts_df=alerts_df,
            alert_stats=alert_stats,
            risk_csv=risk_csv_path,
            alerts_csv=alerts_csv_path,
            summary_json=summary_json_path,
            plots_count=len(plots),
        )

        return {
            "risk_assessment_csv": str(risk_csv_path),
            "generated_alerts_csv": str(alerts_csv_path),
            "risk_summary_json": str(summary_json_path),
            "alert_stats": alert_stats,
            "database_summary": db_summary,
            "visualizations": {k: str(v) for k, v in plots.items()},
            "cli_summary": cli_summary,
        }

    def _sync_locations(self, session, assessed_df: pd.DataFrame) -> None:
        configured = {
            loc.name: loc
            for loc in load_locations(self.settings.locations_config_path)
        }
        seen = (
            assessed_df[["location_name", "latitude", "longitude"]]
            .drop_duplicates(subset=["location_name"])
            .to_dict(orient="records")
        )
        for item in seen:
            name = str(item["location_name"])
            existing = session.execute(
                select(LocationRecord).where(LocationRecord.location_name == name)
            ).scalar_one_or_none()
            cfg = configured.get(name)
            if existing is None:
                session.add(
                    LocationRecord(
                        location_name=name,
                        state=cfg.state if cfg else "",
                        country=cfg.country if cfg else "India",
                        latitude=float(item["latitude"]),
                        longitude=float(item["longitude"]),
                        climate_zone=cfg.climate_zone if cfg else "",
                    )
                )
        session.commit()

    def _persist_risk_assessments(self, session, assessed_df: pd.DataFrame) -> None:
        # Refresh risk_assessments table with latest pipeline evaluation snapshot
        session.query(RiskAssessmentRecord).delete()
        records = [
            RiskAssessmentRecord(
                location_name=str(row["location_name"]),
                latitude=float(row["latitude"]),
                longitude=float(row["longitude"]),
                timestamp=pd.Timestamp(row["timestamp"]).to_pydatetime(),
                dataset_type=str(row["dataset_type"]),
                track_id=str(row["track_id"]),
                forecast_horizon_hours=float(row["forecast_horizon_hours"]),
                anomaly_prediction=int(row.get("anomaly_prediction", 0)),
                anomaly_score=float(row["anomaly_score"]),
                temperature_risk_score=float(row["temperature_risk_score"]),
                rainfall_risk_score=float(row["rainfall_risk_score"]),
                wind_risk_score=float(row["wind_risk_score"]),
                atmospheric_risk_score=float(row["atmospheric_risk_score"]),
                risk_score=float(row["risk_score"]),
                risk_category=str(row["risk_category"]),
                dominant_event_type=str(row["dominant_event_type"]),
                is_statistical_anomaly=bool(row["is_statistical_anomaly"]),
                is_meteorological_hazard=bool(row["is_meteorological_hazard"]),
                score_explanation=str(row["score_explanation"]),
            )
            for _, row in assessed_df.iterrows()
        ]
        session.bulk_save_objects(records)
        session.commit()

    @staticmethod
    def _alerts_to_dataframe(alerts: list[WeatherAlertRecord]) -> pd.DataFrame:
        if not alerts:
            return pd.DataFrame(
                columns=[
                    "alert_id",
                    "location_name",
                    "latitude",
                    "longitude",
                    "dataset_type",
                    "weather_event_type",
                    "risk_score",
                    "risk_category",
                    "description",
                    "forecast_timestamp",
                    "last_seen_timestamp",
                    "detection_timestamp",
                    "expected_duration_hours",
                    "supporting_evidence",
                    "track_id",
                    "status",
                    "acknowledged",
                ]
            )
        rows = [
            {
                "alert_id": a.alert_id,
                "location_name": a.location_name,
                "latitude": a.latitude,
                "longitude": a.longitude,
                "dataset_type": a.dataset_type,
                "weather_event_type": a.weather_event_type,
                "risk_score": a.risk_score,
                "risk_category": a.risk_category,
                "description": a.description,
                "forecast_timestamp": a.forecast_timestamp.isoformat(),
                "last_seen_timestamp": a.last_seen_timestamp.isoformat(),
                "detection_timestamp": a.detection_timestamp.isoformat(),
                "expected_duration_hours": a.expected_duration_hours,
                "supporting_evidence": a.supporting_evidence,
                "track_id": a.track_id,
                "status": a.status,
                "acknowledged": a.acknowledged,
            }
            for a in alerts
        ]
        return pd.DataFrame(rows).sort_values(
            by=["risk_score", "forecast_timestamp"], ascending=[False, True]
        ).reset_index(drop=True)

    @staticmethod
    def _history_to_dataframe(history: list[AlertHistoryRecord]) -> pd.DataFrame:
        if not history:
            return pd.DataFrame()
        return pd.DataFrame(
            [
                {
                    "alert_id": h.alert_id,
                    "previous_status": h.previous_status,
                    "new_status": h.new_status,
                    "new_risk_score": h.new_risk_score,
                    "new_risk_category": h.new_risk_category,
                    "changed_by": h.changed_by,
                    "changed_at": h.changed_at.isoformat(),
                }
                for h in history
            ]
        )

    def _save_dataframe_csv(self, df: pd.DataFrame, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        serializable = df.copy()
        for dt_col in ("timestamp", "collected_at"):
            if dt_col in serializable.columns:
                serializable[dt_col] = pd.to_datetime(
                    serializable[dt_col], utc=True, errors="coerce"
                ).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        serializable.to_csv(path, index=False, encoding="utf-8")

    @staticmethod
    def _format_cli_summary(
        assessed_df: pd.DataFrame,
        alerts_df: pd.DataFrame,
        alert_stats: dict[str, int],
        risk_csv: Path,
        alerts_csv: Path,
        summary_json: Path,
        plots_count: int,
    ) -> str:
        risk_dist = assessed_df["risk_category"].value_counts().to_dict()
        lines = [
            "=" * 78,
            "MODULE 7: WEATHER RISK ASSESSMENT & ALERT GENERATION - SUMMARY REPORT",
            "=" * 78,
            f"Records Evaluated            : {len(assessed_df)}",
            f"Risk Category Distribution   : {risk_dist}",
            f"Alerts Created / Updated     : created={alert_stats['created']}, updated={alert_stats['updated']}, dup_prevented={alert_stats['duplicates_prevented']}",
            f"Total Alerts in Database     : {len(alerts_df)}",
            "-" * 78,
            f"Risk Assessment CSV          : {risk_csv}",
            f"Generated Alerts CSV         : {alerts_csv}",
            f"Risk Summary JSON            : {summary_json}",
            f"Visualizations (Plotly)      : {plots_count} HTML files",
            "=" * 78,
        ]
        return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Module 7: Weather Risk Assessment & Alert Generation."
    )
    parser.add_argument(
        "--min-alert-score",
        type=float,
        default=20.0,
        help="Minimum 0-100 risk score required to generate an alert (default: 20.0).",
    )
    parser.add_argument(
        "--dataset-filter",
        choices=("forecast", "all"),
        default="forecast",
        help="Generate alerts for forecast records or all records (default: forecast).",
    )
    args = parser.parse_args(argv)

    pipeline = WeatherRiskPipeline(min_alert_score=args.min_alert_score)
    result = pipeline.run(dataset_filter=args.dataset_filter)
    print(result["cli_summary"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
