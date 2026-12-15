"""Central integration layer synchronizing Modules 1-7 outputs into SQLAlchemy DB."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy.orm import Session

from config.settings import Settings, get_settings
from src.anomaly_detection.anomaly_pipeline import WeatherAnomalyDetectionPipeline
from src.data_preprocessing.preprocessing_pipeline import WeatherPreprocessingPipeline
from src.feature_extraction.feature_pipeline import WeatherFeatureExtractionPipeline
from src.forecast_analysis.forecast_pipeline import MediumRangeForecastPipeline
from src.risk_assessment.models import (
    AnomalyTrackRecord,
    ForecastResultRecord,
    WeatherObservationRecord,
)
from src.risk_assessment.risk_pipeline import WeatherRiskPipeline
from src.spatiotemporal_tracking.tracking_pipeline import SpatioTemporalTrackingPipeline


class SystemIntegrationService:
    """Coordinates Modules 1-7 and syncs their outputs into the unified database."""

    def __init__(
        self,
        settings: Settings | None = None,
        database_url: str | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.database_url = database_url
        self.logger = logger or logging.getLogger(__name__)

    def run_downstream_modules(self) -> dict[str, Any]:
        """Run Modules 2 -> 3 -> 4 -> 5 -> 6 -> 7 sequentially on collected data."""
        WeatherPreprocessingPipeline(settings=self.settings).run(source_mode="csv")
        WeatherFeatureExtractionPipeline(settings=self.settings).run()
        WeatherAnomalyDetectionPipeline(settings=self.settings).run()
        SpatioTemporalTrackingPipeline(settings=self.settings).run()
        MediumRangeForecastPipeline(settings=self.settings).run()
        risk_res = WeatherRiskPipeline(
            settings=self.settings, database_url=self.database_url
        ).run()
        return {"status": "completed", "risk_summary": risk_res["database_summary"]}

    def sync_outputs_to_db(self, session: Session) -> dict[str, int]:
        """Load latest CSV outputs from Modules 4, 5, and 6 into SQLAlchemy tables."""
        processed = self.settings.data_processed_dir
        counts = {
            "weather_observations": 0,
            "anomaly_tracks": 0,
            "forecast_results": 0,
        }

        # 1. Module 4 observations + anomaly predictions
        m4_path = processed / "detected_weather_anomalies.csv"
        if m4_path.is_file():
            df_m4 = pd.read_csv(m4_path, encoding="utf-8")
            df_m4["timestamp"] = pd.to_datetime(df_m4["timestamp"], utc=True)
            session.query(WeatherObservationRecord).delete()
            obs_rows = [
                WeatherObservationRecord(
                    location_name=str(r["location_name"]),
                    latitude=float(r["latitude"]),
                    longitude=float(r["longitude"]),
                    timestamp=pd.Timestamp(r["timestamp"]).to_pydatetime(),
                    dataset_type=str(r.get("dataset_type", "forecast")),
                    temperature_2m=float(r.get("temperature_2m", 0.0)),
                    temperature_2m_max=float(r.get("temperature_2m_max", 0.0)),
                    temperature_2m_min=float(r.get("temperature_2m_min", 0.0)),
                    relative_humidity_2m=float(r.get("relative_humidity_2m", 0.0)),
                    precipitation=float(r.get("precipitation", 0.0)),
                    wind_speed_10m=float(r.get("wind_speed_10m", 0.0)),
                    wind_direction_10m=float(r.get("wind_direction_10m", 0.0)),
                    surface_pressure=float(r.get("surface_pressure", 0.0)),
                    cloud_cover=float(r.get("cloud_cover", 0.0)),
                    anomaly_prediction=int(r.get("anomaly_prediction", 0)),
                    anomaly_score=float(r.get("anomaly_score", 0.0)),
                    ensemble_anomaly_score=float(r.get("ensemble_anomaly_score", 0.0)),
                    severity_level=str(r.get("severity_level", "Normal")),
                    is_meteorological_hazard=bool(r.get("is_meteorological_hazard", False)),
                    anomaly_category=str(r.get("anomaly_category", "Normal")),
                    anomaly_drivers=str(r.get("anomaly_drivers", "none"))[:255],
                )
                for _, r in df_m4.iterrows()
            ]
            session.bulk_save_objects(obs_rows)
            counts["weather_observations"] = len(obs_rows)

        # 2. Module 5 spatio-temporal tracks
        m5_path = processed / "spatiotemporal" / "anomaly_tracks.csv"
        if m5_path.is_file():
            df_m5 = pd.read_csv(m5_path, encoding="utf-8")
            df_m5["timestamp"] = pd.to_datetime(df_m5["timestamp"], utc=True)
            session.query(AnomalyTrackRecord).delete()
            trk_rows = [
                AnomalyTrackRecord(
                    track_id=str(r["track_id"]),
                    anomaly_id=str(r["anomaly_id"]),
                    location_id=str(r.get("location_id", "LOC_000")),
                    location_name=str(r["location_name"]),
                    latitude=float(r["latitude"]),
                    longitude=float(r["longitude"]),
                    timestamp=pd.Timestamp(r["timestamp"]).to_pydatetime(),
                    cluster_id=str(r.get("cluster_id", "NOISE")),
                    dataset_type=str(r.get("dataset_type", "forecast")),
                    anomaly_score=float(r.get("anomaly_score", 0.0)),
                    severity_level=str(r.get("severity_level", "Normal")),
                    track_duration_hours=float(r.get("track_duration_hours", 0.0)),
                    score_trend=str(r.get("score_trend", "stable")),
                    severity_progression=str(r.get("severity_progression", "Normal"))[:255],
                    lifecycle_status=str(r.get("lifecycle_status", "isolated_single_step")),
                    movement_status=str(
                        r.get("movement_status", "insufficient_spatial_coverage")
                    ),
                    movement_speed_kmh=(
                        None
                        if pd.isna(r.get("movement_speed_kmh"))
                        else float(r["movement_speed_kmh"])
                    ),
                    movement_direction_deg=(
                        None
                        if pd.isna(r.get("movement_direction_deg"))
                        else float(r["movement_direction_deg"])
                    ),
                    temperature_2m=float(r.get("temperature_2m", 0.0)),
                    precipitation=float(r.get("precipitation", 0.0)),
                    wind_speed_10m=float(r.get("wind_speed_10m", 0.0)),
                    surface_pressure=float(r.get("surface_pressure", 0.0)),
                    anomaly_drivers=str(r.get("anomaly_drivers", "none"))[:255],
                )
                for _, r in df_m5.iterrows()
            ]
            session.bulk_save_objects(trk_rows)
            counts["anomaly_tracks"] = len(trk_rows)

        # 3. Module 6 medium-range forecast outputs
        m6_path = processed / "forecast_analysis" / "forecast_anomalies.csv"
        if m6_path.is_file():
            df_m6 = pd.read_csv(m6_path, encoding="utf-8")
            df_m6["timestamp"] = pd.to_datetime(df_m6["timestamp"], utc=True)
            session.query(ForecastResultRecord).delete()
            fc_rows = [
                ForecastResultRecord(
                    location_name=str(r["location_name"]),
                    latitude=float(r["latitude"]),
                    longitude=float(r["longitude"]),
                    timestamp=pd.Timestamp(r["timestamp"]).to_pydatetime(),
                    temperature_2m=float(r.get("temperature_2m", 0.0)),
                    temperature_2m_max=float(r.get("temperature_2m_max", 0.0)),
                    temperature_2m_min=float(r.get("temperature_2m_min", 0.0)),
                    relative_humidity_2m=float(r.get("relative_humidity_2m", 0.0)),
                    precipitation=float(r.get("precipitation", 0.0)),
                    wind_speed_10m=float(r.get("wind_speed_10m", 0.0)),
                    wind_direction_10m=float(r.get("wind_direction_10m", 0.0)),
                    surface_pressure=float(r.get("surface_pressure", 0.0)),
                    cloud_cover=float(r.get("cloud_cover", 0.0)),
                    anomaly_prediction=int(r.get("anomaly_prediction", 0)),
                    anomaly_score=float(r.get("anomaly_score", 0.0)),
                    risk_classification=str(r.get("risk_classification", "Normal")),
                    forecast_temp_anomaly_c=float(r.get("forecast_temp_anomaly_c", 0.0)),
                    track_id=str(r.get("track_id", "NONE")),
                    cluster_id=str(r.get("cluster_id", "NONE")),
                )
                for _, r in df_m6.iterrows()
            ]
            session.bulk_save_objects(fc_rows)
            counts["forecast_results"] = len(fc_rows)

        session.commit()
        self.logger.info("Synchronized Modules 4-6 outputs to DB: %s", counts)
        return counts
