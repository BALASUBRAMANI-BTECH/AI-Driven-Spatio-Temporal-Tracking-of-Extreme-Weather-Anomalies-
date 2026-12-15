"""Unit tests for Module 7 risk evaluators, scoring engine, alert lifecycle & SMTP errors."""

from __future__ import annotations

import smtplib
from unittest.mock import patch

import pandas as pd
import pytest

from src.risk_assessment.alert_generator import AlertGenerator
from src.risk_assessment.alert_manager import AlertManager
from src.risk_assessment.database import create_db_engine, get_session_factory, init_db
from src.risk_assessment.exceptions import RiskInputValidationError
from src.risk_assessment.models import AlertHistoryRecord, NotificationLogRecord
from src.risk_assessment.notification_service import NotificationService, SMTPConfig
from src.risk_assessment.risk_engine import WeatherRiskEngine, score_to_risk_category


def test_risk_score_bands_and_domain_evaluation() -> None:
    assert score_to_risk_category(10.0) == "Normal"
    assert score_to_risk_category(25.0) == "Low"
    assert score_to_risk_category(48.0) == "Moderate"
    assert score_to_risk_category(70.0) == "High"
    assert score_to_risk_category(88.0) == "Extreme"

    df = pd.DataFrame(
        [
            {
                "timestamp": "2026-12-08T00:00:00Z",
                "location_name": "Chennai",
                "latitude": 13.0827,
                "longitude": 80.2707,
                "dataset_type": "forecast",
                "temperature_2m": 28.0,
                "temperature_difference": 0.2,
                "temperature_anomaly_baseline": 0.5,
                "temp_zscore": 0.3,
                "precipitation": 0.0,
                "precipitation_accum_24h": 0.0,
                "consecutive_precip_hours": 0,
                "precip_zscore": 0.0,
                "wind_speed_10m": 12.0,
                "wind_speed_variation": 0.5,
                "wind_speed_zscore": 0.1,
                "pressure_zscore": 0.0,
                "pressure_tendency_3h": 0.0,
                "relative_humidity_2m": 70.0,
                "humidity_zscore": 0.0,
                "anomaly_prediction": 0,
                "anomaly_score": 0.1,
                "track_duration_hours": 0.0,
                "nearby_anomaly_stations_count": 0,
            },
            {
                "timestamp": "2026-12-08T01:00:00Z",
                "location_name": "Chennai",
                "latitude": 13.0827,
                "longitude": 80.2707,
                "dataset_type": "forecast",
                "temperature_2m": 46.5,
                "temperature_difference": 6.0,
                "temperature_anomaly_baseline": 14.0,
                "temp_zscore": 6.0,
                "precipitation": 58.0,
                "precipitation_accum_24h": 130.0,
                "consecutive_precip_hours": 8,
                "precip_zscore": 8.0,
                "wind_speed_10m": 80.0,
                "wind_speed_variation": 20.0,
                "wind_speed_zscore": 5.0,
                "pressure_zscore": -4.0,
                "pressure_tendency_3h": -7.0,
                "relative_humidity_2m": 95.0,
                "humidity_zscore": 2.0,
                "anomaly_prediction": 1,
                "anomaly_score": 0.95,
                "track_duration_hours": 24.0,
                "nearby_anomaly_stations_count": 3,
            },
        ]
    )

    engine = WeatherRiskEngine()
    out = engine.evaluate_dataset(df)

    assert out.loc[0, "risk_category"] == "Normal"
    assert out.loc[0, "risk_score"] < 20.0
    assert out.loc[1, "risk_category"] == "Extreme"
    assert out.loc[1, "risk_score"] >= 80.0
    assert bool(out.loc[1, "is_meteorological_hazard"]) is True
    assert bool(out.loc[1, "is_official_weather_warning"]) is False


def test_missing_input_columns_raises_validation_error() -> None:
    engine = WeatherRiskEngine()
    with pytest.raises(RiskInputValidationError):
        engine.evaluate_dataset(pd.DataFrame([{"location_name": "Chennai"}]))


def test_alert_deduplication_updates_resolution_and_smtp_failure_handling(
    tmp_path,
) -> None:
    db_url = f"sqlite:///{(tmp_path / 'test_alerts.db').as_posix()}"
    engine = create_db_engine(db_url)
    init_db(engine)
    SessionLocal = get_session_factory(engine)

    # Configure SMTP enabled + mock SMTP failure so we verify graceful failure logging
    smtp_cfg = SMTPConfig(
        enabled=True,
        host="smtp.example.invalid",
        port=587,
        to_email="ops@example.com",
    )
    notif = NotificationService(smtp_config=smtp_cfg)
    generator = AlertGenerator(min_alert_score=20.0, notification_service=notif)
    manager = AlertManager()

    base_df = pd.DataFrame(
        [
            {
                "timestamp": "2026-12-08T00:00:00Z",
                "location_name": "Chennai",
                "latitude": 13.0827,
                "longitude": 80.2707,
                "dataset_type": "forecast",
                "dominant_event_type": "Heavy_Rainfall",
                "risk_score": 65.0,
                "risk_category": "High",
                "anomaly_score": 0.8,
                "temperature_2m": 26.0,
                "precipitation": 22.0,
                "wind_speed_10m": 30.0,
                "surface_pressure": 1004.0,
                "track_id": "TRK_0001",
                "is_statistical_anomaly": True,
                "is_meteorological_hazard": True,
                "score_explanation": "Heavy rain test",
            },
            {
                "timestamp": "2026-12-08T02:00:00Z",  # continuing same episode
                "location_name": "Chennai",
                "latitude": 13.0827,
                "longitude": 80.2707,
                "dataset_type": "forecast",
                "dominant_event_type": "Heavy_Rainfall",
                "risk_score": 68.0,
                "risk_category": "High",
                "anomaly_score": 0.85,
                "temperature_2m": 25.8,
                "precipitation": 25.0,
                "wind_speed_10m": 32.0,
                "surface_pressure": 1003.0,
                "track_id": "TRK_0001",
                "is_statistical_anomaly": True,
                "is_meteorological_hazard": True,
                "score_explanation": "Heavy rain test hour 2",
            },
        ]
    )

    with patch("smtplib.SMTP", side_effect=smtplib.SMTPException("SMTP unreachable")):
        with SessionLocal() as session:
            # 1. First run creates 1 consolidated alert (not 2!)
            stats1 = generator.generate_and_persist(session, base_df)
            assert stats1 == {"created": 1, "updated": 0, "duplicates_prevented": 0}

            # Verify notification logged both in_app and failed smtp_email cleanly
            logs = session.query(NotificationLogRecord).all()
            assert any(l.channel == "in_app" and l.status == "logged_only" for l in logs)
            assert any(l.channel == "smtp_email" and l.status == "failed" for l in logs)

            # 2. Second identical run prevents duplicate creation
            stats2 = generator.generate_and_persist(session, base_df)
            assert stats2 == {"created": 0, "updated": 0, "duplicates_prevented": 1}

            # 3. Severity increase updates the existing alert instead of creating a duplicate
            escalated_df = base_df.copy()
            escalated_df["risk_score"] = 86.0
            escalated_df["risk_category"] = "Extreme"
            stats3 = generator.generate_and_persist(session, escalated_df)
            assert stats3 == {"created": 0, "updated": 1, "duplicates_prevented": 0}

            alerts = manager.list_alerts(session)
            assert len(alerts) == 1
            alert = alerts[0]
            assert alert.status == "Updated"
            assert alert.risk_category == "Extreme"

            # 4. Acknowledge and resolve alert via AlertManager
            resolved = manager.update_status(
                session,
                alert.alert_id,
                new_status="Resolved",
                acknowledged=True,
                changed_by="analyst",
                reason="Event passed",
            )
            assert resolved.status == "Resolved"
            assert resolved.acknowledged is True
            assert resolved.resolved_at is not None

            hist = (
                session.query(AlertHistoryRecord)
                .filter_by(alert_id=alert.alert_id)
                .all()
            )
            assert len(hist) == 3  # Active -> Updated -> Resolved
