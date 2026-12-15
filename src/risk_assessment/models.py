"""SQLAlchemy ORM models for locations, risk assessments, alerts, history & notifications."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from src.risk_assessment.database import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class LocationRecord(Base):
    """Configured geographical monitoring locations."""

    __tablename__ = "locations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    location_name: Mapped[str] = mapped_column(String(120), unique=True, index=True)
    state: Mapped[str] = mapped_column(String(120), default="")
    country: Mapped[str] = mapped_column(String(120), default="India")
    latitude: Mapped[float] = mapped_column(Float, nullable=False)
    longitude: Mapped[float] = mapped_column(Float, nullable=False)
    climate_zone: Mapped[str] = mapped_column(String(200), default="")
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow
    )


class RiskAssessmentRecord(Base):
    """Row-level risk evaluation records stored for audit and querying."""

    __tablename__ = "risk_assessments"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    location_name: Mapped[str] = mapped_column(String(120), index=True)
    latitude: Mapped[float] = mapped_column(Float, nullable=False)
    longitude: Mapped[float] = mapped_column(Float, nullable=False)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    dataset_type: Mapped[str] = mapped_column(String(40), index=True)
    track_id: Mapped[str] = mapped_column(String(40), default="NONE", index=True)
    forecast_horizon_hours: Mapped[float] = mapped_column(Float, default=0.0)
    anomaly_prediction: Mapped[int] = mapped_column(Integer, default=0)
    anomaly_score: Mapped[float] = mapped_column(Float, default=0.0)
    temperature_risk_score: Mapped[float] = mapped_column(Float, default=0.0)
    rainfall_risk_score: Mapped[float] = mapped_column(Float, default=0.0)
    wind_risk_score: Mapped[float] = mapped_column(Float, default=0.0)
    atmospheric_risk_score: Mapped[float] = mapped_column(Float, default=0.0)
    risk_score: Mapped[float] = mapped_column(Float, index=True)
    risk_category: Mapped[str] = mapped_column(String(30), index=True)
    dominant_event_type: Mapped[str] = mapped_column(String(80), default="Normal")
    is_statistical_anomaly: Mapped[bool] = mapped_column(Boolean, default=False)
    is_meteorological_hazard: Mapped[bool] = mapped_column(Boolean, default=False)
    score_explanation: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class WeatherAlertRecord(Base):
    """Generated weather risk alerts with deduplication and lifecycle state."""

    __tablename__ = "weather_alerts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    alert_id: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    event_key: Mapped[str] = mapped_column(String(200), index=True)
    location_name: Mapped[str] = mapped_column(String(120), index=True)
    latitude: Mapped[float] = mapped_column(Float, nullable=False)
    longitude: Mapped[float] = mapped_column(Float, nullable=False)
    dataset_type: Mapped[str] = mapped_column(String(40), default="forecast")
    weather_event_type: Mapped[str] = mapped_column(String(100), index=True)
    risk_score: Mapped[float] = mapped_column(Float, nullable=False)
    risk_category: Mapped[str] = mapped_column(String(30), index=True)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    forecast_timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), index=True
    )
    last_seen_timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    detection_timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    expected_duration_hours: Mapped[float] = mapped_column(Float, default=1.0)
    supporting_evidence: Mapped[str] = mapped_column(Text, default="{}")
    track_id: Mapped[str] = mapped_column(String(40), default="NONE")
    status: Mapped[str] = mapped_column(String(20), default="Active", index=True)
    acknowledged: Mapped[bool] = mapped_column(Boolean, default=False)
    acknowledged_by: Mapped[str | None] = mapped_column(String(120), nullable=True)
    acknowledged_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    resolved_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow
    )

    history_entries: Mapped[list["AlertHistoryRecord"]] = relationship(
        back_populates="alert",
        cascade="all, delete-orphan",
        order_by="AlertHistoryRecord.changed_at",
    )


class AlertHistoryRecord(Base):
    """Audit trail of every alert creation, update, acknowledgement, and resolution."""

    __tablename__ = "alert_history"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    alert_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("weather_alerts.alert_id"), index=True
    )
    previous_status: Mapped[str | None] = mapped_column(String(20), nullable=True)
    new_status: Mapped[str] = mapped_column(String(20), nullable=False)
    previous_risk_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    new_risk_score: Mapped[float] = mapped_column(Float, nullable=False)
    previous_risk_category: Mapped[str | None] = mapped_column(String(30), nullable=True)
    new_risk_category: Mapped[str] = mapped_column(String(30), nullable=False)
    change_reason: Mapped[str] = mapped_column(Text, default="")
    changed_by: Mapped[str] = mapped_column(String(120), default="system")
    changed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    alert: Mapped["WeatherAlertRecord"] = relationship(back_populates="history_entries")


class NotificationLogRecord(Base):
    """Audit log of in-app and optional SMTP notification dispatch attempts."""

    __tablename__ = "notification_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    alert_id: Mapped[str] = mapped_column(String(64), index=True)
    channel: Mapped[str] = mapped_column(String(40), nullable=False)
    recipient: Mapped[str] = mapped_column(String(200), default="in_app")
    status: Mapped[str] = mapped_column(String(30), nullable=False)
    message: Mapped[str] = mapped_column(Text, default="")
    error_detail: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class UserAccountRecord(Base):
    """Dashboard user accounts for JWT authentication."""

    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    username: Mapped[str] = mapped_column(String(80), unique=True, index=True)
    full_name: Mapped[str] = mapped_column(String(120), default="Meteorology Operator")
    role: Mapped[str] = mapped_column(String(40), default="analyst")
    hashed_password: Mapped[str] = mapped_column(String(255), nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class WeatherObservationRecord(Base):
    """Persisted weather observations & Module 4 anomaly detections."""

    __tablename__ = "weather_observations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    location_name: Mapped[str] = mapped_column(String(120), index=True)
    latitude: Mapped[float] = mapped_column(Float, nullable=False)
    longitude: Mapped[float] = mapped_column(Float, nullable=False)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    dataset_type: Mapped[str] = mapped_column(String(40), index=True)
    temperature_2m: Mapped[float] = mapped_column(Float, default=0.0)
    temperature_2m_max: Mapped[float] = mapped_column(Float, default=0.0)
    temperature_2m_min: Mapped[float] = mapped_column(Float, default=0.0)
    relative_humidity_2m: Mapped[float] = mapped_column(Float, default=0.0)
    precipitation: Mapped[float] = mapped_column(Float, default=0.0)
    wind_speed_10m: Mapped[float] = mapped_column(Float, default=0.0)
    wind_direction_10m: Mapped[float] = mapped_column(Float, default=0.0)
    surface_pressure: Mapped[float] = mapped_column(Float, default=0.0)
    cloud_cover: Mapped[float] = mapped_column(Float, default=0.0)
    anomaly_prediction: Mapped[int] = mapped_column(Integer, default=0, index=True)
    anomaly_score: Mapped[float] = mapped_column(Float, default=0.0)
    ensemble_anomaly_score: Mapped[float] = mapped_column(Float, default=0.0)
    severity_level: Mapped[str] = mapped_column(String(30), default="Normal", index=True)
    is_meteorological_hazard: Mapped[bool] = mapped_column(Boolean, default=False)
    anomaly_category: Mapped[str] = mapped_column(String(80), default="Normal")
    anomaly_drivers: Mapped[str] = mapped_column(String(255), default="none")


class AnomalyTrackRecord(Base):
    """Persisted Module 5 spatio-temporal anomaly tracking records."""

    __tablename__ = "anomaly_tracks"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    track_id: Mapped[str] = mapped_column(String(40), index=True)
    anomaly_id: Mapped[str] = mapped_column(String(40), unique=True, index=True)
    location_id: Mapped[str] = mapped_column(String(40), default="LOC_000")
    location_name: Mapped[str] = mapped_column(String(120), index=True)
    latitude: Mapped[float] = mapped_column(Float, nullable=False)
    longitude: Mapped[float] = mapped_column(Float, nullable=False)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    cluster_id: Mapped[str] = mapped_column(String(40), default="NOISE", index=True)
    dataset_type: Mapped[str] = mapped_column(String(40), default="forecast", index=True)
    anomaly_score: Mapped[float] = mapped_column(Float, default=0.0)
    severity_level: Mapped[str] = mapped_column(String(30), default="Normal")
    track_duration_hours: Mapped[float] = mapped_column(Float, default=0.0)
    score_trend: Mapped[str] = mapped_column(String(30), default="stable")
    severity_progression: Mapped[str] = mapped_column(String(255), default="Normal")
    lifecycle_status: Mapped[str] = mapped_column(String(40), default="isolated_single_step")
    movement_status: Mapped[str] = mapped_column(String(60), default="insufficient_spatial_coverage")
    movement_speed_kmh: Mapped[float | None] = mapped_column(Float, nullable=True)
    movement_direction_deg: Mapped[float | None] = mapped_column(Float, nullable=True)
    temperature_2m: Mapped[float] = mapped_column(Float, default=0.0)
    precipitation: Mapped[float] = mapped_column(Float, default=0.0)
    wind_speed_10m: Mapped[float] = mapped_column(Float, default=0.0)
    surface_pressure: Mapped[float] = mapped_column(Float, default=0.0)
    anomaly_drivers: Mapped[str] = mapped_column(String(255), default="none")


class ForecastResultRecord(Base):
    """Persisted Module 6 medium-range weather forecast & risk outputs."""

    __tablename__ = "forecast_results"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    location_name: Mapped[str] = mapped_column(String(120), index=True)
    latitude: Mapped[float] = mapped_column(Float, nullable=False)
    longitude: Mapped[float] = mapped_column(Float, nullable=False)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    temperature_2m: Mapped[float] = mapped_column(Float, default=0.0)
    temperature_2m_max: Mapped[float] = mapped_column(Float, default=0.0)
    temperature_2m_min: Mapped[float] = mapped_column(Float, default=0.0)
    relative_humidity_2m: Mapped[float] = mapped_column(Float, default=0.0)
    precipitation: Mapped[float] = mapped_column(Float, default=0.0)
    wind_speed_10m: Mapped[float] = mapped_column(Float, default=0.0)
    wind_direction_10m: Mapped[float] = mapped_column(Float, default=0.0)
    surface_pressure: Mapped[float] = mapped_column(Float, default=0.0)
    cloud_cover: Mapped[float] = mapped_column(Float, default=0.0)
    anomaly_prediction: Mapped[int] = mapped_column(Integer, default=0)
    anomaly_score: Mapped[float] = mapped_column(Float, default=0.0)
    risk_classification: Mapped[str] = mapped_column(String(40), default="Normal", index=True)
    forecast_temp_anomaly_c: Mapped[float] = mapped_column(Float, default=0.0)
    track_id: Mapped[str] = mapped_column(String(40), default="NONE")
    cluster_id: Mapped[str] = mapped_column(String(40), default="NONE")
