"""Pydantic v2 schemas for Module 8 dashboard backend endpoints."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict


class LoginRequest(BaseModel):
    username: str
    password: str


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    username: str
    full_name: str
    role: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserOut


class HealthResponse(BaseModel):
    status: str
    database_connected: bool
    timestamp_utc: str
    modules_integrated: int = 8


class DashboardSummaryResponse(BaseModel):
    total_monitored_locations: int
    total_weather_records: int
    total_detected_anomalies: int
    active_weather_alerts: int
    high_risk_events: int
    extreme_risk_events: int
    risk_category_distribution: dict[str, int]
    latest_observation_timestamp: str | None = None
    forecast_horizon_days: float
    spatial_coverage_status: str


class LocationItem(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    location_name: str
    state: str
    country: str
    latitude: float
    longitude: float
    climate_zone: str


class WeatherObservationOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    location_name: str
    latitude: float
    longitude: float
    timestamp: datetime
    dataset_type: str
    temperature_2m: float
    temperature_2m_max: float
    temperature_2m_min: float
    relative_humidity_2m: float
    precipitation: float
    wind_speed_10m: float
    wind_direction_10m: float
    surface_pressure: float
    cloud_cover: float
    anomaly_prediction: int
    anomaly_score: float
    ensemble_anomaly_score: float
    severity_level: str
    is_meteorological_hazard: bool
    anomaly_category: str
    anomaly_drivers: str


class PaginatedAnomaliesResponse(BaseModel):
    total: int
    page: int
    page_size: int
    items: list[WeatherObservationOut]


class AnomalyTrackOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    track_id: str
    anomaly_id: str
    location_id: str
    location_name: str
    latitude: float
    longitude: float
    timestamp: datetime
    cluster_id: str
    dataset_type: str
    anomaly_score: float
    severity_level: str
    track_duration_hours: float
    score_trend: str
    severity_progression: str
    lifecycle_status: str
    movement_status: str
    movement_speed_kmh: float | None = None
    movement_direction_deg: float | None = None
    temperature_2m: float
    precipitation: float
    wind_speed_10m: float
    surface_pressure: float
    anomaly_drivers: str


class ForecastItemOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    location_name: str
    latitude: float
    longitude: float
    timestamp: datetime
    temperature_2m: float
    temperature_2m_max: float
    temperature_2m_min: float
    relative_humidity_2m: float
    precipitation: float
    wind_speed_10m: float
    wind_direction_10m: float
    surface_pressure: float
    cloud_cover: float
    anomaly_prediction: int
    anomaly_score: float
    risk_classification: str
    forecast_temp_anomaly_c: float
    track_id: str
    cluster_id: str


class RiskAssessmentItemOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    location_name: str
    latitude: float
    longitude: float
    timestamp: datetime
    dataset_type: str
    track_id: str
    forecast_horizon_hours: float
    anomaly_prediction: int
    anomaly_score: float
    temperature_risk_score: float
    rainfall_risk_score: float
    wind_risk_score: float
    atmospheric_risk_score: float
    risk_score: float
    risk_category: str
    dominant_event_type: str
    is_statistical_anomaly: bool
    is_meteorological_hazard: bool
    score_explanation: str
