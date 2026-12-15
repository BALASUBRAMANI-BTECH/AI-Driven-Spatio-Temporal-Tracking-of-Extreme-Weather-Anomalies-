"""Pydantic v2 request and response schemas for Module 7 FastAPI endpoints."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class AlertHistoryResponse(BaseModel):
    """Serialized alert change history record."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    alert_id: str
    previous_status: str | None = None
    new_status: str
    previous_risk_score: float | None = None
    new_risk_score: float
    previous_risk_category: str | None = None
    new_risk_category: str
    change_reason: str
    changed_by: str
    changed_at: datetime


class AlertResponse(BaseModel):
    """Serialized weather risk alert record."""

    model_config = ConfigDict(from_attributes=True)

    alert_id: str
    location_name: str
    latitude: float
    longitude: float
    dataset_type: str
    weather_event_type: str
    risk_score: float
    risk_category: str
    description: str
    forecast_timestamp: datetime
    last_seen_timestamp: datetime
    detection_timestamp: datetime
    expected_duration_hours: float
    supporting_evidence: str
    track_id: str
    status: str
    acknowledged: bool
    acknowledged_by: str | None = None
    acknowledged_at: datetime | None = None
    resolved_at: datetime | None = None
    created_at: datetime
    updated_at: datetime


class AlertDetailResponse(AlertResponse):
    """Alert response including its chronological status/score history."""

    history_entries: list[AlertHistoryResponse] = Field(default_factory=list)


class AlertListResponse(BaseModel):
    """List wrapper for alert queries."""

    count: int
    alerts: list[AlertResponse]


class AlertStatusUpdateRequest(BaseModel):
    """Request body for updating, acknowledging, or resolving an alert."""

    status: Literal["Active", "Updated", "Resolved"]
    acknowledged: bool | None = None
    changed_by: str = Field(default="operator", min_length=1, max_length=120)
    reason: str = Field(default="Manual status update", max_length=500)


class AlertGenerateRequest(BaseModel):
    """Optional parameters for triggering Module 7 pipeline via POST /alerts/generate."""

    min_alert_score: float = Field(default=20.0, ge=0.0, le=100.0)
    dataset_filter: Literal["forecast", "all"] = "forecast"


class AlertGenerateResponse(BaseModel):
    """Summary returned after POST /alerts/generate."""

    status: str
    records_evaluated: int
    alerts_created: int
    alerts_updated: int
    duplicates_prevented: int
    active_alerts_total: int


class RiskSummaryResponse(BaseModel):
    """Project-wide risk assessment & active alert summary."""

    total_assessed_records: int
    active_alerts_count: int
    total_alerts_count: int
    risk_category_distribution: dict[str, int]
    alert_status_distribution: dict[str, int]
    by_location: list[dict[str, Any]]
    advisory_note: str


class LocationRiskResponse(BaseModel):
    """Location-specific risk profile and recent alerts."""

    location_name: str
    latitude: float
    longitude: float
    records_evaluated: int
    max_risk_score: float
    mean_risk_score: float
    highest_risk_category: str
    risk_category_distribution: dict[str, int]
    active_alerts: list[AlertResponse]
