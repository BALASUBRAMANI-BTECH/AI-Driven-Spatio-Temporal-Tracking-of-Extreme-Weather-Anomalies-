"""Deduplicating weather alert generator with continuing-event updates."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from src.risk_assessment.models import AlertHistoryRecord, WeatherAlertRecord
from src.risk_assessment.notification_service import NotificationService


class AlertGenerator:
    """Consolidates continuing weather risk episodes into deduplicated alerts."""

    def __init__(
        self,
        min_alert_score: float = 20.0,
        continuation_gap_hours: float = 12.0,
        notification_service: NotificationService | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.min_alert_score = float(min_alert_score)
        self.continuation_gap_hours = float(continuation_gap_hours)
        self.notification_service = notification_service or NotificationService()
        self.logger = logger or logging.getLogger(__name__)

    def generate_and_persist(
        self,
        session: Session,
        assessed_df: pd.DataFrame,
        dataset_filter: str = "forecast",
    ) -> dict[str, int]:
        """Group continuing events, prevent duplicate alerts, and update severity changes."""
        df = assessed_df.copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

        if dataset_filter != "all" and "dataset_type" in df.columns:
            df = df[df["dataset_type"] == dataset_filter].copy()

        eligible = df[df["risk_score"] >= self.min_alert_score].copy()
        if eligible.empty:
            self.logger.info("No records met min_alert_score=%.1f", self.min_alert_score)
            return {"created": 0, "updated": 0, "duplicates_prevented": 0}

        episodes = self._group_continuing_episodes(eligible)
        now_utc = datetime.now(timezone.utc)

        existing_count = session.query(WeatherAlertRecord).count()
        seq = existing_count

        created = 0
        updated = 0
        duplicates_prevented = 0

        for ep in episodes:
            existing_alert = session.execute(
                select(WeatherAlertRecord).where(
                    WeatherAlertRecord.event_key == ep["event_key"],
                    WeatherAlertRecord.status.in_(["Active", "Updated"]),
                )
            ).scalar_one_or_none()

            if existing_alert is not None:
                # Update only if score/category shifted or episode window extended
                score_changed = abs(existing_alert.risk_score - ep["risk_score"]) >= 1.0
                cat_changed = existing_alert.risk_category != ep["risk_category"]
                new_last_seen = ep["last_seen_timestamp"]
                existing_last = existing_alert.last_seen_timestamp
                if existing_last.tzinfo is None:
                    existing_last = existing_last.replace(tzinfo=timezone.utc)
                extended = new_last_seen > existing_last

                if score_changed or cat_changed or extended:
                    prev_status = existing_alert.status
                    prev_score = existing_alert.risk_score
                    prev_cat = existing_alert.risk_category

                    existing_alert.status = "Updated"
                    existing_alert.risk_score = ep["risk_score"]
                    existing_alert.risk_category = ep["risk_category"]
                    existing_alert.last_seen_timestamp = ep["last_seen_timestamp"]
                    existing_alert.expected_duration_hours = ep["expected_duration_hours"]
                    existing_alert.description = ep["description"]
                    existing_alert.supporting_evidence = ep["supporting_evidence"]
                    existing_alert.updated_at = now_utc

                    session.add(
                        AlertHistoryRecord(
                            alert_id=existing_alert.alert_id,
                            previous_status=prev_status,
                            new_status="Updated",
                            previous_risk_score=prev_score,
                            new_risk_score=ep["risk_score"],
                            previous_risk_category=prev_cat,
                            new_risk_category=ep["risk_category"],
                            change_reason="Continuing weather event updated on new severity/duration",
                            changed_by="system",
                            changed_at=now_utc,
                        )
                    )
                    self.notification_service.notify_alert(
                        session, existing_alert, event_label="updated"
                    )
                    updated += 1
                else:
                    duplicates_prevented += 1
                continue

            seq += 1
            alert_id = f"ALT_{ep['forecast_timestamp'].strftime('%Y%m%d')}_{seq:04d}"
            alert_row = WeatherAlertRecord(
                alert_id=alert_id,
                event_key=ep["event_key"],
                location_name=ep["location_name"],
                latitude=ep["latitude"],
                longitude=ep["longitude"],
                dataset_type=ep["dataset_type"],
                weather_event_type=ep["weather_event_type"],
                risk_score=ep["risk_score"],
                risk_category=ep["risk_category"],
                description=ep["description"],
                forecast_timestamp=ep["forecast_timestamp"],
                last_seen_timestamp=ep["last_seen_timestamp"],
                detection_timestamp=now_utc,
                expected_duration_hours=ep["expected_duration_hours"],
                supporting_evidence=ep["supporting_evidence"],
                track_id=ep["track_id"],
                status="Active",
                acknowledged=False,
            )
            session.add(alert_row)
            session.add(
                AlertHistoryRecord(
                    alert_id=alert_id,
                    previous_status=None,
                    new_status="Active",
                    previous_risk_score=None,
                    new_risk_score=ep["risk_score"],
                    previous_risk_category=None,
                    new_risk_category=ep["risk_category"],
                    change_reason="Initial alert generated from Module 7 risk engine",
                    changed_by="system",
                    changed_at=now_utc,
                )
            )
            self.notification_service.notify_alert(
                session, alert_row, event_label="created"
            )
            created += 1

        session.commit()
        self.logger.info(
            "Alert generation complete: created=%d, updated=%d, duplicates_prevented=%d",
            created,
            updated,
            duplicates_prevented,
        )
        return {
            "created": created,
            "updated": updated,
            "duplicates_prevented": duplicates_prevented,
        }

    def _group_continuing_episodes(self, df: pd.DataFrame) -> list[dict[str, Any]]:
        """Group contiguous hours for the same location & event type into episode alerts."""
        episodes: list[dict[str, Any]] = []
        ordered = df.sort_values(
            by=["location_name", "dominant_event_type", "dataset_type", "timestamp"]
        )

        for (loc, event_type, ds_type), grp in ordered.groupby(
            ["location_name", "dominant_event_type", "dataset_type"], sort=True
        ):
            grp = grp.sort_values("timestamp").reset_index(drop=True)
            chunks: list[list[int]] = [[0]]
            for i in range(1, len(grp)):
                gap_h = (
                    grp.loc[i, "timestamp"] - grp.loc[i - 1, "timestamp"]
                ).total_seconds() / 3600.0
                if gap_h <= self.continuation_gap_hours:
                    chunks[-1].append(i)
                else:
                    chunks.append([i])

            for ep_num, idxs in enumerate(chunks, start=1):
                sub = grp.iloc[idxs]
                peak_idx = sub["risk_score"].idxmax()
                peak_row = sub.loc[peak_idx]
                t_start = sub["timestamp"].min().to_pydatetime()
                t_end = sub["timestamp"].max().to_pydatetime()
                duration_h = round(
                    max(1.0, (t_end - t_start).total_seconds() / 3600.0 + 1.0), 2
                )
                peak_score = round(float(peak_row["risk_score"]), 2)
                peak_cat = str(peak_row["risk_category"])
                track_id = str(peak_row.get("track_id", "NONE"))

                event_key = (
                    f"{loc}|{event_type}|{ds_type}|{t_start.strftime('%Y%m%d%H')}"
                )
                evidence = {
                    "peak_anomaly_score": round(float(peak_row.get("anomaly_score", 0.0)), 4),
                    "temperature_2m_c": round(float(peak_row.get("temperature_2m", 0.0)), 2),
                    "precipitation_mm": round(float(peak_row.get("precipitation", 0.0)), 2),
                    "wind_speed_10m_kmh": round(float(peak_row.get("wind_speed_10m", 0.0)), 2),
                    "surface_pressure_hpa": round(float(peak_row.get("surface_pressure", 0.0)), 2),
                    "is_statistical_anomaly": bool(peak_row.get("is_statistical_anomaly", False)),
                    "is_meteorological_hazard": bool(
                        peak_row.get("is_meteorological_hazard", False)
                    ),
                    "is_official_weather_warning": False,
                    "episode_hours_count": int(len(sub)),
                    "explanation": str(peak_row.get("score_explanation", "")),
                }
                desc = (
                    f"Advisory ({peak_cat}, score {peak_score}/100): {event_type} "
                    f"detected for {loc} starting {t_start.strftime('%Y-%m-%d %H:%M UTC')} "
                    f"(expected duration ~{duration_h:.1f}h). Not an official meteorological warning."
                )

                episodes.append(
                    {
                        "event_key": event_key,
                        "location_name": str(loc),
                        "latitude": float(peak_row["latitude"]),
                        "longitude": float(peak_row["longitude"]),
                        "dataset_type": str(ds_type),
                        "weather_event_type": str(event_type),
                        "risk_score": peak_score,
                        "risk_category": peak_cat,
                        "description": desc,
                        "forecast_timestamp": t_start,
                        "last_seen_timestamp": t_end,
                        "expected_duration_hours": duration_h,
                        "supporting_evidence": json.dumps(evidence),
                        "track_id": track_id,
                    }
                )

        return episodes
