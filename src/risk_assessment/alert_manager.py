"""Alert querying, filtering, acknowledgement, resolution, and history management."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session, joinedload

from src.risk_assessment.exceptions import AlertManagementError
from src.risk_assessment.models import (
    AlertHistoryRecord,
    RiskAssessmentRecord,
    WeatherAlertRecord,
)

VALID_ALERT_STATUSES = frozenset({"Active", "Updated", "Resolved"})


class AlertManager:
    """Provides CRUD, filtering, and lifecycle management for weather risk alerts."""

    def list_alerts(
        self,
        session: Session,
        location: str | None = None,
        risk_category: str | None = None,
        status: str | None = None,
        start_date: datetime | None = None,
        end_date: datetime | None = None,
        limit: int = 200,
    ) -> list[WeatherAlertRecord]:
        stmt = select(WeatherAlertRecord)
        if location:
            stmt = stmt.where(
                func.lower(WeatherAlertRecord.location_name) == location.strip().lower()
            )
        if risk_category:
            stmt = stmt.where(
                func.lower(WeatherAlertRecord.risk_category)
                == risk_category.strip().lower()
            )
        if status:
            stmt = stmt.where(
                func.lower(WeatherAlertRecord.status) == status.strip().lower()
            )
        if start_date:
            stmt = stmt.where(WeatherAlertRecord.forecast_timestamp >= start_date)
        if end_date:
            stmt = stmt.where(WeatherAlertRecord.forecast_timestamp <= end_date)

        stmt = stmt.order_by(
            WeatherAlertRecord.risk_score.desc(),
            WeatherAlertRecord.forecast_timestamp.asc(),
        ).limit(limit)
        return list(session.execute(stmt).scalars().all())

    def list_active_alerts(self, session: Session) -> list[WeatherAlertRecord]:
        stmt = (
            select(WeatherAlertRecord)
            .where(WeatherAlertRecord.status.in_(["Active", "Updated"]))
            .order_by(
                WeatherAlertRecord.risk_score.desc(),
                WeatherAlertRecord.forecast_timestamp.asc(),
            )
        )
        return list(session.execute(stmt).scalars().all())

    def get_alert_by_id(
        self, session: Session, alert_id: str
    ) -> WeatherAlertRecord:
        stmt = (
            select(WeatherAlertRecord)
            .options(joinedload(WeatherAlertRecord.history_entries))
            .where(WeatherAlertRecord.alert_id == alert_id)
        )
        alert = session.execute(stmt).unique().scalar_one_or_none()
        if alert is None:
            raise AlertManagementError(f"Alert '{alert_id}' not found.")
        return alert

    def update_status(
        self,
        session: Session,
        alert_id: str,
        new_status: str,
        acknowledged: bool | None = None,
        changed_by: str = "operator",
        reason: str = "Manual status update",
    ) -> WeatherAlertRecord:
        if new_status not in VALID_ALERT_STATUSES:
            raise AlertManagementError(
                f"Invalid alert status '{new_status}'. Expected one of {sorted(VALID_ALERT_STATUSES)}."
            )

        alert = self.get_alert_by_id(session, alert_id)
        now_utc = datetime.now(timezone.utc)
        prev_status = alert.status

        alert.status = new_status
        alert.updated_at = now_utc

        if acknowledged is True:
            alert.acknowledged = True
            alert.acknowledged_by = changed_by
            alert.acknowledged_at = now_utc
        elif acknowledged is False:
            alert.acknowledged = False

        if new_status == "Resolved":
            alert.resolved_at = now_utc

        session.add(
            AlertHistoryRecord(
                alert_id=alert.alert_id,
                previous_status=prev_status,
                new_status=new_status,
                previous_risk_score=alert.risk_score,
                new_risk_score=alert.risk_score,
                previous_risk_category=alert.risk_category,
                new_risk_category=alert.risk_category,
                change_reason=reason,
                changed_by=changed_by,
                changed_at=now_utc,
            )
        )
        session.commit()
        session.refresh(alert)
        return alert

    def get_risk_summary(self, session: Session) -> dict[str, Any]:
        assessments = list(session.execute(select(RiskAssessmentRecord)).scalars().all())
        alerts = list(session.execute(select(WeatherAlertRecord)).scalars().all())

        risk_dist: dict[str, int] = {}
        loc_stats: dict[str, dict[str, Any]] = {}
        for rec in assessments:
            risk_dist[rec.risk_category] = risk_dist.get(rec.risk_category, 0) + 1
            entry = loc_stats.setdefault(
                rec.location_name,
                {
                    "location_name": rec.location_name,
                    "latitude": rec.latitude,
                    "longitude": rec.longitude,
                    "records": 0,
                    "max_risk_score": 0.0,
                    "score_sum": 0.0,
                    "active_alerts": 0,
                },
            )
            entry["records"] += 1
            entry["score_sum"] += rec.risk_score
            entry["max_risk_score"] = max(entry["max_risk_score"], rec.risk_score)

        status_dist: dict[str, int] = {}
        active_count = 0
        for al in alerts:
            status_dist[al.status] = status_dist.get(al.status, 0) + 1
            if al.status in ("Active", "Updated"):
                active_count += 1
                if al.location_name in loc_stats:
                    loc_stats[al.location_name]["active_alerts"] += 1

        by_location = []
        for _, val in sorted(loc_stats.items()):
            by_location.append(
                {
                    "location_name": val["location_name"],
                    "latitude": val["latitude"],
                    "longitude": val["longitude"],
                    "records": val["records"],
                    "max_risk_score": round(val["max_risk_score"], 2),
                    "mean_risk_score": round(
                        val["score_sum"] / max(1, val["records"]), 2
                    ),
                    "active_alerts": val["active_alerts"],
                }
            )

        return {
            "total_assessed_records": len(assessments),
            "active_alerts_count": active_count,
            "total_alerts_count": len(alerts),
            "risk_category_distribution": risk_dist,
            "alert_status_distribution": status_dist,
            "by_location": by_location,
            "advisory_note": (
                "Application risk scores (0-100) are advisory triage bands and "
                "do not represent calibrated probabilities or official meteorological warnings."
            ),
        }

    def get_location_risk(
        self, session: Session, location: str
    ) -> dict[str, Any]:
        stmt = select(RiskAssessmentRecord).where(
            func.lower(RiskAssessmentRecord.location_name) == location.strip().lower()
        )
        rows = list(session.execute(stmt).scalars().all())
        if not rows:
            raise AlertManagementError(f"No risk assessment records found for '{location}'.")

        dist: dict[str, int] = {}
        scores: list[float] = []
        highest_cat = "Normal"
        best_score = -1.0
        for r in rows:
            dist[r.risk_category] = dist.get(r.risk_category, 0) + 1
            scores.append(r.risk_score)
            if r.risk_score > best_score:
                best_score = r.risk_score
                highest_cat = r.risk_category

        active_alerts = self.list_alerts(session, location=location)
        active_only = [a for a in active_alerts if a.status in ("Active", "Updated")]

        return {
            "location_name": rows[0].location_name,
            "latitude": rows[0].latitude,
            "longitude": rows[0].longitude,
            "records_evaluated": len(rows),
            "max_risk_score": round(max(scores), 2),
            "mean_risk_score": round(sum(scores) / len(scores), 2),
            "highest_risk_category": highest_cat,
            "risk_category_distribution": dist,
            "active_alerts": active_only,
        }
