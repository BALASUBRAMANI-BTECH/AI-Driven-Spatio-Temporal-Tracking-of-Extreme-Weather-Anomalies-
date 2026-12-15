"""In-application and optional SMTP email notification dispatch with failure logging."""

from __future__ import annotations

import logging
import os
import smtplib
from dataclasses import dataclass
from email.message import EmailMessage
from typing import Any

from sqlalchemy.orm import Session

from src.risk_assessment.models import NotificationLogRecord, WeatherAlertRecord


@dataclass(frozen=True)
class SMTPConfig:
    """Optional SMTP configuration loaded from environment variables."""

    enabled: bool = False
    host: str = ""
    port: int = 587
    username: str = ""
    password: str = ""
    from_email: str = ""
    to_email: str = ""

    @classmethod
    def from_env(cls) -> "SMTPConfig":
        enabled = os.getenv("SMTP_ENABLED", "false").strip().lower() == "true"
        return cls(
            enabled=enabled,
            host=os.getenv("SMTP_HOST", "").strip(),
            port=int(os.getenv("SMTP_PORT", "587")),
            username=os.getenv("SMTP_USERNAME", "").strip(),
            password=os.getenv("SMTP_PASSWORD", "").strip(),
            from_email=os.getenv("SMTP_FROM_EMAIL", "").strip(),
            to_email=os.getenv("SMTP_TO_EMAIL", "").strip(),
        )


class NotificationService:
    """Dispatches in-app alert notifications and optional SMTP emails safely."""

    def __init__(
        self,
        smtp_config: SMTPConfig | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.smtp_config = smtp_config or SMTPConfig.from_env()
        self.logger = logger or logging.getLogger(__name__)

    def notify_alert(
        self, session: Session, alert: WeatherAlertRecord, event_label: str = "created"
    ) -> list[dict[str, Any]]:
        """Record an in-app notification and optionally send an SMTP email."""
        results: list[dict[str, Any]] = []
        message_text = (
            f"[{alert.status}] {alert.risk_category} Weather Risk ({alert.risk_score}/100) "
            f"for {alert.location_name}: {alert.weather_event_type} at "
            f"{alert.forecast_timestamp.isoformat()} (Advisory only, not an official warning)."
        )

        # 1. Always record in-application notification
        in_app_log = NotificationLogRecord(
            alert_id=alert.alert_id,
            channel="in_app",
            recipient="dashboard_inbox",
            status="logged_only",
            message=message_text,
            error_detail=None,
        )
        session.add(in_app_log)
        results.append({"channel": "in_app", "status": "logged_only"})

        # 2. Optional external SMTP email ONLY when explicitly enabled and configured
        if (
            self.smtp_config.enabled
            and self.smtp_config.host
            and self.smtp_config.to_email
        ):
            email_status, err_msg = self._send_smtp_email(
                subject=f"[{alert.risk_category}] Weather Advisory: {alert.location_name} ({event_label})",
                body=message_text,
            )
            smtp_log = NotificationLogRecord(
                alert_id=alert.alert_id,
                channel="smtp_email",
                recipient=self.smtp_config.to_email,
                status=email_status,
                message=message_text,
                error_detail=err_msg,
            )
            session.add(smtp_log)
            results.append(
                {"channel": "smtp_email", "status": email_status, "error": err_msg}
            )

        return results

    def _send_smtp_email(self, subject: str, body: str) -> tuple[str, str | None]:
        """Attempt SMTP delivery and return ``(status, error_detail)`` without raising."""
        cfg = self.smtp_config
        msg = EmailMessage()
        msg["Subject"] = subject
        msg["From"] = cfg.from_email or cfg.username or "weather-advisory@localhost"
        msg["To"] = cfg.to_email
        msg.set_content(body)

        try:
            with smtplib.SMTP(cfg.host, cfg.port, timeout=10) as client:
                client.starttls()
                if cfg.username and cfg.password:
                    client.login(cfg.username, cfg.password)
                client.send_message(msg)
            self.logger.info("Sent SMTP notification to %s", cfg.to_email)
            return "sent", None
        except Exception as exc:
            self.logger.error("SMTP notification failed: %s", exc)
            return "failed", str(exc)
