"""Module 8: Unified Dashboard Backend & Integration Layer."""

from src.dashboard_backend.app import app, create_dashboard_app
from src.dashboard_backend.integration_service import SystemIntegrationService

__all__ = ["SystemIntegrationService", "app", "create_dashboard_app"]
