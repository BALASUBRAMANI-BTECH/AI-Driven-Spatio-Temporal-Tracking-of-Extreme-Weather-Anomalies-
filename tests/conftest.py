"""Shared pytest fixtures for Module 1 tests (no live internet required)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from config.locations import DEFAULT_LOCATIONS, Location
from config.settings import Settings


@pytest.fixture()
def temp_settings(tmp_path: Path) -> Settings:
    """Create isolated temporary directories for each test."""
    settings = Settings(
        project_root=tmp_path,
        forecast_days=2,
        historical_lookback_days=2,
        historical_lag_days=2,
        api_timeout_seconds=5,
        api_max_retries=2,
        api_retry_backoff_seconds=0.0,
        data_raw_dir=tmp_path / "data" / "raw",
        data_processed_dir=tmp_path / "data" / "processed",
        logs_dir=tmp_path / "logs",
        locations_config_path=tmp_path / "config" / "locations.json",
    )
    settings.ensure_directories()
    return settings


@pytest.fixture()
def sample_locations() -> list[Location]:
    """Return all 6 configured Indian sample locations."""
    return list(DEFAULT_LOCATIONS)


def make_open_meteo_payload(
    location: Location,
    with_missing: bool = False,
    start_date: str = "2026-12-08",
) -> dict[str, Any]:
    """Build a realistic Open-Meteo JSON response covering 2 days (48 hourly records)."""
    times: list[str] = []
    for day_offset in (0, 1):
        day_num = int(start_date.split("-")[2]) + day_offset
        date_str = f"{start_date[:8]}{day_num:02d}"
        for hour in range(24):
            times.append(f"{date_str}T{hour:02d}:00")

    n = len(times)
    temps = [26.0 + (i % 24) * 0.2 for i in range(n)]
    humidity = [65.0 + (i % 10) for i in range(n)]
    precip = [0.0 if i % 6 != 0 else 1.5 for i in range(n)]
    wind_speed = [12.0 + (i % 5) for i in range(n)]
    wind_dir = [180.0 + (i % 30) for i in range(n)]
    pressure = [1012.0 + (i % 4) * 0.5 for i in range(n)]
    clouds = [35.0 + (i % 20) for i in range(n)]

    if with_missing:
        temps[5] = None
        humidity[10] = None
        precip[12] = None
        wind_speed[20] = None
        clouds[25] = None

    day0 = start_date
    day1_num = int(start_date.split("-")[2]) + 1
    day1 = f"{start_date[:8]}{day1_num:02d}"

    return {
        "latitude": location.latitude,
        "longitude": location.longitude,
        "generationtime_ms": 0.85,
        "utc_offset_seconds": 0,
        "timezone": "UTC",
        "timezone_abbreviation": "UTC",
        "elevation": 16.0,
        "hourly": {
            "time": times,
            "temperature_2m": temps,
            "relative_humidity_2m": humidity,
            "precipitation": precip,
            "wind_speed_10m": wind_speed,
            "wind_direction_10m": wind_dir,
            "surface_pressure": pressure,
            "cloud_cover": clouds,
        },
        "daily": {
            "time": [day0, day1],
            "temperature_2m_max": [31.5, None if with_missing else 32.0],
            "temperature_2m_min": [24.0, 24.5],
        },
    }
