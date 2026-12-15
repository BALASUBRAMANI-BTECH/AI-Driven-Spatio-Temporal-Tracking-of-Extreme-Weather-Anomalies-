"""Centralized configuration management driven by environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent


# Open-Meteo hourly and daily parameters covering all 9 required variables
HOURLY_PARAMETERS: tuple[str, ...] = (
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
    "wind_direction_10m",
    "surface_pressure",
    "cloud_cover",
)

DAILY_PARAMETERS: tuple[str, ...] = (
    "temperature_2m_max",
    "temperature_2m_min",
)

ALL_WEATHER_PARAMETERS: tuple[str, ...] = (
    "temperature_2m",
    "temperature_2m_max",
    "temperature_2m_min",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
    "wind_direction_10m",
    "surface_pressure",
    "cloud_cover",
)

# Physical sanity bounds (generous enough to preserve genuine extreme weather anomalies)
PARAMETER_BOUNDS: dict[str, tuple[float, float]] = {
    "temperature_2m": (-90.0, 65.0),
    "temperature_2m_max": (-90.0, 65.0),
    "temperature_2m_min": (-90.0, 65.0),
    "relative_humidity_2m": (0.0, 100.0),
    "precipitation": (0.0, 2000.0),
    "wind_speed_10m": (0.0, 450.0),
    "wind_direction_10m": (0.0, 360.0),
    "surface_pressure": (500.0, 1100.0),
    "cloud_cover": (0.0, 100.0),
}

PARAMETER_UNITS: dict[str, str] = {
    "temperature_2m": "°C",
    "temperature_2m_max": "°C",
    "temperature_2m_min": "°C",
    "relative_humidity_2m": "%",
    "precipitation": "mm",
    "wind_speed_10m": "km/h",
    "wind_direction_10m": "°",
    "surface_pressure": "hPa",
    "cloud_cover": "%",
}


def _resolve_path(raw_path: str, base_dir: Path) -> Path:
    path = Path(raw_path)
    return path if path.is_absolute() else (base_dir / path).resolve()


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables and defaults."""

    project_root: Path = PROJECT_ROOT
    open_meteo_forecast_url: str = "https://api.open-meteo.com/v1/forecast"
    open_meteo_archive_url: str = "https://archive-api.open-meteo.com/v1/archive"
    forecast_days: int = 7
    historical_lookback_days: int = 30
    historical_lag_days: int = 2
    timezone: str = "UTC"
    api_timeout_seconds: int = 20
    api_max_retries: int = 3
    api_retry_backoff_seconds: float = 1.5
    era5_netcdf_path: Path | None = None
    data_raw_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "raw")
    data_processed_dir: Path = field(
        default_factory=lambda: PROJECT_ROOT / "data" / "processed"
    )
    logs_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "logs")
    locations_config_path: Path = field(
        default_factory=lambda: PROJECT_ROOT / "config" / "locations.json"
    )
    log_level: str = "INFO"

    def ensure_directories(self) -> None:
        """Create required runtime directories if they do not exist."""
        for directory in (
            self.data_raw_dir,
            self.data_raw_dir / "forecast",
            self.data_raw_dir / "historical",
            self.data_processed_dir,
            self.logs_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


def get_settings(env_file: str | Path | None = None) -> Settings:
    """Load environment variables (if .env exists) and construct Settings."""
    dotenv_path = Path(env_file) if env_file else (PROJECT_ROOT / ".env")
    if dotenv_path.exists():
        load_dotenv(dotenv_path=dotenv_path, override=False)

    forecast_days = max(1, min(16, int(os.getenv("FORECAST_DAYS", "7"))))
    lookback_days = max(1, int(os.getenv("HISTORICAL_LOOKBACK_DAYS", "30")))
    lag_days = max(0, int(os.getenv("HISTORICAL_LAG_DAYS", "2")))
    era5_raw = os.getenv("ERA5_NETCDF_PATH", "").strip()
    era5_path = _resolve_path(era5_raw, PROJECT_ROOT) if era5_raw else None

    settings = Settings(
        project_root=PROJECT_ROOT,
        open_meteo_forecast_url=os.getenv(
            "OPEN_METEO_FORECAST_URL", "https://api.open-meteo.com/v1/forecast"
        ).strip(),
        open_meteo_archive_url=os.getenv(
            "OPEN_METEO_ARCHIVE_URL", "https://archive-api.open-meteo.com/v1/archive"
        ).strip(),
        forecast_days=forecast_days,
        historical_lookback_days=lookback_days,
        historical_lag_days=lag_days,
        timezone=os.getenv("TIMEZONE", "UTC").strip() or "UTC",
        api_timeout_seconds=max(1, int(os.getenv("API_TIMEOUT_SECONDS", "20"))),
        api_max_retries=max(1, int(os.getenv("API_MAX_RETRIES", "3"))),
        api_retry_backoff_seconds=max(
            0.0, float(os.getenv("API_RETRY_BACKOFF_SECONDS", "1.5"))
        ),
        era5_netcdf_path=era5_path,
        data_raw_dir=_resolve_path(
            os.getenv("DATA_RAW_DIR", "data/raw"), PROJECT_ROOT
        ),
        data_processed_dir=_resolve_path(
            os.getenv("DATA_PROCESSED_DIR", "data/processed"), PROJECT_ROOT
        ),
        logs_dir=_resolve_path(os.getenv("LOGS_DIR", "logs"), PROJECT_ROOT),
        locations_config_path=_resolve_path(
            os.getenv("LOCATIONS_CONFIG_PATH", "config/locations.json"),
            PROJECT_ROOT,
        ),
        log_level=os.getenv("LOG_LEVEL", "INFO").strip().upper() or "INFO",
    )
    settings.ensure_directories()
    return settings
