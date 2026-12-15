"""Open-Meteo API client for forecast and historical archive weather data."""

from __future__ import annotations

import logging
import time
from datetime import date, datetime, timezone
from typing import Any

import requests

from config.locations import Location
from config.settings import DAILY_PARAMETERS, HOURLY_PARAMETERS, Settings
from src.data_collection.exceptions import (
    APIConnectionError,
    APIResponseValidationError,
    WeatherAPIError,
)
from src.data_collection.validators import validate_open_meteo_response


class OpenMeteoClient:
    """Client for Open-Meteo Forecast API and Historical Weather Archive API."""

    def __init__(
        self,
        settings: Settings,
        session: requests.Session | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.settings = settings
        self.session = session or requests.Session()
        self.logger = logger or logging.getLogger(__name__)

    def check_connectivity(self, sample_location: Location) -> dict[str, Any]:
        """Verify live reachability of the Open-Meteo Forecast API.

        Args:
            sample_location: Location used for a minimal 1-day health check query.

        Returns:
            Dictionary describing connection status, HTTP code, latency, and timestamp.
        """
        checked_at = datetime.now(timezone.utc).isoformat()
        params = {
            "latitude": sample_location.latitude,
            "longitude": sample_location.longitude,
            "hourly": "temperature_2m",
            "forecast_days": 1,
            "timezone": self.settings.timezone,
        }
        start_time = time.perf_counter()
        try:
            response = self.session.get(
                self.settings.open_meteo_forecast_url,
                params=params,
                timeout=self.settings.api_timeout_seconds,
            )
            latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
            response.raise_for_status()
            data = response.json()
            if not isinstance(data, dict) or data.get("error"):
                return {
                    "connected": False,
                    "status_code": response.status_code,
                    "latency_ms": latency_ms,
                    "checked_at": checked_at,
                    "message": str(data.get("reason", "Invalid API response")),
                }
            return {
                "connected": True,
                "status_code": response.status_code,
                "latency_ms": latency_ms,
                "checked_at": checked_at,
                "message": "Connected to Open-Meteo API",
            }
        except requests.RequestException as exc:
            latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
            return {
                "connected": False,
                "status_code": getattr(getattr(exc, "response", None), "status_code", None),
                "latency_ms": latency_ms,
                "checked_at": checked_at,
                "message": str(exc),
            }
        except ValueError as exc:
            latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
            return {
                "connected": False,
                "status_code": None,
                "latency_ms": latency_ms,
                "checked_at": checked_at,
                "message": f"Invalid JSON response: {exc}",
            }

    def fetch_forecast(
        self,
        location: Location,
        forecast_days: int | None = None,
    ) -> dict[str, Any]:
        """Fetch medium-range forecast data (up to 7 days by default) for a location.

        Forecast data is explicitly tagged as ``dataset_type='forecast'`` and kept
        separate from historical observed/reanalysis datasets.
        """
        days = forecast_days or self.settings.forecast_days
        if not 1 <= days <= 16:
            raise ValueError(f"forecast_days must be between 1 and 16, got {days}.")

        params = {
            "latitude": location.latitude,
            "longitude": location.longitude,
            "hourly": ",".join(HOURLY_PARAMETERS),
            "daily": ",".join(DAILY_PARAMETERS),
            "forecast_days": days,
            "timezone": self.settings.timezone,
        }
        self.logger.info(
            "Fetching %d-day forecast from Open-Meteo for %s (%.4f, %.4f)",
            days,
            location.name,
            location.latitude,
            location.longitude,
        )
        payload = self._request_with_retries(
            url=self.settings.open_meteo_forecast_url,
            params=params,
            dataset_type="forecast",
        )
        return self._attach_collection_metadata(
            payload=payload,
            location=location,
            dataset_type="forecast",
            source="open-meteo-forecast",
            extra={"forecast_days": days},
        )

    def fetch_historical(
        self,
        location: Location,
        start_date: date | str,
        end_date: date | str,
    ) -> dict[str, Any]:
        """Fetch historical weather archive data for a location and date range.

        Historical data is fetched from the Open-Meteo Historical Archive endpoint
        and tagged separately as ``dataset_type='historical'``.
        """
        start_str = start_date.isoformat() if isinstance(start_date, date) else start_date
        end_str = end_date.isoformat() if isinstance(end_date, date) else end_date

        params = {
            "latitude": location.latitude,
            "longitude": location.longitude,
            "start_date": start_str,
            "end_date": end_str,
            "hourly": ",".join(HOURLY_PARAMETERS),
            "daily": ",".join(DAILY_PARAMETERS),
            "timezone": self.settings.timezone,
        }
        self.logger.info(
            "Fetching historical archive (%s to %s) for %s (%.4f, %.4f)",
            start_str,
            end_str,
            location.name,
            location.latitude,
            location.longitude,
        )
        payload = self._request_with_retries(
            url=self.settings.open_meteo_archive_url,
            params=params,
            dataset_type="historical",
        )
        return self._attach_collection_metadata(
            payload=payload,
            location=location,
            dataset_type="historical",
            source="open-meteo-archive",
            extra={"start_date": start_str, "end_date": end_str},
        )

    def _request_with_retries(
        self,
        url: str,
        params: dict[str, Any],
        dataset_type: str,
    ) -> dict[str, Any]:
        """Execute an HTTP GET request with retries, timeouts, and validation."""
        last_exception: Exception | None = None
        max_attempts = self.settings.api_max_retries

        for attempt in range(1, max_attempts + 1):
            try:
                response = self.session.get(
                    url,
                    params=params,
                    timeout=self.settings.api_timeout_seconds,
                )
                if response.status_code >= 500 or response.status_code == 429:
                    raise WeatherAPIError(
                        f"Transient HTTP {response.status_code} from {url}"
                    )
                if response.status_code >= 400:
                    raise WeatherAPIError(
                        f"HTTP {response.status_code} from {url}: {response.text[:300]}"
                    )

                try:
                    payload = response.json()
                except ValueError as exc:
                    raise APIResponseValidationError(
                        f"Failed to decode JSON response from {url}: {exc}"
                    ) from exc

                return validate_open_meteo_response(
                    payload, expected_dataset_type=dataset_type
                )

            except (requests.Timeout, requests.ConnectionError) as exc:
                last_exception = APIConnectionError(
                    f"Connection/timeout error calling {url}: {exc}"
                )
            except WeatherAPIError as exc:
                # Non-retryable 4xx (except 429) should fail immediately
                if "HTTP 4" in str(exc) and "HTTP 429" not in str(exc):
                    raise
                last_exception = exc
            except APIResponseValidationError:
                raise

            if attempt < max_attempts:
                sleep_seconds = self.settings.api_retry_backoff_seconds * attempt
                self.logger.warning(
                    "Attempt %d/%d failed (%s). Retrying in %.1fs...",
                    attempt,
                    max_attempts,
                    last_exception,
                    sleep_seconds,
                )
                if sleep_seconds > 0:
                    time.sleep(sleep_seconds)

        assert last_exception is not None
        raise last_exception

    @staticmethod
    def _attach_collection_metadata(
        payload: dict[str, Any],
        location: Location,
        dataset_type: str,
        source: str,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Attach immutable collection metadata without altering API values."""
        enriched = dict(payload)
        metadata = {
            "collected_at": datetime.now(timezone.utc).isoformat(),
            "dataset_type": dataset_type,
            "source": source,
            "location": location.to_dict(),
        }
        if extra:
            metadata.update(extra)
        enriched["_collection_metadata"] = metadata
        return enriched
