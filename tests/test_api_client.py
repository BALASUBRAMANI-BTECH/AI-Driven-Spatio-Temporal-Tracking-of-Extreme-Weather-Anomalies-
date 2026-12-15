"""Unit tests for OpenMeteoClient connectivity, fetching, and error handling."""

from __future__ import annotations

from datetime import date
from unittest.mock import MagicMock

import pytest
import requests

from config.locations import Location
from src.data_collection.exceptions import (
    APIConnectionError,
    APIResponseValidationError,
    WeatherAPIError,
)
from src.data_collection.open_meteo_client import OpenMeteoClient
from tests.conftest import make_open_meteo_payload


def _mock_response(
    status_code: int = 200,
    json_data: object = None,
    json_error: Exception | None = None,
    text: str = "",
) -> MagicMock:
    resp = MagicMock(spec=requests.Response)
    resp.status_code = status_code
    resp.text = text
    if json_error is not None:
        resp.json.side_effect = json_error
    else:
        resp.json.return_value = json_data
    if status_code >= 400:
        http_err = requests.HTTPError(f"HTTP {status_code}", response=resp)
        resp.raise_for_status.side_effect = http_err
    else:
        resp.raise_for_status.return_value = None
    return resp


def test_api_connectivity_success(temp_settings, sample_locations) -> None:
    session = MagicMock(spec=requests.Session)
    session.get.return_value = _mock_response(
        200, {"latitude": 13.08, "longitude": 80.27, "hourly": {"time": ["2026-12-08T00:00"]}}
    )
    client = OpenMeteoClient(temp_settings, session=session)

    status = client.check_connectivity(sample_locations[0])

    assert status["connected"] is True
    assert status["status_code"] == 200
    assert "checked_at" in status
    session.get.assert_called_once()


def test_api_connectivity_failure(temp_settings, sample_locations) -> None:
    session = MagicMock(spec=requests.Session)
    session.get.side_effect = requests.Timeout("Request timed out")
    client = OpenMeteoClient(temp_settings, session=session)

    status = client.check_connectivity(sample_locations[0])

    assert status["connected"] is False
    assert "timed out" in status["message"].lower()


def test_fetch_forecast_attaches_collection_metadata(
    temp_settings, sample_locations
) -> None:
    loc = sample_locations[0]
    session = MagicMock(spec=requests.Session)
    session.get.return_value = _mock_response(200, make_open_meteo_payload(loc))
    client = OpenMeteoClient(temp_settings, session=session)

    payload = client.fetch_forecast(loc, forecast_days=7)

    meta = payload["_collection_metadata"]
    assert meta["dataset_type"] == "forecast"
    assert meta["source"] == "open-meteo-forecast"
    assert meta["location"]["name"] == "Chennai"
    assert meta["collected_at"]


def test_fetch_historical_uses_archive_endpoint(
    temp_settings, sample_locations
) -> None:
    loc = sample_locations[1]
    session = MagicMock(spec=requests.Session)
    session.get.return_value = _mock_response(
        200, make_open_meteo_payload(loc, start_date="2026-11-10")
    )
    client = OpenMeteoClient(temp_settings, session=session)

    payload = client.fetch_historical(loc, date(2026, 11, 10), date(2026, 11, 11))

    assert payload["_collection_metadata"]["dataset_type"] == "historical"
    called_url = session.get.call_args.args[0]
    assert called_url == temp_settings.open_meteo_archive_url


def test_timeout_raises_api_connection_error(temp_settings, sample_locations) -> None:
    session = MagicMock(spec=requests.Session)
    session.get.side_effect = requests.Timeout("Connection timed out")
    client = OpenMeteoClient(temp_settings, session=session)

    with pytest.raises(APIConnectionError):
        client.fetch_forecast(sample_locations[0])
    assert session.get.call_count == temp_settings.api_max_retries


def test_http_500_raises_weather_api_error(temp_settings, sample_locations) -> None:
    session = MagicMock(spec=requests.Session)
    session.get.return_value = _mock_response(500, text="Internal Server Error")
    client = OpenMeteoClient(temp_settings, session=session)

    with pytest.raises(WeatherAPIError):
        client.fetch_forecast(sample_locations[0])


def test_http_400_fails_without_retry(temp_settings, sample_locations) -> None:
    session = MagicMock(spec=requests.Session)
    session.get.return_value = _mock_response(400, text="Bad Request")
    client = OpenMeteoClient(temp_settings, session=session)

    with pytest.raises(WeatherAPIError):
        client.fetch_forecast(sample_locations[0])
    assert session.get.call_count == 1


def test_invalid_json_raises_validation_error(temp_settings, sample_locations) -> None:
    session = MagicMock(spec=requests.Session)
    session.get.return_value = _mock_response(200, json_error=ValueError("bad json"))
    client = OpenMeteoClient(temp_settings, session=session)

    with pytest.raises(APIResponseValidationError):
        client.fetch_forecast(sample_locations[0])


def test_missing_hourly_parameter_raises_validation_error(
    temp_settings, sample_locations
) -> None:
    loc = sample_locations[0]
    broken_payload = make_open_meteo_payload(loc)
    del broken_payload["hourly"]["surface_pressure"]

    session = MagicMock(spec=requests.Session)
    session.get.return_value = _mock_response(200, broken_payload)
    client = OpenMeteoClient(temp_settings, session=session)

    with pytest.raises(APIResponseValidationError, match="surface_pressure"):
        client.fetch_forecast(loc)
