"""End-to-end mocked pipeline and CLI report tests."""

from __future__ import annotations

from datetime import date
from unittest.mock import MagicMock

import requests

from src.data_collection.open_meteo_client import OpenMeteoClient
from src.data_collection.pipeline import WeatherCollectionPipeline
from tests.conftest import make_open_meteo_payload


def test_full_mocked_pipeline_run(temp_settings, sample_locations) -> None:
    session = MagicMock(spec=requests.Session)

    def fake_get(url: str, params: dict, timeout: int):
        lat = float(params["latitude"])
        matched = min(
            sample_locations,
            key=lambda loc: abs(loc.latitude - lat),
        )
        resp = MagicMock(spec=requests.Response)
        resp.status_code = 200
        resp.raise_for_status.return_value = None
        if "archive" in url:
            resp.json.return_value = make_open_meteo_payload(
                matched, start_date="2026-11-20"
            )
        else:
            resp.json.return_value = make_open_meteo_payload(
                matched, with_missing=True
            )
        return resp

    session.get.side_effect = fake_get
    client = OpenMeteoClient(temp_settings, session=session)
    pipeline = WeatherCollectionPipeline(
        settings=temp_settings,
        locations=sample_locations,
        client=client,
    )

    summary = pipeline.run(
        include_forecast=True,
        include_historical=True,
        historical_start_date=date(2026, 11, 20),
        historical_end_date=date(2026, 11, 21),
    )

    assert summary["api_connection"]["connected"] is True
    assert summary["locations_collected"] == 6
    assert summary["datasets"]["forecast"]["records"] == 6 * 48
    assert summary["datasets"]["historical"]["records"] == 6 * 48
    assert not summary["errors"]
    assert "MODULE 1: WEATHER DATA COLLECTION - STATUS REPORT" in summary["cli_report"]
    assert (temp_settings.data_processed_dir / "forecast_weather.csv").exists()
    assert (temp_settings.data_processed_dir / "historical_weather.csv").exists()
    assert (temp_settings.data_processed_dir / "collection_status.json").exists()
    assert (temp_settings.data_processed_dir / "status_preview.html").exists()
