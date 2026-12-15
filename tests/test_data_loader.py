"""Tests for Module 2 WeatherDataLoader (CSV and JSON discovery & loading)."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from src.data_preprocessing.data_loader import WeatherDataLoader
from src.data_preprocessing.exceptions import DataLoadingError
from tests.conftest import make_open_meteo_payload


def test_discovers_and_loads_csv_files(temp_settings, sample_locations) -> None:
    loc = sample_locations[0]
    hist_csv = temp_settings.data_processed_dir / "historical_weather.csv"
    fc_csv = temp_settings.data_processed_dir / "forecast_weather.csv"

    pd.DataFrame(
        [
            {
                "timestamp": "2026-11-20T00:00:00Z",
                "location_name": loc.name,
                "latitude": loc.latitude,
                "longitude": loc.longitude,
                "dataset_type": "historical",
                "temperature_2m": 28.5,
            }
        ]
    ).to_csv(hist_csv, index=False)
    pd.DataFrame(
        [
            {
                "timestamp": "2026-12-08T00:00:00Z",
                "location_name": loc.name,
                "latitude": loc.latitude,
                "longitude": loc.longitude,
                "dataset_type": "forecast",
                "temperature_2m": 29.1,
            }
        ]
    ).to_csv(fc_csv, index=False)

    loader = WeatherDataLoader(
        temp_settings.data_raw_dir, temp_settings.data_processed_dir
    )
    df, paths = loader.load_weather_data(source_mode="csv")

    assert len(paths) == 2
    assert len(df) == 2
    assert set(df["dataset_type"]) == {"historical", "forecast"}


def test_loads_raw_open_meteo_json_files(temp_settings, sample_locations) -> None:
    loc = sample_locations[0]
    payload = make_open_meteo_payload(loc)
    payload["_collection_metadata"] = {
        "collected_at": "2026-12-08T10:00:00+00:00",
        "dataset_type": "forecast",
        "source": "open-meteo-forecast",
        "location": loc.to_dict(),
    }
    raw_file = temp_settings.data_raw_dir / "forecast" / "chennai_test.json"
    raw_file.write_text(json.dumps(payload), encoding="utf-8")

    # Also write ignored metadata JSONs that must NOT be loaded as weather
    (temp_settings.data_raw_dir / "locations.json").write_text("[]", encoding="utf-8")

    loader = WeatherDataLoader(
        temp_settings.data_raw_dir, temp_settings.data_processed_dir
    )
    df, paths = loader.load_weather_data(source_mode="json")

    assert len(paths) == 1
    assert len(df) == 48
    assert set(df["location_name"]) == {"Chennai"}
    assert set(df["dataset_type"]) == {"forecast"}


def test_raises_when_no_inputs_found(temp_settings) -> None:
    loader = WeatherDataLoader(
        temp_settings.data_raw_dir, temp_settings.data_processed_dir
    )
    with pytest.raises(DataLoadingError):
        loader.load_weather_data(source_mode="auto")
