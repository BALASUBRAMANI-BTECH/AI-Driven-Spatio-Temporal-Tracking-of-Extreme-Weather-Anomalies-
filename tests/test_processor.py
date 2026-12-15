"""Tests for WeatherDataProcessor: schema, missing values, dedup, and validation."""

from __future__ import annotations

import pandas as pd
import pytest

from config.settings import ALL_WEATHER_PARAMETERS
from src.data_collection.exceptions import DataProcessingError
from src.data_collection.processor import CANONICAL_COLUMNS, WeatherDataProcessor
from tests.conftest import make_open_meteo_payload


def _wrap_payload(loc, with_missing: bool = False, dataset_type: str = "forecast"):
    payload = make_open_meteo_payload(loc, with_missing=with_missing)
    payload["_collection_metadata"] = {
        "collected_at": "2026-12-08T10:00:00+00:00",
        "dataset_type": dataset_type,
        "source": f"open-meteo-{dataset_type}",
        "location": loc.to_dict(),
    }
    return payload


def test_multi_location_dataframe_structure(sample_locations) -> None:
    processor = WeatherDataProcessor()
    payloads = [_wrap_payload(loc) for loc in sample_locations]

    df, stats = processor.responses_to_dataframe(payloads, dataset_type="forecast")

    assert list(df.columns) == list(CANONICAL_COLUMNS)
    assert stats.locations_count == len(sample_locations)
    assert len(df) == len(sample_locations) * 48
    assert pd.api.types.is_datetime64_any_dtype(df["timestamp"])
    assert pd.api.types.is_datetime64_any_dtype(df["collected_at"])
    for param in ALL_WEATHER_PARAMETERS:
        assert param in df.columns
        assert pd.api.types.is_numeric_dtype(df[param])
        assert df[param].isna().sum() == 0


def test_missing_value_handling_and_daily_fallback(sample_locations) -> None:
    processor = WeatherDataProcessor()
    payload = _wrap_payload(sample_locations[0], with_missing=True)

    df, stats = processor.responses_to_dataframe([payload], dataset_type="forecast")

    assert stats.missing_values_detected > 0
    assert stats.remaining_nulls == 0
    assert stats.missing_values_handled == stats.missing_values_detected
    assert df[list(ALL_WEATHER_PARAMETERS)].isna().sum().sum() == 0


def test_duplicate_removal_and_out_of_range_sanitization(sample_locations) -> None:
    processor = WeatherDataProcessor()
    payload = _wrap_payload(sample_locations[0])
    # Inject out-of-range humidity & duplicate record
    payload["hourly"]["relative_humidity_2m"][3] = 250.0
    payload["hourly"]["time"].append(payload["hourly"]["time"][0])
    for key in payload["hourly"]:
        if key != "time":
            payload["hourly"][key].append(payload["hourly"][key][0])

    df, stats = processor.responses_to_dataframe([payload], dataset_type="forecast")

    assert stats.duplicates_removed == 1
    assert stats.out_of_range_nullified["relative_humidity_2m"] == 1
    assert len(df) == 48
    assert df["relative_humidity_2m"].between(0.0, 100.0).all()


def test_prevents_mixing_forecast_and_historical(sample_locations) -> None:
    processor = WeatherDataProcessor()
    payloads = [
        _wrap_payload(sample_locations[0], dataset_type="forecast"),
        _wrap_payload(sample_locations[1], dataset_type="historical"),
    ]

    with pytest.raises(DataProcessingError, match="Dataset mixing prevented"):
        processor.responses_to_dataframe(payloads, dataset_type="forecast")
