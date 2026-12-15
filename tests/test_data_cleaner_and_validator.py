"""Tests for WeatherDataValidator and WeatherDataCleaner."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from config.settings import ALL_WEATHER_PARAMETERS
from src.data_preprocessing.data_cleaner import WeatherDataCleaner
from src.data_preprocessing.data_validator import WeatherDataValidator
from src.data_preprocessing.exceptions import DataValidationError


def _sample_dirty_dataframe() -> pd.DataFrame:
    rows = []
    for hour in range(24):
        rows.append(
            {
                "timestamp": f"2026-11-20T{hour:02d}:00:00Z",
                "location_name": "Chennai",
                "latitude": 13.0827,
                "longitude": 80.2707,
                "dataset_type": "historical",
                "data_source": "open-meteo-archive",
                "temperature_2m": 28.0 + (hour % 6) * 0.3,
                "temperature_2m_max": 32.0,
                "temperature_2m_min": 24.0,
                "relative_humidity_2m": 72.0,
                "precipitation": 0.0,
                "wind_speed_10m": 12.0,
                "wind_direction_10m": 160.0,
                "surface_pressure": 1012.0,
                "cloud_cover": 40.0,
            }
        )

    # Inject missing values, invalid measurements, inconsistent timestamp formats,
    # an extreme weather event (must be preserved!), duplicate, and invalid rows
    rows[2]["temperature_2m"] = np.nan
    rows[3]["precipitation"] = np.nan
    rows[4]["relative_humidity_2m"] = 180.0  # physically invalid -> nullified & imputed
    rows[5]["timestamp"] = "2026/11/20 05:00:00"  # alternate timestamp format
    rows[10]["temperature_2m"] = 47.5  # genuine extreme heat anomaly -> MUST preserve
    rows[10]["precipitation"] = 85.0  # genuine extreme rainfall -> MUST preserve

    # Duplicate row for hour 0
    rows.append(dict(rows[0]))
    # Invalid coordinate row -> rejected
    bad_coord = dict(rows[1])
    bad_coord["timestamp"] = "2026-11-21T00:00:00Z"
    bad_coord["latitude"] = 140.0
    rows.append(bad_coord)
    # Invalid timestamp row -> rejected
    bad_ts = dict(rows[1])
    bad_ts["timestamp"] = "not-a-date"
    rows.append(bad_ts)

    return pd.DataFrame(rows)


def test_validator_detects_issues_and_enforces_schema() -> None:
    df = _sample_dirty_dataframe()
    validator = WeatherDataValidator()
    result = validator.validate(df)

    assert result.is_valid is True
    assert result.invalid_timestamp_count == 1
    assert result.invalid_coordinate_count == 1
    assert result.duplicate_record_count == 1
    assert result.invalid_measurement_counts["relative_humidity_2m"] == 1

    with pytest.raises(DataValidationError):
        validator.validate(pd.DataFrame({"foo": [1]}))


def test_cleaner_handles_missing_duplicates_timestamps_and_preserves_outliers() -> None:
    df = _sample_dirty_dataframe()
    cleaner = WeatherDataCleaner()
    cleaned_df, summary = cleaner.clean(df)

    # 27 raw rows - 1 invalid ts - 1 invalid coord - 1 duplicate = 24
    assert summary.total_input_records == 27
    assert summary.records_processed == 24
    assert summary.duplicate_records_removed == 1
    assert summary.rejection_reasons["invalid_timestamp"] == 1
    assert summary.rejection_reasons["invalid_coordinates"] == 1
    assert summary.total_missing_after == 0
    assert pd.api.types.is_datetime64_any_dtype(cleaned_df["timestamp"])

    # Invalid humidity 180 was sanitized and imputed within [0, 100]
    assert cleaned_df["relative_humidity_2m"].between(0.0, 100.0).all()

    # Extreme weather event at hour 10 MUST be preserved and flagged
    extreme_row = cleaned_df.loc[cleaned_df["timestamp"].dt.hour == 10].iloc[0]
    assert extreme_row["temperature_2m"] == pytest.approx(47.5)
    assert extreme_row["precipitation"] == pytest.approx(85.0)
    assert bool(extreme_row["is_extreme_weather_event"]) is True
    assert bool(extreme_row["is_outlier_temperature"]) is True
    assert bool(extreme_row["is_outlier_precipitation"]) is True

    for col in ALL_WEATHER_PARAMETERS:
        assert cleaned_df[col].isna().sum() == 0
