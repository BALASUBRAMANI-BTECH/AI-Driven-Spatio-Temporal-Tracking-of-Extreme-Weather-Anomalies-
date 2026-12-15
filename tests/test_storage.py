"""Tests for WeatherStorage JSON, CSV, NetCDF, and location persistence."""

from __future__ import annotations

import json

import pandas as pd

from src.data_collection.processor import WeatherDataProcessor
from src.data_collection.storage import WeatherStorage
from tests.conftest import make_open_meteo_payload


def test_saves_raw_json_processed_csv_and_locations(
    temp_settings, sample_locations
) -> None:
    storage = WeatherStorage(temp_settings)
    processor = WeatherDataProcessor()

    forecast_payloads = []
    historical_payloads = []
    for loc in sample_locations[:2]:
        fp = make_open_meteo_payload(loc)
        fp["_collection_metadata"] = {
            "collected_at": "2026-12-08T10:00:00+00:00",
            "dataset_type": "forecast",
            "source": "open-meteo-forecast",
            "location": loc.to_dict(),
        }
        forecast_payloads.append(fp)

        hp = make_open_meteo_payload(loc, start_date="2026-11-15")
        hp["_collection_metadata"] = {
            "collected_at": "2026-12-08T10:00:00+00:00",
            "dataset_type": "historical",
            "source": "open-meteo-archive",
            "location": loc.to_dict(),
        }
        historical_payloads.append(hp)

    raw_forecast_files = storage.save_raw_responses(
        forecast_payloads, dataset_type="forecast"
    )
    raw_hist_files = storage.save_raw_responses(
        historical_payloads, dataset_type="historical"
    )
    assert len(raw_forecast_files) == 2
    assert len(raw_hist_files) == 2
    for p in raw_forecast_files + raw_hist_files:
        assert p.exists()
        loaded = json.loads(p.read_text(encoding="utf-8"))
        assert "_collection_metadata" in loaded

    forecast_df, _ = processor.responses_to_dataframe(
        forecast_payloads, dataset_type="forecast"
    )
    hist_df, _ = processor.responses_to_dataframe(
        historical_payloads, dataset_type="historical"
    )

    f_csv, f_nc = storage.save_processed_dataset(
        forecast_df, dataset_type="forecast", export_netcdf=True
    )
    h_csv, h_nc = storage.save_processed_dataset(
        hist_df, dataset_type="historical", export_netcdf=True
    )

    assert f_csv.exists() and f_csv.name == "forecast_weather.csv"
    assert h_csv.exists() and h_csv.name == "historical_weather.csv"
    assert f_nc is not None and f_nc.exists()
    assert h_nc is not None and h_nc.exists()

    loaded_f = pd.read_csv(f_csv)
    loaded_h = pd.read_csv(h_csv)
    assert set(loaded_f["dataset_type"]) == {"forecast"}
    assert set(loaded_h["dataset_type"]) == {"historical"}

    loc_json, loc_csv = storage.save_locations(sample_locations)
    assert loc_json.exists() and loc_csv.exists()
    assert len(pd.read_csv(loc_csv)) == len(sample_locations)
