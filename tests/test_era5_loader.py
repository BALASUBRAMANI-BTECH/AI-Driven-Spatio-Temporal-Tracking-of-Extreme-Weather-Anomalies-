"""Tests for optional ECMWF / ERA5 NetCDF ingestion via Xarray."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from config.settings import ALL_WEATHER_PARAMETERS
from src.data_collection.era5_loader import ERA5NetCDFLoader, _select_netcdf_engine
from src.data_collection.exceptions import ERA5IngestionError
from src.data_collection.processor import WeatherDataProcessor


def test_load_era5_netcdf_and_convert_units(
    tmp_path: Path, sample_locations
) -> None:
    nc_path = tmp_path / "sample_era5.nc"
    times = pd.date_range("2026-11-01", periods=6, freq="6h")
    lats = np.array([10.0, 13.0, 19.0, 28.5])
    lons = np.array([72.9, 77.2, 78.1, 80.3])

    shape = (len(times), len(lats), len(lons))
    ds = xr.Dataset(
        data_vars={
            "t2m": (("time", "latitude", "longitude"), np.full(shape, 301.15), {"units": "K"}),
            "mx2t": (("time", "latitude", "longitude"), np.full(shape, 305.15), {"units": "K"}),
            "mn2t": (("time", "latitude", "longitude"), np.full(shape, 297.15), {"units": "K"}),
            "r2": (("time", "latitude", "longitude"), np.full(shape, 72.0), {"units": "%"}),
            "tp": (("time", "latitude", "longitude"), np.full(shape, 0.002), {"units": "m"}),
            "u10": (("time", "latitude", "longitude"), np.full(shape, 3.0), {"units": "m s-1"}),
            "v10": (("time", "latitude", "longitude"), np.full(shape, 4.0), {"units": "m s-1"}),
            "sp": (("time", "latitude", "longitude"), np.full(shape, 101100.0), {"units": "Pa"}),
            "tcc": (("time", "latitude", "longitude"), np.full(shape, 0.45), {"units": "(0 - 1)"}),
        },
        coords={"time": times, "latitude": lats, "longitude": lons},
    )
    ds.to_netcdf(nc_path, engine=_select_netcdf_engine())

    loader = ERA5NetCDFLoader()
    raw_df = loader.load_locations_from_netcdf(nc_path, sample_locations)
    processed_df, stats = WeatherDataProcessor().process_dataframe(
        raw_df, dataset_type="historical_era5"
    )

    assert stats.locations_count == len(sample_locations)
    assert len(processed_df) == len(sample_locations) * len(times)
    assert np.isclose(processed_df["temperature_2m"].iloc[0], 28.0, atol=0.1)
    assert np.isclose(processed_df["surface_pressure"].iloc[0], 1011.0, atol=0.1)
    assert np.isclose(processed_df["precipitation"].iloc[0], 2.0, atol=0.01)
    assert np.isclose(processed_df["cloud_cover"].iloc[0], 45.0, atol=0.1)
    assert np.isclose(processed_df["wind_speed_10m"].iloc[0], 18.0, atol=0.1)  # 5 m/s -> 18 km/h
    for param in ALL_WEATHER_PARAMETERS:
        assert param in processed_df.columns


def test_missing_era5_file_raises_error(tmp_path: Path, sample_locations) -> None:
    loader = ERA5NetCDFLoader()
    with pytest.raises(ERA5IngestionError):
        loader.load_locations_from_netcdf(tmp_path / "does_not_exist.nc", sample_locations)
