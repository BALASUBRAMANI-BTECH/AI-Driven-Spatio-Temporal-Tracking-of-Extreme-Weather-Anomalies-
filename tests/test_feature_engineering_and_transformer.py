"""Tests for WeatherFeatureEngineer and WeatherDataTransformer persistence."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.data_preprocessing.data_cleaner import WeatherDataCleaner
from src.data_preprocessing.data_transformer import WeatherDataTransformer
from src.data_preprocessing.feature_engineering import (
    ENGINEERED_WEATHER_FEATURES,
    TIME_BASED_FEATURES,
    WeatherFeatureEngineer,
)


def _make_clean_multi_dataset_df() -> pd.DataFrame:
    rows = []
    for dataset_type, start_day, base_temp in (
        ("historical", "2026-11-10", 25.0),
        ("forecast", "2026-12-08", 30.0),
    ):
        for loc_name, lat, lon in (("Chennai", 13.08, 80.27), ("Delhi", 28.61, 77.21)):
            for hour in range(6):
                rows.append(
                    {
                        "timestamp": f"{start_day}T{hour:02d}:00:00Z",
                        "location_name": loc_name,
                        "latitude": lat,
                        "longitude": lon,
                        "dataset_type": dataset_type,
                        "data_source": "test",
                        "temperature_2m": base_temp + hour,
                        "temperature_2m_max": base_temp + 6.0,
                        "temperature_2m_min": base_temp - 2.0,
                        "relative_humidity_2m": 60.0 + hour * 2.0,
                        "precipitation": 0.0 if hour != 3 else 12.5,
                        "wind_speed_10m": 10.0 + hour * 1.5,
                        "wind_direction_10m": 120.0 + hour * 5.0,
                        "surface_pressure": 1012.0 - hour * 0.4,
                        "cloud_cover": 25.0 + hour * 5.0,
                    }
                )
    cleaned, _ = WeatherDataCleaner().clean(pd.DataFrame(rows))
    return cleaned


def test_feature_engineering_creates_temporal_and_weather_features() -> None:
    cleaned = _make_clean_multi_dataset_df()
    featured = WeatherFeatureEngineer().engineer_features(cleaned)

    for col in (*ENGINEERED_WEATHER_FEATURES, *TIME_BASED_FEATURES):
        assert col in featured.columns
        assert featured[col].isna().sum() == 0

    # Check location/dataset boundaries do not leak diffs onto first record of each group
    first_rows = featured.groupby(["location_name", "dataset_type"]).first()
    assert (first_rows["temperature_difference"] == 0.0).all()
    assert (first_rows["pressure_variation"] == 0.0).all()
    assert (featured["daily_temperature_variation"] == 8.0).all()
    assert set(featured["rainfall_intensity_level"].unique()).issubset({0, 3})


def test_transformer_fits_historical_only_and_persists_artifacts(tmp_path) -> None:
    cleaned = _make_clean_multi_dataset_df()
    featured = WeatherFeatureEngineer().engineer_features(cleaned)

    transformer = WeatherDataTransformer()
    ml_df = transformer.fit_transform(featured)

    assert transformer.fitted_on_historical_only is True
    assert "location_encoded" in ml_df.columns
    # Original coordinates must be preserved unscaled
    assert set(ml_df["latitude"].round(2)) == {13.08, 28.61}
    assert set(ml_df["longitude"].round(2)) == {80.27, 77.21}

    # Historical mean of StandardScaler temperature_2m should be ~0, while forecast mean > 0
    hist_mean = ml_df.loc[ml_df["dataset_type"] == "historical", "temperature_2m"].mean()
    fc_mean = ml_df.loc[ml_df["dataset_type"] == "forecast", "temperature_2m"].mean()
    assert hist_mean == pytest.approx(0.0, abs=1e-6)
    assert fc_mean > 1.0

    artifacts_dir = tmp_path / "preprocessing_artifacts"
    saved = transformer.save_artifacts(artifacts_dir)
    assert (artifacts_dir / "standard_scaler.joblib").is_file()
    assert (artifacts_dir / "minmax_scaler.joblib").is_file()
    assert (artifacts_dir / "location_encoder.joblib").is_file()
    assert saved["config"].is_file()

    config_data = json.loads(saved["config"].read_text(encoding="utf-8"))
    assert config_data["fitted_on_historical_only"] is True

    # Reloaded transformer must produce identical values on forecast slice
    reloaded = WeatherDataTransformer.load(artifacts_dir)
    forecast_slice = featured.loc[featured["dataset_type"] == "forecast"].copy()
    retransformed = reloaded.transform(forecast_slice)
    np.testing.assert_allclose(
        retransformed["temperature_2m"].values,
        ml_df.loc[ml_df["dataset_type"] == "forecast", "temperature_2m"].values,
    )
