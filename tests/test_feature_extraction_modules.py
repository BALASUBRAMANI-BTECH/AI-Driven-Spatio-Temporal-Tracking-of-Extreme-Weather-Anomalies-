"""Unit tests for Module 3 meteorological, temporal, spatial & statistical extractors."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.feature_extraction.exceptions import FeatureValidationError
from src.feature_extraction.feature_validation import FeatureValidator
from src.feature_extraction.meteorological_features import (
    MeteorologicalFeatureExtractor,
)
from src.feature_extraction.spatial_features import SpatialFeatureExtractor, haversine_km
from src.feature_extraction.statistical_features import StatisticalFeatureExtractor
from src.feature_extraction.temporal_features import TemporalFeatureExtractor


def _make_sample_physical_df() -> pd.DataFrame:
    rows = []
    # Two cities across historical (24h) and forecast (6h)
    configs = [
        ("Chennai", 13.0827, 80.2707, "historical", "2026-11-10", 24, 30.0),
        ("Bengaluru", 12.9716, 77.5946, "historical", "2026-11-10", 24, 24.0),
        ("Chennai", 13.0827, 80.2707, "forecast", "2026-12-08", 6, 33.0),
        ("Bengaluru", 12.9716, 77.5946, "forecast", "2026-12-08", 6, 25.0),
    ]
    for loc, lat, lon, ds_type, day_str, n_hours, base_t in configs:
        for h in range(n_hours):
            wind_dir = 350.0 if h == 0 else (10.0 if h == 1 else 90.0)
            precip = 5.0 if h in (2, 3, 4) else 0.0
            rows.append(
                {
                    "timestamp": f"{day_str}T{h:02d}:00:00Z",
                    "location_name": loc,
                    "latitude": lat,
                    "longitude": lon,
                    "dataset_type": ds_type,
                    "temperature_2m": base_t + (h % 6) * 0.5,
                    "temperature_2m_max": base_t + 5.0,
                    "temperature_2m_min": base_t - 2.0,
                    "relative_humidity_2m": 70.0 + (h % 5),
                    "precipitation": precip,
                    "wind_speed_10m": 10.0 + (h % 4),
                    "wind_direction_10m": wind_dir,
                    "surface_pressure": 1012.0 - (h % 3) * 0.5,
                    "cloud_cover": 40.0 + (h % 10),
                    "is_extreme_weather_event": 1 if (loc == "Chennai" and h == 3) else 0,
                }
            )
    return pd.DataFrame(rows)


def test_meteorological_features_circular_wind_uv_and_precip_streaks() -> None:
    df = _make_sample_physical_df()
    extractor = MeteorologicalFeatureExtractor()
    out = extractor.extract(df)

    chennai_fc = out[
        (out["location_name"] == "Chennai") & (out["dataset_type"] == "forecast")
    ].reset_index(drop=True)

    # Circular wind direction wraparound: 350 -> 10 deg is +20 deg, not -340
    assert chennai_fc.loc[1, "wind_direction_change"] == pytest.approx(20.0)
    assert chennai_fc.loc[1, "wind_direction_abs_change"] == pytest.approx(20.0)

    # At h=2, wind_dir=90 deg -> u = -speed, v ~ 0
    ws2 = chennai_fc.loc[2, "wind_speed_10m"]
    assert chennai_fc.loc[2, "wind_u_component"] == pytest.approx(-ws2, abs=1e-6)
    assert chennai_fc.loc[2, "wind_v_component"] == pytest.approx(0.0, abs=1e-6)

    # Consecutive precipitation hours streak at h=2,3,4 -> 1,2,3 and resets at h=5 -> 0
    assert chennai_fc["consecutive_precip_hours"].tolist() == [0, 0, 1, 2, 3, 0]
    assert chennai_fc.loc[4, "precipitation_accum_3h"] == pytest.approx(15.0)
    assert (chennai_fc["daily_temperature_range"] == 7.0).all()

    # Baseline fitted from historical only (~30-32.5 C), so forecast (33+ C) has positive anomaly
    assert chennai_fc["temperature_anomaly_baseline"].mean() > 1.0


def test_temporal_features_are_strictly_causal() -> None:
    df = _make_sample_physical_df()
    out1 = TemporalFeatureExtractor().extract(df)

    # Perturb the final future observation for Chennai forecast and ensure past rolling values are unchanged
    df_perturbed = df.copy()
    mask = (
        (df_perturbed["location_name"] == "Chennai")
        & (df_perturbed["dataset_type"] == "forecast")
        & (df_perturbed["timestamp"] == "2026-12-08T05:00:00Z")
    )
    df_perturbed.loc[mask, "temperature_2m"] = 99.0
    out2 = TemporalFeatureExtractor().extract(df_perturbed)

    early_mask = (
        (out1["location_name"] == "Chennai")
        & (out1["dataset_type"] == "forecast")
        & (out1["hour_of_day"] < 5)
    )
    pd.testing.assert_series_equal(
        out1.loc[early_mask, "temp_rolling_mean_6h"],
        out2.loc[early_mask, "temp_rolling_mean_6h"],
    )
    assert set(out1["season"].unique()) == {"PostMonsoon", "Winter"}
    assert (out1.groupby(["location_name", "dataset_type"]).first()["obs_time_diff_hours"] == 0.0).all()


def test_spatial_features_preserve_coords_and_compute_distances() -> None:
    df = _make_sample_physical_df()
    extractor = SpatialFeatureExtractor()
    out = extractor.extract(df)

    assert extractor.spatial_topology == "isolated_city_stations"
    assert set(out["latitude"].round(4)) == {13.0827, 12.9716}
    assert set(out["longitude"].round(4)) == {80.2707, 77.5946}

    expected_dist = haversine_km(13.0827, 80.2707, 12.9716, 77.5946)
    assert out["distance_to_nearest_station_km"].iloc[0] == pytest.approx(expected_dist, rel=1e-4)
    # With 2 stations, IDW neighbor temperature for Chennai equals Bengaluru's temperature at t
    ch_fc = out[(out["location_name"] == "Chennai") & (out["dataset_type"] == "forecast")].reset_index(drop=True)
    bg_fc = out[(out["location_name"] == "Bengaluru") & (out["dataset_type"] == "forecast")].reset_index(drop=True)
    np.testing.assert_allclose(ch_fc["idw_neighbor_temp"], bg_fc["temperature_2m"])


def test_statistical_features_and_validator() -> None:
    df = _make_sample_physical_df()
    df = MeteorologicalFeatureExtractor().extract(df)
    df = TemporalFeatureExtractor().extract(df)
    df = SpatialFeatureExtractor().extract(df)

    stats_extractor = StatisticalFeatureExtractor(min_seasonal_samples=24)
    enriched, summary_df = stats_extractor.extract(df)

    assert stats_extractor.fitted_on_historical_only is True
    assert {"mean", "median", "std", "min", "max", "p25", "p75", "p90", "iqr"}.issubset(
        summary_df.columns
    )
    assert "temp_zscore" in enriched.columns
    assert "composite_anomaly_zscore" in enriched.columns

    # Add redundant Module 2 alias to confirm validator prunes it cleanly
    enriched["hour"] = enriched["hour_of_day"]
    validated, val_res, feat_dict = FeatureValidator().validate_and_select(enriched)

    assert val_res.is_valid is True
    assert "hour" not in validated.columns
    assert "hour_of_day" in validated.columns
    assert "feature_name" in feat_dict.columns

    # Inject NaN and verify validator fails loudly
    broken = validated.copy()
    broken.loc[0, "temp_zscore"] = np.nan
    with pytest.raises(FeatureValidationError):
        FeatureValidator().validate_and_select(broken)
