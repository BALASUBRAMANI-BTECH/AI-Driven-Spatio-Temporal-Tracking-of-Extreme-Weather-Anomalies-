"""Unit tests for Module 4 ML anomaly detectors, training, persistence, and severity."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.anomaly_detection.model_training import (
    AnomalyModelTrainer,
    predict_new_weather,
)
from src.anomaly_detection.severity_classification import WeatherSeverityClassifier


def _make_synthetic_feature_df(n_normal: int = 120, include_anomalies: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    timestamps = pd.date_range("2026-11-01", periods=n_normal, freq="1h", tz="UTC")
    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "location_name": ["Chennai"] * n_normal,
            "latitude": [13.0827] * n_normal,
            "longitude": [80.2707] * n_normal,
            "dataset_type": ["historical"] * n_normal,
            "temperature_2m": rng.normal(28.0, 1.0, n_normal),
            "temperature_2m_max": rng.normal(31.0, 0.8, n_normal),
            "temperature_2m_min": rng.normal(24.5, 0.8, n_normal),
            "relative_humidity_2m": rng.normal(72.0, 3.0, n_normal),
            "precipitation": np.zeros(n_normal),
            "precipitation_accum_24h": np.zeros(n_normal),
            "wind_speed_10m": rng.normal(12.0, 2.0, n_normal),
            "wind_direction_10m": rng.normal(160.0, 15.0, n_normal),
            "surface_pressure": rng.normal(1012.0, 1.0, n_normal),
            "cloud_cover": rng.normal(35.0, 8.0, n_normal),
            "pressure_tendency_3h": rng.normal(0.0, 0.4, n_normal),
            "temperature_anomaly_baseline": rng.normal(0.0, 0.8, n_normal),
            "temp_zscore": rng.normal(0.0, 0.8, n_normal),
            "precip_zscore": np.zeros(n_normal),
            "wind_speed_zscore": rng.normal(0.0, 0.8, n_normal),
            "pressure_zscore": rng.normal(0.0, 0.8, n_normal),
            "composite_anomaly_zscore": rng.uniform(0.1, 1.4, n_normal),
        }
    )

    if include_anomalies:
        # Inject missing values inside normal rows + 2 clear unseen forecast anomalies
        df.loc[5, "cloud_cover"] = np.nan
        df.loc[10, "relative_humidity_2m"] = np.nan

        anomalies = pd.DataFrame(
            [
                {
                    "timestamp": pd.Timestamp("2026-12-08T00:00:00Z"),
                    "location_name": "Chennai",
                    "latitude": 13.0827,
                    "longitude": 80.2707,
                    "dataset_type": "forecast",
                    "temperature_2m": 46.5,
                    "temperature_2m_max": 48.0,
                    "temperature_2m_min": 33.0,
                    "relative_humidity_2m": 14.0,
                    "precipitation": 0.0,
                    "precipitation_accum_24h": 0.0,
                    "wind_speed_10m": 48.0,
                    "wind_direction_10m": 250.0,
                    "surface_pressure": 990.0,
                    "cloud_cover": 5.0,
                    "pressure_tendency_3h": -5.5,
                    "temperature_anomaly_baseline": 18.5,
                    "temp_zscore": 10.5,
                    "precip_zscore": 0.0,
                    "wind_speed_zscore": 12.0,
                    "pressure_zscore": -10.0,
                    "composite_anomaly_zscore": 12.0,
                },
                {
                    "timestamp": pd.Timestamp("2026-12-08T01:00:00Z"),
                    "location_name": "Chennai",
                    "latitude": 13.0827,
                    "longitude": 80.2707,
                    "dataset_type": "forecast",
                    "temperature_2m": 25.0,
                    "temperature_2m_max": 27.0,
                    "temperature_2m_min": 23.0,
                    "relative_humidity_2m": 99.0,
                    "precipitation": 68.0,
                    "precipitation_accum_24h": 140.0,
                    "wind_speed_10m": 82.0,
                    "wind_direction_10m": 40.0,
                    "surface_pressure": 980.0,
                    "cloud_cover": 100.0,
                    "pressure_tendency_3h": -8.0,
                    "temperature_anomaly_baseline": -3.0,
                    "temp_zscore": -2.5,
                    "precip_zscore": 15.0,
                    "wind_speed_zscore": 18.0,
                    "pressure_zscore": -15.0,
                    "composite_anomaly_zscore": 18.0,
                },
            ]
        )
        df = pd.concat([df, anomalies], ignore_index=True)
    return df


def test_training_persistence_and_new_data_prediction(tmp_path) -> None:
    df = _make_synthetic_feature_df(n_normal=120, include_anomalies=True)
    trainer = AnomalyModelTrainer(contamination=0.05, train_ratio=0.8)
    prepared = trainer.validate_and_prepare_dataframe(df)
    bundle = trainer.train(prepared)

    assert bundle.split_strategy == "chronological_historical_80_20_plus_unseen_forecast"
    assert len(bundle.train_indices) == 96
    assert len(bundle.eval_indices) == 24
    assert len(bundle.forecast_indices) == 2

    models_dir = tmp_path / "models" / "anomaly_detection"
    saved = trainer.save_bundle(bundle, models_dir)
    assert saved["isolation_forest"].is_file()
    assert saved["local_outlier_factor"].is_file()
    assert saved["one_class_svm"].is_file()
    assert saved["model_config"].is_file()

    # Predict on unseen normal + extreme rows using persisted artifacts
    unseen_normal = _make_synthetic_feature_df(n_normal=10, include_anomalies=False)
    unseen_extreme = prepared.iloc[-2:].copy()
    unseen_batch = pd.concat([unseen_normal, unseen_extreme], ignore_index=True)

    preds_df = predict_new_weather(unseen_batch, models_dir=models_dir)
    assert len(preds_df) == 12
    # Both injected extreme anomalies must be flagged by Isolation Forest & LOF & OneClassSVM
    extreme_preds = preds_df.iloc[-2:]
    assert (extreme_preds["anomaly_prediction"] == 1).all()
    assert (extreme_preds["lof_prediction"] == 1).all()
    assert (extreme_preds["ocsvm_prediction"] == 1).all()
    assert (extreme_preds["severity_level"] == "Extreme").all()
    assert bool(extreme_preds["is_meteorological_hazard"].all()) is True


def test_severity_distinguishes_benign_statistical_anomaly_from_hazard() -> None:
    clf = WeatherSeverityClassifier()
    sample = pd.DataFrame(
        [
            {
                "temperature_2m": 25.0,
                "precipitation": 0.0,
                "precipitation_accum_24h": 0.0,
                "wind_speed_10m": 12.0,
                "surface_pressure": 1012.0,
                "pressure_tendency_3h": 0.1,
                "temperature_anomaly_baseline": 1.2,
                "composite_anomaly_zscore": 1.8,
                "anomaly_prediction": 1,  # ML flagged statistical anomaly
                "model_agreement_count": 1,
            },
            {
                "temperature_2m": 41.5,
                "precipitation": 0.0,
                "precipitation_accum_24h": 0.0,
                "wind_speed_10m": 22.0,
                "surface_pressure": 1004.0,
                "pressure_tendency_3h": -1.0,
                "temperature_anomaly_baseline": 6.0,
                "composite_anomaly_zscore": 3.5,
                "anomaly_prediction": 1,
                "model_agreement_count": 3,
            },
        ]
    )

    out = clf.classify(sample)
    # Row 0: ML anomaly without meteorological stress -> Normal / Statistical_Benign, NOT hazard
    assert out.loc[0, "severity_level"] == "Normal"
    assert bool(out.loc[0, "is_meteorological_hazard"]) is False
    assert out.loc[0, "anomaly_category"] == "Statistical_Benign"

    # Row 1: Genuine 41.5 C severe heat -> Severe meteorological hazard
    assert out.loc[1, "severity_level"] == "Severe"
    assert bool(out.loc[1, "is_meteorological_hazard"]) is True
