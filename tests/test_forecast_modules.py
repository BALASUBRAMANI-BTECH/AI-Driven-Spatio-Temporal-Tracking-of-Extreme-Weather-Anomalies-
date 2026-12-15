"""Unit tests for Module 6 forecast loader, comparison, detector, and risk assessment."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.forecast_analysis.exceptions import ForecastInputValidationError
from src.forecast_analysis.forecast_anomaly_detection import ForecastAnomalyDetector
from src.forecast_analysis.forecast_feature_engineering import ForecastFeatureBuilder
from src.forecast_analysis.forecast_loader import ForecastDataLoader
from src.forecast_analysis.forecast_risk_assessment import ForecastRiskAssessor
from src.forecast_analysis.historical_comparison import HistoricalBaselineComparator


def _make_synthetic_forecast_and_historical(
    temp_settings, include_extreme_forecast: bool = True
) -> tuple[pd.Path if False else object, object]:
    fc_rows = []
    hist_rows = []
    # 5 days of historical data (< 14 days -> should trigger limited comparison flag)
    for day in range(1, 6):
        for hr in range(24):
            hist_rows.append(
                {
                    "timestamp": f"2026-11-{day:02d}T{hr:02d}:00:00Z",
                    "location_name": "Chennai",
                    "latitude": 13.0827,
                    "longitude": 80.2707,
                    "dataset_type": "historical",
                    "temperature_2m": 28.0 + (hr % 6) * 0.4,
                    "temperature_2m_max": 31.0,
                    "temperature_2m_min": 25.0,
                    "relative_humidity_2m": 72.0,
                    "precipitation": 0.0,
                    "wind_speed_10m": 12.0,
                    "wind_direction_10m": 160.0,
                    "surface_pressure": 1012.0,
                    "cloud_cover": 40.0,
                }
            )

    # 3-day synthetic forecast (with missing value + invalid timestamp + optional extreme event)
    for day in (8, 9, 10):
        for hr in range(24):
            is_ext = include_extreme_forecast and day == 10 and hr in (12, 13)
            fc_rows.append(
                {
                    "timestamp": f"2026-12-{day:02d}T{hr:02d}:00:00Z",
                    "location_name": "Chennai",
                    "latitude": 13.0827,
                    "longitude": 80.2707,
                    "dataset_type": "forecast",
                    "temperature_2m": 46.0 if is_ext else 28.5 + (hr % 6) * 0.3,
                    "temperature_2m_max": 47.0 if is_ext else 31.5,
                    "temperature_2m_min": 25.5,
                    "relative_humidity_2m": 18.0 if is_ext else 70.0,
                    "precipitation": 55.0 if is_ext else 0.0,
                    "wind_speed_10m": 78.0 if is_ext else 13.0,
                    "wind_direction_10m": 150.0,
                    "surface_pressure": 985.0 if is_ext else 1011.5,
                    "cloud_cover": 95.0 if is_ext else 35.0,
                }
            )

    # Inject missing temperature and an invalid timestamp row
    fc_rows[3]["temperature_2m"] = np.nan
    fc_rows.append(
        {
            "timestamp": "not-a-valid-timestamp",
            "location_name": "Chennai",
            "latitude": 13.0827,
            "longitude": 80.2707,
            "dataset_type": "forecast",
            "temperature_2m": 28.0,
            "temperature_2m_max": 30.0,
            "temperature_2m_min": 25.0,
            "relative_humidity_2m": 70.0,
            "precipitation": 0.0,
            "wind_speed_10m": 12.0,
            "wind_direction_10m": 160.0,
            "surface_pressure": 1012.0,
            "cloud_cover": 40.0,
        }
    )

    fc_csv = temp_settings.data_processed_dir / "forecast_weather.csv"
    hist_csv = temp_settings.data_processed_dir / "historical_weather.csv"
    pd.DataFrame(fc_rows).to_csv(fc_csv, index=False)
    pd.DataFrame(hist_rows).to_csv(hist_csv, index=False)
    return fc_csv, hist_csv


def test_forecast_loader_handles_missing_and_invalid_timestamps(temp_settings) -> None:
    fc_csv, hist_csv = _make_synthetic_forecast_and_historical(temp_settings)
    loader = ForecastDataLoader(temp_settings.data_processed_dir)
    bundle = loader.load(forecast_csv_path=fc_csv, historical_csv_path=hist_csv)

    assert len(bundle.forecast_df) == 72  # bad timestamp dropped
    assert bundle.metadata["forecast_missing_imputed"] == 1
    assert bundle.metadata["forecast_horizon_days"] == pytest.approx(3.0, abs=0.05)
    assert bundle.forecast_df["temperature_2m"].isna().sum() == 0


def test_historical_comparison_flags_limited_baseline(temp_settings) -> None:
    fc_csv, hist_csv = _make_synthetic_forecast_and_historical(temp_settings)
    bundle = ForecastDataLoader(temp_settings.data_processed_dir).load(fc_csv, hist_csv)

    comparator = HistoricalBaselineComparator(min_days_sufficient=14.0)
    fc_comp, summary_df = comparator.fit_and_compare(
        bundle.forecast_df, bundle.historical_df
    )

    assert comparator.sufficiency_summary["status"] == "limited_short_historical_window"
    assert comparator.sufficiency_summary["seasonal_comparison_supported"] is False
    assert "forecast_temp_anomaly_c" in fc_comp.columns
    assert summary_df.loc[0, "baseline_status"] == "limited_short_historical_window"


def test_risk_assessment_5_tiers_and_not_official_warning() -> None:
    assessor = ForecastRiskAssessor()
    sample = pd.DataFrame(
        [
            {
                "location_name": "Chennai",
                "latitude": 13.08,
                "longitude": 80.27,
                "timestamp": "2026-12-08T00:00:00Z",
                "temperature_2m": 28.0,
                "precipitation": 0.0,
                "precipitation_accum_24h": 0.0,
                "wind_speed_10m": 12.0,
                "pressure_zscore": 0.1,
                "pressure_tendency_3h": 0.0,
                "temperature_anomaly_baseline": 0.5,
                "composite_anomaly_zscore": 0.8,
                "anomaly_prediction": 0,
                "anomaly_score": 0.15,
            },
            {
                "location_name": "Chennai",
                "latitude": 13.08,
                "longitude": 80.27,
                "timestamp": "2026-12-08T01:00:00Z",
                "temperature_2m": 29.0,
                "precipitation": 0.0,
                "precipitation_accum_24h": 0.0,
                "wind_speed_10m": 15.0,
                "pressure_zscore": -0.5,
                "pressure_tendency_3h": -0.5,
                "temperature_anomaly_baseline": 2.1,
                "composite_anomaly_zscore": 2.0,
                "anomaly_prediction": 1,
                "anomaly_score": 0.58,
            },
            {
                "location_name": "Chennai",
                "latitude": 13.08,
                "longitude": 80.27,
                "timestamp": "2026-12-08T02:00:00Z",
                "temperature_2m": 37.5,
                "precipitation": 9.0,
                "precipitation_accum_24h": 20.0,
                "wind_speed_10m": 38.0,
                "pressure_zscore": -1.0,
                "pressure_tendency_3h": -2.0,
                "temperature_anomaly_baseline": 5.0,
                "composite_anomaly_zscore": 2.6,
                "anomaly_prediction": 1,
                "anomaly_score": 0.72,
            },
            {
                "location_name": "Chennai",
                "latitude": 13.08,
                "longitude": 80.27,
                "timestamp": "2026-12-08T03:00:00Z",
                "temperature_2m": 41.5,
                "precipitation": 22.0,
                "precipitation_accum_24h": 70.0,
                "wind_speed_10m": 55.0,
                "pressure_zscore": -2.8,
                "pressure_tendency_3h": -4.5,
                "temperature_anomaly_baseline": 8.0,
                "composite_anomaly_zscore": 4.2,
                "anomaly_prediction": 0,
                "anomaly_score": 0.68,
            },
            {
                "location_name": "Chennai",
                "latitude": 13.08,
                "longitude": 80.27,
                "timestamp": "2026-12-08T04:00:00Z",
                "temperature_2m": 46.0,
                "precipitation": 60.0,
                "precipitation_accum_24h": 130.0,
                "wind_speed_10m": 82.0,
                "pressure_zscore": -4.2,
                "pressure_tendency_3h": -7.0,
                "temperature_anomaly_baseline": 14.0,
                "composite_anomaly_zscore": 8.0,
                "anomaly_prediction": 1,
                "anomaly_score": 1.0,
            },
        ]
    )

    out = assessor.assess(sample)
    assert out["risk_classification"].tolist() == [
        "Normal",
        "Low Risk",
        "Moderate Risk",
        "High Risk",
        "Extreme Risk",
    ]
    assert (out["is_official_weather_warning"] == False).all()  # noqa: E712


def test_feature_compatibility_validation_fails_on_missing_columns(tmp_path) -> None:
    # Minimal mock model_config.json requiring columns absent from DataFrame
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True)
    detector = ForecastAnomalyDetector(models_dir=models_dir)
    detector.feature_columns = ["temperature_2m", "nonexistent_col"]
    detector.preprocessor = object()  # type: ignore[assignment]
    detector.iforest = object()  # type: ignore[assignment]
    detector.scorer = object()  # type: ignore[assignment]

    with pytest.raises(ForecastInputValidationError, match="nonexistent_col"):
        detector.detect(pd.DataFrame([{"temperature_2m": 25.0}]))
