"""Time-based and meteorological feature engineering for Module 2."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.data_preprocessing.exceptions import FeatureEngineeringError

ENGINEERED_WEATHER_FEATURES: tuple[str, ...] = (
    "temperature_difference",
    "daily_temperature_variation",
    "rainfall_intensity",
    "rainfall_intensity_level",
    "precipitation_rolling_3h",
    "wind_speed_variation",
    "humidity_variation",
    "pressure_variation",
)

TIME_BASED_FEATURES: tuple[str, ...] = (
    "hour",
    "day",
    "month",
    "year",
    "day_of_week",
    "is_weekend",
    "hour_sin",
    "hour_cos",
    "month_sin",
    "month_cos",
)


class WeatherFeatureEngineer:
    """Computes reliable temporal and meteorological features from cleaned data."""

    def __init__(self, logger: logging.Logger | None = None) -> None:
        self.logger = logger or logging.getLogger(__name__)

    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add time-based and weather variation features without cross-location leakage.

        All lagged/differential features are computed strictly within each
        ``(location_name, dataset_type)`` group sorted chronologically.
        """
        if df.empty:
            raise FeatureEngineeringError("Cannot engineer features on an empty DataFrame.")

        required = {
            "timestamp",
            "location_name",
            "temperature_2m",
            "temperature_2m_max",
            "temperature_2m_min",
            "precipitation",
            "wind_speed_10m",
            "relative_humidity_2m",
            "surface_pressure",
        }
        missing = sorted(required - set(df.columns))
        if missing:
            raise FeatureEngineeringError(
                f"Missing required columns for feature engineering: {missing}"
            )

        working = df.copy()
        if "dataset_type" not in working.columns:
            working["dataset_type"] = "unknown"

        working["timestamp"] = pd.to_datetime(working["timestamp"], utc=True)
        working = working.sort_values(
            by=["dataset_type", "location_name", "timestamp"]
        ).reset_index(drop=True)

        # 1. Time-based features
        ts = working["timestamp"]
        working["hour"] = ts.dt.hour.astype(int)
        working["day"] = ts.dt.day.astype(int)
        working["month"] = ts.dt.month.astype(int)
        working["year"] = ts.dt.year.astype(int)
        working["day_of_week"] = ts.dt.dayofweek.astype(int)
        working["is_weekend"] = (working["day_of_week"] >= 5).astype(int)

        working["hour_sin"] = np.sin(2.0 * np.pi * working["hour"] / 24.0)
        working["hour_cos"] = np.cos(2.0 * np.pi * working["hour"] / 24.0)
        working["month_sin"] = np.sin(2.0 * np.pi * (working["month"] - 1) / 12.0)
        working["month_cos"] = np.cos(2.0 * np.pi * (working["month"] - 1) / 12.0)

        # 2. Meteorological features (grouped by location and dataset_type)
        grp = working.groupby(["location_name", "dataset_type"], sort=False)

        # Hourly temperature change (deg C per step)
        working["temperature_difference"] = grp["temperature_2m"].diff().fillna(0.0)

        # Diurnal temperature range (deg C)
        working["daily_temperature_variation"] = (
            working["temperature_2m_max"] - working["temperature_2m_min"]
        ).clip(lower=0.0)

        # Rainfall intensity (mm/h), rolling 3h accumulation, and WMO-style intensity tier
        working["rainfall_intensity"] = working["precipitation"].astype(float)
        working["rainfall_intensity_level"] = self._categorize_rainfall_intensity(
            working["rainfall_intensity"]
        )
        working["precipitation_rolling_3h"] = grp["precipitation"].transform(
            lambda s: s.rolling(window=3, min_periods=1).sum()
        )

        # Hourly atmospheric tendency features
        working["wind_speed_variation"] = grp["wind_speed_10m"].diff().fillna(0.0)
        working["humidity_variation"] = grp["relative_humidity_2m"].diff().fillna(0.0)
        working["pressure_variation"] = grp["surface_pressure"].diff().fillna(0.0)

        self.logger.info(
            "Engineered %d meteorological + %d temporal features for %d records",
            len(ENGINEERED_WEATHER_FEATURES),
            len(TIME_BASED_FEATURES),
            len(working),
        )
        return working

    @staticmethod
    def _categorize_rainfall_intensity(precip: pd.Series) -> pd.Series:
        """Map hourly precipitation (mm/h) into ordinal intensity levels (0-4)."""
        conditions = [
            precip <= 0.0,
            (precip > 0.0) & (precip <= 2.5),
            (precip > 2.5) & (precip <= 10.0),
            (precip > 10.0) & (precip <= 50.0),
            precip > 50.0,
        ]
        choices = [0, 1, 2, 3, 4]
        return pd.Series(
            np.select(conditions, choices, default=0), index=precip.index, dtype=int
        )
