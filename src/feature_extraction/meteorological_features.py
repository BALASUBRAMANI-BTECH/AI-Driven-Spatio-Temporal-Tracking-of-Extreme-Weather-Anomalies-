"""Meteorological feature extraction for Module 3 (temperature, rain, wind, atmosphere)."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from src.feature_extraction.exceptions import FeatureInputValidationError

REQUIRED_METEOROLOGICAL_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "location_name",
    "temperature_2m",
    "temperature_2m_max",
    "temperature_2m_min",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
    "wind_direction_10m",
    "surface_pressure",
    "cloud_cover",
)


class MeteorologicalFeatureExtractor:
    """Extracts domain-grounded meteorological features in chronological location order."""

    def __init__(self, logger: logging.Logger | None = None) -> None:
        self.logger = logger or logging.getLogger(__name__)
        self.temperature_baseline: dict[tuple[str, int], float] = {}
        self.location_temp_baseline: dict[str, float] = {}
        self.global_temp_baseline: float = 0.0

    def extract(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute temperature, rainfall, wind, and atmospheric features.

        Historical rows (``dataset_type in {'historical', 'historical_era5'}``) are
        used exclusively to establish the temperature anomaly baseline when available,
        preventing forecast data leakage into baseline statistics.
        """
        missing = [c for c in REQUIRED_METEOROLOGICAL_COLUMNS if c not in df.columns]
        if missing:
            raise FeatureInputValidationError(
                f"Missing required meteorological columns: {missing}"
            )
        if df.empty:
            raise FeatureInputValidationError(
                "Cannot extract meteorological features from an empty DataFrame."
            )

        working = df.copy()
        if "dataset_type" not in working.columns:
            working["dataset_type"] = "unknown"

        working["timestamp"] = pd.to_datetime(working["timestamp"], utc=True)
        working = working.sort_values(
            by=["dataset_type", "location_name", "timestamp"]
        ).reset_index(drop=True)

        # Fit historical-only baseline for temperature anomaly
        self._fit_temperature_baseline(working)

        grp = working.groupby(["location_name", "dataset_type"], sort=False)

        # --- Temperature Features ---
        working["temperature_difference"] = grp["temperature_2m"].diff().fillna(0.0)
        working["daily_temperature_range"] = (
            working["temperature_2m_max"] - working["temperature_2m_min"]
        ).clip(lower=0.0)
        working["temperature_variation"] = grp["temperature_2m"].transform(
            lambda s: s.rolling(window=6, min_periods=1).std().fillna(0.0)
        )
        working["temperature_anomaly_baseline"] = self._compute_temperature_anomaly(
            working
        )

        # --- Rainfall Features ---
        working["rainfall_intensity"] = working["precipitation"].astype(float)
        working["precipitation_accum_3h"] = grp["precipitation"].transform(
            lambda s: s.rolling(window=3, min_periods=1).sum()
        )
        working["precipitation_accum_6h"] = grp["precipitation"].transform(
            lambda s: s.rolling(window=6, min_periods=1).sum()
        )
        working["precipitation_accum_24h"] = grp["precipitation"].transform(
            lambda s: s.rolling(window=24, min_periods=1).sum()
        )
        working["rainfall_variation"] = grp["precipitation"].diff().fillna(0.0)
        working["consecutive_precip_hours"] = grp["precipitation"].transform(
            self._consecutive_wet_hours
        )

        # --- Wind Features ---
        working["wind_speed_variation"] = grp["wind_speed_10m"].diff().fillna(0.0)
        working["wind_direction_change"] = grp["wind_direction_10m"].transform(
            self._circular_angle_diff
        )
        working["wind_direction_abs_change"] = working["wind_direction_change"].abs()

        # Meteorological convention: u = -ws * sin(theta), v = -ws * cos(theta)
        wind_rad = np.deg2rad(working["wind_direction_10m"].astype(float))
        wind_spd = working["wind_speed_10m"].astype(float)
        working["wind_u_component"] = -wind_spd * np.sin(wind_rad)
        working["wind_v_component"] = -wind_spd * np.cos(wind_rad)

        # --- Atmospheric Features ---
        working["pressure_variation"] = grp["surface_pressure"].diff().fillna(0.0)
        working["pressure_tendency_3h"] = grp["surface_pressure"].diff(3).fillna(0.0)
        working["humidity_variation"] = grp["relative_humidity_2m"].diff().fillna(0.0)
        working["cloud_cover_variation"] = grp["cloud_cover"].diff().fillna(0.0)

        self.logger.info(
            "Extracted meteorological features for %d records", len(working)
        )
        return working

    def _fit_temperature_baseline(self, df: pd.DataFrame) -> None:
        """Compute historical location + hour-of-day baseline temperatures."""
        hist_mask = df["dataset_type"].isin(["historical", "historical_era5"])
        base_df = df.loc[hist_mask] if hist_mask.any() else df

        hours = base_df["timestamp"].dt.hour
        grouped = base_df.groupby([base_df["location_name"], hours])["temperature_2m"].mean()
        self.temperature_baseline = {
            (str(loc), int(hr)): float(val) for (loc, hr), val in grouped.items()
        }
        loc_grouped = base_df.groupby("location_name")["temperature_2m"].mean()
        self.location_temp_baseline = {
            str(loc): float(val) for loc, val in loc_grouped.items()
        }
        self.global_temp_baseline = float(base_df["temperature_2m"].mean())

    def _compute_temperature_anomaly(self, df: pd.DataFrame) -> pd.Series:
        """Return temperature deviation from historical location-hour baseline."""
        hours = df["timestamp"].dt.hour
        baseline_vals = [
            self.temperature_baseline.get(
                (str(loc), int(hr)),
                self.location_temp_baseline.get(str(loc), self.global_temp_baseline),
            )
            for loc, hr in zip(df["location_name"], hours)
        ]
        return df["temperature_2m"].astype(float) - pd.Series(
            baseline_vals, index=df.index, dtype=float
        )

    @staticmethod
    def _consecutive_wet_hours(series: pd.Series) -> pd.Series:
        """Count consecutive observations with precipitation > 0 mm."""
        counts = np.zeros(len(series), dtype=int)
        streak = 0
        for idx, val in enumerate(series.to_numpy(dtype=float)):
            if val > 0.0:
                streak += 1
            else:
                streak = 0
            counts[idx] = streak
        return pd.Series(counts, index=series.index, dtype=int)

    @staticmethod
    def _circular_angle_diff(series: pd.Series) -> pd.Series:
        """Compute signed shortest angular change in degrees [-180, 180]."""
        raw_diff = series.astype(float).diff().fillna(0.0)
        return ((raw_diff + 180.0) % 360.0) - 180.0

    def get_baseline_summary(self) -> dict[str, Any]:
        """Return serializable baseline configuration for reproducibility."""
        return {
            "location_temp_baseline_c": self.location_temp_baseline,
            "global_temp_baseline_c": self.global_temp_baseline,
            "hourly_baseline_entries": len(self.temperature_baseline),
        }
