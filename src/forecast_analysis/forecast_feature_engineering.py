"""Computes exact Module 4 compatible feature set on upcoming forecast batches."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.data_preprocessing.feature_engineering import WeatherFeatureEngineer
from src.feature_extraction.meteorological_features import (
    MeteorologicalFeatureExtractor,
)
from src.feature_extraction.spatial_features import SpatialFeatureExtractor
from src.feature_extraction.temporal_features import TemporalFeatureExtractor
from src.forecast_analysis.historical_comparison import HistoricalBaselineComparator


class ForecastFeatureBuilder:
    """Reuses Module 2 & 3 transformations to prepare forecast features for Module 4."""

    def __init__(self, logger: logging.Logger | None = None) -> None:
        self.logger = logger or logging.getLogger(__name__)
        self.m2_engineer = WeatherFeatureEngineer(logger=self.logger)
        self.m3_meteo = MeteorologicalFeatureExtractor(logger=self.logger)
        self.m3_temporal = TemporalFeatureExtractor(logger=self.logger)
        self.m3_spatial = SpatialFeatureExtractor(logger=self.logger)

    def build_features(
        self,
        forecast_df: pd.DataFrame,
        comparator: HistoricalBaselineComparator,
    ) -> pd.DataFrame:
        """Engineer all meteorological, temporal, spatial & baseline features on forecast data.

        Crucially, temperature anomaly baselines and Z-scores / IQR scores are
        calculated using ``comparator``'s **historical** baselines rather than
        refitting baselines on the forecast data itself.
        """
        working = forecast_df.copy()
        working["dataset_type"] = "forecast"

        # Reuse Module 2 temporal & variation base features
        working = self.m2_engineer.engineer_features(working)

        # Reuse Module 3 meteorological, temporal & spatial extractors
        working = self.m3_meteo.extract(working)
        working = self.m3_temporal.extract(working)
        working = self.m3_spatial.extract(working)

        # Override temperature_anomaly_baseline with historical location-hour baseline
        hours = working["timestamp"].dt.hour
        locs = working["location_name"].astype(str)
        global_t_mean = comparator.global_baselines["temperature_2m"]["mean"]
        hist_hourly_vals = np.array(
            [
                comparator.hourly_temp_baselines.get(
                    (loc, int(hr)),
                    comparator.location_baselines.get(
                        (loc, "temperature_2m"), {"mean": global_t_mean}
                    )["mean"],
                )
                for loc, hr in zip(locs, hours)
            ],
            dtype=float,
        )
        working["temperature_anomaly_baseline"] = (
            working["temperature_2m"].to_numpy(dtype=float) - hist_hourly_vals
        )

        # Compute exact Z-score & IQR columns expected by Module 4 using historical stats
        z_map = (
            ("temperature_2m", "temp_zscore"),
            ("temperature_2m_max", "temp_max_zscore"),
            ("temperature_2m_min", "temp_min_zscore"),
            ("relative_humidity_2m", "humidity_zscore"),
            ("precipitation", "precip_zscore"),
            ("wind_speed_10m", "wind_speed_zscore"),
            ("surface_pressure", "pressure_zscore"),
            ("cloud_cover", "cloud_cover_zscore"),
        )
        for param, z_col in z_map:
            vals = working[param].to_numpy(dtype=float)
            means = np.array(
                [
                    comparator.location_baselines.get(
                        (loc, param), comparator.global_baselines[param]
                    )["mean"]
                    for loc in locs
                ],
                dtype=float,
            )
            stds = np.array(
                [
                    comparator.location_baselines.get(
                        (loc, param), comparator.global_baselines[param]
                    )["std"]
                    for loc in locs
                ],
                dtype=float,
            )
            with np.errstate(divide="ignore", invalid="ignore"):
                working[z_col] = np.where(stds > 1e-6, (vals - means) / stds, 0.0)

        for param, iqr_col in (
            ("temperature_2m", "temp_iqr_score"),
            ("surface_pressure", "pressure_iqr_score"),
        ):
            vals = working[param].to_numpy(dtype=float)
            meds = np.array(
                [
                    comparator.location_baselines.get(
                        (loc, param), comparator.global_baselines[param]
                    )["median"]
                    for loc in locs
                ],
                dtype=float,
            )
            iqrs = np.array(
                [
                    max(
                        comparator.location_baselines.get(
                            (loc, param), comparator.global_baselines[param]
                        )["iqr"],
                        comparator.location_baselines.get(
                            (loc, param), comparator.global_baselines[param]
                        )["std"],
                        1e-6,
                    )
                    for loc in locs
                ],
                dtype=float,
            )
            working[iqr_col] = (vals - meds) / iqrs

        working["composite_anomaly_zscore"] = (
            working[["temp_zscore", "precip_zscore", "wind_speed_zscore", "pressure_zscore"]]
            .abs()
            .max(axis=1)
        )

        self.logger.info(
            "Built %d forecast feature columns across %d records",
            working.shape[1],
            len(working),
        )
        return working
