"""Causal temporal feature extraction for Module 3 (no future-data leakage)."""

from __future__ import annotations

import logging

import pandas as pd

from src.feature_extraction.exceptions import FeatureInputValidationError


def map_month_to_season(month: int) -> tuple[str, int]:
    """Map calendar month (1-12) to Indian meteorological season name and code."""
    if month in (12, 1, 2):
        return "Winter", 0
    if month in (3, 4, 5):
        return "PreMonsoon_Summer", 1
    if month in (6, 7, 8, 9):
        return "Monsoon", 2
    return "PostMonsoon", 3


class TemporalFeatureExtractor:
    """Extracts calendar, observation-delta, and causal rolling temporal features."""

    def __init__(self, logger: logging.Logger | None = None) -> None:
        self.logger = logger or logging.getLogger(__name__)

    def extract(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generate temporal features strictly per location in chronological order.

        All rolling averages and standard deviations are causal (past/current rows
        only, never centered or forward-looking) to prevent future-data leakage.
        """
        for col in ("timestamp", "location_name"):
            if col not in df.columns:
                raise FeatureInputValidationError(
                    f"Missing required temporal column '{col}'."
                )
        if df.empty:
            raise FeatureInputValidationError(
                "Cannot extract temporal features from an empty DataFrame."
            )

        working = df.copy()
        if "dataset_type" not in working.columns:
            working["dataset_type"] = "unknown"

        working["timestamp"] = pd.to_datetime(working["timestamp"], utc=True)
        working = working.sort_values(
            by=["dataset_type", "location_name", "timestamp"]
        ).reset_index(drop=True)

        ts = working["timestamp"]
        working["hour_of_day"] = ts.dt.hour.astype(int)
        working["day_of_month"] = ts.dt.day.astype(int)
        working["month"] = ts.dt.month.astype(int)
        working["year"] = ts.dt.year.astype(int)
        working["day_of_week"] = ts.dt.dayofweek.astype(int)

        seasons = working["month"].map(map_month_to_season)
        working["season"] = seasons.map(lambda x: x[0])
        working["season_code"] = seasons.map(lambda x: x[1]).astype(int)

        grp = working.groupby(["location_name", "dataset_type"], sort=False)

        # Time difference in hours between consecutive observations per location/dataset
        working["obs_time_diff_hours"] = grp["timestamp"].transform(
            lambda s: s.diff().dt.total_seconds().div(3600.0).fillna(0.0)
        )

        # Causal rolling averages and standard deviations (6h and 24h windows)
        rolling_targets = (
            ("temperature_2m", "temp"),
            ("precipitation", "precip"),
            ("wind_speed_10m", "wind"),
            ("surface_pressure", "pressure"),
            ("relative_humidity_2m", "humidity"),
        )
        for source_col, prefix in rolling_targets:
            if source_col not in working.columns:
                continue
            working[f"{prefix}_rolling_mean_6h"] = grp[source_col].transform(
                lambda s: s.rolling(window=6, min_periods=1).mean()
            )
            working[f"{prefix}_rolling_std_6h"] = grp[source_col].transform(
                lambda s: s.rolling(window=6, min_periods=1).std().fillna(0.0)
            )
            working[f"{prefix}_rolling_mean_24h"] = grp[source_col].transform(
                lambda s: s.rolling(window=24, min_periods=1).mean()
            )
            working[f"{prefix}_rolling_std_24h"] = grp[source_col].transform(
                lambda s: s.rolling(window=24, min_periods=1).std().fillna(0.0)
            )

        self.logger.info("Extracted temporal & causal rolling features for %d records", len(working))
        return working
