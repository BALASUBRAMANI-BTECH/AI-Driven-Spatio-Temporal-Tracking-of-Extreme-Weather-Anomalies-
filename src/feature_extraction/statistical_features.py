"""Statistical baseline analysis and Z-score / IQR feature extraction."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from config.settings import ALL_WEATHER_PARAMETERS
from src.feature_extraction.exceptions import FeatureInputValidationError

ZSCORE_COLUMN_MAP: dict[str, str] = {
    "temperature_2m": "temp_zscore",
    "temperature_2m_max": "temp_max_zscore",
    "temperature_2m_min": "temp_min_zscore",
    "relative_humidity_2m": "humidity_zscore",
    "precipitation": "precip_zscore",
    "wind_speed_10m": "wind_speed_zscore",
    "surface_pressure": "pressure_zscore",
    "cloud_cover": "cloud_cover_zscore",
}


class StatisticalFeatureExtractor:
    """Computes location- and season-aware historical summary stats and Z-scores."""

    def __init__(
        self,
        min_seasonal_samples: int = 24,
        logger: logging.Logger | None = None,
    ) -> None:
        self.min_seasonal_samples = min_seasonal_samples
        self.logger = logger or logging.getLogger(__name__)
        self.summary_df: pd.DataFrame = pd.DataFrame()
        self.fitted_on_historical_only: bool = False

    def extract(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Calculate summary statistics and attach Z-score / IQR anomaly features.

        Baselines (mean, median, std, percentiles, IQR) are computed strictly on
        historical records when available so forecast data never leaks into baselines.

        Returns:
            Tuple of ``(enriched_dataframe, statistical_summary_dataframe)``.
        """
        if df.empty:
            raise FeatureInputValidationError(
                "Cannot compute statistical features on an empty DataFrame."
            )
        if "location_name" not in df.columns:
            raise FeatureInputValidationError("Missing required 'location_name' column.")

        working = df.copy()
        if "dataset_type" not in working.columns:
            working["dataset_type"] = "unknown"
        if "season" not in working.columns:
            working["season"] = "All"

        hist_mask = working["dataset_type"].isin(["historical", "historical_era5"])
        if hist_mask.any():
            base_df = working.loc[hist_mask].copy()
            self.fitted_on_historical_only = True
        else:
            base_df = working.copy()
            self.fitted_on_historical_only = False

        available_params = [p for p in ALL_WEATHER_PARAMETERS if p in working.columns]
        if not available_params:
            raise FeatureInputValidationError("No weather parameters available for stats.")

        # 1. Build summary statistics table per (location_name, season) and location overall
        summary_rows: list[dict[str, Any]] = []
        loc_stats_lookup: dict[tuple[str, str], dict[str, float]] = {}
        seasonal_stats_lookup: dict[tuple[str, str, str], dict[str, float]] = {}
        global_stats_lookup: dict[str, dict[str, float]] = {}

        for param in available_params:
            global_stats_lookup[param] = self._compute_series_stats(base_df[param])

            for loc_name, loc_grp in base_df.groupby("location_name"):
                stats = self._compute_series_stats(loc_grp[param])
                loc_stats_lookup[(str(loc_name), param)] = stats
                summary_rows.append(
                    {
                        "location_name": str(loc_name),
                        "season": "ALL_HISTORICAL",
                        "parameter": param,
                        **stats,
                    }
                )

                for season_name, s_grp in loc_grp.groupby("season"):
                    if len(s_grp) >= self.min_seasonal_samples:
                        s_stats = self._compute_series_stats(s_grp[param])
                        seasonal_stats_lookup[
                            (str(loc_name), str(season_name), param)
                        ] = s_stats
                        summary_rows.append(
                            {
                                "location_name": str(loc_name),
                                "season": str(season_name),
                                "parameter": param,
                                **s_stats,
                            }
                        )

        self.summary_df = pd.DataFrame(summary_rows)

        # 2. Compute Z-scores using seasonal-location baseline if sufficient, else location baseline
        for param, z_col in ZSCORE_COLUMN_MAP.items():
            if param not in working.columns:
                continue
            z_values = np.zeros(len(working), dtype=float)
            vals = working[param].to_numpy(dtype=float)
            locs = working["location_name"].astype(str).to_numpy()
            seasons = working["season"].astype(str).to_numpy()

            for i in range(len(working)):
                stats = seasonal_stats_lookup.get(
                    (locs[i], seasons[i], param),
                    loc_stats_lookup.get(
                        (locs[i], param), global_stats_lookup[param]
                    ),
                )
                std = stats["std"]
                z_values[i] = (vals[i] - stats["mean"]) / std if std > 1e-6 else 0.0

            working[z_col] = z_values

        # 3. Robust IQR anomaly scores for temperature and surface pressure
        for param, iqr_col in (
            ("temperature_2m", "temp_iqr_score"),
            ("surface_pressure", "pressure_iqr_score"),
        ):
            if param not in working.columns:
                continue
            iqr_scores = np.zeros(len(working), dtype=float)
            vals = working[param].to_numpy(dtype=float)
            locs = working["location_name"].astype(str).to_numpy()
            seasons = working["season"].astype(str).to_numpy()

            for i in range(len(working)):
                stats = seasonal_stats_lookup.get(
                    (locs[i], seasons[i], param),
                    loc_stats_lookup.get(
                        (locs[i], param), global_stats_lookup[param]
                    ),
                )
                scale = stats["iqr"] if stats["iqr"] > 1e-6 else max(stats["std"], 1e-6)
                iqr_scores[i] = (vals[i] - stats["median"]) / scale

            working[iqr_col] = iqr_scores

        # Composite multi-variable extremity index (unsupervised summary for Module 4)
        core_z_cols = [
            c
            for c in ("temp_zscore", "precip_zscore", "wind_speed_zscore", "pressure_zscore")
            if c in working.columns
        ]
        if core_z_cols:
            working["composite_anomaly_zscore"] = (
                working[core_z_cols].abs().max(axis=1)
            )

        self.logger.info(
            "Computed statistical baselines (historical_only=%s, summary_rows=%d)",
            self.fitted_on_historical_only,
            len(self.summary_df),
        )
        return working, self.summary_df

    @staticmethod
    def _compute_series_stats(series: pd.Series) -> dict[str, float]:
        """Calculate mean, median, std, min, max, percentiles, and IQR."""
        clean = pd.to_numeric(series, errors="coerce").dropna().astype(float)
        if clean.empty:
            return {
                "count": 0,
                "mean": 0.0,
                "median": 0.0,
                "std": 0.0,
                "min": 0.0,
                "max": 0.0,
                "p10": 0.0,
                "p25": 0.0,
                "p75": 0.0,
                "p90": 0.0,
                "p95": 0.0,
                "iqr": 0.0,
            }
        p10, p25, p75, p90, p95 = np.percentile(clean, [10, 25, 75, 90, 95])
        return {
            "count": int(len(clean)),
            "mean": float(clean.mean()),
            "median": float(clean.median()),
            "std": float(clean.std(ddof=0)),
            "min": float(clean.min()),
            "max": float(clean.max()),
            "p10": float(p10),
            "p25": float(p25),
            "p75": float(p75),
            "p90": float(p90),
            "p95": float(p95),
            "iqr": float(p75 - p25),
        }
