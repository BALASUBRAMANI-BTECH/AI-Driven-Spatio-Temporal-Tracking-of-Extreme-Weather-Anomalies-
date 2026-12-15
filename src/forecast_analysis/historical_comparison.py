"""Historical weather baseline comparison (strictly free of future forecast leakage)."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from config.settings import ALL_WEATHER_PARAMETERS
from src.feature_extraction.temporal_features import map_month_to_season


class HistoricalBaselineComparator:
    """Compares medium-range forecast values against historical reference baselines."""

    def __init__(
        self,
        min_days_sufficient: float = 14.0,
        min_days_seasonal: float = 60.0,
        logger: logging.Logger | None = None,
    ) -> None:
        self.min_days_sufficient = float(min_days_sufficient)
        self.min_days_seasonal = float(min_days_seasonal)
        self.logger = logger or logging.getLogger(__name__)
        self.location_baselines: dict[tuple[str, str], dict[str, float]] = {}
        self.hourly_temp_baselines: dict[tuple[str, int], float] = {}
        self.global_baselines: dict[str, dict[str, float]] = {}
        self.sufficiency_summary: dict[str, Any] = {}

    def fit_and_compare(
        self,
        forecast_df: pd.DataFrame,
        historical_df: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Compute historical baselines and attach forecast-vs-historical deviations.

        Returns:
            Tuple of ``(forecast_with_deviations_df, location_comparison_summary_df)``.
        """
        fc = forecast_df.copy()
        fc["timestamp"] = pd.to_datetime(fc["timestamp"], utc=True)
        fc["season"] = fc["timestamp"].dt.month.map(lambda m: map_month_to_season(int(m))[0])

        if historical_df.empty:
            self.sufficiency_summary = {
                "has_historical_data": False,
                "historical_days": 0.0,
                "status": "insufficient_no_historical_data",
                "seasonal_comparison_supported": False,
                "limitation_note": (
                    "No historical observations available; baseline deviations use "
                    "forecast-internal distributions and comparisons are limited."
                ),
            }
            ref_df = fc
        else:
            hist = historical_df.copy()
            hist["timestamp"] = pd.to_datetime(hist["timestamp"], utc=True)
            hist["season"] = hist["timestamp"].dt.month.map(
                lambda m: map_month_to_season(int(m))[0]
            )
            hist_days = round(
                (hist["timestamp"].max() - hist["timestamp"].min()).total_seconds()
                / 86400.0,
                2,
            )
            hist_seasons = sorted(hist["season"].unique().tolist())
            fc_seasons = sorted(fc["season"].unique().tolist())
            matching_seasons = set(hist_seasons) & set(fc_seasons)

            if hist_days < self.min_days_sufficient:
                status = "limited_short_historical_window"
                note = (
                    f"Only {hist_days} days of historical data available "
                    f"(< {self.min_days_sufficient}d recommended); baseline comparison is limited."
                )
            elif hist_days < self.min_days_seasonal or not matching_seasons:
                status = "sufficient_recent_baseline_limited_seasonal_climatology"
                note = (
                    f"{hist_days} days of recent historical data available "
                    f"(seasons: {hist_seasons}); multi-year seasonal climatology "
                    f"for forecast season(s) {fc_seasons} is limited."
                )
            else:
                status = "sufficient_baseline"
                note = f"{hist_days} days of historical baseline including matching season(s)."

            self.sufficiency_summary = {
                "has_historical_data": True,
                "historical_days": hist_days,
                "historical_records": int(len(hist)),
                "historical_seasons": hist_seasons,
                "forecast_seasons": fc_seasons,
                "seasonal_comparison_supported": bool(matching_seasons)
                and hist_days >= self.min_days_seasonal,
                "status": status,
                "limitation_note": note,
            }
            ref_df = hist

        # Fit location-specific, hourly-temperature, and global historical stats
        self.location_baselines = {}
        self.global_baselines = {}
        for param in ALL_WEATHER_PARAMETERS:
            self.global_baselines[param] = self._series_stats(ref_df[param])
            for loc, grp in ref_df.groupby("location_name"):
                self.location_baselines[(str(loc), param)] = self._series_stats(
                    grp[param]
                )

        hr_grouped = ref_df.groupby(
            [ref_df["location_name"].astype(str), ref_df["timestamp"].dt.hour]
        )["temperature_2m"].mean()
        self.hourly_temp_baselines = {
            (str(loc), int(hr)): float(val) for (loc, hr), val in hr_grouped.items()
        }

        # Attach row-level historical comparison & deviations onto forecast_df
        deviation_map = (
            ("temperature_2m", "hist_temp_mean", "hist_temp_std", "forecast_temp_anomaly_c", "forecast_temp_zscore"),
            ("precipitation", "hist_precip_mean", "hist_precip_std", "forecast_precip_deviation_mm", "forecast_precip_zscore"),
            ("wind_speed_10m", "hist_wind_mean", "hist_wind_std", "forecast_wind_deviation_kmh", "forecast_wind_zscore"),
            ("surface_pressure", "hist_pressure_mean", "hist_pressure_std", "forecast_pressure_deviation_hpa", "forecast_pressure_zscore"),
            ("relative_humidity_2m", "hist_humidity_mean", "hist_humidity_std", "forecast_humidity_deviation_pct", "forecast_humidity_zscore"),
            ("cloud_cover", "hist_cloud_mean", "hist_cloud_std", "forecast_cloud_deviation_pct", "forecast_cloud_zscore"),
        )
        locs = fc["location_name"].astype(str).tolist()
        for param, mean_col, std_col, dev_col, z_col in deviation_map:
            means = np.array(
                [
                    self.location_baselines.get(
                        (loc, param), self.global_baselines[param]
                    )["mean"]
                    for loc in locs
                ],
                dtype=float,
            )
            stds = np.array(
                [
                    self.location_baselines.get(
                        (loc, param), self.global_baselines[param]
                    )["std"]
                    for loc in locs
                ],
                dtype=float,
            )
            vals = fc[param].to_numpy(dtype=float)
            fc[mean_col] = means
            fc[std_col] = stds
            fc[dev_col] = vals - means
            with np.errstate(divide="ignore", invalid="ignore"):
                fc[z_col] = np.where(stds > 1e-6, (vals - means) / stds, 0.0)

        # Build location-wise comparison summary CSV table
        summary_rows: list[dict[str, Any]] = []
        for loc, grp in fc.groupby("location_name"):
            loc_str = str(loc)
            t_stats = self.location_baselines.get(
                (loc_str, "temperature_2m"), self.global_baselines["temperature_2m"]
            )
            p_stats = self.location_baselines.get(
                (loc_str, "precipitation"), self.global_baselines["precipitation"]
            )
            w_stats = self.location_baselines.get(
                (loc_str, "wind_speed_10m"), self.global_baselines["wind_speed_10m"]
            )
            sp_stats = self.location_baselines.get(
                (loc_str, "surface_pressure"), self.global_baselines["surface_pressure"]
            )
            summary_rows.append(
                {
                    "location_name": loc_str,
                    "latitude": round(float(grp["latitude"].iloc[0]), 4),
                    "longitude": round(float(grp["longitude"].iloc[0]), 4),
                    "forecast_records": int(len(grp)),
                    "forecast_temp_mean_c": round(float(grp["temperature_2m"].mean()), 2),
                    "historical_temp_mean_c": round(t_stats["mean"], 2),
                    "historical_temp_std_c": round(t_stats["std"], 2),
                    "temp_anomaly_mean_c": round(float(grp["temperature_2m"].mean()) - t_stats["mean"], 2),
                    "forecast_precip_total_mm": round(float(grp["precipitation"].sum()), 2),
                    "historical_precip_hourly_mean_mm": round(p_stats["mean"], 4),
                    "forecast_wind_mean_kmh": round(float(grp["wind_speed_10m"].mean()), 2),
                    "historical_wind_mean_kmh": round(w_stats["mean"], 2),
                    "wind_deviation_kmh": round(float(grp["wind_speed_10m"].mean()) - w_stats["mean"], 2),
                    "forecast_pressure_mean_hpa": round(float(grp["surface_pressure"].mean()), 2),
                    "historical_pressure_mean_hpa": round(sp_stats["mean"], 2),
                    "pressure_deviation_hpa": round(float(grp["surface_pressure"].mean()) - sp_stats["mean"], 2),
                    "baseline_status": self.sufficiency_summary["status"],
                }
            )

        comparison_df = pd.DataFrame(summary_rows).sort_values("location_name").reset_index(
            drop=True
        )
        self.logger.info(
            "Historical comparison finished (status=%s) across %d location(s)",
            self.sufficiency_summary["status"],
            len(comparison_df),
        )
        return fc, comparison_df

    @staticmethod
    def _series_stats(series: pd.Series) -> dict[str, float]:
        clean = pd.to_numeric(series, errors="coerce").dropna().astype(float)
        if clean.empty:
            return {"mean": 0.0, "median": 0.0, "std": 0.0, "iqr": 0.0}
        q25, q75 = np.percentile(clean, [25, 75])
        return {
            "mean": float(clean.mean()),
            "median": float(clean.median()),
            "std": float(clean.std(ddof=0)),
            "iqr": float(q75 - q25),
        }
