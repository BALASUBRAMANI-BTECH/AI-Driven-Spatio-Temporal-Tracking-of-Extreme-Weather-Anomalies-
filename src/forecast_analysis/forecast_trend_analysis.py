"""Medium-range forecast trend analysis across temperature, rain, wind, humidity & pressure."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd


class ForecastTrendAnalyzer:
    """Computes daily forecast aggregates and multi-day parameter trends per location."""

    def __init__(self, logger: logging.Logger | None = None) -> None:
        self.logger = logger or logging.getLogger(__name__)

    def analyze(
        self, forecast_df: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Compute daily summaries and location-level multi-day forecast trends.

        Returns:
            Tuple of ``(daily_forecast_df, location_trends_df)``.
        """
        working = forecast_df.copy()
        working["timestamp"] = pd.to_datetime(working["timestamp"], utc=True)
        working["forecast_date"] = working["timestamp"].dt.strftime("%Y-%m-%d")

        # Daily summary per location & forecast date
        daily_df = (
            working.groupby(["location_name", "forecast_date"], as_index=False)
            .agg(
                latitude=("latitude", "first"),
                longitude=("longitude", "first"),
                temp_mean_c=("temperature_2m", "mean"),
                temp_max_c=("temperature_2m_max", "max"),
                temp_min_c=("temperature_2m_min", "min"),
                daily_precip_mm=("precipitation", "sum"),
                wind_mean_kmh=("wind_speed_10m", "mean"),
                wind_max_kmh=("wind_speed_10m", "max"),
                humidity_mean_pct=("relative_humidity_2m", "mean"),
                pressure_mean_hpa=("surface_pressure", "mean"),
                cloud_mean_pct=("cloud_cover", "mean"),
            )
            .sort_values(["location_name", "forecast_date"])
            .reset_index(drop=True)
        )

        # Location-wise multi-day slope & shift detection
        trend_rows: list[dict[str, Any]] = []
        for loc, grp in working.groupby("location_name", sort=True):
            ordered = grp.sort_values("timestamp")
            days_elapsed = (
                ordered["timestamp"] - ordered["timestamp"].iloc[0]
            ).dt.total_seconds().to_numpy(dtype=float) / 86400.0

            temp_slope = self._linear_slope(days_elapsed, ordered["temperature_2m"].to_numpy())
            wind_slope = self._linear_slope(days_elapsed, ordered["wind_speed_10m"].to_numpy())
            hum_slope = self._linear_slope(
                days_elapsed, ordered["relative_humidity_2m"].to_numpy()
            )
            press_slope = self._linear_slope(
                days_elapsed, ordered["surface_pressure"].to_numpy()
            )

            temp_net = float(ordered["temperature_2m"].iloc[-1] - ordered["temperature_2m"].iloc[0])
            press_net = float(
                ordered["surface_pressure"].iloc[-1] - ordered["surface_pressure"].iloc[0]
            )
            cloud_net = float(ordered["cloud_cover"].iloc[-1] - ordered["cloud_cover"].iloc[0])

            precip_total = float(ordered["precipitation"].sum())
            max_24h_precip = float(
                ordered.get("precipitation_accum_24h", ordered["precipitation"]).max()
            )
            max_wind = float(ordered["wind_speed_10m"].max())
            max_3h_drop = float(
                ordered.get("pressure_tendency_3h", pd.Series([0.0])).min()
            )

            unusual_flags: list[str] = []
            if temp_slope >= 0.8:
                unusual_flags.append("strong_warming_trend")
            elif temp_slope <= -0.8:
                unusual_flags.append("strong_cooling_trend")
            if max_24h_precip >= 30.0:
                unusual_flags.append("heavy_rain_window")
            if max_wind >= 35.0:
                unusual_flags.append("elevated_wind_episode")
            if max_3h_drop <= -4.0:
                unusual_flags.append("rapid_barometric_drop")

            trend_rows.append(
                {
                    "location_name": str(loc),
                    "temp_trend_c_per_day": round(temp_slope, 3),
                    "temp_net_change_c": round(temp_net, 2),
                    "precip_total_mm": round(precip_total, 2),
                    "max_24h_precip_mm": round(max_24h_precip, 2),
                    "wind_trend_kmh_per_day": round(wind_slope, 3),
                    "max_wind_kmh": round(max_wind, 2),
                    "humidity_trend_pct_per_day": round(hum_slope, 3),
                    "pressure_trend_hpa_per_day": round(press_slope, 3),
                    "pressure_net_change_hpa": round(press_net, 2),
                    "max_3h_pressure_drop_hpa": round(max_3h_drop, 2),
                    "cloud_cover_net_change_pct": round(cloud_net, 2),
                    "unusual_trend_flags": ", ".join(unusual_flags) if unusual_flags else "none",
                }
            )

        trends_df = pd.DataFrame(trend_rows)
        self.logger.info(
            "Completed forecast trend analysis across %d location(s) (%d daily rows)",
            len(trends_df),
            len(daily_df),
        )
        return daily_df, trends_df

    @staticmethod
    def _linear_slope(x: np.ndarray, y: np.ndarray) -> float:
        if len(x) < 2 or np.ptp(x) <= 1e-9:
            return 0.0
        slope, _ = np.polyfit(x, y.astype(float), 1)
        return float(slope)
