"""Anomaly movement estimation with strict spatial-coverage safeguards."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from src.spatiotemporal_tracking.distance_calculation import (
    bearing_to_compass,
    calculate_bearing_deg,
    haversine_distance_km,
)


class MovementEstimator:
    """Estimates movement speed & bearing ONLY when spatial coverage is sufficient.

    Isolated city-level datasets cannot support cyclone/storm propagation claims;
    in such sparse settings, movement speeds/directions are explicitly reported as
    ``insufficient_spatial_coverage`` instead of fabricating trajectories.
    """

    def __init__(self, logger: logging.Logger | None = None) -> None:
        self.logger = logger or logging.getLogger(__name__)
        self.movement_summary: dict[str, Any] = {}

    def estimate(
        self,
        df: pd.DataFrame,
        spatial_coverage_sufficient: bool,
    ) -> pd.DataFrame:
        """Compute displacement, speed, and bearing when spatial density supports it."""
        if df.empty:
            self.movement_summary = {
                "spatial_coverage_sufficient": False,
                "status": "no_anomalies",
                "trajectories_estimated": 0,
            }
            return df.copy()

        working = df.copy()
        n = len(working)

        if not spatial_coverage_sufficient:
            working["movement_displacement_km"] = np.nan
            working["movement_speed_kmh"] = np.nan
            working["movement_direction_deg"] = np.nan
            working["movement_compass"] = "INSUFFICIENT_COVERAGE"
            working["movement_status"] = "insufficient_spatial_coverage"

            self.movement_summary = {
                "spatial_coverage_sufficient": False,
                "status": "insufficient_spatial_coverage",
                "trajectories_estimated": 0,
                "reason": (
                    "Input contains isolated city stations with sparse spatial "
                    "coverage; storm/system movement speed and direction are not "
                    "invented from isolated points."
                ),
            }
            self.logger.info(
                "Movement estimation skipped: insufficient_spatial_coverage (sparse isolated stations)"
            )
            return working

        displacements = np.full(n, np.nan, dtype=float)
        speeds = np.full(n, np.nan, dtype=float)
        bearings = np.full(n, np.nan, dtype=float)
        compasses: list[str] = ["STATIONARY"] * n
        statuses: list[str] = ["stationary_or_initial"] * n
        estimated_steps = 0

        for idx, row in working.iterrows():
            p_lat = row.get("prev_latitude", np.nan)
            p_lon = row.get("prev_longitude", np.nan)
            elapsed_h = float(row.get("elapsed_hours_since_prev", 0.0))

            if pd.isna(p_lat) or pd.isna(p_lon) or elapsed_h <= 0.0:
                continue

            cur_lat = float(row["latitude"])
            cur_lon = float(row["longitude"])
            dist_km = haversine_distance_km(float(p_lat), float(p_lon), cur_lat, cur_lon)
            displacements[idx] = round(dist_km, 2)

            if dist_km <= 0.01:
                speeds[idx] = 0.0
                bearings[idx] = 0.0
                compasses[idx] = "STATIONARY"
                statuses[idx] = "stationary_same_location"
            else:
                speed_kmh = dist_km / elapsed_h
                bearing = calculate_bearing_deg(
                    float(p_lat), float(p_lon), cur_lat, cur_lon
                )
                speeds[idx] = round(speed_kmh, 2)
                bearings[idx] = round(bearing, 2)
                compasses[idx] = bearing_to_compass(bearing)
                statuses[idx] = "estimated"
                estimated_steps += 1

        working["movement_displacement_km"] = displacements
        working["movement_speed_kmh"] = speeds
        working["movement_direction_deg"] = bearings
        working["movement_compass"] = compasses
        working["movement_status"] = statuses

        valid_speeds = speeds[~np.isnan(speeds) & (speeds > 0)]
        self.movement_summary = {
            "spatial_coverage_sufficient": True,
            "status": "estimated" if estimated_steps > 0 else "stationary_tracks_only",
            "trajectories_estimated": estimated_steps,
            "mean_speed_kmh": (
                round(float(np.mean(valid_speeds)), 2) if valid_speeds.size > 0 else 0.0
            ),
            "max_speed_kmh": (
                round(float(np.max(valid_speeds)), 2) if valid_speeds.size > 0 else 0.0
            ),
        }
        self.logger.info(
            "Movement estimation complete: estimated_steps=%d, status=%s",
            estimated_steps,
            self.movement_summary["status"],
        )
        return working
