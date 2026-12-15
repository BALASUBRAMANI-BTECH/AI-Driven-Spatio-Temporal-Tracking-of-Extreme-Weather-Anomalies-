"""Spatio-temporal anomaly association into continuous Track IDs."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from src.spatiotemporal_tracking.distance_calculation import haversine_distance_km


class AnomalyAssociator:
    """Links successive anomaly observations into tracks using space, time & driver rules."""

    def __init__(
        self,
        max_time_gap_hours: float = 6.0,
        max_link_distance_km: float = 350.0,
        allow_cross_location_linking: bool = True,
        logger: logging.Logger | None = None,
    ) -> None:
        self.max_time_gap_hours = float(max_time_gap_hours)
        self.max_link_distance_km = float(max_link_distance_km)
        self.allow_cross_location_linking = bool(allow_cross_location_linking)
        self.logger = logger or logging.getLogger(__name__)

    def associate(self, df: pd.DataFrame) -> pd.DataFrame:
        """Assign ``track_id`` and predecessor links chronologically across anomalies.

        Two anomalies are associated only when:
        1. They share the same ``dataset_type`` (historical vs forecast).
        2. ``0 < elapsed_hours <= max_time_gap_hours``.
        3. ``distance_km <= max_link_distance_km`` (same-station persistence preferred).
        4. Drivers are meteorologically compatible (same station OR shared driver tag).
        """
        if df.empty:
            out = df.copy()
            for col in (
                "track_id",
                "track_step_index",
                "prev_anomaly_id",
                "prev_location_name",
                "prev_latitude",
                "prev_longitude",
                "elapsed_hours_since_prev",
                "step_distance_km",
            ):
                out[col] = pd.Series(dtype=object)
            return out

        working = df.copy()
        working["timestamp"] = pd.to_datetime(working["timestamp"], utc=True)
        working = working.sort_values(
            by=["dataset_type", "timestamp", "location_name"]
        ).reset_index(drop=True)

        track_ids = [""] * len(working)
        step_indices = np.zeros(len(working), dtype=int)
        prev_anom_ids: list[str | None] = [None] * len(working)
        prev_loc_names: list[str | None] = [None] * len(working)
        prev_lats = np.full(len(working), np.nan, dtype=float)
        prev_lons = np.full(len(working), np.nan, dtype=float)
        elapsed_hours_arr = np.zeros(len(working), dtype=float)
        step_dist_arr = np.zeros(len(working), dtype=float)

        track_counter = 0

        for ds_type, ds_grp in working.groupby("dataset_type", sort=False):
            # Active tracks: track_id -> dict with last observation metadata
            active_tracks: dict[str, dict[str, Any]] = {}

            for idx, row in ds_grp.iterrows():
                cur_ts = row["timestamp"]
                cur_loc = str(row["location_name"])
                cur_lat = float(row["latitude"])
                cur_lon = float(row["longitude"])
                cur_drivers = self._parse_driver_set(str(row.get("anomaly_drivers", "")))

                # Prune expired tracks exceeding max_time_gap_hours
                expired = [
                    tid
                    for tid, info in active_tracks.items()
                    if (cur_ts - info["last_ts"]).total_seconds() / 3600.0
                    > self.max_time_gap_hours
                ]
                for tid in expired:
                    del active_tracks[tid]

                best_tid: str | None = None
                best_cost = float("inf")
                best_gap = 0.0
                best_dist = 0.0

                for tid, info in active_tracks.items():
                    gap_h = (cur_ts - info["last_ts"]).total_seconds() / 3600.0
                    if gap_h <= 0.0 or gap_h > self.max_time_gap_hours:
                        continue

                    same_station = cur_loc == info["last_loc"]
                    if not same_station and not self.allow_cross_location_linking:
                        continue

                    dist_km = (
                        0.0
                        if same_station
                        else haversine_distance_km(
                            info["last_lat"], info["last_lon"], cur_lat, cur_lon
                        )
                    )
                    if dist_km > self.max_link_distance_km:
                        continue

                    if not same_station and not self._drivers_compatible(
                        cur_drivers, info["last_drivers"]
                    ):
                        continue

                    # Cost prioritizes same-station continuity, then smaller distance & time gap
                    cost = (0.0 if same_station else 1000.0 + dist_km) + gap_h * 10.0
                    if cost < best_cost:
                        best_cost = cost
                        best_tid = tid
                        best_gap = gap_h
                        best_dist = dist_km

                if best_tid is None:
                    track_counter += 1
                    best_tid = f"TRK_{track_counter:04d}"
                    step_idx = 0
                    prev_id = None
                    prev_loc = None
                    p_lat = np.nan
                    p_lon = np.nan
                    gap_val = 0.0
                    dist_val = 0.0
                else:
                    prev_info = active_tracks[best_tid]
                    step_idx = prev_info["step_index"] + 1
                    prev_id = prev_info["last_anomaly_id"]
                    prev_loc = prev_info["last_loc"]
                    p_lat = prev_info["last_lat"]
                    p_lon = prev_info["last_lon"]
                    gap_val = round(best_gap, 4)
                    dist_val = round(best_dist, 4)

                track_ids[idx] = best_tid
                step_indices[idx] = step_idx
                prev_anom_ids[idx] = prev_id
                prev_loc_names[idx] = prev_loc
                prev_lats[idx] = p_lat
                prev_lons[idx] = p_lon
                elapsed_hours_arr[idx] = gap_val
                step_dist_arr[idx] = dist_val

                active_tracks[best_tid] = {
                    "last_ts": cur_ts,
                    "last_loc": cur_loc,
                    "last_lat": cur_lat,
                    "last_lon": cur_lon,
                    "last_drivers": cur_drivers,
                    "last_anomaly_id": str(row.get("anomaly_id", idx)),
                    "step_index": step_idx,
                }

        working["track_id"] = track_ids
        working["track_step_index"] = step_indices
        working["prev_anomaly_id"] = prev_anom_ids
        working["prev_location_name"] = prev_loc_names
        working["prev_latitude"] = prev_lats
        working["prev_longitude"] = prev_lons
        working["elapsed_hours_since_prev"] = elapsed_hours_arr
        working["step_distance_km"] = step_dist_arr

        self.logger.info(
            "Associated %d anomalies into %d track(s)",
            len(working),
            track_counter,
        )
        return working

    @staticmethod
    def _parse_driver_set(driver_str: str) -> set[str]:
        tokens = {
            tok.strip()
            for tok in driver_str.split(",")
            if tok.strip() and tok.strip() not in ("none", "multivariate_combination")
        }
        return tokens

    @staticmethod
    def _drivers_compatible(a: set[str], b: set[str]) -> bool:
        if not a or not b:
            return False
        if "multivariate_statistical_pattern" in a and "multivariate_statistical_pattern" in b:
            return True
        return len(a & b) > 0
