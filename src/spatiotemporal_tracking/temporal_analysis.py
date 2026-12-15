"""Temporal anomaly lifecycle, duration, and intensity evolution analysis."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd


class TemporalTracker:
    """Analyzes anomaly onset, duration, severity/weather deltas, and turnover."""

    def __init__(self, logger: logging.Logger | None = None) -> None:
        self.logger = logger or logging.getLogger(__name__)
        self.timestamp_turnover: list[dict[str, Any]] = []

    def analyze(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute per-track temporal metrics and network appearance/disappearance counts."""
        if df.empty:
            self.timestamp_turnover = []
            return df.copy()

        working = df.copy()
        working["timestamp"] = pd.to_datetime(working["timestamp"], utc=True)
        working = working.sort_values(
            by=["dataset_type", "track_id", "timestamp", "track_step_index"]
        ).reset_index(drop=True)

        # Compute track-level summary attributes
        track_groups = working.groupby("track_id", sort=False)
        working["track_start_time"] = track_groups["timestamp"].transform("min")
        working["track_last_observed_time"] = track_groups["timestamp"].transform("max")
        working["track_duration_hours"] = (
            (
                working["track_last_observed_time"] - working["track_start_time"]
            ).dt.total_seconds()
            / 3600.0
        ).round(2)
        working["track_length_steps"] = track_groups["anomaly_id"].transform("count").astype(int)

        # Step-by-step meteorological and score changes along each track
        working["score_change_from_prev"] = (
            track_groups["anomaly_score"].diff().fillna(0.0).round(4)
        )
        working["temp_change_from_prev"] = (
            track_groups["temperature_2m"].diff().fillna(0.0).round(3)
        )
        working["precip_change_from_prev"] = (
            track_groups["precipitation"].diff().fillna(0.0).round(3)
        )
        working["wind_speed_change_from_prev"] = (
            track_groups["wind_speed_10m"].diff().fillna(0.0).round(3)
        )
        working["pressure_change_from_prev"] = (
            track_groups["surface_pressure"].diff().fillna(0.0).round(3)
        )

        # Overall track score change & trend
        first_scores = track_groups["anomaly_score"].transform("first")
        last_scores = track_groups["anomaly_score"].transform("last")
        working["track_score_change"] = (last_scores - first_scores).round(4)
        working["score_trend"] = np.where(
            working["track_score_change"] > 0.05,
            "intensifying",
            np.where(working["track_score_change"] < -0.05, "weakening", "stable"),
        )

        # Severity progression string per track (deduplicating consecutive identical levels)
        prog_map: dict[str, str] = {}
        for tid, grp in track_groups:
            seq = grp["severity_level"].astype(str).tolist()
            collapsed: list[str] = []
            for item in seq:
                if not collapsed or collapsed[-1] != item:
                    collapsed.append(item)
            prog_map[str(tid)] = " -> ".join(collapsed)
        working["severity_progression"] = working["track_id"].map(prog_map)

        # Lifecycle stage for each observation within its track
        lifecycle: list[str] = []
        for _, row in working.iterrows():
            step = int(row["track_step_index"])
            total = int(row["track_length_steps"])
            delta = float(row["score_change_from_prev"])
            if total == 1:
                lifecycle.append("isolated_single_step")
            elif step == 0:
                lifecycle.append("appearing")
            elif step == total - 1:
                lifecycle.append("disappearing")
            elif delta > 0.05:
                lifecycle.append("intensifying")
            elif delta < -0.05:
                lifecycle.append("weakening")
            else:
                lifecycle.append("persisting")
        working["lifecycle_status"] = lifecycle

        # Compute network-wide appearing / persisting / disappearing location turnover
        self.timestamp_turnover = self._compute_network_turnover(working)

        self.logger.info(
            "Temporal analysis complete across %d tracks (%d timestamp transitions)",
            working["track_id"].nunique(),
            len(self.timestamp_turnover),
        )
        return working

    @staticmethod
    def _compute_network_turnover(df: pd.DataFrame) -> list[dict[str, Any]]:
        """Detect newly appearing and disappearing anomaly locations across timestamps."""
        turnover: list[dict[str, Any]] = []
        for ds_type, ds_grp in df.groupby("dataset_type", sort=True):
            prev_locs: set[str] = set()
            for ts, ts_grp in ds_grp.groupby("timestamp", sort=True):
                cur_locs = set(ts_grp["location_name"].astype(str).unique())
                appearing = sorted(cur_locs - prev_locs)
                persisting = sorted(cur_locs & prev_locs)
                disappearing = sorted(prev_locs - cur_locs)
                turnover.append(
                    {
                        "dataset_type": str(ds_type),
                        "timestamp": pd.Timestamp(ts).strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "active_locations_count": len(cur_locs),
                        "newly_appearing_count": len(appearing),
                        "persisting_count": len(persisting),
                        "disappearing_count": len(disappearing),
                        "newly_appearing_locations": appearing,
                        "disappearing_locations": disappearing,
                    }
                )
                prev_locs = cur_locs
        return turnover
