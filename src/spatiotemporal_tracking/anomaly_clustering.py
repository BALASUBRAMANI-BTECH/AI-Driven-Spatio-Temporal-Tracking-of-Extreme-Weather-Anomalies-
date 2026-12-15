"""Spatio-temporal DBSCAN anomaly clustering using Haversine coordinates."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN

from src.spatiotemporal_tracking.distance_calculation import (
    EARTH_RADIUS_KM,
    pairwise_haversine_matrix,
)


class AnomalyClusterer:
    """Clusters nearby anomalies in space and time using Haversine DBSCAN."""

    def __init__(
        self,
        eps_km: float = 350.0,
        max_time_gap_hours: float = 6.0,
        min_samples: int = 2,
        logger: logging.Logger | None = None,
    ) -> None:
        self.eps_km = float(eps_km)
        self.max_time_gap_hours = float(max_time_gap_hours)
        self.min_samples = int(min_samples)
        self.logger = logger or logging.getLogger(__name__)

    def cluster(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Assign spatio-temporal ``cluster_id`` and build cluster summaries.

        Within each ``dataset_type``, pure spatial DBSCAN (Haversine metric) first
        identifies spatial neighborhoods, and observations are further separated into
        contiguous temporal episodes whenever consecutive timestamps differ by more
        than ``max_time_gap_hours`` so weeks-apart events at the same city are never
        merged into one cluster.
        """
        if df.empty:
            out = df.copy()
            out["spatial_cluster_id"] = pd.Series(dtype=str)
            out["cluster_id"] = pd.Series(dtype=str)
            return out, pd.DataFrame()

        working = df.copy()
        working["timestamp"] = pd.to_datetime(working["timestamp"], utc=True)

        spatial_labels = np.full(len(working), -1, dtype=int)
        st_cluster_ids = ["NOISE"] * len(working)
        cluster_counter = 0

        eps_rad = self.eps_km / EARTH_RADIUS_KM

        for _, ds_grp in working.groupby("dataset_type", sort=False):
            idxs = ds_grp.index.to_numpy()
            if len(idxs) < self.min_samples:
                continue

            coords_rad = np.radians(
                ds_grp[["latitude", "longitude"]].to_numpy(dtype=float)
            )
            db = DBSCAN(
                eps=eps_rad,
                min_samples=self.min_samples,
                metric="haversine",
            )
            labels = db.fit_predict(coords_rad)
            spatial_labels[idxs] = labels

            # Split each spatial cluster into temporally contiguous episodes
            for sp_label in sorted(set(labels)):
                if sp_label == -1:
                    continue
                member_idxs = idxs[labels == sp_label]
                sub_df = working.loc[member_idxs].sort_values("timestamp")
                sub_times = sub_df["timestamp"].to_numpy()

                episodes: list[list[int]] = [[int(sub_df.index[0])]]
                for pos in range(1, len(sub_df)):
                    gap_h = (
                        pd.Timestamp(sub_times[pos]) - pd.Timestamp(sub_times[pos - 1])
                    ).total_seconds() / 3600.0
                    if gap_h <= self.max_time_gap_hours:
                        episodes[-1].append(int(sub_df.index[pos]))
                    else:
                        episodes.append([int(sub_df.index[pos])])

                for ep_indices in episodes:
                    if len(ep_indices) < self.min_samples:
                        continue
                    cluster_counter += 1
                    cid = f"CLU_{cluster_counter:04d}"
                    for r_idx in ep_indices:
                        st_cluster_ids[r_idx] = cid

        working["spatial_cluster_id"] = [
            f"SP_{lbl:03d}" if lbl >= 0 else "NOISE" for lbl in spatial_labels
        ]
        working["cluster_id"] = st_cluster_ids

        clusters_df = self._summarize_clusters(working)
        self.logger.info(
            "Clustering complete: %d spatio-temporal clusters across %d anomalies",
            len(clusters_df),
            len(working),
        )
        return working, clusters_df

    @staticmethod
    def _summarize_clusters(df: pd.DataFrame) -> pd.DataFrame:
        """Create per-cluster summary metrics for `anomaly_clusters.csv`."""
        clustered = df[df["cluster_id"] != "NOISE"]
        if clustered.empty:
            return pd.DataFrame(
                columns=[
                    "cluster_id",
                    "dataset_type",
                    "anomaly_count",
                    "unique_locations",
                    "locations_list",
                    "centroid_latitude",
                    "centroid_longitude",
                    "spatial_span_km",
                    "start_time",
                    "end_time",
                    "duration_hours",
                    "mean_anomaly_score",
                    "max_anomaly_score",
                    "dominant_severity",
                    "dominant_drivers",
                ]
            )

        rows: list[dict[str, Any]] = []
        for cid, grp in clustered.groupby("cluster_id", sort=True):
            unique_locs = sorted(grp["location_name"].astype(str).unique().tolist())
            lats = grp["latitude"].to_numpy(dtype=float)
            lons = grp["longitude"].to_numpy(dtype=float)
            if len(unique_locs) >= 2:
                mat = pairwise_haversine_matrix(lats, lons)
                span_km = float(np.max(mat))
            else:
                span_km = 0.0

            t_start = grp["timestamp"].min()
            t_end = grp["timestamp"].max()
            dur_h = (t_end - t_start).total_seconds() / 3600.0

            dom_sev = str(grp["severity_level"].mode().iloc[0])
            dom_drv = str(grp["anomaly_drivers"].mode().iloc[0])

            rows.append(
                {
                    "cluster_id": str(cid),
                    "dataset_type": str(grp["dataset_type"].iloc[0]),
                    "anomaly_count": int(len(grp)),
                    "unique_locations": len(unique_locs),
                    "locations_list": ", ".join(unique_locs),
                    "centroid_latitude": round(float(lats.mean()), 4),
                    "centroid_longitude": round(float(lons.mean()), 4),
                    "spatial_span_km": round(span_km, 2),
                    "start_time": t_start.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "end_time": t_end.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "duration_hours": round(dur_h, 2),
                    "mean_anomaly_score": round(float(grp["anomaly_score"].mean()), 4),
                    "max_anomaly_score": round(float(grp["anomaly_score"].max()), 4),
                    "dominant_severity": dom_sev,
                    "dominant_drivers": dom_drv,
                }
            )

        return pd.DataFrame(rows).sort_values(
            by=["anomaly_count", "max_anomaly_score"], ascending=[False, False]
        ).reset_index(drop=True)
