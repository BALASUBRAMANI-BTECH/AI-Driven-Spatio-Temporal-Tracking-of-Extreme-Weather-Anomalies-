"""Geospatial validation, neighborhood detection, and GeoDataFrame construction."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from shapely.geometry import Point

try:
    import geopandas as gpd
except ImportError:  # pragma: no cover - graceful fallback when optional GDAL/pyogrio absent
    gpd = None

from src.spatiotemporal_tracking.distance_calculation import pairwise_haversine_matrix
from src.spatiotemporal_tracking.exceptions import TrackingInputValidationError

REQUIRED_TRACKING_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "location_name",
    "latitude",
    "longitude",
    "anomaly_prediction",
    "anomaly_score",
    "severity_level",
    "temperature_2m",
    "precipitation",
    "wind_speed_10m",
    "surface_pressure",
)


class SpatialAnalyzer:
    """Validates anomaly coordinates, assigns IDs, and builds spatial neighborhoods."""

    def __init__(
        self,
        neighborhood_radius_km: float = 350.0,
        dense_station_threshold: int = 10,
        logger: logging.Logger | None = None,
    ) -> None:
        self.neighborhood_radius_km = float(neighborhood_radius_km)
        self.dense_station_threshold = int(dense_station_threshold)
        self.logger = logger or logging.getLogger(__name__)
        self.spatial_coverage_summary: dict[str, Any] = {}

    def validate_and_filter_anomalies(
        self,
        df: pd.DataFrame,
        include_hazards: bool = False,
    ) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
        """Validate Module 4 records, reject bad coords/timestamps, and filter anomalies.

        Returns:
            Tuple of ``(valid_all_records_df, filtered_anomalies_df, validation_stats)``.
        """
        if df.empty:
            raise TrackingInputValidationError("Module 4 anomaly dataset is empty.")

        missing = [c for c in REQUIRED_TRACKING_COLUMNS if c not in df.columns]
        if missing:
            raise TrackingInputValidationError(
                f"Module 4 dataset missing required tracking columns: {missing}"
            )

        working = df.copy()
        if "dataset_type" not in working.columns:
            working["dataset_type"] = "forecast"
        if "is_meteorological_hazard" not in working.columns:
            working["is_meteorological_hazard"] = False
        if "anomaly_drivers" not in working.columns:
            working["anomaly_drivers"] = "multivariate_statistical_pattern"

        working["timestamp"] = pd.to_datetime(
            working["timestamp"], utc=True, errors="coerce"
        )
        working["latitude"] = pd.to_numeric(working["latitude"], errors="coerce")
        working["longitude"] = pd.to_numeric(working["longitude"], errors="coerce")

        valid_mask = (
            working["timestamp"].notna()
            & working["location_name"].notna()
            & working["latitude"].between(-90.0, 90.0)
            & working["longitude"].between(-180.0, 180.0)
        )
        rejected_invalid = int((~valid_mask).sum())
        if rejected_invalid > 0:
            self.logger.warning(
                "Rejected %d record(s) with invalid timestamp or coordinates",
                rejected_invalid,
            )
        valid_all = working.loc[valid_mask].copy()
        if valid_all.empty:
            raise TrackingInputValidationError(
                "All records were rejected due to invalid timestamps or coordinates."
            )

        valid_all = valid_all.sort_values(
            by=["dataset_type", "timestamp", "location_name"]
        ).reset_index(drop=True)

        # Assign deterministic location_id across all valid stations
        location_id_map = {
            name: f"LOC_{idx + 1:03d}"
            for idx, name in enumerate(sorted(valid_all["location_name"].astype(str).unique()))
        }
        valid_all["location_id"] = valid_all["location_name"].astype(str).map(location_id_map)

        # Filter detected anomalies while preserving original records intact
        anom_mask = valid_all["anomaly_prediction"].astype(int) == 1
        if include_hazards:
            anom_mask = anom_mask | valid_all["is_meteorological_hazard"].astype(bool)

        anomalies = valid_all.loc[anom_mask].copy().reset_index(drop=True)
        anomalies["anomaly_id"] = [
            f"ANOM_{i + 1:05d}" for i in range(len(anomalies))
        ]

        stats = {
            "total_input_records": int(len(df)),
            "valid_records": int(len(valid_all)),
            "rejected_invalid_records": rejected_invalid,
            "detected_anomalies_filtered": int(len(anomalies)),
        }
        self.logger.info(
            "Validated %d records (rejected=%d); filtered %d anomalies for tracking",
            len(valid_all),
            rejected_invalid,
            len(anomalies),
        )
        return valid_all, anomalies, stats

    def analyze_spatial_relationships(
        self, anomalies_df: pd.DataFrame
    ) -> pd.DataFrame:
        """Build Shapely Point geometry (and GeoDataFrame if geopandas is installed) and neighbor metrics."""
        if anomalies_df.empty:
            if gpd is not None:
                result_df: pd.DataFrame = gpd.GeoDataFrame(
                    anomalies_df.copy(), geometry=[], crs="EPSG:4326"
                )
            else:
                result_df = anomalies_df.copy()
                result_df["geometry"] = []
            self.spatial_coverage_summary = {
                "unique_anomaly_stations": 0,
                "spatial_coverage_sufficient_for_movement": False,
                "coverage_status": "no_anomalies",
            }
            return result_df

        geometries = [
            Point(float(lon), float(lat))
            for lon, lat in zip(anomalies_df["longitude"], anomalies_df["latitude"])
        ]
        if gpd is not None:
            gdf: pd.DataFrame = gpd.GeoDataFrame(
                anomalies_df.copy(), geometry=geometries, crs="EPSG:4326"
            )
        else:
            gdf = anomalies_df.copy()
            gdf["geometry"] = geometries

        # Station-level spatial density assessment
        stations = (
            gdf[["location_id", "location_name", "latitude", "longitude"]]
            .drop_duplicates(subset=["location_id"])
            .reset_index(drop=True)
        )
        n_stations = len(stations)
        if n_stations >= 2:
            st_mat = pairwise_haversine_matrix(
                stations["latitude"].to_numpy(), stations["longitude"].to_numpy()
            )
            np.fill_diagonal(st_mat, np.inf)
            nearest_km = np.min(st_mat, axis=1)
            median_nn_km = float(np.median(nearest_km))
            min_nn_km = float(np.min(nearest_km))
            max_nn_km = float(np.max(nearest_km))
        else:
            median_nn_km = 0.0
            min_nn_km = 0.0
            max_nn_km = 0.0

        sufficient_coverage = (
            n_stations >= self.dense_station_threshold and median_nn_km <= 200.0
        )
        self.spatial_coverage_summary = {
            "unique_anomaly_stations": n_stations,
            "neighborhood_radius_km": self.neighborhood_radius_km,
            "median_nearest_station_km": round(median_nn_km, 2),
            "min_nearest_station_km": round(min_nn_km, 2),
            "max_nearest_station_km": round(max_nn_km, 2),
            "spatial_coverage_sufficient_for_movement": sufficient_coverage,
            "coverage_status": (
                "dense_regional_network"
                if sufficient_coverage
                else "sparse_isolated_city_stations"
            ),
            "scientific_note": (
                "City-level anomalies are isolated point observations; geographic "
                "proximity alone does not establish a single moving weather system."
            ),
        }

        # Contemporaneous neighbor count within neighborhood_radius_km at the same timestamp
        neighbor_counts = np.zeros(len(gdf), dtype=int)
        nearest_neighbor_km = np.full(len(gdf), np.nan, dtype=float)
        neighbor_names: list[str] = [""] * len(gdf)

        for _, grp in gdf.groupby(["dataset_type", "timestamp"], sort=False):
            idxs = grp.index.to_numpy()
            if len(idxs) < 2:
                continue
            mat = pairwise_haversine_matrix(
                grp["latitude"].to_numpy(), grp["longitude"].to_numpy()
            )
            names = grp["location_name"].astype(str).tolist()
            for i_pos, row_idx in enumerate(idxs):
                dists = mat[i_pos]
                within = [
                    j_pos
                    for j_pos, d in enumerate(dists)
                    if j_pos != i_pos and 0.0 < d <= self.neighborhood_radius_km
                ]
                neighbor_counts[row_idx] = len(within)
                other_dists = [d for j_pos, d in enumerate(dists) if j_pos != i_pos]
                if other_dists:
                    nearest_neighbor_km[row_idx] = round(float(min(other_dists)), 2)
                if within:
                    neighbor_names[row_idx] = ", ".join(names[j] for j in within)

        gdf["nearby_anomaly_stations_count"] = neighbor_counts
        gdf["nearest_contemporaneous_anomaly_km"] = nearest_neighbor_km
        gdf["nearby_anomaly_stations"] = neighbor_names

        self.logger.info(
            "Spatial analysis complete: stations=%d, status=%s",
            n_stations,
            self.spatial_coverage_summary["coverage_status"],
        )
        return gdf
