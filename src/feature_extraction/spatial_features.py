"""Spatial feature extraction for isolated city stations and multi-site comparisons."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from src.feature_extraction.exceptions import FeatureInputValidationError

EARTH_RADIUS_KM = 6371.0


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate great-circle distance in kilometers between two coordinates."""
    phi1, lam1, phi2, lam2 = np.radians([lat1, lon1, lat2, lon2])
    dphi = phi2 - phi1
    dlam = lam2 - lam1
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2.0) ** 2
    return float(2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0))))


class SpatialFeatureExtractor:
    """Extracts coordinate encodings, station distances, and neighbor comparisons."""

    def __init__(self, logger: logging.Logger | None = None) -> None:
        self.logger = logger or logging.getLogger(__name__)
        self.spatial_topology: str = "isolated_city_stations"
        self.station_count: int = 0

    def extract(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute spatial features while preserving original latitude and longitude.

        Note: When inputs represent discrete city stations rather than a gridded
        reanalysis mesh, neighborhood features reflect inter-city station comparisons
        rather than spatial-grid interpolation.
        """
        for col in ("latitude", "longitude", "location_name", "timestamp"):
            if col not in df.columns:
                raise FeatureInputValidationError(
                    f"Missing required spatial column '{col}'."
                )
        if df.empty:
            raise FeatureInputValidationError(
                "Cannot extract spatial features from an empty DataFrame."
            )

        working = df.copy()
        if "dataset_type" not in working.columns:
            working["dataset_type"] = "unknown"

        working["latitude"] = working["latitude"].astype(float)
        working["longitude"] = working["longitude"].astype(float)
        working["timestamp"] = pd.to_datetime(working["timestamp"], utc=True)

        # Preserve/ensure location identifier encoding
        if "location_encoded" not in working.columns:
            loc_codes = {
                name: idx
                for idx, name in enumerate(sorted(working["location_name"].astype(str).unique()))
            }
            working["location_encoded"] = working["location_name"].astype(str).map(loc_codes)

        # Latitude / longitude derived encodings (originals preserved untouched)
        working["abs_latitude"] = working["latitude"].abs()
        working["lat_rad"] = np.deg2rad(working["latitude"])
        working["lon_rad"] = np.deg2rad(working["longitude"])
        working["lat_sin"] = np.sin(working["lat_rad"])
        working["lat_cos"] = np.cos(working["lat_rad"])
        working["lon_sin"] = np.sin(working["lon_rad"])
        working["lon_cos"] = np.cos(working["lon_rad"])

        stations = (
            working[["location_name", "latitude", "longitude"]]
            .drop_duplicates(subset=["location_name"])
            .reset_index(drop=True)
        )
        self.station_count = len(stations)
        self.spatial_topology = (
            "isolated_city_stations" if self.station_count < 25 else "dense_station_network"
        )

        centroid_lat = float(stations["latitude"].mean())
        centroid_lon = float(stations["longitude"].mean())
        centroid_dist_map = {
            row["location_name"]: haversine_km(
                row["latitude"], row["longitude"], centroid_lat, centroid_lon
            )
            for _, row in stations.iterrows()
        }
        working["distance_from_centroid_km"] = working["location_name"].map(centroid_dist_map)

        # Pairwise station distance matrix & nearest station distance
        nearest_dist_map: dict[str, float] = {}
        station_names = stations["location_name"].tolist()
        dist_matrix = np.zeros((len(stations), len(stations)), dtype=float)
        for i, row_i in stations.iterrows():
            dists = []
            for j, row_j in stations.iterrows():
                d = haversine_km(
                    row_i["latitude"], row_i["longitude"], row_j["latitude"], row_j["longitude"]
                )
                dist_matrix[i, j] = d
                if i != j:
                    dists.append(d)
            nearest_dist_map[row_i["location_name"]] = min(dists) if dists else 0.0

        working["distance_to_nearest_station_km"] = working["location_name"].map(
            nearest_dist_map
        )

        # Distance between consecutive extreme/anomaly observations chronologically across sites
        working["prev_extreme_event_distance_km"] = self._compute_prev_extreme_distances(
            working
        )

        # Spatial neighborhood comparisons across stations at matching timestamp & dataset
        if self.station_count >= 2:
            working = self._add_network_comparisons(
                working, station_names=station_names, dist_matrix=dist_matrix
            )
        else:
            for col in (
                "temp_diff_from_network_mean",
                "pressure_diff_from_network_mean",
                "wind_diff_from_network_mean",
                "precip_diff_from_network_mean",
                "idw_neighbor_temp",
                "temp_spatial_gradient_vs_neighbors",
            ):
                working[col] = 0.0

        self.logger.info(
            "Extracted spatial features (%s, stations=%d) for %d records",
            self.spatial_topology,
            self.station_count,
            len(working),
        )
        return working

    @staticmethod
    def _compute_prev_extreme_distances(df: pd.DataFrame) -> pd.Series:
        """Compute Haversine distance from the previous flagged extreme event location."""
        if "is_extreme_weather_event" not in df.columns:
            return pd.Series(0.0, index=df.index, dtype=float)

        ordered = df.sort_values(by=["dataset_type", "timestamp", "location_name"])
        distances = pd.Series(0.0, index=ordered.index, dtype=float)

        for _, grp in ordered.groupby("dataset_type", sort=False):
            prev_lat: float | None = None
            prev_lon: float | None = None
            for idx, row in grp.iterrows():
                if bool(row["is_extreme_weather_event"]):
                    cur_lat = float(row["latitude"])
                    cur_lon = float(row["longitude"])
                    if prev_lat is not None and prev_lon is not None:
                        distances.loc[idx] = haversine_km(
                            prev_lat, prev_lon, cur_lat, cur_lon
                        )
                    prev_lat, prev_lon = cur_lat, cur_lon

        return distances.reindex(df.index).fillna(0.0)

    @staticmethod
    def _add_network_comparisons(
        df: pd.DataFrame,
        station_names: list[str],
        dist_matrix: np.ndarray,
    ) -> pd.DataFrame:
        """Compare each station's observations against contemporaneous neighbor stations."""
        working = df.copy()
        ts_grp = working.groupby(["dataset_type", "timestamp"], sort=False)

        col_pairs = (
            ("temperature_2m", "temp_diff_from_network_mean"),
            ("surface_pressure", "pressure_diff_from_network_mean"),
            ("wind_speed_10m", "wind_diff_from_network_mean"),
            ("precipitation", "precip_diff_from_network_mean"),
        )
        for src_col, out_col in col_pairs:
            if src_col in working.columns:
                net_mean = ts_grp[src_col].transform("mean")
                working[out_col] = working[src_col].astype(float) - net_mean
            else:
                working[out_col] = 0.0

        # Inverse-Distance-Weighted neighbor temperature across other stations at timestamp t
        if "temperature_2m" in working.columns:
            name_to_idx = {name: idx for idx, name in enumerate(station_names)}
            with np.errstate(divide="ignore"):
                inv_dist = np.where(dist_matrix > 0.0, 1.0 / dist_matrix, 0.0)

            pivoted = working.pivot_table(
                index=["dataset_type", "timestamp"],
                columns="location_name",
                values="temperature_2m",
                aggfunc="mean",
            ).reindex(columns=station_names)

            temp_vals = pivoted.to_numpy(dtype=float)  # (T, S)
            valid_mask = ~np.isnan(temp_vals)
            filled_temps = np.where(valid_mask, temp_vals, 0.0)

            # For each station s, weighted sum of other stations at each timestamp
            numerator = filled_temps @ inv_dist.T  # (T, S)
            denominator = valid_mask.astype(float) @ inv_dist.T  # (T, S)
            with np.errstate(divide="ignore", invalid="ignore"):
                idw_matrix = np.where(denominator > 0.0, numerator / denominator, np.nan)

            idw_df = pd.DataFrame(
                idw_matrix, index=pivoted.index, columns=station_names
            ).stack().rename("idw_neighbor_temp")

            key_index = pd.MultiIndex.from_arrays(
                [working["dataset_type"], working["timestamp"], working["location_name"]],
                names=["dataset_type", "timestamp", "location_name"],
            )
            aligned_idw = idw_df.reindex(key_index).to_numpy(dtype=float)
            working["idw_neighbor_temp"] = np.where(
                np.isnan(aligned_idw),
                working["temperature_2m"].astype(float),
                aligned_idw,
            )
            working["temp_spatial_gradient_vs_neighbors"] = (
                working["temperature_2m"].astype(float) - working["idw_neighbor_temp"]
            )

        return working

    def get_metadata(self) -> dict[str, Any]:
        """Return spatial topology metadata for documentation & reports."""
        return {
            "spatial_topology": self.spatial_topology,
            "station_count": self.station_count,
            "note": (
                "Input represents isolated city station coordinates; spatial features "
                "measure inter-station distances and network neighbor contrasts rather "
                "than gridded spatial-field derivatives."
            ),
        }
