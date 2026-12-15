"""Unit tests for Module 5 distance, clustering, association, temporal & movement modules."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.spatiotemporal_tracking.anomaly_association import AnomalyAssociator
from src.spatiotemporal_tracking.anomaly_clustering import AnomalyClusterer
from src.spatiotemporal_tracking.distance_calculation import (
    bearing_to_compass,
    calculate_bearing_deg,
    haversine_distance_km,
)
from src.spatiotemporal_tracking.movement_estimation import MovementEstimator
from src.spatiotemporal_tracking.spatial_analysis import SpatialAnalyzer
from src.spatiotemporal_tracking.temporal_analysis import TemporalTracker


def test_haversine_distance_and_bearing() -> None:
    # Chennai (13.0827, 80.2707) -> Bengaluru (12.9716, 77.5946) ~ 290 km West
    dist = haversine_distance_km(13.0827, 80.2707, 12.9716, 77.5946)
    assert 280.0 <= dist <= 300.0

    bearing_north = calculate_bearing_deg(10.0, 77.0, 12.0, 77.0)
    assert bearing_north == pytest.approx(0.0, abs=0.5)
    assert bearing_to_compass(bearing_north) == "N"

    bearing_east = calculate_bearing_deg(10.0, 77.0, 10.0, 79.0)
    assert 85.0 <= bearing_east <= 95.0
    assert bearing_to_compass(bearing_east) == "E"


def test_missing_coordinates_rejected_and_sparse_coverage_flagged() -> None:
    df = pd.DataFrame(
        [
            {
                "timestamp": "2026-12-08T00:00:00Z",
                "location_name": "Chennai",
                "latitude": 13.0827,
                "longitude": 80.2707,
                "dataset_type": "forecast",
                "anomaly_prediction": 1,
                "anomaly_score": 0.85,
                "severity_level": "Moderate",
                "temperature_2m": 32.0,
                "precipitation": 10.0,
                "wind_speed_10m": 25.0,
                "surface_pressure": 1005.0,
                "anomaly_drivers": "unusual_rainfall",
            },
            {
                "timestamp": "2026-12-08T01:00:00Z",
                "location_name": "BadCity",
                "latitude": 145.0,  # invalid latitude -> rejected
                "longitude": 80.0,
                "dataset_type": "forecast",
                "anomaly_prediction": 1,
                "anomaly_score": 0.9,
                "severity_level": "Severe",
                "temperature_2m": 30.0,
                "precipitation": 20.0,
                "wind_speed_10m": 30.0,
                "surface_pressure": 1000.0,
                "anomaly_drivers": "unusual_rainfall",
            },
            {
                "timestamp": "2026-12-08T00:00:00Z",
                "location_name": "NormalCity",
                "latitude": 11.0,
                "longitude": 77.0,
                "dataset_type": "forecast",
                "anomaly_prediction": 0,
                "anomaly_score": 0.1,
                "severity_level": "Normal",
                "temperature_2m": 26.0,
                "precipitation": 0.0,
                "wind_speed_10m": 10.0,
                "surface_pressure": 1012.0,
                "anomaly_drivers": "none",
            },
        ]
    )

    analyzer = SpatialAnalyzer()
    valid_all, anomalies, stats = analyzer.validate_and_filter_anomalies(df)
    assert stats["rejected_invalid_records"] == 1
    assert len(valid_all) == 2
    assert len(anomalies) == 1

    gdf = analyzer.analyze_spatial_relationships(anomalies)
    assert len(gdf) == 1
    assert analyzer.spatial_coverage_summary["spatial_coverage_sufficient_for_movement"] is False


def test_dbscan_clustering_and_driver_aware_association_with_irregular_times() -> None:
    # Nearby cities (Chennai & Bengaluru ~290 km), but with:
    # - Episode 1: Chennai & Bengaluru both have unusual_rainfall within 2h -> clustered & associated
    # - Episode 2: Chennai 48h later has high_temperature -> separate cluster & separate track!
    df = pd.DataFrame(
        [
            {
                "anomaly_id": "ANOM_00001",
                "location_id": "LOC_002",
                "timestamp": "2026-12-08T00:00:00Z",
                "location_name": "Chennai",
                "latitude": 13.0827,
                "longitude": 80.2707,
                "dataset_type": "forecast",
                "anomaly_prediction": 1,
                "anomaly_score": 0.65,
                "severity_level": "Moderate",
                "temperature_2m": 27.0,
                "precipitation": 12.0,
                "wind_speed_10m": 25.0,
                "surface_pressure": 1006.0,
                "anomaly_drivers": "unusual_rainfall",
            },
            {
                "anomaly_id": "ANOM_00002",
                "location_id": "LOC_001",
                "timestamp": "2026-12-08T03:00:00Z",  # irregular 3h gap
                "location_name": "Bengaluru",
                "latitude": 12.9716,
                "longitude": 77.5946,
                "dataset_type": "forecast",
                "anomaly_prediction": 1,
                "anomaly_score": 0.85,
                "severity_level": "Severe",
                "temperature_2m": 23.0,
                "precipitation": 18.0,
                "wind_speed_10m": 32.0,
                "surface_pressure": 912.0,
                "anomaly_drivers": "unusual_rainfall",
            },
            {
                "anomaly_id": "ANOM_00003",
                "location_id": "LOC_002",
                "timestamp": "2026-12-10T12:00:00Z",
                "location_name": "Chennai",
                "latitude": 13.0827,
                "longitude": 80.2707,
                "dataset_type": "forecast",
                "anomaly_prediction": 1,
                "anomaly_score": 0.72,
                "severity_level": "Moderate",
                "temperature_2m": 41.0,
                "precipitation": 0.0,
                "wind_speed_10m": 10.0,
                "surface_pressure": 1010.0,
                "anomaly_drivers": "high_temperature",
            },
            {
                "anomaly_id": "ANOM_00004",
                "location_id": "LOC_003",
                "timestamp": "2026-12-08T01:00:00Z",
                "location_name": "Delhi",  # ~1750 km away, incompatible driver
                "latitude": 28.6139,
                "longitude": 77.2090,
                "dataset_type": "forecast",
                "anomaly_prediction": 1,
                "anomaly_score": 0.70,
                "severity_level": "Moderate",
                "temperature_2m": 5.0,
                "precipitation": 0.0,
                "wind_speed_10m": 15.0,
                "surface_pressure": 1018.0,
                "anomaly_drivers": "low_temperature",
            },
        ]
    )

    clustered, clusters_df = AnomalyClusterer(
        eps_km=350.0, max_time_gap_hours=6.0, min_samples=2
    ).cluster(df)
    assert len(clusters_df) == 1
    assert clusters_df.loc[0, "anomaly_count"] == 2

    associated = AnomalyAssociator(
        max_time_gap_hours=6.0, max_link_distance_km=350.0
    ).associate(clustered)
    # ANOM_00001 and ANOM_00002 share one track; ANOM_00003 and ANOM_00004 have separate tracks
    t_ch1 = associated.loc[associated["anomaly_id"] == "ANOM_00001", "track_id"].iloc[0]
    t_bg = associated.loc[associated["anomaly_id"] == "ANOM_00002", "track_id"].iloc[0]
    t_ch2 = associated.loc[associated["anomaly_id"] == "ANOM_00003", "track_id"].iloc[0]
    t_dl = associated.loc[associated["anomaly_id"] == "ANOM_00004", "track_id"].iloc[0]
    assert t_ch1 == t_bg
    assert t_ch2 != t_ch1
    assert t_dl != t_ch1

    tracked = TemporalTracker().analyze(associated)
    bg_row = tracked.loc[tracked["anomaly_id"] == "ANOM_00002"].iloc[0]
    assert bg_row["track_duration_hours"] == pytest.approx(3.0)
    assert bg_row["score_trend"] == "intensifying"
    assert bg_row["severity_progression"] == "Moderate -> Severe"

    # Sparse coverage safeguards movement estimation
    mov_sparse = MovementEstimator().estimate(tracked, spatial_coverage_sufficient=False)
    assert (mov_sparse["movement_status"] == "insufficient_spatial_coverage").all()
    assert mov_sparse["movement_speed_kmh"].isna().all()


def test_movement_estimation_on_dense_synthetic_network() -> None:
    # Create a dense synthetic 12-station network where an anomaly moves northward ~111 km/hr
    rows = []
    for i in range(12):
        rows.append(
            {
                "anomaly_id": f"ANOM_{i+1:05d}",
                "location_id": f"LOC_{i+1:03d}",
                "timestamp": f"2026-12-08T{i:02d}:00:00Z",
                "location_name": f"GridStation_{i}",
                "latitude": 10.0 + i * 1.0,  # +1 deg lat/hr (~111.19 km/h North)
                "longitude": 78.0,
                "dataset_type": "forecast",
                "anomaly_prediction": 1,
                "anomaly_score": 0.75,
                "severity_level": "Severe",
                "temperature_2m": 25.0,
                "precipitation": 25.0,
                "wind_speed_10m": 60.0,
                "surface_pressure": 990.0,
                "anomaly_drivers": "unusual_rainfall, extreme_wind",
            }
        )
    df = pd.DataFrame(rows)
    analyzer = SpatialAnalyzer(neighborhood_radius_km=200.0, dense_station_threshold=10)
    gdf = analyzer.analyze_spatial_relationships(df)
    assert analyzer.spatial_coverage_summary["spatial_coverage_sufficient_for_movement"] is True

    clustered, _ = AnomalyClusterer(eps_km=200.0, max_time_gap_hours=2.0).cluster(
        pd.DataFrame(gdf.drop(columns=["geometry"]))
    )
    associated = AnomalyAssociator(max_time_gap_hours=2.0, max_link_distance_km=200.0).associate(
        clustered
    )
    tracked = TemporalTracker().analyze(associated)
    moved = MovementEstimator().estimate(tracked, spatial_coverage_sufficient=True)

    est_rows = moved[moved["movement_status"] == "estimated"]
    assert len(est_rows) == 11
    assert est_rows["movement_speed_kmh"].mean() == pytest.approx(111.19, abs=1.0)
    assert (est_rows["movement_compass"] == "N").all()
