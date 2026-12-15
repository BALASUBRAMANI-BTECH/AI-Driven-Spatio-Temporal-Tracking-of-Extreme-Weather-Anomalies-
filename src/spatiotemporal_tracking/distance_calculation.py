"""Haversine distance, bearing, and pairwise spatial matrix utilities."""

from __future__ import annotations

import numpy as np

EARTH_RADIUS_KM = 6371.0088

COMPASS_SECTORS: tuple[str, ...] = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")


def haversine_distance_km(
    lat1: float, lon1: float, lat2: float, lon2: float
) -> float:
    """Calculate great-circle Haversine distance in kilometers between two coordinates."""
    phi1, lam1, phi2, lam2 = np.radians([lat1, lon1, lat2, lon2])
    dphi = phi2 - phi1
    dlam = lam2 - lam1
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2.0) ** 2
    return float(2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0))))


def pairwise_haversine_matrix(
    latitudes: np.ndarray, longitudes: np.ndarray
) -> np.ndarray:
    """Compute vectorized NxN pairwise Haversine distance matrix (km)."""
    lat_rad = np.radians(np.asarray(latitudes, dtype=float))
    lon_rad = np.radians(np.asarray(longitudes, dtype=float))

    dlat = lat_rad[:, None] - lat_rad[None, :]
    dlon = lon_rad[:, None] - lon_rad[None, :]
    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(lat_rad[:, None]) * np.cos(lat_rad[None, :]) * np.sin(dlon / 2.0) ** 2
    )
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def calculate_bearing_deg(
    lat1: float, lon1: float, lat2: float, lon2: float
) -> float:
    """Calculate initial forward bearing in degrees [0, 360) from point 1 to point 2."""
    if abs(lat1 - lat2) < 1e-12 and abs(lon1 - lon2) < 1e-12:
        return 0.0
    phi1, lam1, phi2, lam2 = np.radians([lat1, lon1, lat2, lon2])
    dlon = lam2 - lam1
    x = np.sin(dlon) * np.cos(phi2)
    y = np.cos(phi1) * np.sin(phi2) - np.sin(phi1) * np.cos(phi2) * np.cos(dlon)
    bearing = np.degrees(np.arctan2(x, y))
    return float((bearing + 360.0) % 360.0)


def bearing_to_compass(bearing_deg: float) -> str:
    """Convert azimuth angle [0, 360) into an 8-point compass direction."""
    idx = int(((bearing_deg + 22.5) % 360.0) // 45.0)
    return COMPASS_SECTORS[idx]
