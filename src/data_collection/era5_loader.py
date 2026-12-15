"""Optional ECMWF / ERA5 NetCDF historical data loader using Xarray."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import xarray as xr

from config.locations import Location
from config.settings import ALL_WEATHER_PARAMETERS
from src.data_collection.exceptions import ERA5IngestionError

# Common ERA5 / CF variable aliases mapped onto Module 1's canonical parameter names
ERA5_VARIABLE_ALIASES: dict[str, tuple[str, ...]] = {
    "temperature_2m": ("temperature_2m", "t2m", "2m_temperature"),
    "temperature_2m_max": ("temperature_2m_max", "mx2t", "tmax"),
    "temperature_2m_min": ("temperature_2m_min", "mn2t", "tmin"),
    "relative_humidity_2m": ("relative_humidity_2m", "r2", "rh", "r"),
    "precipitation": ("precipitation", "tp", "total_precipitation"),
    "wind_speed_10m": ("wind_speed_10m", "si10", "wind_speed"),
    "wind_direction_10m": ("wind_direction_10m", "wdir10", "wind_direction"),
    "surface_pressure": ("surface_pressure", "sp"),
    "cloud_cover": ("cloud_cover", "tcc", "total_cloud_cover"),
}


class ERA5NetCDFLoader:
    """Load historical ECMWF/ERA5 weather variables from NetCDF files via Xarray."""

    def __init__(self, logger: logging.Logger | None = None) -> None:
        self.logger = logger or logging.getLogger(__name__)

    def load_locations_from_netcdf(
        self,
        netcdf_path: str | Path,
        locations: Iterable[Location],
    ) -> pd.DataFrame:
        """Extract nearest-grid-point historical records for each location.

        Args:
            netcdf_path: Path to an ERA5 NetCDF (``.nc``) dataset.
            locations: Configured geographical locations to sample.

        Returns:
            Raw DataFrame matching Module 1's canonical schema before final cleaning.

        Raises:
            ERA5IngestionError: If the NetCDF file cannot be opened or lacks coordinates.
        """
        path = Path(netcdf_path)
        if not path.exists():
            raise ERA5IngestionError(f"ERA5 NetCDF file not found: {path}")

        collected_at = datetime.now(timezone.utc).isoformat()
        frames: list[pd.DataFrame] = []

        try:
            with xr.open_dataset(path) as ds:
                lat_dim = self._find_coord_name(ds, ("latitude", "lat"))
                lon_dim = self._find_coord_name(ds, ("longitude", "lon"))
                time_dim = self._find_coord_name(ds, ("time", "valid_time"))

                if not lat_dim or not lon_dim or not time_dim:
                    raise ERA5IngestionError(
                        "NetCDF dataset must include latitude, longitude, and time coordinates."
                    )

                for loc in locations:
                    point_ds = ds.sel(
                        {lat_dim: loc.latitude, lon_dim: loc.longitude},
                        method="nearest",
                    )
                    frame = self._extract_location_dataframe(
                        point_ds=point_ds,
                        time_dim=time_dim,
                        location=loc,
                        collected_at=collected_at,
                    )
                    frames.append(frame)
        except ERA5IngestionError:
            raise
        except Exception as exc:
            raise ERA5IngestionError(
                f"Failed to read ERA5 NetCDF dataset '{path}': {exc}"
            ) from exc

        if not frames:
            return pd.DataFrame()

        combined = pd.concat(frames, ignore_index=True)
        self.logger.info(
            "Loaded %d historical records from ERA5 NetCDF '%s'",
            len(combined),
            path.name,
        )
        return combined

    def _extract_location_dataframe(
        self,
        point_ds: xr.Dataset,
        time_dim: str,
        location: Location,
        collected_at: str,
    ) -> pd.DataFrame:
        """Convert a single point-extracted xarray Dataset to a tidy DataFrame."""
        timestamps = pd.to_datetime(point_ds[time_dim].values, utc=True)
        data: dict[str, object] = {
            "timestamp": timestamps,
            "location_name": location.name,
            "state": location.state,
            "country": location.country,
            "latitude": float(location.latitude),
            "longitude": float(location.longitude),
            "dataset_type": "historical_era5",
            "data_source": "ecmwf-era5-netcdf",
            "collected_at": collected_at,
        }

        for canonical_name, aliases in ERA5_VARIABLE_ALIASES.items():
            var_name = next((a for a in aliases if a in point_ds.data_vars), None)
            if var_name is None:
                data[canonical_name] = np.nan
                continue

            arr = point_ds[var_name]
            values = np.asarray(arr.values, dtype="float64").reshape(-1)
            units = str(arr.attrs.get("units", "")).strip().lower()
            values = self._convert_era5_units(canonical_name, values, units)
            data[canonical_name] = values

        # Derive wind speed & direction from u10/v10 components when explicit fields are absent
        if (
            np.all(np.isnan(data["wind_speed_10m"]))
            and "u10" in point_ds.data_vars
            and "v10" in point_ds.data_vars
        ):
            u10 = np.asarray(point_ds["u10"].values, dtype="float64").reshape(-1)
            v10 = np.asarray(point_ds["v10"].values, dtype="float64").reshape(-1)
            data["wind_speed_10m"] = np.sqrt(u10**2 + v10**2) * 3.6  # m/s -> km/h
            data["wind_direction_10m"] = (np.degrees(np.arctan2(-u10, -v10)) + 360.0) % 360.0

        df = pd.DataFrame(data)
        # Ensure all canonical parameters exist
        for param in ALL_WEATHER_PARAMETERS:
            if param not in df.columns:
                df[param] = np.nan

        return df

    @staticmethod
    def _convert_era5_units(
        canonical_name: str, values: np.ndarray, units: str
    ) -> np.ndarray:
        """Normalize common ERA5 SI units to Module 1 standard units."""
        valid = values[~np.isnan(values)]
        if valid.size == 0:
            return values

        if canonical_name in (
            "temperature_2m",
            "temperature_2m_max",
            "temperature_2m_min",
        ):
            if units in ("k", "kelvin") or np.nanmean(valid) > 150.0:
                return values - 273.15
        elif canonical_name == "surface_pressure":
            if units in ("pa", "pascal") or np.nanmean(valid) > 2000.0:
                return values / 100.0
        elif canonical_name == "precipitation":
            if units in ("m", "meter", "meters"):
                return values * 1000.0
        elif canonical_name == "wind_speed_10m":
            if units in ("m s-1", "m s**-1", "m/s"):
                return values * 3.6
        elif canonical_name == "cloud_cover":
            if np.nanmax(valid) <= 1.0 and units in ("", "(0 - 1)", "1", "fraction"):
                return values * 100.0

        return values

    @staticmethod
    def _find_coord_name(ds: xr.Dataset, candidates: tuple[str, ...]) -> str | None:
        for name in candidates:
            if name in ds.coords or name in ds.dims:
                return name
        return None


def _select_netcdf_engine() -> str:
    """Select an installed Xarray NetCDF backend engine."""
    try:
        __import__("netCDF4")
        return "netcdf4"
    except ImportError:
        pass

    try:
        __import__("h5netcdf")
        __import__("h5py")
        return "h5netcdf"
    except ImportError:
        pass

    try:
        __import__("scipy")
        return "scipy"
    except ImportError:
        pass

    raise ERA5IngestionError(
        "No NetCDF engine found. Install 'netCDF4', 'h5netcdf' + 'h5py', or 'scipy'."
    )


def export_dataframe_to_netcdf(df: pd.DataFrame, output_path: str | Path) -> Path:
    """Persist a processed multi-location weather DataFrame as a CF-like NetCDF file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if df.empty:
        raise ERA5IngestionError("Cannot export empty DataFrame to NetCDF.")

    indexed = df.copy()
    indexed["timestamp"] = pd.to_datetime(indexed["timestamp"], utc=True)
    # Remove timezone awareness for NetCDF compatibility while preserving UTC semantics
    indexed["timestamp"] = indexed["timestamp"].dt.tz_localize(None)
    indexed = indexed.set_index(["location_name", "timestamp"]).sort_index()

    value_cols = [c for c in ALL_WEATHER_PARAMETERS if c in indexed.columns]
    ds = xr.Dataset.from_dataframe(indexed[value_cols])
    ds.attrs["source_module"] = "Module 1 - Weather Data Collection"
    ds.attrs["time_standard"] = "UTC"
    engine = _select_netcdf_engine()
    if engine == "scipy":
        # Scipy NetCDF3 backend requires numeric or char arrays rather than datetime64[ns]
        ds = ds.assign_coords(
            timestamp=(ds["timestamp"].values.astype("datetime64[s]").astype("int64"))
        )
        ds["timestamp"].attrs["units"] = "seconds since 1970-01-01 00:00:00"
    ds.to_netcdf(path, engine=engine)
    return path
