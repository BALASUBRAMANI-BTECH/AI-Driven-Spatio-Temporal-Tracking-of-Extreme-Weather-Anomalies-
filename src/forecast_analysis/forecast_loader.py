"""Loads and separates forecast, historical reference, and Module 5 tracking data."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config.settings import ALL_WEATHER_PARAMETERS, PARAMETER_BOUNDS
from src.forecast_analysis.exceptions import ForecastInputValidationError

REQUIRED_FORECAST_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "location_name",
    "latitude",
    "longitude",
    *ALL_WEATHER_PARAMETERS,
)


@dataclass
class LoadedForecastBundle:
    """Strictly separated forecast, historical, and tracking DataFrames."""

    forecast_df: pd.DataFrame
    historical_df: pd.DataFrame
    tracks_df: pd.DataFrame
    metadata: dict[str, Any]


class ForecastDataLoader:
    """Loads Module 1-5 datasets while strictly separating forecast vs historical."""

    def __init__(
        self,
        processed_dir: str | Path,
        logger: logging.Logger | None = None,
    ) -> None:
        self.processed_dir = Path(processed_dir)
        self.logger = logger or logging.getLogger(__name__)

    def load(
        self,
        forecast_csv_path: str | Path | None = None,
        historical_csv_path: str | Path | None = None,
        tracks_csv_path: str | Path | None = None,
    ) -> LoadedForecastBundle:
        """Load, validate, and clean forecast and historical datasets separately."""
        fc_path = (
            Path(forecast_csv_path)
            if forecast_csv_path
            else (self.processed_dir / "forecast_weather.csv")
        )
        if not fc_path.is_file():
            # Fallback to Module 2 cleaned dataset filtered strictly to forecast rows
            cleaned_fallback = self.processed_dir / "cleaned_weather_data.csv"
            if not cleaned_fallback.is_file():
                raise ForecastInputValidationError(
                    f"Forecast dataset not found at '{fc_path}' or '{cleaned_fallback}'."
                )
            raw_fc = pd.read_csv(cleaned_fallback, encoding="utf-8")
            if "dataset_type" in raw_fc.columns:
                raw_fc = raw_fc[raw_fc["dataset_type"] == "forecast"].copy()
            fc_source = cleaned_fallback
        else:
            raw_fc = pd.read_csv(fc_path, encoding="utf-8")
            fc_source = fc_path

        if "dataset_type" in raw_fc.columns:
            raw_fc = raw_fc[raw_fc["dataset_type"] == "forecast"].copy()
        else:
            raw_fc["dataset_type"] = "forecast"

        forecast_df, fc_stats = self._validate_and_clean_weather(
            raw_fc, expected_type="forecast"
        )

        # Load historical reference data strictly separately
        hist_path = (
            Path(historical_csv_path)
            if historical_csv_path
            else (self.processed_dir / "historical_weather.csv")
        )
        if hist_path.is_file():
            raw_hist = pd.read_csv(hist_path, encoding="utf-8")
            if "dataset_type" in raw_hist.columns:
                raw_hist = raw_hist[
                    raw_hist["dataset_type"].isin(["historical", "historical_era5"])
                ].copy()
            else:
                raw_hist["dataset_type"] = "historical"
            historical_df, hist_stats = self._validate_and_clean_weather(
                raw_hist, expected_type="historical"
            )
            hist_source = str(hist_path)
        else:
            historical_df = pd.DataFrame()
            hist_stats = {"records": 0, "missing_imputed": 0}
            hist_source = None
            self.logger.warning(
                "No historical reference dataset found at %s; comparisons will be limited.",
                hist_path,
            )

        # Load Module 5 forecast tracking results if available
        trk_path = (
            Path(tracks_csv_path)
            if tracks_csv_path
            else (self.processed_dir / "spatiotemporal" / "anomaly_tracks.csv")
        )
        if trk_path.is_file():
            raw_trk = pd.read_csv(trk_path, encoding="utf-8")
            if "dataset_type" in raw_trk.columns:
                tracks_df = raw_trk[raw_trk["dataset_type"] == "forecast"].copy()
            else:
                tracks_df = raw_trk.copy()
            if not tracks_df.empty and "timestamp" in tracks_df.columns:
                tracks_df["timestamp"] = pd.to_datetime(
                    tracks_df["timestamp"], utc=True, errors="coerce"
                )
        else:
            tracks_df = pd.DataFrame()

        # Compute exact supported forecast horizon
        min_ts = forecast_df["timestamp"].min()
        max_ts = forecast_df["timestamp"].max()
        horizon_hours = round((max_ts - min_ts).total_seconds() / 3600.0 + 1.0, 2)
        horizon_days = round(horizon_hours / 24.0, 2)

        metadata = {
            "forecast_source": str(fc_source),
            "historical_source": hist_source,
            "tracks_source": str(trk_path) if trk_path.is_file() else None,
            "forecast_start_utc": min_ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "forecast_end_utc": max_ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "forecast_horizon_hours": horizon_hours,
            "forecast_horizon_days": horizon_days,
            "forecast_records": int(len(forecast_df)),
            "forecast_locations": int(forecast_df["location_name"].nunique()),
            "forecast_missing_imputed": fc_stats["missing_imputed"],
            "historical_records": int(len(historical_df)),
            "historical_days": (
                round(
                    (
                        historical_df["timestamp"].max()
                        - historical_df["timestamp"].min()
                    ).total_seconds()
                    / 86400.0,
                    2,
                )
                if not historical_df.empty
                else 0.0
            ),
            "measurement_status": "medium_range_model_forecast_not_observed",
        }

        self.logger.info(
            "Loaded %d forecast records (%.1f-day horizon across %d locations) "
            "and %d historical reference records",
            len(forecast_df),
            horizon_days,
            forecast_df["location_name"].nunique(),
            len(historical_df),
        )
        return LoadedForecastBundle(
            forecast_df=forecast_df,
            historical_df=historical_df,
            tracks_df=tracks_df,
            metadata=metadata,
        )

    def _validate_and_clean_weather(
        self, df: pd.DataFrame, expected_type: str
    ) -> tuple[pd.DataFrame, dict[str, int]]:
        """Validate schema, coordinates, timestamps, and handle missing values."""
        if df.empty:
            raise ForecastInputValidationError(
                f"Input '{expected_type}' weather dataset is empty."
            )

        missing_cols = [c for c in REQUIRED_FORECAST_COLUMNS if c not in df.columns]
        if missing_cols:
            raise ForecastInputValidationError(
                f"'{expected_type}' dataset missing required columns: {missing_cols}"
            )

        working = df.copy()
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
        rejected = int((~valid_mask).sum())
        if rejected > 0:
            self.logger.warning(
                "Dropped %d invalid '%s' row(s) with bad timestamp/coordinates",
                rejected,
                expected_type,
            )
            working = working.loc[valid_mask].copy()

        if working.empty:
            raise ForecastInputValidationError(
                f"All '{expected_type}' rows were rejected during validation."
            )

        working = (
            working.sort_values(by=["location_name", "timestamp"])
            .drop_duplicates(subset=["location_name", "timestamp"], keep="last")
            .reset_index(drop=True)
        )

        # Sanitize numerical ranges & impute missing forecast values per location
        for col in ALL_WEATHER_PARAMETERS:
            working[col] = pd.to_numeric(working[col], errors="coerce")
            if col in PARAMETER_BOUNDS:
                low, high = PARAMETER_BOUNDS[col]
                bad = working[col].notna() & ((working[col] < low) | (working[col] > high))
                if bad.any():
                    working.loc[bad, col] = np.nan

        param_cols = list(ALL_WEATHER_PARAMETERS)
        missing_before = int(working[param_cols].isna().sum().sum())

        for col in param_cols:
            if working[col].isna().any():
                if col == "precipitation":
                    working[col] = working[col].fillna(0.0)
                else:
                    working[col] = working.groupby("location_name", group_keys=False)[
                        col
                    ].transform(lambda s: s.interpolate(method="linear").ffill().bfill())
                    if working[col].isna().any():
                        working[col] = working[col].fillna(working[col].median())

        missing_after = int(working[param_cols].isna().sum().sum())
        return working, {
            "records": int(len(working)),
            "rejected": rejected,
            "missing_imputed": max(0, missing_before - missing_after),
        }
