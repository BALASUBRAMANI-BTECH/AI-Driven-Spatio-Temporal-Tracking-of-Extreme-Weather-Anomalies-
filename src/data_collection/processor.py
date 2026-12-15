"""Data processing, cleaning, validation, and standardization for Module 1."""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from config.locations import Location
from config.settings import ALL_WEATHER_PARAMETERS, DAILY_PARAMETERS, HOURLY_PARAMETERS
from src.data_collection.exceptions import DataProcessingError
from src.data_collection.validators import sanitize_numerical_columns

CANONICAL_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "location_name",
    "state",
    "country",
    "latitude",
    "longitude",
    "dataset_type",
    "data_source",
    "collected_at",
    *ALL_WEATHER_PARAMETERS,
)

CONTINUOUS_PARAMETERS: tuple[str, ...] = (
    "temperature_2m",
    "temperature_2m_max",
    "temperature_2m_min",
    "relative_humidity_2m",
    "wind_speed_10m",
    "wind_direction_10m",
    "surface_pressure",
    "cloud_cover",
)


@dataclass
class ProcessingStats:
    """Audit metrics produced during weather dataset processing."""

    dataset_type: str
    raw_records: int = 0
    processed_records: int = 0
    locations_count: int = 0
    duplicates_removed: int = 0
    missing_values_detected: int = 0
    missing_values_handled: int = 0
    out_of_range_nullified: dict[str, int] = field(default_factory=dict)
    remaining_nulls: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Return dictionary representation for logging and status reporting."""
        return asdict(self)


class WeatherDataProcessor:
    """Transforms raw Open-Meteo or ERA5 data into validated Pandas DataFrames."""

    def __init__(self, logger: logging.Logger | None = None) -> None:
        self.logger = logger or logging.getLogger(__name__)

    def responses_to_dataframe(
        self,
        raw_payloads: list[dict[str, Any]],
        dataset_type: str,
    ) -> tuple[pd.DataFrame, ProcessingStats]:
        """Convert a list of raw Open-Meteo payloads into one cleaned DataFrame.

        Args:
            raw_payloads: List of raw JSON dictionaries from ``OpenMeteoClient``.
            dataset_type: Expected dataset category (``forecast`` or ``historical``).

        Returns:
            Tuple of ``(processed_dataframe, processing_stats)``.
        """
        if not raw_payloads:
            raise DataProcessingError(
                f"No raw payloads provided for dataset_type='{dataset_type}'."
            )

        location_frames: list[pd.DataFrame] = []
        for payload in raw_payloads:
            meta = payload.get("_collection_metadata", {})
            loc_meta = meta.get("location", {})
            payload_type = meta.get("dataset_type", dataset_type)
            if payload_type != dataset_type:
                raise DataProcessingError(
                    f"Dataset mixing prevented: expected '{dataset_type}', got '{payload_type}'."
                )

            loc_name = str(loc_meta.get("name") or "Unknown")
            latitude = float(loc_meta.get("latitude", payload["latitude"]))
            longitude = float(loc_meta.get("longitude", payload["longitude"]))
            state = str(loc_meta.get("state", ""))
            country = str(loc_meta.get("country", "India"))
            collected_at = str(
                meta.get("collected_at") or datetime.now(timezone.utc).isoformat()
            )
            data_source = str(meta.get("source") or f"open-meteo-{dataset_type}")

            hourly = payload["hourly"]
            hourly_df = pd.DataFrame({"timestamp": hourly["time"]})
            for param in HOURLY_PARAMETERS:
                hourly_df[param] = hourly[param]

            hourly_df["timestamp"] = pd.to_datetime(
                hourly_df["timestamp"], utc=True, errors="coerce"
            )
            hourly_df["_date"] = hourly_df["timestamp"].dt.strftime("%Y-%m-%d")

            daily = payload["daily"]
            daily_df = pd.DataFrame({"_date": daily["time"]})
            for param in DAILY_PARAMETERS:
                daily_df[param] = daily[param]

            merged = hourly_df.merge(daily_df, on="_date", how="left").drop(
                columns=["_date"]
            )
            merged["location_name"] = loc_name
            merged["state"] = state
            merged["country"] = country
            merged["latitude"] = latitude
            merged["longitude"] = longitude
            merged["dataset_type"] = dataset_type
            merged["data_source"] = data_source
            merged["collected_at"] = collected_at

            location_frames.append(merged)

        combined_raw = pd.concat(location_frames, ignore_index=True)
        return self.process_dataframe(combined_raw, dataset_type=dataset_type)

    def process_dataframe(
        self,
        df: pd.DataFrame,
        dataset_type: str,
    ) -> tuple[pd.DataFrame, ProcessingStats]:
        """Validate, clean, deduplicate, and impute missing values in a DataFrame."""
        if df.empty:
            raise DataProcessingError("Cannot process an empty weather DataFrame.")

        stats = ProcessingStats(dataset_type=dataset_type, raw_records=len(df))
        working = df.copy()

        # Standardize timestamps and collection timestamps in UTC
        working["timestamp"] = pd.to_datetime(
            working["timestamp"], utc=True, errors="coerce"
        )
        working["collected_at"] = pd.to_datetime(
            working["collected_at"], utc=True, errors="coerce"
        )
        working["collected_at"] = working["collected_at"].fillna(
            pd.Timestamp.now(tz="UTC")
        )

        # Drop records with unparseable timestamps or missing coordinates
        working["latitude"] = pd.to_numeric(working["latitude"], errors="coerce")
        working["longitude"] = pd.to_numeric(working["longitude"], errors="coerce")
        working = working.dropna(
            subset=["timestamp", "location_name", "latitude", "longitude"]
        ).copy()

        # Sort before deduplication so keep="last" retains the newest record
        working = working.sort_values(
            by=["location_name", "timestamp", "collected_at"]
        ).reset_index(drop=True)

        before_dedup = len(working)
        working = working.drop_duplicates(
            subset=["location_name", "timestamp", "dataset_type"],
            keep="last",
        ).reset_index(drop=True)
        stats.duplicates_removed = before_dedup - len(working)

        # Ensure all 9 weather parameter columns exist
        for param in ALL_WEATHER_PARAMETERS:
            if param not in working.columns:
                working[param] = np.nan

        # Coerce numerical columns and nullify physically invalid readings
        working, out_of_range = sanitize_numerical_columns(working)
        stats.out_of_range_nullified = out_of_range

        param_cols = list(ALL_WEATHER_PARAMETERS)
        missing_before = int(working[param_cols].isna().sum().sum())
        stats.missing_values_detected = missing_before

        if missing_before > 0:
            working = self._handle_missing_values(working)

        missing_after = int(working[param_cols].isna().sum().sum())
        stats.remaining_nulls = missing_after
        stats.missing_values_handled = missing_before - missing_after

        # Enforce canonical column order and clean rounding
        for col in ("state", "country"):
            if col not in working.columns:
                working[col] = ""
            working[col] = working[col].fillna("").astype(str)

        working = working.loc[:, list(CANONICAL_COLUMNS)].sort_values(
            by=["location_name", "timestamp"]
        ).reset_index(drop=True)

        stats.processed_records = len(working)
        stats.locations_count = int(working["location_name"].nunique())

        self.logger.info(
            "Processed %s dataset: %d records across %d locations "
            "(duplicates_removed=%d, missing_handled=%d/%d, remaining_nulls=%d)",
            dataset_type,
            stats.processed_records,
            stats.locations_count,
            stats.duplicates_removed,
            stats.missing_values_handled,
            stats.missing_values_detected,
            stats.remaining_nulls,
        )
        return working, stats

    def _handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Impute missing weather values cleanly per geographical location."""
        working = df.copy()

        # Derive missing daily max/min temperatures from available hourly temperature_2m first
        if working["temperature_2m_max"].isna().any() or working["temperature_2m_min"].isna().any():
            date_key = working["timestamp"].dt.strftime("%Y-%m-%d")
            daily_max_fallback = working.groupby(["location_name", date_key])[
                "temperature_2m"
            ].transform("max")
            daily_min_fallback = working.groupby(["location_name", date_key])[
                "temperature_2m"
            ].transform("min")
            working["temperature_2m_max"] = working["temperature_2m_max"].fillna(
                daily_max_fallback
            )
            working["temperature_2m_min"] = working["temperature_2m_min"].fillna(
                daily_min_fallback
            )

        # Interpolate continuous variables inside each location group, then edge-fill
        for col in CONTINUOUS_PARAMETERS:
            if col in working.columns and working[col].isna().any():
                working[col] = working.groupby("location_name", group_keys=False)[
                    col
                ].transform(
                    lambda series: series.interpolate(method="linear").ffill().bfill()
                )

        # Precipitation missing values default to 0.0 mm rather than artificial interpolation
        if "precipitation" in working.columns and working["precipitation"].isna().any():
            working["precipitation"] = working["precipitation"].fillna(0.0)

        return working


def build_locations_dataframe(locations: list[Location]) -> pd.DataFrame:
    """Create a structured DataFrame from configured Location objects."""
    return pd.DataFrame([loc.to_dict() for loc in locations])
