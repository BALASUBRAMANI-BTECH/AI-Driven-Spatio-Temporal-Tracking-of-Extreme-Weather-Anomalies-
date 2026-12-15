"""Weather data cleaning, imputation, deduplication, and outlier preservation."""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from config.settings import ALL_WEATHER_PARAMETERS, PARAMETER_BOUNDS
from src.data_preprocessing.exceptions import DataCleaningError

CONTINUOUS_WEATHER_COLS: tuple[str, ...] = (
    "temperature_2m",
    "temperature_2m_max",
    "temperature_2m_min",
    "relative_humidity_2m",
    "wind_speed_10m",
    "wind_direction_10m",
    "surface_pressure",
    "cloud_cover",
)

OUTLIER_COLUMN_MAP: dict[str, str] = {
    "temperature_2m": "is_outlier_temperature",
    "precipitation": "is_outlier_precipitation",
    "wind_speed_10m": "is_outlier_wind_speed",
    "surface_pressure": "is_outlier_surface_pressure",
    "relative_humidity_2m": "is_outlier_humidity",
}


@dataclass
class CleaningSummary:
    """Detailed audit report of cleaning operations and outlier preservation."""

    total_input_records: int = 0
    records_processed: int = 0
    records_rejected: int = 0
    rejection_reasons: dict[str, int] = field(default_factory=dict)
    missing_values_before: dict[str, int] = field(default_factory=dict)
    total_missing_before: int = 0
    missing_values_after: dict[str, int] = field(default_factory=dict)
    total_missing_after: int = 0
    missing_values_imputed: int = 0
    invalid_measurements_nullified: dict[str, int] = field(default_factory=dict)
    duplicate_records_removed: int = 0
    outlier_counts_by_parameter: dict[str, int] = field(default_factory=dict)
    total_outlier_flags: int = 0
    extreme_weather_records: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Convert summary metrics to a JSON-serializable dictionary."""
        return asdict(self)


class WeatherDataCleaner:
    """Cleans raw weather records while preserving and flagging extreme weather events."""

    def __init__(self, logger: logging.Logger | None = None) -> None:
        self.logger = logger or logging.getLogger(__name__)

    def clean(self, df: pd.DataFrame) -> tuple[pd.DataFrame, CleaningSummary]:
        """Execute full cleaning, imputation, deduplication, and outlier flagging.

        Genuine extreme weather values are NEVER deleted; they are retained intact
        and flagged with per-variable outlier indicators plus ``is_extreme_weather_event``.
        """
        if df.empty:
            raise DataCleaningError("Cannot clean an empty weather DataFrame.")

        working = df.copy()
        summary = CleaningSummary(total_input_records=len(working))
        rejection_reasons: dict[str, int] = {
            "missing_location_name": 0,
            "invalid_timestamp": 0,
            "invalid_coordinates": 0,
            "all_weather_missing": 0,
            "duplicate_record": 0,
        }

        # Ensure optional metadata columns exist
        if "dataset_type" not in working.columns:
            working["dataset_type"] = "unknown"
        if "data_source" not in working.columns:
            working["data_source"] = "unknown"
        if "state" not in working.columns:
            working["state"] = ""
        if "country" not in working.columns:
            working["country"] = "India"
        if "collected_at" not in working.columns:
            working["collected_at"] = pd.Timestamp.now(tz="UTC")

        # 1. Standardize location_name and reject missing locations
        working["location_name"] = (
            working["location_name"].astype(str).str.strip().replace({"": np.nan, "nan": np.nan, "None": np.nan})
        )
        missing_loc_mask = working["location_name"].isna()
        rejection_reasons["missing_location_name"] = int(missing_loc_mask.sum())
        working = working.loc[~missing_loc_mask].copy()

        # 2. Standardize inconsistent timestamps to UTC
        working["timestamp"] = pd.to_datetime(
            working["timestamp"], utc=True, format="mixed", errors="coerce"
        )
        invalid_ts_mask = working["timestamp"].isna()
        rejection_reasons["invalid_timestamp"] = int(invalid_ts_mask.sum())
        working = working.loc[~invalid_ts_mask].copy()

        working["collected_at"] = pd.to_datetime(
            working["collected_at"], utc=True, format="mixed", errors="coerce"
        ).fillna(pd.Timestamp.now(tz="UTC"))

        # 3. Validate latitude and longitude
        working["latitude"] = pd.to_numeric(working["latitude"], errors="coerce")
        working["longitude"] = pd.to_numeric(working["longitude"], errors="coerce")
        invalid_coord_mask = (
            working["latitude"].isna()
            | working["longitude"].isna()
            | (working["latitude"] < -90.0)
            | (working["latitude"] > 90.0)
            | (working["longitude"] < -180.0)
            | (working["longitude"] > 180.0)
        )
        rejection_reasons["invalid_coordinates"] = int(invalid_coord_mask.sum())
        working = working.loc[~invalid_coord_mask].copy()

        if working.empty:
            raise DataCleaningError(
                "All records were rejected during location/timestamp/coordinate validation."
            )

        # Ensure all 9 weather parameter columns exist
        for param in ALL_WEATHER_PARAMETERS:
            if param not in working.columns:
                working[param] = np.nan

        # Record missing values BEFORE invalid-measurement sanitization/imputation
        weather_cols = list(ALL_WEATHER_PARAMETERS)
        summary.missing_values_before = {
            col: int(working[col].isna().sum()) for col in weather_cols
        }
        summary.total_missing_before = sum(summary.missing_values_before.values())

        # 4. Check and nullify invalid / physically impossible weather measurements
        working, invalid_counts = self._sanitize_invalid_measurements(working)
        summary.invalid_measurements_nullified = invalid_counts

        # Reject rows where ALL weather parameters are missing/invalid
        all_missing_mask = working[weather_cols].isna().all(axis=1)
        rejection_reasons["all_weather_missing"] = int(all_missing_mask.sum())
        working = working.loc[~all_missing_mask].copy()

        # 5. Sort and remove duplicate records (keep latest collected_at)
        working = working.sort_values(
            by=["location_name", "dataset_type", "timestamp", "collected_at"]
        ).reset_index(drop=True)
        before_dedup = len(working)
        working = working.drop_duplicates(
            subset=["location_name", "timestamp", "dataset_type"],
            keep="last",
        ).reset_index(drop=True)
        dups_removed = before_dedup - len(working)
        rejection_reasons["duplicate_record"] = dups_removed
        summary.duplicate_records_removed = dups_removed

        # 6. Impute missing numerical values cleanly per location & dataset_type
        working = self._impute_missing_values(working)

        summary.missing_values_after = {
            col: int(working[col].isna().sum()) for col in weather_cols
        }
        summary.total_missing_after = sum(summary.missing_values_after.values())
        summary.missing_values_imputed = max(
            0,
            (summary.total_missing_before + sum(invalid_counts.values()))
            - summary.total_missing_after,
        )

        # 7. Flag (but preserve!) genuine extreme weather outliers
        working, outlier_counts = self._flag_extreme_outliers(working)
        summary.outlier_counts_by_parameter = outlier_counts
        summary.total_outlier_flags = sum(outlier_counts.values())
        summary.extreme_weather_records = int(working["is_extreme_weather_event"].sum())

        # Finalize column ordering & clean metadata strings
        working["state"] = working["state"].fillna("").astype(str)
        working["country"] = working["country"].fillna("India").astype(str)
        working["dataset_type"] = working["dataset_type"].astype(str)
        working["data_source"] = working["data_source"].astype(str)

        if "_source_file" in working.columns:
            working = working.drop(columns=["_source_file"])

        working = working.sort_values(
            by=["dataset_type", "location_name", "timestamp"]
        ).reset_index(drop=True)

        summary.rejection_reasons = rejection_reasons
        summary.records_processed = len(working)
        summary.records_rejected = sum(rejection_reasons.values())

        self.logger.info(
            "Cleaning complete: input=%d, processed=%d, rejected=%d, "
            "missing_imputed=%d, extreme_events_flagged=%d",
            summary.total_input_records,
            summary.records_processed,
            summary.records_rejected,
            summary.missing_values_imputed,
            summary.extreme_weather_records,
        )
        return working, summary

    @staticmethod
    def _sanitize_invalid_measurements(
        df: pd.DataFrame,
    ) -> tuple[pd.DataFrame, dict[str, int]]:
        """Coerce numerics, strip +/-inf, and nullify physically impossible readings."""
        working = df.copy()
        invalid_counts: dict[str, int] = {}

        for col in ALL_WEATHER_PARAMETERS:
            raw_non_null = working[col].notna()
            numeric = pd.to_numeric(working[col], errors="coerce")
            inf_mask = numeric.notna() & ~np.isfinite(numeric)
            non_numeric_mask = raw_non_null & numeric.isna()

            numeric = numeric.mask(inf_mask, np.nan)
            bounds_mask = pd.Series(False, index=working.index)
            if col in PARAMETER_BOUNDS:
                low, high = PARAMETER_BOUNDS[col]
                bounds_mask = numeric.notna() & ((numeric < low) | (numeric > high))
                numeric = numeric.mask(bounds_mask, np.nan)

            working[col] = numeric
            invalid_counts[col] = int(
                (non_numeric_mask | inf_mask | bounds_mask).sum()
            )

        # Cross-variable sanity: daily min cannot exceed daily max
        inconsistent_minmax = (
            working["temperature_2m_min"].notna()
            & working["temperature_2m_max"].notna()
            & (working["temperature_2m_min"] > working["temperature_2m_max"])
        )
        if inconsistent_minmax.any():
            count = int(inconsistent_minmax.sum())
            working.loc[inconsistent_minmax, ["temperature_2m_min", "temperature_2m_max"]] = np.nan
            invalid_counts["temperature_2m_min"] += count
            invalid_counts["temperature_2m_max"] += count

        return working, invalid_counts

    @staticmethod
    def _impute_missing_values(df: pd.DataFrame) -> pd.DataFrame:
        """Impute missing numerical values without cross-location leakage."""
        working = df.copy()

        # Derive missing daily min/max from available hourly temperature_2m per city/day
        if working["temperature_2m_max"].isna().any() or working["temperature_2m_min"].isna().any():
            date_key = working["timestamp"].dt.strftime("%Y-%m-%d")
            grp = ["location_name", "dataset_type", date_key]
            working["temperature_2m_max"] = working["temperature_2m_max"].fillna(
                working.groupby(grp)["temperature_2m"].transform("max")
            )
            working["temperature_2m_min"] = working["temperature_2m_min"].fillna(
                working.groupby(grp)["temperature_2m"].transform("min")
            )

        # Interpolate continuous measurements within each (location_name, dataset_type)
        for col in CONTINUOUS_WEATHER_COLS:
            if working[col].isna().any():
                working[col] = working.groupby(
                    ["location_name", "dataset_type"], group_keys=False
                )[col].transform(
                    lambda s: s.interpolate(method="linear").ffill().bfill()
                )
            if working[col].isna().any():
                # Fallback to location median then global median
                working[col] = working[col].fillna(
                    working.groupby("location_name")[col].transform("median")
                )
                working[col] = working[col].fillna(working[col].median())

        # Precipitation missing values default to 0.0 mm
        if working["precipitation"].isna().any():
            working["precipitation"] = working["precipitation"].fillna(0.0)

        return working

    @staticmethod
    def _flag_extreme_outliers(
        df: pd.DataFrame,
    ) -> tuple[pd.DataFrame, dict[str, int]]:
        """Detect statistical outliers per location while preserving all values."""
        working = df.copy()
        outlier_counts: dict[str, int] = {}

        for param, flag_col in OUTLIER_COLUMN_MAP.items():
            flags = pd.Series(False, index=working.index)

            for _, grp in working.groupby("location_name"):
                series = grp[param].astype(float)
                if param == "precipitation":
                    # Only compare non-zero rainfall hours so dry hours don't distort IQR
                    wet = series[series > 0.0]
                    if len(wet) >= 4:
                        q1, q3 = wet.quantile(0.25), wet.quantile(0.75)
                        iqr = q3 - q1
                        threshold = max(10.0, q3 + 1.5 * iqr)
                    else:
                        threshold = 10.0
                    grp_flags = series >= threshold
                else:
                    q1, q3 = series.quantile(0.25), series.quantile(0.75)
                    iqr = q3 - q1
                    if iqr > 0:
                        lower = q1 - 1.5 * iqr
                        upper = q3 + 1.5 * iqr
                        grp_flags = (series < lower) | (series > upper)
                    else:
                        median = series.median()
                        mad = np.median(np.abs(series - median))
                        if mad > 0:
                            z_mad = 0.6745 * np.abs(series - median) / mad
                            grp_flags = z_mad > 3.5
                        else:
                            grp_flags = pd.Series(False, index=grp.index)

                flags.loc[grp.index] = grp_flags

            working[flag_col] = flags.astype(bool)
            outlier_counts[param] = int(flags.sum())

        flag_cols = list(OUTLIER_COLUMN_MAP.values())
        working["outlier_flag_count"] = working[flag_cols].sum(axis=1).astype(int)
        working["is_extreme_weather_event"] = working["outlier_flag_count"] > 0
        return working, outlier_counts
