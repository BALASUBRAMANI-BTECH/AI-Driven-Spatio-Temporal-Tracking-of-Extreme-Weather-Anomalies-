"""Incoming weather dataset schema, coordinate, and measurement validation."""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from config.settings import ALL_WEATHER_PARAMETERS, PARAMETER_BOUNDS
from src.data_preprocessing.exceptions import DataValidationError

REQUIRED_BASE_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "location_name",
    "latitude",
    "longitude",
)


@dataclass
class ValidationResult:
    """Structured outcome of validating a raw weather DataFrame."""

    is_valid: bool
    total_records: int
    missing_columns: list[str] = field(default_factory=list)
    missing_values_by_column: dict[str, int] = field(default_factory=dict)
    invalid_timestamp_count: int = 0
    invalid_coordinate_count: int = 0
    invalid_measurement_counts: dict[str, int] = field(default_factory=dict)
    duplicate_record_count: int = 0
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize validation findings into a plain dictionary."""
        return asdict(self)


class WeatherDataValidator:
    """Validates incoming Module 1 weather DataFrames prior to cleaning."""

    def __init__(self, logger: logging.Logger | None = None) -> None:
        self.logger = logger or logging.getLogger(__name__)

    def validate(
        self,
        df: pd.DataFrame,
        raise_on_schema_error: bool = True,
    ) -> ValidationResult:
        """Inspect structure, coordinates, timestamps, duplicates, and value bounds."""
        if not isinstance(df, pd.DataFrame) or df.empty:
            if raise_on_schema_error:
                raise DataValidationError("Input weather dataset is empty.")
            return ValidationResult(is_valid=False, total_records=0)

        present_weather_cols = [c for c in ALL_WEATHER_PARAMETERS if c in df.columns]
        missing_required = [c for c in REQUIRED_BASE_COLUMNS if c not in df.columns]
        if not present_weather_cols:
            missing_required.append("weather_parameters")

        if missing_required and raise_on_schema_error:
            raise DataValidationError(
                f"Dataset missing required columns: {missing_required}"
            )

        result = ValidationResult(
            is_valid=len(missing_required) == 0,
            total_records=len(df),
            missing_columns=missing_required,
        )

        # Missing counts per existing relevant column
        tracked_cols = [
            c
            for c in (*REQUIRED_BASE_COLUMNS, *ALL_WEATHER_PARAMETERS)
            if c in df.columns
        ]
        result.missing_values_by_column = {
            col: int(df[col].isna().sum()) for col in tracked_cols
        }

        # Timestamp parseability
        if "timestamp" in df.columns:
            parsed_ts = pd.to_datetime(
                df["timestamp"], utc=True, format="mixed", errors="coerce"
            )
            result.invalid_timestamp_count = int(parsed_ts.isna().sum())

        # Latitude / longitude validity
        if "latitude" in df.columns and "longitude" in df.columns:
            lat = pd.to_numeric(df["latitude"], errors="coerce")
            lon = pd.to_numeric(df["longitude"], errors="coerce")
            invalid_coords = (
                lat.isna()
                | lon.isna()
                | (lat < -90.0)
                | (lat > 90.0)
                | (lon < -180.0)
                | (lon > 180.0)
            )
            result.invalid_coordinate_count = int(invalid_coords.sum())

        # Weather parameter physical sanity checks
        for col in present_weather_cols:
            numeric_series = pd.to_numeric(df[col], errors="coerce")
            non_null_raw = df[col].notna()
            non_numeric = int((non_null_raw & numeric_series.isna()).sum())
            inf_count = int(np.isinf(numeric_series.fillna(0.0)).sum())

            out_of_bounds = 0
            if col in PARAMETER_BOUNDS:
                low, high = PARAMETER_BOUNDS[col]
                out_of_bounds = int(
                    (
                        numeric_series.notna()
                        & np.isfinite(numeric_series)
                        & ((numeric_series < low) | (numeric_series > high))
                    ).sum()
                )
            result.invalid_measurement_counts[col] = (
                non_numeric + inf_count + out_of_bounds
            )

        # Duplicate detection across (location_name, timestamp, dataset_type)
        if "location_name" in df.columns and "timestamp" in df.columns:
            subset_cols = ["location_name", "timestamp"]
            if "dataset_type" in df.columns:
                subset_cols.append("dataset_type")
            temp_df = df[subset_cols].copy()
            temp_df["timestamp"] = pd.to_datetime(
                temp_df["timestamp"], utc=True, format="mixed", errors="coerce"
            )
            result.duplicate_record_count = int(
                temp_df.dropna(subset=["timestamp"]).duplicated(subset=subset_cols).sum()
            )

        if result.invalid_timestamp_count > 0:
            result.warnings.append(
                f"Detected {result.invalid_timestamp_count} invalid/unparseable timestamp(s)."
            )
        if result.invalid_coordinate_count > 0:
            result.warnings.append(
                f"Detected {result.invalid_coordinate_count} invalid coordinate row(s)."
            )
        if result.duplicate_record_count > 0:
            result.warnings.append(
                f"Detected {result.duplicate_record_count} duplicate weather record(s)."
            )

        self.logger.info(
            "Validation finished: rows=%d, invalid_ts=%d, invalid_coords=%d, duplicates=%d",
            result.total_records,
            result.invalid_timestamp_count,
            result.invalid_coordinate_count,
            result.duplicate_record_count,
        )
        return result
