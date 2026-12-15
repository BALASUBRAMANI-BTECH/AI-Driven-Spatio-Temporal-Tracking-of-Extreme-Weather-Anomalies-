"""Validation utilities for API responses and processed weather records."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from config.settings import (
    ALL_WEATHER_PARAMETERS,
    DAILY_PARAMETERS,
    HOURLY_PARAMETERS,
    PARAMETER_BOUNDS,
)
from src.data_collection.exceptions import APIResponseValidationError

VALID_DATASET_TYPES = frozenset({"forecast", "historical", "historical_era5"})


def validate_open_meteo_response(
    payload: Any,
    expected_dataset_type: str | None = None,
) -> dict[str, Any]:
    """Validate structure and required sections of an Open-Meteo JSON response.

    Args:
        payload: Parsed JSON response object.
        expected_dataset_type: Optional dataset type check (``forecast`` or ``historical``).

    Returns:
        Validated dictionary payload.

    Raises:
        APIResponseValidationError: If required fields or time-series arrays are invalid.
    """
    if not isinstance(payload, dict):
        raise APIResponseValidationError("API response must be a JSON object.")

    if payload.get("error"):
        reason = payload.get("reason", "Unknown Open-Meteo API error")
        raise APIResponseValidationError(f"Open-Meteo returned error payload: {reason}")

    for coord_key in ("latitude", "longitude"):
        if coord_key not in payload or not isinstance(payload[coord_key], (int, float)):
            raise APIResponseValidationError(
                f"API response missing numeric '{coord_key}'."
            )

    hourly = payload.get("hourly")
    if not isinstance(hourly, dict):
        raise APIResponseValidationError("API response missing 'hourly' section.")

    hourly_times = hourly.get("time")
    if not isinstance(hourly_times, list) or not hourly_times:
        raise APIResponseValidationError("API response 'hourly.time' must be non-empty.")

    expected_len = len(hourly_times)
    for param in HOURLY_PARAMETERS:
        if param not in hourly:
            raise APIResponseValidationError(
                f"API response missing required hourly parameter '{param}'."
            )
        series = hourly[param]
        if not isinstance(series, list) or len(series) != expected_len:
            raise APIResponseValidationError(
                f"Hourly parameter '{param}' length mismatch (expected {expected_len})."
            )

    daily = payload.get("daily")
    if not isinstance(daily, dict):
        raise APIResponseValidationError("API response missing 'daily' section.")

    daily_times = daily.get("time")
    if not isinstance(daily_times, list) or not daily_times:
        raise APIResponseValidationError("API response 'daily.time' must be non-empty.")

    daily_len = len(daily_times)
    for param in DAILY_PARAMETERS:
        if param not in daily:
            raise APIResponseValidationError(
                f"API response missing required daily parameter '{param}'."
            )
        series = daily[param]
        if not isinstance(series, list) or len(series) != daily_len:
            raise APIResponseValidationError(
                f"Daily parameter '{param}' length mismatch (expected {daily_len})."
            )

    if expected_dataset_type and expected_dataset_type not in VALID_DATASET_TYPES:
        raise APIResponseValidationError(
            f"Unsupported dataset type '{expected_dataset_type}'."
        )

    return payload


def sanitize_numerical_columns(
    df: pd.DataFrame,
    bounds: dict[str, tuple[float, float]] | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Coerce weather columns to numeric and nullify physically invalid values.

    Args:
        df: Input weather DataFrame.
        bounds: Mapping of column names to ``(min_val, max_val)`` tuples.

    Returns:
        Tuple of ``(cleaned_df, out_of_range_counts)``.
    """
    active_bounds = bounds or PARAMETER_BOUNDS
    cleaned = df.copy()
    out_of_range_counts: dict[str, int] = {}

    for col in ALL_WEATHER_PARAMETERS:
        if col not in cleaned.columns:
            continue

        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
        if col in active_bounds:
            low, high = active_bounds[col]
            invalid_mask = cleaned[col].notna() & (
                (cleaned[col] < low) | (cleaned[col] > high)
            )
            invalid_count = int(invalid_mask.sum())
            if invalid_count > 0:
                cleaned.loc[invalid_mask, col] = np.nan
            out_of_range_counts[col] = invalid_count

    return cleaned, out_of_range_counts
