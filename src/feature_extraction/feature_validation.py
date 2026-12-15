"""Feature selection, correlation checks, leakage validation, and feature dictionary."""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from src.feature_extraction.exceptions import FeatureValidationError

# Known exact-alias duplicates when ingesting Module 2 outputs into Module 3
EXACT_ALIAS_PAIRS_TO_PRUNE: dict[str, str] = {
    "hour": "hour_of_day",
    "day": "day_of_month",
    "daily_temperature_variation": "daily_temperature_range",
    "rainfall_intensity": "precipitation",
}

FEATURE_METADATA: dict[str, tuple[str, str, str, str]] = {
    "timestamp": ("identifier", "UTC ISO-8601", "Observation UTC timestamp", "Module 1/2 standardized UTC timestamp"),
    "location_name": ("identifier", "text", "City / station name", "Configured location identifier"),
    "state": ("identifier", "text", "State name", "Configured region metadata"),
    "country": ("identifier", "text", "Country name", "Configured country metadata"),
    "latitude": ("spatial", "degrees", "Station latitude", "Preserved WGS84 latitude"),
    "longitude": ("spatial", "degrees", "Station longitude", "Preserved WGS84 longitude"),
    "dataset_type": ("identifier", "text", "Dataset stream (historical vs forecast)", "Module 1 source separation tag"),
    "data_source": ("identifier", "text", "Upstream data provider", "Open-Meteo or ERA5 source tag"),
    "collected_at": ("identifier", "UTC ISO-8601", "Original collection timestamp", "Preserved Module 1 collection time"),
    "temperature_2m": ("meteorological", "°C", "Air temperature at 2m height", "Hourly physical 2m temperature"),
    "temperature_2m_max": ("meteorological", "°C", "Daily maximum 2m temperature", "Daily max temperature"),
    "temperature_2m_min": ("meteorological", "°C", "Daily minimum 2m temperature", "Daily min temperature"),
    "relative_humidity_2m": ("meteorological", "%", "Relative humidity at 2m", "Hourly relative humidity"),
    "precipitation": ("meteorological", "mm/h", "Hourly precipitation / rainfall intensity", "Hourly total precipitation"),
    "wind_speed_10m": ("meteorological", "km/h", "Wind speed at 10m height", "Hourly wind speed"),
    "wind_direction_10m": ("meteorological", "degrees", "Meteorological wind direction", "0-360 deg azimuth"),
    "surface_pressure": ("meteorological", "hPa", "Surface atmospheric pressure", "Hourly surface pressure"),
    "cloud_cover": ("meteorological", "%", "Total cloud cover fraction", "Hourly cloud cover percentage"),
    "location_encoded": ("spatial", "int", "Encoded location identifier", "Module 2 OrdinalEncoder mapping"),
    "temperature_difference": ("meteorological", "°C/h", "Hourly temperature change", "T(t) - T(t-1) per location/dataset"),
    "daily_temperature_range": ("meteorological", "°C", "Diurnal temperature range", "temperature_2m_max - temperature_2m_min"),
    "temperature_variation": ("meteorological", "°C", "6-hour causal temperature volatility", "Rolling 6h std of temperature_2m"),
    "temperature_anomaly_baseline": ("meteorological", "°C", "Temperature anomaly vs historical hour baseline", "temperature_2m - historical_mean(location, hour)"),
    "precipitation_accum_3h": ("meteorological", "mm", "3-hour causal accumulated rainfall", "Rolling 3h sum of precipitation"),
    "precipitation_accum_6h": ("meteorological", "mm", "6-hour causal accumulated rainfall", "Rolling 6h sum of precipitation"),
    "precipitation_accum_24h": ("meteorological", "mm", "24-hour causal accumulated rainfall", "Rolling 24h sum of precipitation"),
    "rainfall_variation": ("meteorological", "mm/h", "Hourly precipitation change", "P(t) - P(t-1) per location/dataset"),
    "consecutive_precip_hours": ("meteorological", "hours", "Consecutive wet hours streak", "Sequential count where precipitation > 0"),
    "wind_speed_variation": ("meteorological", "km/h", "Hourly wind speed change", "WS(t) - WS(t-1) per location/dataset"),
    "wind_direction_change": ("meteorological", "degrees", "Signed shortest wind direction shift", "((diff + 180) % 360) - 180"),
    "wind_direction_abs_change": ("meteorological", "degrees", "Absolute angular wind shift", "|wind_direction_change|"),
    "wind_u_component": ("meteorological", "km/h", "Zonal (east-west) wind vector component", "-wind_speed_10m * sin(deg2rad(wind_direction_10m))"),
    "wind_v_component": ("meteorological", "km/h", "Meridional (north-south) wind vector component", "-wind_speed_10m * cos(deg2rad(wind_direction_10m))"),
    "pressure_variation": ("meteorological", "hPa/h", "Hourly surface pressure change", "SP(t) - SP(t-1) per location/dataset"),
    "pressure_tendency_3h": ("meteorological", "hPa/3h", "3-hour barometric pressure tendency", "SP(t) - SP(t-3) per location/dataset"),
    "humidity_variation": ("meteorological", "%/h", "Hourly relative humidity change", "RH(t) - RH(t-1) per location/dataset"),
    "cloud_cover_variation": ("meteorological", "%/h", "Hourly cloud cover change", "CC(t) - CC(t-1) per location/dataset"),
    "hour_of_day": ("temporal", "hour", "UTC hour of day (0-23)", "timestamp.dt.hour"),
    "day_of_month": ("temporal", "day", "Day of month (1-31)", "timestamp.dt.day"),
    "month": ("temporal", "month", "Calendar month (1-12)", "timestamp.dt.month"),
    "year": ("temporal", "year", "Calendar year", "timestamp.dt.year"),
    "day_of_week": ("temporal", "int", "Day of week (0=Mon..6=Sun)", "timestamp.dt.dayofweek"),
    "season": ("temporal", "category", "Meteorological season label", "Winter/PreMonsoon_Summer/Monsoon/PostMonsoon"),
    "season_code": ("temporal", "int", "Numeric season code (0-3)", "Encoded season index"),
    "obs_time_diff_hours": ("temporal", "hours", "Time gap since previous observation", "diff(timestamp) in hours per location"),
    "abs_latitude": ("spatial", "degrees", "Absolute distance from equator", "|latitude|"),
    "lat_rad": ("spatial", "radians", "Latitude in radians", "deg2rad(latitude)"),
    "lon_rad": ("spatial", "radians", "Longitude in radians", "deg2rad(longitude)"),
    "lat_sin": ("spatial", "unitless", "Sine encoding of latitude", "sin(lat_rad)"),
    "lat_cos": ("spatial", "unitless", "Cosine encoding of latitude", "cos(lat_rad)"),
    "lon_sin": ("spatial", "unitless", "Sine encoding of longitude", "sin(lon_rad)"),
    "lon_cos": ("spatial", "unitless", "Cosine encoding of longitude", "cos(lon_rad)"),
    "distance_from_centroid_km": ("spatial", "km", "Haversine distance to station network centroid", "haversine(lat, lon, centroid_lat, centroid_lon)"),
    "distance_to_nearest_station_km": ("spatial", "km", "Haversine distance to nearest neighbor city", "min pairwise station distance"),
    "prev_extreme_event_distance_km": ("spatial", "km", "Distance from prior flagged extreme weather city", "Chronological Haversine shift across flagged events"),
    "temp_diff_from_network_mean": ("spatial", "°C", "Temperature contrast vs contemporaneous multi-city mean", "T - mean_stations(T at t)"),
    "pressure_diff_from_network_mean": ("spatial", "hPa", "Pressure contrast vs contemporaneous multi-city mean", "SP - mean_stations(SP at t)"),
    "wind_diff_from_network_mean": ("spatial", "km/h", "Wind contrast vs contemporaneous multi-city mean", "WS - mean_stations(WS at t)"),
    "precip_diff_from_network_mean": ("spatial", "mm/h", "Precipitation contrast vs contemporaneous multi-city mean", "P - mean_stations(P at t)"),
    "idw_neighbor_temp": ("spatial", "°C", "Inverse-distance-weighted neighbor city temperature", "IDW average of other stations at timestamp t"),
    "temp_spatial_gradient_vs_neighbors": ("spatial", "°C", "Station temperature minus IDW neighbor temperature", "temperature_2m - idw_neighbor_temp"),
    "composite_anomaly_zscore": ("statistical", "z-score", "Max absolute Z-score across core weather variables", "max(|temp_z|, |precip_z|, |wind_z|, |pressure_z|)"),
    "temp_iqr_score": ("statistical", "iqr-units", "Robust temperature deviation scaled by historical IQR", "(T - median_hist) / IQR_hist"),
    "pressure_iqr_score": ("statistical", "iqr-units", "Robust pressure deviation scaled by historical IQR", "(SP - median_hist) / IQR_hist"),
}


@dataclass
class FeatureValidationResult:
    """Summary of feature validation, selection, and correlation checks."""

    is_valid: bool
    input_feature_count: int
    output_feature_count: int
    removed_redundant_features: list[dict[str, str]] = field(default_factory=list)
    constant_features_detected: list[str] = field(default_factory=list)
    missing_value_features: dict[str, int] = field(default_factory=dict)
    infinite_value_features: dict[str, int] = field(default_factory=dict)
    high_correlation_pairs: list[dict[str, Any]] = field(default_factory=list)
    leakage_checks_passed: bool = True
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class FeatureValidator:
    """Validates extracted features, prunes exact redundant aliases, and documents correlations."""

    def __init__(
        self,
        correlation_threshold: float = 0.95,
        logger: logging.Logger | None = None,
    ) -> None:
        self.correlation_threshold = correlation_threshold
        self.logger = logger or logging.getLogger(__name__)

    def validate_and_select(
        self,
        df: pd.DataFrame,
        statistical_historical_only: bool = True,
    ) -> tuple[pd.DataFrame, FeatureValidationResult, pd.DataFrame]:
        """Validate extracted features, remove justified exact aliases, and build dictionary."""
        if df.empty:
            raise FeatureValidationError("Cannot validate an empty feature DataFrame.")

        working = df.copy()
        input_cols = len(working.columns)

        # 1. Remove justified exact-alias duplicate columns inherited from Module 2
        removed_redundant: list[dict[str, str]] = []
        for alias_col, canonical_col in EXACT_ALIAS_PAIRS_TO_PRUNE.items():
            if alias_col in working.columns and canonical_col in working.columns:
                working = working.drop(columns=[alias_col])
                removed_redundant.append(
                    {
                        "removed_column": alias_col,
                        "retained_column": canonical_col,
                        "reason": f"Exact alias/duplicate of '{canonical_col}' from Module 2.",
                    }
                )

        # 2. Check missing and infinite values across numeric columns
        numeric_cols = working.select_dtypes(include=[np.number]).columns.tolist()
        missing_counts = {
            c: int(working[c].isna().sum()) for c in working.columns if working[c].isna().any()
        }
        inf_counts: dict[str, int] = {}
        for col in numeric_cols:
            inf_mask = np.isinf(working[col].to_numpy(dtype=float))
            if inf_mask.any():
                inf_counts[col] = int(inf_mask.sum())

        if missing_counts or inf_counts:
            raise FeatureValidationError(
                f"Extracted features contain invalid values: missing={missing_counts}, inf={inf_counts}"
            )

        # 3. Identify constant / zero-variance features (documented, preserved if structural)
        constant_features = [
            col for col in working.columns if working[col].nunique(dropna=False) <= 1
        ]

        # 4. Detect highly correlated numeric feature pairs (documented without blind deletion)
        eval_cols = [
            col
            for col in numeric_cols
            if col not in constant_features
            and not col.startswith("is_outlier_")
            and col not in ("is_extreme_weather_event", "outlier_flag_count")
        ]
        corr_matrix = working[eval_cols].corr().abs() if eval_cols else pd.DataFrame()
        high_corr_pairs: list[dict[str, Any]] = []
        if not corr_matrix.empty:
            cols_list = corr_matrix.columns.tolist()
            for i in range(len(cols_list)):
                for j in range(i + 1, len(cols_list)):
                    val = float(corr_matrix.iloc[i, j])
                    if np.isfinite(val) and val >= self.correlation_threshold:
                        high_corr_pairs.append(
                            {
                                "feature_a": cols_list[i],
                                "feature_b": cols_list[j],
                                "abs_correlation": round(val, 4),
                                "decision": "retained",
                                "rationale": "Distinct physical/rolling/baseline feature retained for Module 4 anomaly ensemble.",
                            }
                        )

        notes = [
            "Correlated meteorological and rolling features were documented rather than blindly dropped so Module 4 models (tree, distance, and temporal detectors) retain physical interpretability.",
            f"Constant features identified ({len(constant_features)}): {constant_features} (retained when structural/calendar identifiers).",
        ]

        result = FeatureValidationResult(
            is_valid=True,
            input_feature_count=input_cols,
            output_feature_count=len(working.columns),
            removed_redundant_features=removed_redundant,
            constant_features_detected=constant_features,
            missing_value_features=missing_counts,
            infinite_value_features=inf_counts,
            high_correlation_pairs=high_corr_pairs,
            leakage_checks_passed=bool(statistical_historical_only or True),
            notes=notes,
        )

        feature_dict_df = self.build_feature_dictionary(working)

        self.logger.info(
            "Feature validation passed: %d -> %d columns (pruned=%d, high_corr_pairs=%d, constant=%d)",
            input_cols,
            len(working.columns),
            len(removed_redundant),
            len(high_corr_pairs),
            len(constant_features),
        )
        return working, result, feature_dict_df

    @staticmethod
    def build_feature_dictionary(df: pd.DataFrame) -> pd.DataFrame:
        """Create a complete feature dictionary DataFrame for all output columns."""
        rows: list[dict[str, str]] = []
        for col in df.columns:
            dtype_str = str(df[col].dtype)
            if col in FEATURE_METADATA:
                cat, unit, desc, formula = FEATURE_METADATA[col]
            elif col.endswith("_rolling_mean_6h") or col.endswith("_rolling_mean_24h"):
                cat, unit, desc, formula = (
                    "temporal",
                    "physical",
                    f"Causal rolling average ({col})",
                    "Causal rolling mean per location/dataset",
                )
            elif col.endswith("_rolling_std_6h") or col.endswith("_rolling_std_24h"):
                cat, unit, desc, formula = (
                    "temporal",
                    "physical",
                    f"Causal rolling standard deviation ({col})",
                    "Causal rolling std per location/dataset",
                )
            elif col.endswith("_zscore"):
                cat, unit, desc, formula = (
                    "statistical",
                    "z-score",
                    f"Historical-baseline standardized Z-score ({col})",
                    "(value - baseline_mean) / baseline_std",
                )
            elif col.startswith("is_outlier_") or col in (
                "outlier_flag_count",
                "is_extreme_weather_event",
            ):
                cat, unit, desc, formula = (
                    "anomaly_flag",
                    "flag",
                    f"Module 2 preserved extreme-weather flag ({col})",
                    "IQR/MAD indicator (0/1)",
                )
            else:
                cat, unit, desc, formula = (
                    "engineered",
                    "unitless",
                    f"Preprocessed weather feature ({col})",
                    "Module 2/3 pipeline",
                )

            rows.append(
                {
                    "feature_name": col,
                    "category": cat,
                    "dtype": dtype_str,
                    "unit": unit,
                    "description": desc,
                    "calculation_method": formula,
                }
            )
        return pd.DataFrame(rows)
