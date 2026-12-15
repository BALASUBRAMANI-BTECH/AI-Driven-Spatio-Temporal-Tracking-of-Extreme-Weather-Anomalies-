"""Feature scaling, location encoding, and leakage-free artifact persistence."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, OrdinalEncoder, StandardScaler

from config.settings import PARAMETER_UNITS
from src.data_preprocessing.exceptions import TransformationError

STANDARD_SCALED_FEATURES: tuple[str, ...] = (
    "temperature_2m",
    "temperature_2m_max",
    "temperature_2m_min",
    "surface_pressure",
    "temperature_difference",
    "daily_temperature_variation",
    "wind_speed_variation",
    "humidity_variation",
    "pressure_variation",
)

MINMAX_SCALED_FEATURES: tuple[str, ...] = (
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
    "wind_direction_10m",
    "cloud_cover",
    "rainfall_intensity",
    "precipitation_rolling_3h",
)


class WeatherDataTransformer:
    """Fits and applies scalers & encoders while preventing forecast data leakage."""

    def __init__(self, logger: logging.Logger | None = None) -> None:
        self.logger = logger or logging.getLogger(__name__)
        self.standard_scaler: StandardScaler | None = None
        self.minmax_scaler: MinMaxScaler | None = None
        self.location_encoder: OrdinalEncoder | None = None
        self.standard_features: list[str] = []
        self.minmax_features: list[str] = []
        self.location_mapping: dict[str, int] = {}
        self.fitted_on_historical_only: bool = False
        self.fitted_at: str = ""

    def fit(self, df: pd.DataFrame) -> "WeatherDataTransformer":
        """Fit scalers and location encoder (preferring historical records only)."""
        if df.empty:
            raise TransformationError("Cannot fit transformer on an empty DataFrame.")

        fit_df = df
        if "dataset_type" in df.columns:
            hist_mask = df["dataset_type"].isin(["historical", "historical_era5"])
            if hist_mask.any():
                fit_df = df.loc[hist_mask].copy()
                self.fitted_on_historical_only = True
            else:
                self.fitted_on_historical_only = False
                self.logger.warning(
                    "No historical records found; fitting scalers on provided dataset."
                )

        self.standard_features = [
            col for col in STANDARD_SCALED_FEATURES if col in fit_df.columns
        ]
        self.minmax_features = [
            col for col in MINMAX_SCALED_FEATURES if col in fit_df.columns
        ]

        if not self.standard_features and not self.minmax_features:
            raise TransformationError("No numerical weather features available to scale.")

        if self.standard_features:
            self.standard_scaler = StandardScaler()
            self.standard_scaler.fit(fit_df[self.standard_features].astype(float))

        if self.minmax_features:
            self.minmax_scaler = MinMaxScaler()
            self.minmax_scaler.fit(fit_df[self.minmax_features].astype(float))

        # Fit deterministic ordinal encoder across all known locations in df
        self.location_encoder = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
        )
        loc_values = df[["location_name"]].astype(str)
        self.location_encoder.fit(loc_values)
        categories = self.location_encoder.categories_[0]
        self.location_mapping = {str(name): idx for idx, name in enumerate(categories)}
        self.fitted_at = datetime.now(timezone.utc).isoformat()

        self.logger.info(
            "Fitted WeatherDataTransformer (historical_only=%s, std_cols=%d, minmax_cols=%d, locations=%d)",
            self.fitted_on_historical_only,
            len(self.standard_features),
            len(self.minmax_features),
            len(self.location_mapping),
        )
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform a feature-engineered DataFrame into ML-ready form."""
        if self.location_encoder is None or (
            self.standard_scaler is None and self.minmax_scaler is None
        ):
            raise TransformationError(
                "WeatherDataTransformer must be fitted or loaded before calling transform()."
            )
        if df.empty:
            raise TransformationError("Cannot transform an empty DataFrame.")

        transformed = df.copy()

        # Preserve original location coordinates while adding encoded location column
        transformed["location_encoded"] = (
            self.location_encoder.transform(transformed[["location_name"]].astype(str))
            .ravel()
            .astype(int)
        )

        if self.standard_scaler is not None and self.standard_features:
            transformed[self.standard_features] = self.standard_scaler.transform(
                transformed[self.standard_features].astype(float)
            )

        if self.minmax_scaler is not None and self.minmax_features:
            transformed[self.minmax_features] = self.minmax_scaler.transform(
                transformed[self.minmax_features].astype(float)
            )

        # Cast boolean outlier flags to integer 0/1 for direct ML consumption
        for col in transformed.columns:
            if col.startswith("is_outlier_") or col == "is_extreme_weather_event":
                transformed[col] = transformed[col].astype(int)

        return transformed

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fit preprocessing parameters and transform the dataset."""
        return self.fit(df).transform(df)

    def save_artifacts(self, artifacts_dir: str | Path) -> dict[str, Path]:
        """Persist fitted scalers, encoder, and configuration JSON."""
        target_dir = Path(artifacts_dir)
        target_dir.mkdir(parents=True, exist_ok=True)

        saved: dict[str, Path] = {}
        if self.standard_scaler is not None:
            std_path = target_dir / "standard_scaler.joblib"
            joblib.dump(self.standard_scaler, std_path)
            saved["standard_scaler"] = std_path

        if self.minmax_scaler is not None:
            mm_path = target_dir / "minmax_scaler.joblib"
            joblib.dump(self.minmax_scaler, mm_path)
            saved["minmax_scaler"] = mm_path

        if self.location_encoder is not None:
            enc_path = target_dir / "location_encoder.joblib"
            joblib.dump(self.location_encoder, enc_path)
            saved["location_encoder"] = enc_path

        config_payload: dict[str, Any] = {
            "fitted_at": self.fitted_at,
            "fitted_on_historical_only": self.fitted_on_historical_only,
            "standard_scaled_features": self.standard_features,
            "minmax_scaled_features": self.minmax_features,
            "location_mapping": self.location_mapping,
            "unit_schema": PARAMETER_UNITS,
            "standard_scaler_params": (
                {
                    "mean": self.standard_scaler.mean_.tolist(),
                    "scale": self.standard_scaler.scale_.tolist(),
                }
                if self.standard_scaler is not None
                else {}
            ),
            "minmax_scaler_params": (
                {
                    "data_min": self.minmax_scaler.data_min_.tolist(),
                    "data_max": self.minmax_scaler.data_max_.tolist(),
                }
                if self.minmax_scaler is not None
                else {}
            ),
        }
        config_path = target_dir / "preprocessing_config.json"
        with config_path.open("w", encoding="utf-8") as fh:
            json.dump(config_payload, fh, indent=2)
        saved["config"] = config_path

        self.logger.info("Saved preprocessing artifacts to %s", target_dir)
        return saved

    @classmethod
    def load(
        cls, artifacts_dir: str | Path, logger: logging.Logger | None = None
    ) -> "WeatherDataTransformer":
        """Reload a previously fitted transformer from disk."""
        target_dir = Path(artifacts_dir)
        config_path = target_dir / "preprocessing_config.json"
        if not config_path.is_file():
            raise TransformationError(
                f"Missing preprocessing_config.json in '{target_dir}'."
            )

        with config_path.open("r", encoding="utf-8") as fh:
            config = json.load(fh)

        instance = cls(logger=logger)
        instance.fitted_at = config.get("fitted_at", "")
        instance.fitted_on_historical_only = bool(
            config.get("fitted_on_historical_only", False)
        )
        instance.standard_features = list(config.get("standard_scaled_features", []))
        instance.minmax_features = list(config.get("minmax_scaled_features", []))
        instance.location_mapping = dict(config.get("location_mapping", {}))

        std_path = target_dir / "standard_scaler.joblib"
        if std_path.is_file():
            instance.standard_scaler = joblib.load(std_path)

        mm_path = target_dir / "minmax_scaler.joblib"
        if mm_path.is_file():
            instance.minmax_scaler = joblib.load(mm_path)

        enc_path = target_dir / "location_encoder.joblib"
        if enc_path.is_file():
            instance.location_encoder = joblib.load(enc_path)

        return instance
