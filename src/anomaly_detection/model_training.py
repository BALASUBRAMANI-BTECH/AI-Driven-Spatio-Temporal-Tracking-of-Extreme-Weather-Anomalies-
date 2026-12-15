"""Chronological model training, preprocessing persistence, and new-data inference."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.anomaly_detection.anomaly_scoring import AnomalyScorer
from src.anomaly_detection.exceptions import (
    AnomalyInputValidationError,
    ModelPredictionError,
    ModelTrainingError,
)
from src.anomaly_detection.isolation_forest import IsolationForestDetector
from src.anomaly_detection.local_outlier_factor import LocalOutlierFactorDetector
from src.anomaly_detection.one_class_svm import OneClassSVMDetector
from src.anomaly_detection.severity_classification import (
    SeverityThresholds,
    WeatherSeverityClassifier,
)

REQUIRED_METADATA_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "location_name",
    "latitude",
    "longitude",
)

CORE_WEATHER_COLUMNS: tuple[str, ...] = (
    "temperature_2m",
    "temperature_2m_max",
    "temperature_2m_min",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
    "wind_direction_10m",
    "surface_pressure",
    "cloud_cover",
)

# Columns explicitly excluded from X to prevent leakage, proxy labels, or station-ID overfitting
EXCLUDED_FEATURE_COLUMNS: frozenset[str] = frozenset(
    {
        "timestamp",
        "location_name",
        "state",
        "country",
        "dataset_type",
        "data_source",
        "collected_at",
        "season",
        "latitude",
        "longitude",
        "location_encoded",
        "year",
        "is_outlier_temperature",
        "is_outlier_precipitation",
        "is_outlier_wind_speed",
        "is_outlier_surface_pressure",
        "is_outlier_humidity",
        "outlier_flag_count",
        "is_extreme_weather_event",
        "prev_extreme_event_distance_km",
        "abs_latitude",
        "lat_rad",
        "lon_rad",
        "lat_sin",
        "lat_cos",
        "lon_sin",
        "lon_cos",
        "distance_from_centroid_km",
        "distance_to_nearest_station_km",
        # Exclude calendar date/season indices so LOF/OCSVM don't flag month/day shifts as anomalies
        "hour_of_day",
        "day_of_month",
        "month",
        "day_of_week",
        "is_weekend",
        "month_sin",
        "month_cos",
        "season_code",
        "obs_time_diff_hours",
    }
)


@dataclass
class TrainingBundle:
    """Artifacts and split indices produced by chronological anomaly model training."""

    feature_columns: list[str]
    preprocessor: Pipeline
    models: dict[str, Any]
    scorer: AnomalyScorer
    training_times: dict[str, float]
    train_indices: np.ndarray
    eval_indices: np.ndarray
    forecast_indices: np.ndarray
    split_strategy: str


class AnomalyModelTrainer:
    """Trains, saves, reloads, and serves Isolation Forest, LOF, and One-Class SVM."""

    def __init__(
        self,
        contamination: float = 0.05,
        train_ratio: float = 0.8,
        random_state: int = 42,
        logger: logging.Logger | None = None,
    ) -> None:
        self.contamination = float(contamination)
        self.train_ratio = float(train_ratio)
        self.random_state = int(random_state)
        self.logger = logger or logging.getLogger(__name__)

    def validate_and_prepare_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate required columns, reject invalid rows, and sort chronologically."""
        if df.empty:
            raise AnomalyInputValidationError("Input feature dataset is empty.")

        missing_meta = [c for c in REQUIRED_METADATA_COLUMNS if c not in df.columns]
        missing_weather = [c for c in CORE_WEATHER_COLUMNS if c not in df.columns]
        if missing_meta or missing_weather:
            raise AnomalyInputValidationError(
                f"Input missing required columns: metadata={missing_meta}, weather={missing_weather}"
            )

        working = df.copy()
        if "dataset_type" not in working.columns:
            working["dataset_type"] = "historical"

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
                "Rejected %d invalid record(s) with bad timestamp/location/coordinates",
                rejected,
            )
            working = working.loc[valid_mask].copy()

        if working.empty:
            raise AnomalyInputValidationError(
                "All records were rejected during input validation."
            )

        working = working.sort_values(
            by=["timestamp", "location_name", "dataset_type"]
        ).reset_index(drop=True)
        return working

    @staticmethod
    def select_feature_columns(df: pd.DataFrame) -> list[str]:
        """Select clean numeric weather/temporal/statistical features for ML training."""
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        selected = [
            col
            for col in numeric_cols
            if col not in EXCLUDED_FEATURE_COLUMNS and not df[col].isna().all()
        ]
        if not selected:
            raise AnomalyInputValidationError(
                "No valid numerical ML feature columns found after filtering exclusions."
            )
        return selected

    def split_chronologically(
        self, df: pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
        """Create leakage-free chronological train/eval splits."""
        if "dataset_type" in df.columns and df["dataset_type"].isin(
            ["historical", "historical_era5"]
        ).any():
            hist_mask = df["dataset_type"].isin(["historical", "historical_era5"])
            hist_positions = np.flatnonzero(hist_mask.to_numpy())
            fc_positions = np.flatnonzero(~hist_mask.to_numpy())

            if len(hist_positions) >= 10:
                cutoff = max(5, int(len(hist_positions) * self.train_ratio))
                train_idx = hist_positions[:cutoff]
                eval_idx = hist_positions[cutoff:]
                strategy = "chronological_historical_80_20_plus_unseen_forecast"
            else:
                train_idx = hist_positions
                eval_idx = np.array([], dtype=int)
                strategy = "all_historical_train_unseen_forecast"
            return train_idx, eval_idx, fc_positions, strategy

        # Fallback when dataset_type has no historical tag (e.g., synthetic test DataFrames)
        n = len(df)
        if n < 10:
            raise ModelTrainingError(
                f"Need at least 10 records for chronological split, got {n}."
            )
        cutoff = max(5, int(n * self.train_ratio))
        return (
            np.arange(0, cutoff, dtype=int),
            np.arange(cutoff, n, dtype=int),
            np.array([], dtype=int),
            "chronological_80_20_split",
        )

    def train(self, df: pd.DataFrame) -> TrainingBundle:
        """Fit imputer, StandardScaler, and all 3 anomaly detectors strictly on train split."""
        feature_cols = self.select_feature_columns(df)
        train_idx, eval_idx, fc_idx, split_strategy = self.split_chronologically(df)

        X_all_raw = df[feature_cols].replace([np.inf, -np.inf], np.nan).to_numpy(dtype=float)
        X_train_raw = X_all_raw[train_idx]

        # Fit imputer + StandardScaler ONLY on training split (prevents temporal/forecast leakage)
        preprocessor = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        X_train = preprocessor.fit_transform(X_train_raw)

        detectors = {
            "IsolationForest": IsolationForestDetector(
                contamination=self.contamination,
                random_state=self.random_state,
            ),
            "LocalOutlierFactor": LocalOutlierFactorDetector(
                contamination=self.contamination,
                n_neighbors=20,
            ),
            "OneClassSVM": OneClassSVMDetector(
                nu=self.contamination,
                kernel="rbf",
                gamma="scale",
            ),
        }

        training_times: dict[str, float] = {}
        train_raw_scores: dict[str, np.ndarray] = {}

        for name, detector in detectors.items():
            t0 = time.perf_counter()
            detector.fit(X_train)
            elapsed = round(time.perf_counter() - t0, 4)
            training_times[name] = elapsed
            train_raw_scores[name] = detector.raw_scores(X_train)
            self.logger.info(
                "Trained %s on %d samples x %d features in %.4fs",
                name,
                X_train.shape[0],
                X_train.shape[1],
                elapsed,
            )

        scorer = AnomalyScorer(primary_model_name="IsolationForest").fit(
            train_raw_scores
        )

        return TrainingBundle(
            feature_columns=feature_cols,
            preprocessor=preprocessor,
            models=detectors,
            scorer=scorer,
            training_times=training_times,
            train_indices=train_idx,
            eval_indices=eval_idx,
            forecast_indices=fc_idx,
            split_strategy=split_strategy,
        )

    def save_bundle(
        self,
        bundle: TrainingBundle,
        models_dir: str | Path,
        severity_classifier: WeatherSeverityClassifier | None = None,
    ) -> dict[str, Path]:
        """Persist trained models, preprocessor, scorer, feature list, and config."""
        out_dir = Path(models_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        saved: dict[str, Path] = {}
        saved["isolation_forest"] = bundle.models["IsolationForest"].save(
            out_dir / "isolation_forest.joblib"
        )
        saved["local_outlier_factor"] = bundle.models["LocalOutlierFactor"].save(
            out_dir / "local_outlier_factor.joblib"
        )
        saved["one_class_svm"] = bundle.models["OneClassSVM"].save(
            out_dir / "one_class_svm.joblib"
        )

        prep_path = out_dir / "feature_preprocessor.joblib"
        joblib.dump(bundle.preprocessor, prep_path)
        saved["feature_preprocessor"] = prep_path

        saved["anomaly_scorer"] = bundle.scorer.save(out_dir / "anomaly_scorer.joblib")

        clf = severity_classifier or WeatherSeverityClassifier()
        config_payload = {
            "saved_at": datetime.now(timezone.utc).isoformat(),
            "contamination": self.contamination,
            "train_ratio": self.train_ratio,
            "split_strategy": bundle.split_strategy,
            "train_samples": int(len(bundle.train_indices)),
            "eval_samples": int(len(bundle.eval_indices)),
            "forecast_samples": int(len(bundle.forecast_indices)),
            "feature_count": len(bundle.feature_columns),
            "feature_columns": bundle.feature_columns,
            "training_times_seconds": bundle.training_times,
            "models": {
                name: model.get_params() for name, model in bundle.models.items()
            },
            "scorer": bundle.scorer.get_config(),
            "severity": clf.get_config(),
        }
        config_path = out_dir / "model_config.json"
        with config_path.open("w", encoding="utf-8") as fh:
            json.dump(config_payload, fh, indent=2)
        saved["model_config"] = config_path

        self.logger.info("Saved anomaly detection models & config to %s", out_dir)
        return saved


def predict_new_weather(
    new_df: pd.DataFrame,
    models_dir: str | Path,
    thresholds: SeverityThresholds | None = None,
) -> pd.DataFrame:
    """Reusable inference function: load persisted models and score unseen weather data."""
    artifact_dir = Path(models_dir)
    config_path = artifact_dir / "model_config.json"
    if not config_path.is_file():
        raise ModelPredictionError(f"Missing model_config.json in '{artifact_dir}'.")

    with config_path.open("r", encoding="utf-8") as fh:
        config = json.load(fh)

    feature_cols: list[str] = list(config["feature_columns"])
    trainer = AnomalyModelTrainer()
    clean_df = trainer.validate_and_prepare_dataframe(new_df)

    missing_feats = [c for c in feature_cols if c not in clean_df.columns]
    if missing_feats:
        raise AnomalyInputValidationError(
            f"New weather data missing trained feature columns: {missing_feats[:10]}"
        )

    preprocessor: Pipeline = joblib.load(artifact_dir / "feature_preprocessor.joblib")
    scorer = AnomalyScorer.load(artifact_dir / "anomaly_scorer.joblib")
    models = {
        "IsolationForest": IsolationForestDetector.load(
            artifact_dir / "isolation_forest.joblib"
        ),
        "LocalOutlierFactor": LocalOutlierFactorDetector.load(
            artifact_dir / "local_outlier_factor.joblib"
        ),
        "OneClassSVM": OneClassSVMDetector.load(artifact_dir / "one_class_svm.joblib"),
    }

    X_raw = (
        clean_df[feature_cols].replace([np.inf, -np.inf], np.nan).to_numpy(dtype=float)
    )
    X_scaled = preprocessor.transform(X_raw)

    raw_scores = {name: m.raw_scores(X_scaled) for name, m in models.items()}
    preds = {name: m.predict(X_scaled) for name, m in models.items()}

    scored = scorer.score_dataframe(clean_df, raw_scores, preds)
    severity_clf = WeatherSeverityClassifier(
        thresholds=thresholds
        or SeverityThresholds(**config.get("severity", {}).get("thresholds", {}))
    )
    return severity_clf.classify(scored)
