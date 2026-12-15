"""Applies Module 4's pre-trained Isolation Forest & scaler onto forecast features."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.anomaly_detection.anomaly_scoring import AnomalyScorer
from src.anomaly_detection.isolation_forest import IsolationForestDetector
from src.forecast_analysis.exceptions import (
    ForecastInputValidationError,
    ForecastModelError,
)


class ForecastAnomalyDetector:
    """Loads Module 4's saved Isolation Forest pipeline to score future forecasts."""

    def __init__(
        self,
        models_dir: str | Path,
        logger: logging.Logger | None = None,
    ) -> None:
        self.models_dir = Path(models_dir)
        self.logger = logger or logging.getLogger(__name__)
        self.feature_columns: list[str] = []
        self.preprocessor: Pipeline | None = None
        self.iforest: IsolationForestDetector | None = None
        self.scorer: AnomalyScorer | None = None
        self.model_config: dict[str, Any] = {}

    def load_models(self) -> None:
        """Load saved Module 4 Isolation Forest, preprocessor, scorer & feature schema."""
        config_path = self.models_dir / "model_config.json"
        if not config_path.is_file():
            raise ForecastModelError(
                f"Module 4 model_config.json not found in '{self.models_dir}'."
            )

        with config_path.open("r", encoding="utf-8") as fh:
            self.model_config = json.load(fh)

        self.feature_columns = list(self.model_config.get("feature_columns", []))
        if not self.feature_columns:
            raise ForecastModelError("model_config.json contains empty feature_columns.")

        prep_path = self.models_dir / "feature_preprocessor.joblib"
        if_path = self.models_dir / "isolation_forest.joblib"
        scorer_path = self.models_dir / "anomaly_scorer.joblib"

        for req_path in (prep_path, if_path, scorer_path):
            if not req_path.is_file():
                raise ForecastModelError(f"Missing Module 4 artifact: {req_path}")

        self.preprocessor = joblib.load(prep_path)
        self.iforest = IsolationForestDetector.load(if_path)
        self.scorer = AnomalyScorer.load(scorer_path)

        self.logger.info(
            "Loaded Module 4 IsolationForest model (%d features) from %s",
            len(self.feature_columns),
            self.models_dir,
        )

    def detect(self, forecast_features_df: pd.DataFrame) -> pd.DataFrame:
        """Validate incoming forecast features and predict future anomalies."""
        if self.iforest is None or self.preprocessor is None or self.scorer is None:
            self.load_models()

        assert self.iforest is not None
        assert self.preprocessor is not None
        assert self.scorer is not None

        if forecast_features_df.empty:
            raise ForecastInputValidationError("Forecast feature DataFrame is empty.")

        missing = [c for c in self.feature_columns if c not in forecast_features_df.columns]
        if missing:
            raise ForecastInputValidationError(
                f"Forecast features missing {len(missing)} required Module 4 column(s): {missing[:10]}"
            )

        X_raw = (
            forecast_features_df[self.feature_columns]
            .replace([np.inf, -np.inf], np.nan)
            .to_numpy(dtype=float)
        )
        X_scaled = self.preprocessor.transform(X_raw)

        raw_scores = self.iforest.raw_scores(X_scaled)
        preds = self.iforest.predict(X_scaled)
        norm_scores = self.scorer.normalize("IsolationForest", raw_scores)

        out = forecast_features_df.copy()
        out["model_name"] = "IsolationForest"
        out["anomaly_prediction"] = preds.astype(int)
        out["forecast_raw_score"] = raw_scores.astype(float)
        out["anomaly_score"] = norm_scores.astype(float)
        out["model_agreement_count"] = preds.astype(int)

        # Reuse driver identification logic aligned with Module 4 thresholds
        out["anomaly_drivers"] = self._label_forecast_drivers(out)

        self.logger.info(
            "Forecast anomaly detection complete: %d/%d potential anomalies flagged (%.2f%%)",
            int(preds.sum()),
            len(preds),
            100.0 * float(preds.mean()),
        )
        return out

    @staticmethod
    def _label_forecast_drivers(df: pd.DataFrame) -> pd.Series:
        drivers: list[str] = []
        for _, row in df.iterrows():
            if int(row["anomaly_prediction"]) == 0:
                drivers.append("none")
                continue
            tags: list[str] = []
            tz = float(row.get("temp_zscore", 0.0))
            if tz >= 2.0:
                tags.append("high_temperature")
            elif tz <= -2.0:
                tags.append("low_temperature")
            if float(row.get("precip_zscore", 0.0)) >= 2.0 or float(
                row.get("precipitation", 0.0)
            ) >= 5.0:
                tags.append("unusual_rainfall")
            if float(row.get("wind_speed_zscore", 0.0)) >= 2.0:
                tags.append("extreme_wind")
            if abs(float(row.get("pressure_zscore", 0.0))) >= 2.0:
                tags.append("abnormal_pressure")
            if abs(float(row.get("humidity_zscore", 0.0))) >= 2.0:
                tags.append("unusual_humidity")
            if len(tags) >= 2:
                tags.append("multivariate_combination")
            elif not tags:
                tags.append("multivariate_statistical_pattern")
            drivers.append(", ".join(tags))
        return pd.Series(drivers, index=df.index, dtype=str)
