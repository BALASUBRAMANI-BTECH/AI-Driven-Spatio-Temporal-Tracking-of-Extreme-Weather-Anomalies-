"""Anomaly score normalization, ensemble consensus, and meteorological driver tagging."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.anomaly_detection.exceptions import ModelPredictionError


class AnomalyScorer:
    """Transforms raw model decision scores into documented [0, 1] anomaly scores."""

    def __init__(self, primary_model_name: str = "IsolationForest") -> None:
        self.primary_model_name = primary_model_name
        self.score_bounds: dict[str, tuple[float, float]] = {}
        self.is_fitted: bool = False

    def fit(self, train_raw_scores: dict[str, np.ndarray]) -> "AnomalyScorer":
        """Fit [p01, p99] normalization bounds strictly on training raw scores."""
        self.score_bounds = {}
        for model_name, scores in train_raw_scores.items():
            arr = np.asarray(scores, dtype=float)
            low = float(np.percentile(arr, 1))
            high = float(np.percentile(arr, 99))
            if high <= low:
                high = low + 1e-6
            self.score_bounds[model_name] = (low, high)
        self.is_fitted = True
        return self

    def normalize(self, model_name: str, raw_scores: np.ndarray) -> np.ndarray:
        """Normalize raw oriented anomaly scores into [0, 1] using training bounds."""
        if not self.is_fitted or model_name not in self.score_bounds:
            raise ModelPredictionError(
                f"AnomalyScorer is not fitted for model '{model_name}'."
            )
        low, high = self.score_bounds[model_name]
        arr = np.asarray(raw_scores, dtype=float)
        return np.clip((arr - low) / (high - low), 0.0, 1.0)

    def score_dataframe(
        self,
        df: pd.DataFrame,
        raw_scores_by_model: dict[str, np.ndarray],
        predictions_by_model: dict[str, np.ndarray],
    ) -> pd.DataFrame:
        """Attach raw scores, normalized [0,1] scores, predictions, and driver tags."""
        out = df.copy()
        model_key_map = {
            "IsolationForest": "iforest",
            "LocalOutlierFactor": "lof",
            "OneClassSVM": "ocsvm",
        }

        norm_score_cols: list[str] = []
        pred_cols: list[str] = []

        for model_name, prefix in model_key_map.items():
            if model_name not in raw_scores_by_model:
                continue
            raw_vals = np.asarray(raw_scores_by_model[model_name], dtype=float)
            preds = np.asarray(predictions_by_model[model_name], dtype=int)
            norm_vals = self.normalize(model_name, raw_vals)

            out[f"{prefix}_raw_score"] = raw_vals
            out[f"{prefix}_anomaly_score"] = norm_vals
            out[f"{prefix}_prediction"] = preds
            norm_score_cols.append(f"{prefix}_anomaly_score")
            pred_cols.append(f"{prefix}_prediction")

        if self.primary_model_name not in predictions_by_model:
            raise ModelPredictionError(
                f"Primary model '{self.primary_model_name}' missing from predictions."
            )

        primary_prefix = model_key_map[self.primary_model_name]
        out["model_name"] = self.primary_model_name
        out["anomaly_prediction"] = out[f"{primary_prefix}_prediction"].astype(int)
        out["anomaly_score"] = out[f"{primary_prefix}_anomaly_score"].astype(float)
        out["ensemble_anomaly_score"] = out[norm_score_cols].mean(axis=1).astype(float)
        out["model_agreement_count"] = out[pred_cols].sum(axis=1).astype(int)
        out["anomaly_drivers"] = self._identify_drivers(out)
        return out

    @staticmethod
    def _identify_drivers(df: pd.DataFrame) -> pd.Series:
        """Label meteorological factors contributing to unusual conditions."""
        drivers: list[str] = []
        has_temp_z = "temp_zscore" in df.columns
        has_precip_z = "precip_zscore" in df.columns
        has_wind_z = "wind_speed_zscore" in df.columns
        has_press_z = "pressure_zscore" in df.columns
        has_hum_z = "humidity_zscore" in df.columns

        for idx, row in df.iterrows():
            if int(row["anomaly_prediction"]) == 0 and int(row["model_agreement_count"]) == 0:
                drivers.append("none")
                continue

            tags: list[str] = []
            if has_temp_z:
                tz = float(row["temp_zscore"])
                if tz >= 2.0:
                    tags.append("high_temperature")
                elif tz <= -2.0:
                    tags.append("low_temperature")
            if has_precip_z and (
                float(row["precip_zscore"]) >= 2.0 or float(row.get("precipitation", 0.0)) >= 5.0
            ):
                tags.append("unusual_rainfall")
            if has_wind_z and float(row["wind_speed_zscore"]) >= 2.0:
                tags.append("extreme_wind")
            if has_press_z and abs(float(row["pressure_zscore"])) >= 2.0:
                tags.append("abnormal_pressure")
            if has_hum_z and abs(float(row["humidity_zscore"])) >= 2.0:
                tags.append("unusual_humidity")

            if len(tags) >= 2:
                tags.append("multivariate_combination")
            elif not tags:
                tags.append("multivariate_statistical_pattern")

            drivers.append(", ".join(tags))

        return pd.Series(drivers, index=df.index, dtype=str)

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, out)
        return out

    @classmethod
    def load(cls, path: str | Path) -> "AnomalyScorer":
        in_path = Path(path)
        if not in_path.is_file():
            raise ModelPredictionError(f"AnomalyScorer artifact not found: {in_path}")
        return joblib.load(in_path)

    def get_config(self) -> dict[str, Any]:
        return {
            "primary_model_name": self.primary_model_name,
            "score_bounds_p01_p99": {
                k: [round(v[0], 6), round(v[1], 6)] for k, v in self.score_bounds.items()
            },
        }
