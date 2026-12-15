"""Isolation Forest anomaly detection model wrapper."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest

from src.anomaly_detection.exceptions import ModelPredictionError, ModelTrainingError


class IsolationForestDetector:
    """Primary unsupervised weather anomaly detector using Isolation Forest."""

    model_name: str = "IsolationForest"

    def __init__(
        self,
        contamination: float = 0.05,
        n_estimators: int = 200,
        max_samples: str | int | float = "auto",
        random_state: int = 42,
    ) -> None:
        if not (0.0 < contamination <= 0.5):
            raise ValueError(f"contamination must be in (0, 0.5], got {contamination}")
        self.contamination = float(contamination)
        self.n_estimators = int(n_estimators)
        self.max_samples = max_samples
        self.random_state = int(random_state)
        self.model = IsolationForest(
            contamination=self.contamination,
            n_estimators=self.n_estimators,
            max_samples=self.max_samples,
            random_state=self.random_state,
            n_jobs=-1,
        )
        self.is_fitted: bool = False

    def fit(self, X: np.ndarray) -> "IsolationForestDetector":
        """Fit Isolation Forest on scaled training features."""
        if X.size == 0 or len(X) < 5:
            raise ModelTrainingError("IsolationForest requires at least 5 training samples.")
        self.model.fit(X)
        self.is_fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return binary predictions: 1 = Anomaly, 0 = Normal."""
        self._check_fitted()
        raw_preds = self.model.predict(X)
        return np.where(raw_preds == -1, 1, 0).astype(int)

    def raw_scores(self, X: np.ndarray) -> np.ndarray:
        """Return oriented raw anomaly scores (higher = more anomalous, i.e., -decision_function)."""
        self._check_fitted()
        return (-self.model.decision_function(X)).astype(float)

    def save(self, path: str | Path) -> Path:
        """Persist trained detector via Joblib."""
        self._check_fitted()
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, out)
        return out

    @classmethod
    def load(cls, path: str | Path) -> "IsolationForestDetector":
        """Load trained detector from Joblib file."""
        in_path = Path(path)
        if not in_path.is_file():
            raise ModelPredictionError(f"IsolationForest artifact not found: {in_path}")
        obj = joblib.load(in_path)
        if not isinstance(obj, cls):
            raise ModelPredictionError(f"Unexpected artifact type in {in_path}")
        return obj

    def get_params(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "contamination": self.contamination,
            "n_estimators": self.n_estimators,
            "max_samples": self.max_samples,
            "random_state": self.random_state,
        }

    def _check_fitted(self) -> None:
        if not self.is_fitted:
            raise ModelPredictionError("IsolationForestDetector is not fitted.")
