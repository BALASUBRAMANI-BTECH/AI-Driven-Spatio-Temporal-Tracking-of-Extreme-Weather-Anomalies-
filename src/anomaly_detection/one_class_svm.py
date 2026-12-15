"""One-Class SVM anomaly detector wrapper for normalized feature spaces."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.svm import OneClassSVM

from src.anomaly_detection.exceptions import ModelPredictionError, ModelTrainingError


class OneClassSVMDetector:
    """Support-vector boundary anomaly detector trained on scaled features."""

    model_name: str = "OneClassSVM"

    def __init__(
        self,
        nu: float = 0.05,
        kernel: str = "rbf",
        gamma: str | float = "scale",
    ) -> None:
        if not (0.0 < nu <= 0.5):
            raise ValueError(f"nu must be in (0, 0.5], got {nu}")
        self.nu = float(nu)
        self.kernel = kernel
        self.gamma = gamma
        self.model = OneClassSVM(kernel=self.kernel, nu=self.nu, gamma=self.gamma)
        self.is_fitted: bool = False

    def fit(self, X: np.ndarray) -> "OneClassSVMDetector":
        """Fit One-Class SVM on normalized training features."""
        if X.size == 0 or len(X) < 5:
            raise ModelTrainingError("OneClassSVM requires at least 5 training samples.")
        self.model.fit(X)
        self.is_fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return binary predictions: 1 = Anomaly, 0 = Normal."""
        self._check_fitted()
        raw_preds = self.model.predict(X)
        return np.where(raw_preds == -1, 1, 0).astype(int)

    def raw_scores(self, X: np.ndarray) -> np.ndarray:
        """Return oriented raw anomaly scores (higher = more anomalous)."""
        self._check_fitted()
        return (-self.model.decision_function(X)).astype(float)

    def save(self, path: str | Path) -> Path:
        """Persist trained One-Class SVM via Joblib."""
        self._check_fitted()
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, out)
        return out

    @classmethod
    def load(cls, path: str | Path) -> "OneClassSVMDetector":
        """Load trained One-Class SVM from Joblib file."""
        in_path = Path(path)
        if not in_path.is_file():
            raise ModelPredictionError(f"OneClassSVM artifact not found: {in_path}")
        obj = joblib.load(in_path)
        if not isinstance(obj, cls):
            raise ModelPredictionError(f"Unexpected artifact type in {in_path}")
        return obj

    def get_params(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "nu": self.nu,
            "kernel": self.kernel,
            "gamma": self.gamma,
        }

    def _check_fitted(self) -> None:
        if not self.is_fitted:
            raise ModelPredictionError("OneClassSVMDetector is not fitted.")
