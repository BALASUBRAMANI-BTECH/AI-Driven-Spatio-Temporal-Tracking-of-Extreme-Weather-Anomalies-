"""Local Outlier Factor (LOF) anomaly detector in novelty-detection mode."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.neighbors import LocalOutlierFactor

from src.anomaly_detection.exceptions import ModelPredictionError, ModelTrainingError


class LocalOutlierFactorDetector:
    """Density-based anomaly detector using LOF with novelty=True for unseen data."""

    model_name: str = "LocalOutlierFactor"

    def __init__(
        self,
        contamination: float = 0.05,
        n_neighbors: int = 20,
        metric: str = "minkowski",
    ) -> None:
        if not (0.0 < contamination <= 0.5):
            raise ValueError(f"contamination must be in (0, 0.5], got {contamination}")
        self.contamination = float(contamination)
        self.n_neighbors = int(n_neighbors)
        self.metric = metric
        self.effective_n_neighbors: int = self.n_neighbors
        self.model: LocalOutlierFactor | None = None
        self.is_fitted: bool = False

    def fit(self, X: np.ndarray) -> "LocalOutlierFactorDetector":
        """Fit LOF in novelty=True mode so unseen future forecasts can be scored."""
        if X.size == 0 or len(X) < 5:
            raise ModelTrainingError("LOF requires at least 5 training samples.")
        self.effective_n_neighbors = min(self.n_neighbors, max(2, len(X) - 1))
        self.model = LocalOutlierFactor(
            n_neighbors=self.effective_n_neighbors,
            contamination=self.contamination,
            metric=self.metric,
            novelty=True,
            n_jobs=-1,
        )
        self.model.fit(X)
        self.is_fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return binary predictions on unseen samples: 1 = Anomaly, 0 = Normal."""
        self._check_fitted()
        assert self.model is not None
        raw_preds = self.model.predict(X)
        return np.where(raw_preds == -1, 1, 0).astype(int)

    def raw_scores(self, X: np.ndarray) -> np.ndarray:
        """Return oriented raw anomaly scores (higher = more anomalous)."""
        self._check_fitted()
        assert self.model is not None
        return (-self.model.decision_function(X)).astype(float)

    def save(self, path: str | Path) -> Path:
        """Persist trained LOF novelty detector via Joblib."""
        self._check_fitted()
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, out)
        return out

    @classmethod
    def load(cls, path: str | Path) -> "LocalOutlierFactorDetector":
        """Load trained LOF detector from Joblib file."""
        in_path = Path(path)
        if not in_path.is_file():
            raise ModelPredictionError(f"LOF artifact not found: {in_path}")
        obj = joblib.load(in_path)
        if not isinstance(obj, cls):
            raise ModelPredictionError(f"Unexpected artifact type in {in_path}")
        return obj

    def get_params(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "contamination": self.contamination,
            "n_neighbors": self.effective_n_neighbors,
            "novelty": True,
            "metric": self.metric,
        }

    def _check_fitted(self) -> None:
        if not self.is_fitted or self.model is None:
            raise ModelPredictionError("LocalOutlierFactorDetector is not fitted.")
