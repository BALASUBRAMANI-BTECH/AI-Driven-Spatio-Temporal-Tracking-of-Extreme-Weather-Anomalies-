"""Unsupervised anomaly model comparison without fabricated ground-truth accuracy."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from src.anomaly_detection.model_training import TrainingBundle


class ModelEvaluator:
    """Compares Isolation Forest, LOF, and One-Class SVM using unsupervised metrics."""

    def __init__(self, logger: logging.Logger | None = None) -> None:
        self.logger = logger or logging.getLogger(__name__)

    def compare_models(
        self,
        scored_df: pd.DataFrame,
        bundle: TrainingBundle,
    ) -> pd.DataFrame:
        """Build model comparison table across count, score stats, agreement & consistency."""
        model_specs = (
            ("IsolationForest", "iforest"),
            ("LocalOutlierFactor", "lof"),
            ("OneClassSVM", "ocsvm"),
        )
        primary_preds = scored_df["iforest_prediction"].to_numpy(dtype=int)
        has_m2_flag = "is_extreme_weather_event" in scored_df.columns
        m2_flags = (
            scored_df["is_extreme_weather_event"].astype(int).to_numpy()
            if has_m2_flag
            else None
        )

        rows: list[dict[str, object]] = []
        for model_name, prefix in model_specs:
            pred_col = f"{prefix}_prediction"
            raw_col = f"{prefix}_raw_score"
            norm_col = f"{prefix}_anomaly_score"
            if pred_col not in scored_df.columns:
                continue

            preds = scored_df[pred_col].to_numpy(dtype=int)
            raw_scores = scored_df[raw_col].to_numpy(dtype=float)
            norm_scores = scored_df[norm_col].to_numpy(dtype=float)

            n_anom = int(preds.sum())
            anom_rate_pct = round(100.0 * n_anom / max(1, len(preds)), 2)

            agreement_pct = round(
                100.0 * float(np.mean(preds == primary_preds)), 2
            )
            # Handle degenerate constant arrays gracefully in Cohen's kappa
            if len(np.unique(preds)) > 1 and len(np.unique(primary_preds)) > 1:
                kappa = round(float(cohen_kappa_score(primary_preds, preds)), 4)
            else:
                kappa = 1.0 if np.array_equal(preds, primary_preds) else 0.0

            train_rate = round(
                100.0 * float(preds[bundle.train_indices].mean()), 2
            )
            eval_rate = (
                round(100.0 * float(preds[bundle.eval_indices].mean()), 2)
                if len(bundle.eval_indices) > 0
                else train_rate
            )
            forecast_rate = (
                round(100.0 * float(preds[bundle.forecast_indices].mean()), 2)
                if len(bundle.forecast_indices) > 0
                else None
            )
            rate_drift = round(abs(eval_rate - train_rate), 2)

            if m2_flags is not None and m2_flags.sum() > 0:
                m2_overlap = round(
                    100.0 * float(np.mean(preds[m2_flags == 1] == 1)), 2
                )
            else:
                m2_overlap = None

            rows.append(
                {
                    "model_name": model_name,
                    "is_primary": model_name == "IsolationForest",
                    "total_records": int(len(preds)),
                    "detected_anomalies": n_anom,
                    "anomaly_rate_pct": anom_rate_pct,
                    "raw_score_mean": round(float(np.mean(raw_scores)), 4),
                    "raw_score_std": round(float(np.std(raw_scores)), 4),
                    "raw_score_min": round(float(np.min(raw_scores)), 4),
                    "raw_score_max": round(float(np.max(raw_scores)), 4),
                    "norm_score_mean": round(float(np.mean(norm_scores)), 4),
                    "norm_score_p95": round(float(np.percentile(norm_scores, 95)), 4),
                    "agreement_with_iforest_pct": agreement_pct,
                    "kappa_vs_iforest": kappa,
                    "train_anomaly_rate_pct": train_rate,
                    "eval_anomaly_rate_pct": eval_rate,
                    "forecast_anomaly_rate_pct": forecast_rate,
                    "split_rate_drift_pct": rate_drift,
                    "m2_statistical_flag_overlap_pct": m2_overlap,
                    "training_time_seconds": bundle.training_times.get(model_name, 0.0),
                }
            )

        comparison_df = pd.DataFrame(rows)
        self.logger.info(
            "Model comparison completed across %d anomaly models", len(comparison_df)
        )
        return comparison_df
