"""Atmospheric risk evaluator (barometric pressure drops & humidity extremes)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class AtmosphericRiskConfig:
    """Configurable station-relative pressure & humidity thresholds."""

    extreme_pressure_zscore: float = -3.5
    high_pressure_zscore: float = -2.5
    moderate_pressure_zscore: float = -2.0

    extreme_pressure_drop_3h_hpa: float = -6.0
    high_pressure_drop_3h_hpa: float = -4.0

    extreme_low_humidity_pct: float = 12.0
    high_humidity_pct: float = 97.0
    humidity_zscore_elevated: float = 2.5

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


class AtmosphericRiskEvaluator:
    """Evaluates elevation-invariant pressure anomalies and extreme humidity patterns."""

    def __init__(self, config: AtmosphericRiskConfig | None = None) -> None:
        self.config = config or AtmosphericRiskConfig()

    def evaluate(
        self,
        pressure_zscore: float = 0.0,
        pressure_tendency_3h_hpa: float = 0.0,
        relative_humidity_pct: float = 60.0,
        humidity_zscore: float = 0.0,
    ) -> dict[str, Any]:
        c = self.config
        score = 0.0
        reasons: list[str] = []
        is_hazard = False
        event_type = "Atmospheric_Normal"

        if (
            pressure_zscore <= c.extreme_pressure_zscore
            or pressure_tendency_3h_hpa <= c.extreme_pressure_drop_3h_hpa
        ):
            score = max(score, 84.0)
            is_hazard = True
            event_type = "Severe_Pressure_Anomaly"
            reasons.append(
                f"Marked barometric drop (z={pressure_zscore:.2f}, Δ3h={pressure_tendency_3h_hpa:.1f} hPa)"
            )
        elif (
            pressure_zscore <= c.high_pressure_zscore
            or pressure_tendency_3h_hpa <= c.high_pressure_drop_3h_hpa
        ):
            score = max(score, 62.0)
            is_hazard = True
            event_type = "Low_Pressure_Anomaly"
            reasons.append(
                f"Low-pressure anomaly (z={pressure_zscore:.2f}, Δ3h={pressure_tendency_3h_hpa:.1f} hPa)"
            )
        elif abs(float(pressure_zscore)) >= abs(c.moderate_pressure_zscore):
            score = max(score, 32.0)
            event_type = "Pressure_Deviation"
            reasons.append(f"Pressure deviation (z={pressure_zscore:+.2f})")

        if relative_humidity_pct <= c.extreme_low_humidity_pct:
            score = max(score, 44.0)
            is_hazard = True
            if event_type == "Atmospheric_Normal":
                event_type = "Extreme_Dry_Air"
            reasons.append(f"Extreme low humidity ({relative_humidity_pct:.1f}%)")
        elif relative_humidity_pct >= c.high_humidity_pct:
            score = max(score, 34.0)
            if event_type == "Atmospheric_Normal":
                event_type = "High_Humidity_Saturation"
            reasons.append(f"Near-saturated humidity ({relative_humidity_pct:.1f}%)")
        elif abs(float(humidity_zscore)) >= c.humidity_zscore_elevated:
            score = max(score, 28.0)
            if event_type == "Atmospheric_Normal":
                event_type = "Humidity_Anomaly"
            reasons.append(f"Unusual humidity Z-score ({humidity_zscore:+.2f})")

        return {
            "score": round(float(np.clip(score, 0.0, 100.0)), 2),
            "is_hazard": is_hazard,
            "event_type": event_type,
            "reasons": reasons,
        }
