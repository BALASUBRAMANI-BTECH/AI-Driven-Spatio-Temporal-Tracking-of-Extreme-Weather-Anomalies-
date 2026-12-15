"""Temperature risk evaluator (heat stress, cold stress, rapid thermal shifts)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class TemperatureRiskConfig:
    """Configurable temperature risk thresholds (advisory bands, not official warnings)."""

    extreme_high_c: float = 45.0
    high_high_c: float = 40.0
    moderate_high_c: float = 36.0

    extreme_low_c: float = 0.0
    high_low_c: float = 4.0
    moderate_low_c: float = 8.0

    rapid_change_1h_c: float = 5.0
    baseline_anomaly_moderate_c: float = 4.0
    baseline_anomaly_high_c: float = 7.0
    zscore_elevated: float = 2.0

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


class TemperatureRiskEvaluator:
    """Evaluates heat, cold, and rapid temperature-change risks."""

    def __init__(self, config: TemperatureRiskConfig | None = None) -> None:
        self.config = config or TemperatureRiskConfig()

    def evaluate(
        self,
        temperature_c: float,
        temp_diff_1h_c: float = 0.0,
        temp_anomaly_c: float = 0.0,
        temp_zscore: float = 0.0,
    ) -> dict[str, Any]:
        """Return sub-score [0, 100], hazard flag, event subtype, and explanation."""
        c = self.config
        score = 0.0
        reasons: list[str] = []
        is_hazard = False
        event_type = "Temperature_Normal"

        if temperature_c >= c.extreme_high_c:
            score = max(score, 92.0)
            is_hazard = True
            event_type = "Extreme_Heat"
            reasons.append(f"Extreme high temperature ({temperature_c:.1f}C >= {c.extreme_high_c}C)")
        elif temperature_c >= c.high_high_c:
            score = max(score, 72.0)
            is_hazard = True
            event_type = "High_Heat"
            reasons.append(f"High temperature ({temperature_c:.1f}C >= {c.high_high_c}C)")
        elif temperature_c >= c.moderate_high_c:
            score = max(score, 48.0)
            is_hazard = True
            event_type = "Elevated_Heat"
            reasons.append(f"Elevated temperature ({temperature_c:.1f}C >= {c.moderate_high_c}C)")

        if temperature_c <= c.extreme_low_c:
            score = max(score, 92.0)
            is_hazard = True
            event_type = "Extreme_Cold"
            reasons.append(f"Extreme low temperature ({temperature_c:.1f}C <= {c.extreme_low_c}C)")
        elif temperature_c <= c.high_low_c:
            score = max(score, 72.0)
            is_hazard = True
            event_type = "Severe_Cold"
            reasons.append(f"Low temperature stress ({temperature_c:.1f}C <= {c.high_low_c}C)")
        elif temperature_c <= c.moderate_low_c:
            score = max(score, 42.0)
            is_hazard = True
            event_type = "Cold_Stress"
            reasons.append(f"Cool temperature stress ({temperature_c:.1f}C <= {c.moderate_low_c}C)")

        abs_diff = abs(float(temp_diff_1h_c))
        if abs_diff >= c.rapid_change_1h_c:
            score = max(score, 55.0)
            score = min(100.0, score + 10.0)
            is_hazard = True
            if event_type == "Temperature_Normal":
                event_type = "Rapid_Temperature_Shift"
            reasons.append(f"Rapid 1h temperature change ({temp_diff_1h_c:+.1f}C)")

        abs_anom = abs(float(temp_anomaly_c))
        if abs_anom >= c.baseline_anomaly_high_c:
            score = max(score, 58.0)
            reasons.append(f"Large baseline temperature deviation ({temp_anomaly_c:+.1f}C)")
            if event_type == "Temperature_Normal":
                event_type = "Thermal_Baseline_Anomaly"
        elif abs_anom >= c.baseline_anomaly_moderate_c:
            score = max(score, 36.0)
            reasons.append(f"Moderate baseline temperature deviation ({temp_anomaly_c:+.1f}C)")
            if event_type == "Temperature_Normal":
                event_type = "Thermal_Baseline_Anomaly"
        elif abs(float(temp_zscore)) >= c.zscore_elevated:
            score = max(score, min(35.0, abs(float(temp_zscore)) * 10.0))
            reasons.append(f"Statistical temperature Z-score ({temp_zscore:+.2f})")

        return {
            "score": round(float(np.clip(score, 0.0, 100.0)), 2),
            "is_hazard": is_hazard,
            "event_type": event_type,
            "reasons": reasons,
        }
