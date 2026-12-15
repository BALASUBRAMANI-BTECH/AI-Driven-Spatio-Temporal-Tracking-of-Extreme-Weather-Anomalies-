"""Rainfall risk evaluator (heavy hourly rain, 24h accumulation, persistent wet streaks)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class RainfallRiskConfig:
    """Configurable rainfall risk thresholds (mm/h, mm/24h, consecutive wet hours)."""

    extreme_1h_mm: float = 50.0
    high_1h_mm: float = 15.0
    moderate_1h_mm: float = 7.5

    extreme_24h_mm: float = 115.5
    high_24h_mm: float = 64.5
    moderate_24h_mm: float = 30.0

    persistent_hours_moderate: int = 6
    persistent_hours_high: int = 12
    zscore_elevated: float = 2.0

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


class RainfallRiskEvaluator:
    """Evaluates heavy rainfall, cumulative accumulation, and persistent rain risks."""

    def __init__(self, config: RainfallRiskConfig | None = None) -> None:
        self.config = config or RainfallRiskConfig()

    def evaluate(
        self,
        precip_1h_mm: float,
        precip_24h_mm: float = 0.0,
        consecutive_wet_hours: int = 0,
        precip_zscore: float = 0.0,
    ) -> dict[str, Any]:
        c = self.config
        score = 0.0
        reasons: list[str] = []
        is_hazard = False
        event_type = "Rainfall_Normal"

        if precip_1h_mm >= c.extreme_1h_mm or precip_24h_mm >= c.extreme_24h_mm:
            score = max(score, 92.0)
            is_hazard = True
            event_type = "Extreme_Rainfall"
            reasons.append(
                f"Extreme rainfall (1h={precip_1h_mm:.1f}mm, 24h={precip_24h_mm:.1f}mm)"
            )
        elif precip_1h_mm >= c.high_1h_mm or precip_24h_mm >= c.high_24h_mm:
            score = max(score, 74.0)
            is_hazard = True
            event_type = "Heavy_Rainfall"
            reasons.append(
                f"Heavy rainfall (1h={precip_1h_mm:.1f}mm, 24h={precip_24h_mm:.1f}mm)"
            )
        elif precip_1h_mm >= c.moderate_1h_mm or precip_24h_mm >= c.moderate_24h_mm:
            score = max(score, 50.0)
            is_hazard = True
            event_type = "Moderate_Rainfall"
            reasons.append(
                f"Moderate rainfall (1h={precip_1h_mm:.1f}mm, 24h={precip_24h_mm:.1f}mm)"
            )

        if consecutive_wet_hours >= c.persistent_hours_high:
            score = max(score, 62.0)
            is_hazard = True
            if event_type == "Rainfall_Normal":
                event_type = "Persistent_Rainfall"
            reasons.append(f"Persistent rainfall streak ({consecutive_wet_hours}h)")
        elif consecutive_wet_hours >= c.persistent_hours_moderate and precip_1h_mm > 0.0:
            score = max(score, 42.0)
            if event_type == "Rainfall_Normal":
                event_type = "Persistent_Rainfall"
            reasons.append(f"Extended rainfall episode ({consecutive_wet_hours}h)")

        if precip_1h_mm > 0.0 and precip_zscore >= c.zscore_elevated:
            score = max(score, min(38.0, precip_zscore * 8.0))
            reasons.append(f"Elevated rainfall Z-score (+{precip_zscore:.2f})")
            if event_type == "Rainfall_Normal":
                event_type = "Unusual_Rainfall_Pattern"

        return {
            "score": round(float(np.clip(score, 0.0, 100.0)), 2),
            "is_hazard": is_hazard,
            "event_type": event_type,
            "reasons": reasons,
        }
