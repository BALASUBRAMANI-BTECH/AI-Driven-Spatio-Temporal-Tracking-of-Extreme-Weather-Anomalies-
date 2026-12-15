"""Wind risk evaluator (sustained high wind, rapid gusts/shifts)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class WindRiskConfig:
    """Configurable wind speed and gust-change thresholds (km/h)."""

    extreme_wind_kmh: float = 75.0
    high_wind_kmh: float = 50.0
    moderate_wind_kmh: float = 35.0
    rapid_wind_change_kmh: float = 15.0
    zscore_elevated: float = 2.0

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


class WindRiskEvaluator:
    """Evaluates hazardous wind speed and rapid wind surge risks."""

    def __init__(self, config: WindRiskConfig | None = None) -> None:
        self.config = config or WindRiskConfig()

    def evaluate(
        self,
        wind_speed_kmh: float,
        wind_variation_1h_kmh: float = 0.0,
        wind_zscore: float = 0.0,
    ) -> dict[str, Any]:
        c = self.config
        score = 0.0
        reasons: list[str] = []
        is_hazard = False
        event_type = "Wind_Normal"

        if wind_speed_kmh >= c.extreme_wind_kmh:
            score = max(score, 90.0)
            is_hazard = True
            event_type = "Extreme_Wind"
            reasons.append(f"Extreme wind speed ({wind_speed_kmh:.1f} km/h)")
        elif wind_speed_kmh >= c.high_wind_kmh:
            score = max(score, 72.0)
            is_hazard = True
            event_type = "Gale_Wind"
            reasons.append(f"Hazardous gale wind ({wind_speed_kmh:.1f} km/h)")
        elif wind_speed_kmh >= c.moderate_wind_kmh:
            score = max(score, 46.0)
            is_hazard = True
            event_type = "Strong_Wind"
            reasons.append(f"Strong wind speed ({wind_speed_kmh:.1f} km/h)")

        if abs(float(wind_variation_1h_kmh)) >= c.rapid_wind_change_kmh:
            score = min(100.0, max(score, 48.0) + 10.0)
            is_hazard = True
            if event_type == "Wind_Normal":
                event_type = "Rapid_Wind_Surge"
            reasons.append(f"Rapid 1h wind change ({wind_variation_1h_kmh:+.1f} km/h)")

        if wind_zscore >= c.zscore_elevated:
            score = max(score, min(35.0, wind_zscore * 9.0))
            reasons.append(f"Unusual wind Z-score (+{wind_zscore:.2f})")
            if event_type == "Wind_Normal":
                event_type = "Unusual_Wind_Pattern"

        return {
            "score": round(float(np.clip(score, 0.0, 100.0)), 2),
            "is_hazard": is_hazard,
            "event_type": event_type,
            "reasons": reasons,
        }
