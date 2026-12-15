"""Transparent weather severity classification distinguishing statistical vs hazardous events."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import pandas as pd

SEVERITY_ORDER: tuple[str, ...] = ("Normal", "Moderate", "Severe", "Extreme")


@dataclass(frozen=True)
class SeverityThresholds:
    """Configurable meteorological thresholds aligned with IMD-style hazard levels."""

    extreme_temp_high_c: float = 45.0
    severe_temp_high_c: float = 40.0
    moderate_temp_high_c: float = 36.0

    extreme_temp_low_c: float = 0.0
    severe_temp_low_c: float = 4.0
    moderate_temp_low_c: float = 7.0

    extreme_precip_1h_mm: float = 50.0
    severe_precip_1h_mm: float = 15.0
    moderate_precip_1h_mm: float = 7.5

    extreme_precip_24h_mm: float = 115.5
    severe_precip_24h_mm: float = 64.5
    moderate_precip_24h_mm: float = 30.0

    extreme_wind_kmh: float = 75.0
    severe_wind_kmh: float = 50.0
    moderate_wind_kmh: float = 35.0

    # Station-relative pressure thresholds (elevation-invariant across coastal & highland cities)
    extreme_pressure_zscore: float = -3.5
    severe_pressure_zscore: float = -2.5
    extreme_pressure_drop_3h_hpa: float = -6.0
    severe_pressure_drop_3h_hpa: float = -4.0

    moderate_temp_anomaly_c: float = 4.0
    severe_composite_zscore: float = 3.0
    moderate_composite_zscore: float = 2.5

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


class WeatherSeverityClassifier:
    """Classifies observations into Normal, Moderate, Severe, or Extreme severity.

    Crucially, an ML statistical anomaly without meteorological hazard indicators
    is NOT automatically promoted to a dangerous weather severity level.
    """

    def __init__(self, thresholds: SeverityThresholds | None = None) -> None:
        self.thresholds = thresholds or SeverityThresholds()

    def classify(self, df: pd.DataFrame) -> pd.DataFrame:
        """Assign ``severity_level``, ``is_meteorological_hazard``, and ``anomaly_category``."""
        out = df.copy()
        t = self.thresholds

        severities: list[str] = []
        hazards: list[bool] = []
        categories: list[str] = []
        rationales: list[str] = []

        for _, row in out.iterrows():
            temp = float(row.get("temperature_2m", 25.0))
            precip = float(row.get("precipitation", 0.0))
            precip_24h = float(row.get("precipitation_accum_24h", precip))
            wind = float(row.get("wind_speed_10m", 0.0))
            pressure_z = float(row.get("pressure_zscore", 0.0))
            press_drop_3h = float(row.get("pressure_tendency_3h", 0.0))
            temp_anom = abs(float(row.get("temperature_anomaly_baseline", 0.0)))
            comp_z = float(row.get("composite_anomaly_zscore", 0.0))
            ml_anom = int(row.get("anomaly_prediction", 0))
            agreement = int(row.get("model_agreement_count", 0))

            extreme_hits = self._check_extreme_hits(
                temp, precip, precip_24h, wind, pressure_z, press_drop_3h, t
            )
            severe_hits = self._check_severe_hits(
                temp, precip, precip_24h, wind, pressure_z, press_drop_3h, t
            )
            moderate_hits = self._check_moderate_hits(
                temp, precip, precip_24h, wind, temp_anom, t
            )

            if extreme_hits or (len(severe_hits) >= 2 and ml_anom == 1):
                sev = "Extreme"
                is_hazard = True
                cat = "Meteorological_Extreme"
                why = "; ".join(extreme_hits or severe_hits)
            elif severe_hits or (
                moderate_hits and agreement >= 2 and comp_z >= t.severe_composite_zscore
            ):
                sev = "Severe"
                is_hazard = True
                cat = "Meteorological_Severe"
                why = "; ".join(severe_hits or moderate_hits)
            elif moderate_hits:
                sev = "Moderate"
                is_hazard = True
                cat = "Meteorological_Moderate"
                why = "; ".join(moderate_hits)
            elif ml_anom == 1 and agreement >= 2 and comp_z >= t.moderate_composite_zscore:
                sev = "Moderate"
                is_hazard = False
                cat = "Statistical_MultiModel_Anomaly"
                why = f"Multi-model consensus ({agreement}/3) with z={comp_z:.2f}, no physical hazard threshold crossed"
            elif ml_anom == 1:
                sev = "Normal"
                is_hazard = False
                cat = "Statistical_Benign"
                why = "ML statistical anomaly without meteorological hazard stress"
            else:
                sev = "Normal"
                is_hazard = False
                cat = "Normal"
                why = "Within normal meteorological and statistical range"

            severities.append(sev)
            hazards.append(is_hazard)
            categories.append(cat)
            rationales.append(why)

        out["severity_level"] = severities
        out["is_meteorological_hazard"] = hazards
        out["anomaly_category"] = categories
        out["severity_rationale"] = rationales
        return out

    @staticmethod
    def _check_extreme_hits(
        temp: float,
        precip: float,
        precip_24h: float,
        wind: float,
        pressure_z: float,
        press_drop_3h: float,
        t: SeverityThresholds,
    ) -> list[str]:
        hits: list[str] = []
        if temp >= t.extreme_temp_high_c:
            hits.append(f"extreme_heat({temp:.1f}C)")
        if temp <= t.extreme_temp_low_c:
            hits.append(f"extreme_cold({temp:.1f}C)")
        if precip >= t.extreme_precip_1h_mm:
            hits.append(f"extreme_hourly_rain({precip:.1f}mm)")
        if precip_24h >= t.extreme_precip_24h_mm:
            hits.append(f"extreme_24h_rain({precip_24h:.1f}mm)")
        if wind >= t.extreme_wind_kmh:
            hits.append(f"extreme_wind({wind:.1f}km/h)")
        if pressure_z <= t.extreme_pressure_zscore:
            hits.append(f"extreme_pressure_anomaly(z={pressure_z:.2f})")
        if press_drop_3h <= t.extreme_pressure_drop_3h_hpa:
            hits.append(f"rapid_pressure_drop({press_drop_3h:.1f}hPa/3h)")
        return hits

    @staticmethod
    def _check_severe_hits(
        temp: float,
        precip: float,
        precip_24h: float,
        wind: float,
        pressure_z: float,
        press_drop_3h: float,
        t: SeverityThresholds,
    ) -> list[str]:
        hits: list[str] = []
        if temp >= t.severe_temp_high_c:
            hits.append(f"severe_heat({temp:.1f}C)")
        if temp <= t.severe_temp_low_c:
            hits.append(f"severe_cold({temp:.1f}C)")
        if precip >= t.severe_precip_1h_mm:
            hits.append(f"heavy_hourly_rain({precip:.1f}mm)")
        if precip_24h >= t.severe_precip_24h_mm:
            hits.append(f"heavy_24h_rain({precip_24h:.1f}mm)")
        if wind >= t.severe_wind_kmh:
            hits.append(f"gale_wind({wind:.1f}km/h)")
        if pressure_z <= t.severe_pressure_zscore:
            hits.append(f"low_pressure_anomaly(z={pressure_z:.2f})")
        if press_drop_3h <= t.severe_pressure_drop_3h_hpa:
            hits.append(f"pressure_drop({press_drop_3h:.1f}hPa/3h)")
        return hits

    @staticmethod
    def _check_moderate_hits(
        temp: float,
        precip: float,
        precip_24h: float,
        wind: float,
        temp_anom: float,
        t: SeverityThresholds,
    ) -> list[str]:
        hits: list[str] = []
        if temp >= t.moderate_temp_high_c:
            hits.append(f"elevated_heat({temp:.1f}C)")
        if temp <= t.moderate_temp_low_c:
            hits.append(f"cold_stress({temp:.1f}C)")
        if precip >= t.moderate_precip_1h_mm:
            hits.append(f"moderate_hourly_rain({precip:.1f}mm)")
        if precip_24h >= t.moderate_precip_24h_mm:
            hits.append(f"moderate_24h_rain({precip_24h:.1f}mm)")
        if wind >= t.moderate_wind_kmh:
            hits.append(f"strong_wind({wind:.1f}km/h)")
        if temp_anom >= t.moderate_temp_anomaly_c:
            hits.append(f"temp_anomaly_shift({temp_anom:.1f}C)")
        return hits

    def get_config(self) -> dict[str, Any]:
        return {
            "severity_levels": list(SEVERITY_ORDER),
            "thresholds": self.thresholds.to_dict(),
            "policy_note": (
                "ML statistical anomalies without physical meteorological hazard "
                "thresholds are labeled Normal/Statistical_Benign rather than "
                "automatically escalated to dangerous weather severity."
            ),
        }
