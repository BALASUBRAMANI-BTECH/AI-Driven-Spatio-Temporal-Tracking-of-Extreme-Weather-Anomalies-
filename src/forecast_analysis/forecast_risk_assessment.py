"""Configurable 5-tier medium-range forecast risk assessment."""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from typing import Any

import pandas as pd

RISK_ORDER: dict[str, int] = {
    "Normal": 0,
    "Low Risk": 1,
    "Moderate Risk": 2,
    "High Risk": 3,
    "Extreme Risk": 4,
}


@dataclass(frozen=True)
class RiskThresholds:
    """Configurable meteorological and anomaly-evidence risk thresholds."""

    extreme_temp_high_c: float = 45.0
    high_temp_high_c: float = 40.0
    moderate_temp_high_c: float = 36.0

    extreme_temp_low_c: float = 0.0
    high_temp_low_c: float = 4.0
    moderate_temp_low_c: float = 7.0

    extreme_precip_1h_mm: float = 50.0
    high_precip_1h_mm: float = 15.0
    moderate_precip_1h_mm: float = 7.5

    extreme_precip_24h_mm: float = 115.5
    high_precip_24h_mm: float = 64.5
    moderate_precip_24h_mm: float = 30.0

    extreme_wind_kmh: float = 75.0
    high_wind_kmh: float = 50.0
    moderate_wind_kmh: float = 35.0

    extreme_pressure_zscore: float = -3.5
    high_pressure_zscore: float = -2.5
    extreme_pressure_drop_3h_hpa: float = -6.0
    high_pressure_drop_3h_hpa: float = -4.0

    moderate_temp_anomaly_c: float = 4.0
    high_composite_zscore: float = 3.0
    moderate_composite_zscore: float = 2.5
    low_composite_zscore: float = 1.8

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


class ForecastRiskAssessor:
    """Assigns Normal / Low Risk / Moderate Risk / High Risk / Extreme Risk levels.

    Explicitly separates statistical ML anomalies, potential meteorological hazards,
    and official weather warnings (never claiming to issue official warnings).
    """

    def __init__(
        self,
        thresholds: RiskThresholds | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.thresholds = thresholds or RiskThresholds()
        self.logger = logger or logging.getLogger(__name__)

    def assess(
        self,
        forecast_scored_df: pd.DataFrame,
        tracks_df: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Merge Module 5 forecast tracks and classify 5-tier forecast risk."""
        out = forecast_scored_df.copy()
        out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True)

        # Attach Module 5 forecast tracking context when available
        if tracks_df is not None and not tracks_df.empty:
            trk_cols = [
                c
                for c in (
                    "location_name",
                    "timestamp",
                    "track_id",
                    "cluster_id",
                    "track_duration_hours",
                    "score_trend",
                    "lifecycle_status",
                )
                if c in tracks_df.columns
            ]
            trk_subset = tracks_df[trk_cols].drop_duplicates(
                subset=["location_name", "timestamp"], keep="last"
            )
            out = out.merge(
                trk_subset, on=["location_name", "timestamp"], how="left"
            )
        for col, default_val in (
            ("track_id", "NONE"),
            ("cluster_id", "NONE"),
            ("track_duration_hours", 0.0),
            ("score_trend", "none"),
            ("lifecycle_status", "none"),
        ):
            if col not in out.columns:
                out[col] = default_val
            else:
                out[col] = out[col].fillna(default_val)

        t = self.thresholds
        risk_levels: list[str] = []
        is_stat_anom: list[bool] = []
        is_pot_hazard: list[bool] = []
        risk_categories: list[str] = []
        rationales: list[str] = []

        for _, row in out.iterrows():
            temp = float(row.get("temperature_2m", 25.0))
            precip = float(row.get("precipitation", 0.0))
            precip_24h = float(row.get("precipitation_accum_24h", precip))
            wind = float(row.get("wind_speed_10m", 0.0))
            press_z = float(row.get("pressure_zscore", 0.0))
            press_drop_3h = float(row.get("pressure_tendency_3h", 0.0))
            temp_anom = abs(float(row.get("temperature_anomaly_baseline", 0.0)))
            comp_z = float(row.get("composite_anomaly_zscore", 0.0))
            ml_anom = int(row.get("anomaly_prediction", 0))
            ml_score = float(row.get("anomaly_score", 0.0))

            ext_hits = self._extreme_hits(
                temp, precip, precip_24h, wind, press_z, press_drop_3h, t
            )
            high_hits = self._high_hits(
                temp, precip, precip_24h, wind, press_z, press_drop_3h, t
            )
            mod_hits = self._moderate_hits(
                temp, precip, precip_24h, wind, temp_anom, t
            )

            if ext_hits or (len(high_hits) >= 2 and ml_anom == 1):
                risk = "Extreme Risk"
                hazard = True
                cat = "Potential_Extreme_Meteorological_Hazard"
                why = "; ".join(ext_hits or high_hits)
            elif high_hits or (mod_hits and ml_anom == 1 and comp_z >= t.high_composite_zscore):
                risk = "High Risk"
                hazard = True
                cat = "Potential_High_Meteorological_Hazard"
                why = "; ".join(high_hits or mod_hits)
            elif mod_hits:
                risk = "Moderate Risk"
                hazard = True
                cat = "Potential_Moderate_Meteorological_Hazard"
                why = "; ".join(mod_hits)
            elif ml_anom == 1 and ml_score >= 0.70 and comp_z >= t.moderate_composite_zscore:
                risk = "Moderate Risk"
                hazard = False
                cat = "Statistical_Forecast_Anomaly"
                why = f"Elevated ML forecast anomaly (score={ml_score:.2f}, z={comp_z:.2f}) without severe physical hazard thresholds"
            elif ml_anom == 1 or comp_z >= t.low_composite_zscore:
                risk = "Low Risk"
                hazard = False
                cat = "Statistical_Forecast_Anomaly"
                why = (
                    f"Mild statistical deviation in forecast (ml_anom={ml_anom}, "
                    f"score={ml_score:.2f}, z={comp_z:.2f}); non-hazardous"
                )
            else:
                risk = "Normal"
                hazard = False
                cat = "Normal"
                why = "Forecast within expected historical range"

            risk_levels.append(risk)
            is_stat_anom.append(bool(ml_anom == 1))
            is_pot_hazard.append(hazard)
            risk_categories.append(cat)
            rationales.append(why)

        out["risk_classification"] = risk_levels
        out["risk_rank"] = out["risk_classification"].map(RISK_ORDER).astype(int)
        out["is_statistical_anomaly"] = is_stat_anom
        out["is_potential_meteorological_hazard"] = is_pot_hazard
        out["is_official_weather_warning"] = False
        out["risk_category"] = risk_categories
        out["risk_rationale"] = rationales

        self.logger.info(
            "Forecast risk assessment complete: %s",
            out["risk_classification"].value_counts().to_dict(),
        )
        return out

    @staticmethod
    def build_location_summary(
        assessed_df: pd.DataFrame,
        trends_df: pd.DataFrame,
        comparison_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Create per-location medium-range forecast summary connecting Modules 1-6."""
        rows: list[dict[str, Any]] = []
        for loc, grp in assessed_df.groupby("location_name", sort=True):
            max_rank_idx = grp["risk_rank"].idxmax()
            highest_risk = str(grp.loc[max_rank_idx, "risk_classification"])
            active_tracks = sorted(
                {str(t) for t in grp["track_id"].unique() if str(t) != "NONE"}
            )
            rows.append(
                {
                    "location_name": str(loc),
                    "latitude": round(float(grp["latitude"].iloc[0]), 4),
                    "longitude": round(float(grp["longitude"].iloc[0]), 4),
                    "forecast_start_utc": grp["timestamp"].min().strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "forecast_end_utc": grp["timestamp"].max().strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "forecast_hours": int(len(grp)),
                    "temp_mean_c": round(float(grp["temperature_2m"].mean()), 2),
                    "temp_min_c": round(float(grp["temperature_2m_min"].min()), 2),
                    "temp_max_c": round(float(grp["temperature_2m_max"].max()), 2),
                    "total_precip_mm": round(float(grp["precipitation"].sum()), 2),
                    "wind_mean_kmh": round(float(grp["wind_speed_10m"].mean()), 2),
                    "wind_max_kmh": round(float(grp["wind_speed_10m"].max()), 2),
                    "humidity_mean_pct": round(float(grp["relative_humidity_2m"].mean()), 2),
                    "pressure_mean_hpa": round(float(grp["surface_pressure"].mean()), 2),
                    "cloud_cover_mean_pct": round(float(grp["cloud_cover"].mean()), 2),
                    "forecast_anomalies_detected": int(grp["anomaly_prediction"].sum()),
                    "potential_hazards_count": int(
                        grp["is_potential_meteorological_hazard"].sum()
                    ),
                    "max_anomaly_score": round(float(grp["anomaly_score"].max()), 4),
                    "highest_risk_level": highest_risk,
                    "module5_active_tracks": ", ".join(active_tracks) if active_tracks else "none",
                    "module5_tracks_count": len(active_tracks),
                }
            )

        summary_df = pd.DataFrame(rows)
        if not trends_df.empty:
            summary_df = summary_df.merge(
                trends_df[
                    [
                        "location_name",
                        "temp_trend_c_per_day",
                        "max_24h_precip_mm",
                        "unusual_trend_flags",
                    ]
                ],
                on="location_name",
                how="left",
            )
        if not comparison_df.empty:
            summary_df = summary_df.merge(
                comparison_df[
                    ["location_name", "temp_anomaly_mean_c", "baseline_status"]
                ],
                on="location_name",
                how="left",
            )
        return summary_df.sort_values("location_name").reset_index(drop=True)

    @staticmethod
    def _extreme_hits(
        temp: float,
        precip: float,
        precip_24h: float,
        wind: float,
        press_z: float,
        press_drop_3h: float,
        t: RiskThresholds,
    ) -> list[str]:
        hits: list[str] = []
        if temp >= t.extreme_temp_high_c:
            hits.append(f"extreme_heat({temp:.1f}C)")
        if temp <= t.extreme_temp_low_c:
            hits.append(f"extreme_cold({temp:.1f}C)")
        if precip >= t.extreme_precip_1h_mm:
            hits.append(f"extreme_rain({precip:.1f}mm/h)")
        if precip_24h >= t.extreme_precip_24h_mm:
            hits.append(f"extreme_24h_rain({precip_24h:.1f}mm)")
        if wind >= t.extreme_wind_kmh:
            hits.append(f"extreme_wind({wind:.1f}km/h)")
        if press_z <= t.extreme_pressure_zscore:
            hits.append(f"extreme_pressure_drop(z={press_z:.2f})")
        if press_drop_3h <= t.extreme_pressure_drop_3h_hpa:
            hits.append(f"rapid_barometric_fall({press_drop_3h:.1f}hPa/3h)")
        return hits

    @staticmethod
    def _high_hits(
        temp: float,
        precip: float,
        precip_24h: float,
        wind: float,
        press_z: float,
        press_drop_3h: float,
        t: RiskThresholds,
    ) -> list[str]:
        hits: list[str] = []
        if temp >= t.high_temp_high_c:
            hits.append(f"high_heat({temp:.1f}C)")
        if temp <= t.high_temp_low_c:
            hits.append(f"high_cold({temp:.1f}C)")
        if precip >= t.high_precip_1h_mm:
            hits.append(f"heavy_rain({precip:.1f}mm/h)")
        if precip_24h >= t.high_precip_24h_mm:
            hits.append(f"heavy_24h_rain({precip_24h:.1f}mm)")
        if wind >= t.high_wind_kmh:
            hits.append(f"gale_wind({wind:.1f}km/h)")
        if press_z <= t.high_pressure_zscore:
            hits.append(f"low_pressure_anomaly(z={press_z:.2f})")
        if press_drop_3h <= t.high_pressure_drop_3h_hpa:
            hits.append(f"pressure_fall({press_drop_3h:.1f}hPa/3h)")
        return hits

    @staticmethod
    def _moderate_hits(
        temp: float,
        precip: float,
        precip_24h: float,
        wind: float,
        temp_anom: float,
        t: RiskThresholds,
    ) -> list[str]:
        hits: list[str] = []
        if temp >= t.moderate_temp_high_c:
            hits.append(f"elevated_heat({temp:.1f}C)")
        if temp <= t.moderate_temp_low_c:
            hits.append(f"cold_stress({temp:.1f}C)")
        if precip >= t.moderate_precip_1h_mm:
            hits.append(f"moderate_rain({precip:.1f}mm/h)")
        if precip_24h >= t.moderate_precip_24h_mm:
            hits.append(f"moderate_24h_rain({precip_24h:.1f}mm)")
        if wind >= t.moderate_wind_kmh:
            hits.append(f"strong_wind({wind:.1f}km/h)")
        if temp_anom >= t.moderate_temp_anomaly_c:
            hits.append(f"temp_baseline_deviation({temp_anom:.1f}C)")
        return hits

    def get_config(self) -> dict[str, Any]:
        return {
            "risk_levels": list(RISK_ORDER.keys()),
            "thresholds": self.thresholds.to_dict(),
            "disclaimer": (
                "Experimental AI forecast anomaly & risk assessment only; does NOT "
                "constitute an official meteorological warning."
            ),
        }
