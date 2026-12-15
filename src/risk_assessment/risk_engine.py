"""Transparent configurable 0-100 Weather Risk Scoring Engine."""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.risk_assessment.atmospheric_risk import AtmosphericRiskEvaluator
from src.risk_assessment.exceptions import RiskInputValidationError
from src.risk_assessment.rainfall_risk import RainfallRiskEvaluator
from src.risk_assessment.temperature_risk import TemperatureRiskEvaluator
from src.risk_assessment.wind_risk import WindRiskEvaluator


@dataclass(frozen=True)
class RiskScoreWeights:
    """Weights summing to 100 points for transparent non-probabilistic risk scoring."""

    weather_threshold_max_pts: float = 40.0
    ml_anomaly_max_pts: float = 25.0
    duration_max_pts: float = 15.0
    spatial_coverage_max_pts: float = 10.0
    forecast_confidence_max_pts: float = 10.0
    multi_hazard_bonus_per_domain: float = 5.0

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def score_to_risk_category(score: float) -> str:
    """Map normalized 0-100 risk score into application scoring bands (not official warnings)."""
    if score >= 80.0:
        return "Extreme"
    if score >= 60.0:
        return "High"
    if score >= 40.0:
        return "Moderate"
    if score >= 20.0:
        return "Low"
    return "Normal"


class WeatherRiskEngine:
    """Integrates domain risks, ML anomaly evidence, duration, space & confidence."""

    def __init__(
        self,
        weights: RiskScoreWeights | None = None,
        temp_evaluator: TemperatureRiskEvaluator | None = None,
        rain_evaluator: RainfallRiskEvaluator | None = None,
        wind_evaluator: WindRiskEvaluator | None = None,
        atmos_evaluator: AtmosphericRiskEvaluator | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.weights = weights or RiskScoreWeights()
        self.temp_evaluator = temp_evaluator or TemperatureRiskEvaluator()
        self.rain_evaluator = rain_evaluator or RainfallRiskEvaluator()
        self.wind_evaluator = wind_evaluator or WindRiskEvaluator()
        self.atmos_evaluator = atmos_evaluator or AtmosphericRiskEvaluator()
        self.logger = logger or logging.getLogger(__name__)

    def evaluate_dataset(
        self,
        anomalies_df: pd.DataFrame,
        tracks_df: pd.DataFrame | None = None,
        forecast_df: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Merge Modules 4, 5, and 6 inputs and calculate transparent 0-100 risk scores."""
        if anomalies_df.empty:
            raise RiskInputValidationError("Module 4 anomaly dataset is empty.")

        for col in ("timestamp", "location_name", "latitude", "longitude", "anomaly_score"):
            if col not in anomalies_df.columns:
                raise RiskInputValidationError(
                    f"Missing required column '{col}' in anomaly input."
                )

        working = anomalies_df.copy()
        working["timestamp"] = pd.to_datetime(working["timestamp"], utc=True, errors="coerce")
        working["latitude"] = pd.to_numeric(working["latitude"], errors="coerce")
        working["longitude"] = pd.to_numeric(working["longitude"], errors="coerce")

        valid_mask = (
            working["timestamp"].notna()
            & working["location_name"].notna()
            & working["latitude"].between(-90.0, 90.0)
            & working["longitude"].between(-180.0, 180.0)
        )
        if not valid_mask.all():
            dropped = int((~valid_mask).sum())
            self.logger.warning("Dropped %d invalid row(s) during risk assessment", dropped)
            working = working.loc[valid_mask].copy()

        if working.empty:
            raise RiskInputValidationError("No valid records remaining for risk scoring.")

        if "dataset_type" not in working.columns:
            working["dataset_type"] = "forecast"

        # Merge Module 5 tracking context (track_id, duration, nearby stations)
        working = self._merge_module5_tracks(working, tracks_df)
        # Merge Module 6 forecast context (forecast_raw_score, risk_classification)
        working = self._merge_module6_forecast(working, forecast_df)

        # Calculate forecast lead hours relative to earliest forecast timestamp
        fc_mask = working["dataset_type"] == "forecast"
        fc_start = (
            working.loc[fc_mask, "timestamp"].min()
            if fc_mask.any()
            else working["timestamp"].min()
        )

        w = self.weights
        results: list[dict[str, Any]] = []

        for _, row in working.iterrows():
            t_res = self.temp_evaluator.evaluate(
                temperature_c=float(row.get("temperature_2m", 25.0)),
                temp_diff_1h_c=float(row.get("temperature_difference", 0.0)),
                temp_anomaly_c=float(row.get("temperature_anomaly_baseline", 0.0)),
                temp_zscore=float(row.get("temp_zscore", 0.0)),
            )
            r_res = self.rain_evaluator.evaluate(
                precip_1h_mm=float(row.get("precipitation", 0.0)),
                precip_24h_mm=float(row.get("precipitation_accum_24h", 0.0)),
                consecutive_wet_hours=int(row.get("consecutive_precip_hours", 0)),
                precip_zscore=float(row.get("precip_zscore", 0.0)),
            )
            w_res = self.wind_evaluator.evaluate(
                wind_speed_kmh=float(row.get("wind_speed_10m", 0.0)),
                wind_variation_1h_kmh=float(row.get("wind_speed_variation", 0.0)),
                wind_zscore=float(row.get("wind_speed_zscore", 0.0)),
            )
            a_res = self.atmos_evaluator.evaluate(
                pressure_zscore=float(row.get("pressure_zscore", 0.0)),
                pressure_tendency_3h_hpa=float(row.get("pressure_tendency_3h", 0.0)),
                relative_humidity_pct=float(row.get("relative_humidity_2m", 60.0)),
                humidity_zscore=float(row.get("humidity_zscore", 0.0)),
            )

            domain_scores = {
                "Temperature": t_res["score"],
                "Rainfall": r_res["score"],
                "Wind": w_res["score"],
                "Atmospheric": a_res["score"],
            }
            domain_events = {
                "Temperature": t_res["event_type"],
                "Rainfall": r_res["event_type"],
                "Wind": w_res["event_type"],
                "Atmospheric": a_res["event_type"],
            }
            hazard_domains = sum(
                1 for res in (t_res, r_res, w_res, a_res) if res["is_hazard"]
            )
            is_met_hazard = hazard_domains > 0

            # 1. Weather threshold component (0-40)
            max_domain_score = max(domain_scores.values())
            bonus = max(0, hazard_domains - 1) * w.multi_hazard_bonus_per_domain
            weather_comp = min(
                w.weather_threshold_max_pts,
                (max_domain_score / 100.0) * w.weather_threshold_max_pts + bonus,
            )

            # 2. ML anomaly severity component (0-25)
            anom_score = float(np.clip(row.get("anomaly_score", 0.0), 0.0, 1.0))
            ml_pred = int(row.get("anomaly_prediction", 0))
            ml_comp = anom_score * w.ml_anomaly_max_pts
            if ml_pred == 0:
                ml_comp *= 0.6

            # 3. Duration component from Module 5 track duration (0-15)
            dur_hours = float(row.get("track_duration_hours", 0.0))
            dur_comp = min(w.duration_max_pts, (dur_hours / 24.0) * w.duration_max_pts)

            # 4. Spatial coverage component from Module 5 nearby stations (0-10)
            nearby_count = int(row.get("nearby_anomaly_stations_count", 0))
            spatial_comp = min(w.spatial_coverage_max_pts, nearby_count * 3.5)

            # 5. Forecast confidence component (0-10): decays across 7-10 day horizon
            if str(row.get("dataset_type")) == "forecast":
                lead_hours = max(
                    0.0, (row["timestamp"] - fc_start).total_seconds() / 3600.0
                )
                lead_days = lead_hours / 24.0
                conf_factor = max(0.3, 1.0 - (lead_days / 10.0))
                conf_comp = w.forecast_confidence_max_pts * conf_factor
            else:
                lead_hours = 0.0
                conf_comp = w.forecast_confidence_max_pts * 0.8

            raw_total = weather_comp + ml_comp + dur_comp + spatial_comp + conf_comp
            # Keep pure non-hazardous statistical ML anomalies capped below High hazard
            if not is_met_hazard and ml_pred == 1 and raw_total >= 60.0:
                raw_total = 55.0

            risk_score = round(float(np.clip(raw_total, 0.0, 100.0)), 2)
            risk_cat = score_to_risk_category(risk_score)

            dominant_domain = max(domain_scores, key=domain_scores.get)  # type: ignore[arg-type]
            if domain_scores[dominant_domain] > 0.0:
                dominant_event = domain_events[dominant_domain]
            elif ml_pred == 1:
                dominant_event = "Multivariate_Statistical_Anomaly"
            else:
                dominant_event = "Normal_Conditions"

            all_reasons = (
                t_res["reasons"]
                + r_res["reasons"]
                + w_res["reasons"]
                + a_res["reasons"]
            )
            explanation = (
                f"score={risk_score} ({risk_cat}) [weather={weather_comp:.1f}, "
                f"ml={ml_comp:.1f}, dur={dur_comp:.1f}, space={spatial_comp:.1f}, "
                f"conf={conf_comp:.1f}] | {'; '.join(all_reasons) if all_reasons else 'Within normal range'}"
            )

            results.append(
                {
                    "temperature_risk_score": t_res["score"],
                    "rainfall_risk_score": r_res["score"],
                    "wind_risk_score": w_res["score"],
                    "atmospheric_risk_score": a_res["score"],
                    "weather_threshold_component": round(weather_comp, 2),
                    "ml_anomaly_component": round(ml_comp, 2),
                    "duration_component": round(dur_comp, 2),
                    "spatial_coverage_component": round(spatial_comp, 2),
                    "forecast_confidence_component": round(conf_comp, 2),
                    "forecast_horizon_hours": round(lead_hours, 2),
                    "risk_score": risk_score,
                    "risk_category": risk_cat,
                    "dominant_event_type": dominant_event,
                    "is_statistical_anomaly": bool(ml_pred == 1),
                    "is_meteorological_hazard": bool(is_met_hazard),
                    "is_official_weather_warning": False,
                    "score_explanation": explanation,
                }
            )

        res_df = pd.DataFrame(results, index=working.index)
        overlap_cols = [c for c in res_df.columns if c in working.columns]
        if overlap_cols:
            working = working.drop(columns=overlap_cols)
        combined = pd.concat([working, res_df], axis=1)
        self.logger.info(
            "Risk scoring complete for %d records: %s",
            len(combined),
            combined["risk_category"].value_counts().to_dict(),
        )
        return combined

    @staticmethod
    def _merge_module5_tracks(
        df: pd.DataFrame, tracks_df: pd.DataFrame | None
    ) -> pd.DataFrame:
        out = df.copy()
        if tracks_df is not None and not tracks_df.empty:
            trk = tracks_df.copy()
            trk["timestamp"] = pd.to_datetime(trk["timestamp"], utc=True, errors="coerce")
            cols = [
                c
                for c in (
                    "location_name",
                    "timestamp",
                    "dataset_type",
                    "track_id",
                    "cluster_id",
                    "track_duration_hours",
                    "nearby_anomaly_stations_count",
                    "lifecycle_status",
                )
                if c in trk.columns
            ]
            join_keys = [
                k for k in ("location_name", "timestamp", "dataset_type") if k in cols
            ]
            trk_dedup = trk[cols].drop_duplicates(subset=join_keys, keep="last")
            out = out.merge(trk_dedup, on=join_keys, how="left")

        for col, default_val in (
            ("track_id", "NONE"),
            ("cluster_id", "NONE"),
            ("track_duration_hours", 0.0),
            ("nearby_anomaly_stations_count", 0),
            ("lifecycle_status", "none"),
        ):
            if col not in out.columns:
                out[col] = default_val
            else:
                out[col] = out[col].fillna(default_val)
        return out

    @staticmethod
    def _merge_module6_forecast(
        df: pd.DataFrame, forecast_df: pd.DataFrame | None
    ) -> pd.DataFrame:
        out = df.copy()
        if forecast_df is None or forecast_df.empty:
            return out

        fc = forecast_df.copy()
        fc["timestamp"] = pd.to_datetime(fc["timestamp"], utc=True, errors="coerce")
        fc_cols = [
            c
            for c in (
                "location_name",
                "timestamp",
                "risk_classification",
                "forecast_temp_anomaly_c",
            )
            if c in fc.columns
        ]
        if len(fc_cols) <= 2:
            return out
        fc_dedup = fc[fc_cols].drop_duplicates(
            subset=["location_name", "timestamp"], keep="last"
        )
        out = out.merge(fc_dedup, on=["location_name", "timestamp"], how="left")
        return out

    def get_methodology_config(self) -> dict[str, Any]:
        """Return documented scoring weights, bands, and domain thresholds."""
        return {
            "weights": self.weights.to_dict(),
            "scoring_bands": {
                "0-19": "Normal",
                "20-39": "Low",
                "40-59": "Moderate",
                "60-79": "High",
                "80-100": "Extreme",
            },
            "methodology_note": (
                "Risk score (0-100) combines weather thresholds (40), ML anomaly score (25), "
                "track duration (15), spatial coverage (10), and forecast lead confidence (10). "
                "It is an application triage score, NOT a calibrated probability or official warning."
            ),
            "domain_thresholds": {
                "temperature": self.temp_evaluator.config.to_dict(),
                "rainfall": self.rain_evaluator.config.to_dict(),
                "wind": self.wind_evaluator.config.to_dict(),
                "atmospheric": self.atmos_evaluator.config.to_dict(),
            },
        }
