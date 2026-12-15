"""Integration tests for Module 7 pipeline, SQLAlchemy DB, and all 8 FastAPI endpoints."""

from __future__ import annotations

import json

import pandas as pd
from fastapi.testclient import TestClient

from src.anomaly_detection.anomaly_pipeline import WeatherAnomalyDetectionPipeline
from src.data_collection.processor import WeatherDataProcessor
from src.data_collection.storage import WeatherStorage
from src.data_preprocessing.preprocessing_pipeline import WeatherPreprocessingPipeline
from src.feature_extraction.feature_pipeline import WeatherFeatureExtractionPipeline
from src.forecast_analysis.forecast_pipeline import MediumRangeForecastPipeline
from src.risk_assessment.api import create_app
from src.risk_assessment.risk_pipeline import WeatherRiskPipeline
from src.spatiotemporal_tracking.tracking_pipeline import SpatioTemporalTrackingPipeline
from tests.conftest import make_open_meteo_payload


def test_modules4_to_7_pipeline_and_fastapi_endpoints(
    temp_settings, sample_locations
) -> None:
    # Seed Modules 1 -> 6 offline
    storage = WeatherStorage(temp_settings)
    m1_proc = WeatherDataProcessor()
    hist_payloads, fc_payloads = [], []
    for loc in sample_locations[:3]:
        hp = make_open_meteo_payload(loc, start_date="2026-11-10")
        hp["_collection_metadata"] = {
            "collected_at": "2026-12-08T10:00:00+00:00",
            "dataset_type": "historical",
            "source": "open-meteo-archive",
            "location": loc.to_dict(),
        }
        hist_payloads.append(hp)

        fp = make_open_meteo_payload(loc, start_date="2026-12-08")
        if loc.name == "Chennai":
            fp["hourly"]["temperature_2m"][-1] = 46.0
            fp["hourly"]["precipitation"][-1] = 56.0
            fp["hourly"]["wind_speed_10m"][-1] = 80.0
        fp["_collection_metadata"] = {
            "collected_at": "2026-12-08T10:00:00+00:00",
            "dataset_type": "forecast",
            "source": "open-meteo-forecast",
            "location": loc.to_dict(),
        }
        fc_payloads.append(fp)

    h_df, _ = m1_proc.responses_to_dataframe(hist_payloads, "historical")
    f_df, _ = m1_proc.responses_to_dataframe(fc_payloads, "forecast")
    storage.save_processed_dataset(h_df, "historical", export_netcdf=False)
    storage.save_processed_dataset(f_df, "forecast", export_netcdf=False)

    WeatherPreprocessingPipeline(settings=temp_settings).run(source_mode="csv")
    WeatherFeatureExtractionPipeline(settings=temp_settings).run()
    models_dir = temp_settings.project_root / "models" / "anomaly_detection"
    WeatherAnomalyDetectionPipeline(
        settings=temp_settings, contamination=0.05
    ).run(models_dir=models_dir)
    SpatioTemporalTrackingPipeline(settings=temp_settings).run(
        output_dir=temp_settings.data_processed_dir / "spatiotemporal"
    )
    MediumRangeForecastPipeline(settings=temp_settings).run(
        models_dir=models_dir,
        output_dir=temp_settings.data_processed_dir / "forecast_analysis",
    )

    # Run Module 7 pipeline with isolated SQLite DB
    db_url = f"sqlite:///{(temp_settings.data_processed_dir / 'risk_assessment' / 'test_risk.db').as_posix()}"
    risk_out_dir = temp_settings.data_processed_dir / "risk_assessment"
    res = WeatherRiskPipeline(
        settings=temp_settings,
        database_url=db_url,
        min_alert_score=20.0,
    ).run(output_dir=risk_out_dir)

    assert (risk_out_dir / "risk_assessment_results.csv").is_file()
    assert (risk_out_dir / "generated_alerts.csv").is_file()
    assert (risk_out_dir / "risk_summary.json").is_file()
    for viz_name in (
        "active_weather_alerts.html",
        "location_wise_risk_map.html",
        "risk_severity_distribution.html",
        "weather_event_category_distribution.html",
        "alert_history_timeline.html",
        "risk_score_trends.html",
    ):
        viz_file = risk_out_dir / "reports" / viz_name
        assert viz_file.is_file() and viz_file.stat().st_size > 0

    assert res["alert_stats"]["created"] >= 1

    # Test all 8 FastAPI endpoints via TestClient
    app = create_app(database_url=db_url, settings=temp_settings)
    client = TestClient(app)

    r_alerts = client.get("/alerts")
    assert r_alerts.status_code == 200
    assert r_alerts.json()["count"] >= 1
    first_alert_id = r_alerts.json()["alerts"][0]["alert_id"]

    r_active = client.get("/alerts/active")
    assert r_active.status_code == 200
    assert r_active.json()["count"] >= 1

    r_loc = client.get("/alerts/location/Chennai")
    assert r_loc.status_code == 200
    assert r_loc.json()["count"] >= 1

    r_detail = client.get(f"/alerts/{first_alert_id}")
    assert r_detail.status_code == 200
    assert len(r_detail.json()["history_entries"]) >= 1

    assert client.get("/alerts/DOES_NOT_EXIST").status_code == 404

    r_summary = client.get("/risk/summary")
    assert r_summary.status_code == 200
    assert r_summary.json()["total_assessed_records"] == 3 * 48 * 2

    r_loc_risk = client.get("/risk/location/Chennai")
    assert r_loc_risk.status_code == 200
    assert r_loc_risk.json()["location_name"] == "Chennai"

    r_gen = client.post(
        "/alerts/generate",
        json={"min_alert_score": 20.0, "dataset_filter": "forecast"},
    )
    assert r_gen.status_code == 201
    assert r_gen.json()["duplicates_prevented"] >= 1

    r_patch = client.patch(
        f"/alerts/{first_alert_id}/status",
        json={
            "status": "Resolved",
            "acknowledged": True,
            "changed_by": "test_operator",
            "reason": "Verified via API",
        },
    )
    assert r_patch.status_code == 200
    assert r_patch.json()["status"] == "Resolved"
    assert r_patch.json()["acknowledged"] is True
    assert len(r_patch.json()["history_entries"]) >= 2
