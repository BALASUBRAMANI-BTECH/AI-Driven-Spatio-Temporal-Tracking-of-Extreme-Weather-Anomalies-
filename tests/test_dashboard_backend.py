"""Tests for Module 8 unified FastAPI backend, JWT authentication, and DB sync."""

from __future__ import annotations

from fastapi.testclient import TestClient

from src.dashboard_backend.app import create_dashboard_app
from src.dashboard_backend.integration_service import SystemIntegrationService
from src.risk_assessment.database import create_db_engine, get_session_factory, init_db


def test_dashboard_auth_and_all_endpoints(temp_settings, sample_locations) -> None:
    # Seed a small synthetic dataset across Modules 1-7 in temp_settings
    from src.anomaly_detection.anomaly_pipeline import WeatherAnomalyDetectionPipeline
    from src.data_collection.processor import WeatherDataProcessor
    from src.data_collection.storage import WeatherStorage
    from src.data_preprocessing.preprocessing_pipeline import WeatherPreprocessingPipeline
    from src.feature_extraction.feature_pipeline import WeatherFeatureExtractionPipeline
    from src.forecast_analysis.forecast_pipeline import MediumRangeForecastPipeline
    from src.risk_assessment.risk_pipeline import WeatherRiskPipeline
    from src.spatiotemporal_tracking.tracking_pipeline import SpatioTemporalTrackingPipeline
    from tests.conftest import make_open_meteo_payload

    storage = WeatherStorage(temp_settings)
    m1_proc = WeatherDataProcessor()
    hist_payloads, fc_payloads = [], []
    for loc in sample_locations[:2]:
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

    db_url = f"sqlite:///{(temp_settings.data_processed_dir / 'dashboard_test.db').as_posix()}"
    WeatherRiskPipeline(settings=temp_settings, database_url=db_url).run(
        output_dir=temp_settings.data_processed_dir / "risk_assessment"
    )

    app = create_dashboard_app(
        database_url=db_url, settings=temp_settings, sync_on_startup=True
    )
    client = TestClient(app)

    # 1. Public health endpoint works without token
    assert client.get("/health").status_code == 200
    assert client.get("/health").json()["database_connected"] is True

    # 2. Protected routes reject unauthenticated requests
    assert client.get("/dashboard/summary").status_code == 401

    # 3. Bad credentials rejected
    assert (
        client.post(
            "/auth/login", json={"username": "admin", "password": "wrong"}
        ).status_code
        == 401
    )

    # 4. Valid login returns JWT token
    login_resp = client.post(
        "/auth/login",
        json={"username": "admin", "password": "WeatherAdmin@2026"},
    )
    assert login_resp.status_code == 200
    token = login_resp.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    assert client.get("/auth/me", headers=headers).json()["username"] == "admin"

    # 5. All dashboard endpoints return live DB records
    summary = client.get("/dashboard/summary", headers=headers)
    assert summary.status_code == 200
    assert summary.json()["total_monitored_locations"] == 2
    assert summary.json()["total_weather_records"] == 2 * 48 * 2

    assert len(client.get("/weather/locations", headers=headers).json()) == 2
    assert len(client.get("/weather/latest", headers=headers).json()) == 2

    anom_page = client.get(
        "/anomalies?anomaly_only=true&page=1&page_size=10", headers=headers
    )
    assert anom_page.status_code == 200
    assert anom_page.json()["total"] >= 1

    assert client.get("/anomalies/summary", headers=headers).status_code == 200

    trk = client.get("/tracking", headers=headers)
    assert trk.status_code == 200
    assert trk.json()["count"] >= 1
    first_tid = trk.json()["items"][0]["track_id"]
    assert client.get(f"/tracking/{first_tid}", headers=headers).status_code == 200

    fc = client.get("/forecast", headers=headers)
    assert fc.status_code == 200
    assert len(fc.json()) == 2 * 48
    assert client.get("/forecast/summary", headers=headers).status_code == 200

    assert client.get("/risk/summary", headers=headers).status_code == 200
    assert len(client.get("/risk/assessments", headers=headers).json()) >= 1
    assert client.get("/alerts/active", headers=headers).status_code == 200
    assert client.post("/auth/logout", headers=headers).status_code == 200
