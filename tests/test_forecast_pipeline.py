"""End-to-end integration test from Modules 1-5 into Module 6 forecast outputs."""

from __future__ import annotations

import json

import pandas as pd

from src.anomaly_detection.anomaly_pipeline import WeatherAnomalyDetectionPipeline
from src.data_collection.processor import WeatherDataProcessor
from src.data_collection.storage import WeatherStorage
from src.data_preprocessing.preprocessing_pipeline import WeatherPreprocessingPipeline
from src.feature_extraction.feature_pipeline import WeatherFeatureExtractionPipeline
from src.forecast_analysis.forecast_pipeline import MediumRangeForecastPipeline
from src.spatiotemporal_tracking.tracking_pipeline import SpatioTemporalTrackingPipeline
from tests.conftest import make_open_meteo_payload


def test_modules1_to_6_pipeline_end_to_end(temp_settings, sample_locations) -> None:
    # Seed Modules 1 -> 2 -> 3 -> 4 -> 5 offline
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

        fp = make_open_meteo_payload(loc, with_missing=True, start_date="2026-12-08")
        # Inject a clear synthetic extreme heat+rain forecast event on final hour for Chennai
        if loc.name == "Chennai":
            fp["hourly"]["temperature_2m"][-1] = 46.0
            fp["hourly"]["precipitation"][-1] = 58.0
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

    # Run Module 6 using saved Module 4 IsolationForest model (no retraining)
    fc_out_dir = temp_settings.data_processed_dir / "forecast_analysis"
    result = MediumRangeForecastPipeline(settings=temp_settings).run(
        models_dir=models_dir,
        output_dir=fc_out_dir,
    )

    anomalies_csv = fc_out_dir / "forecast_anomalies.csv"
    summary_csv = fc_out_dir / "forecast_summary.csv"
    comparison_csv = fc_out_dir / "historical_comparison.csv"
    report_json = fc_out_dir / "forecast_risk_report.json"
    viz_dir = fc_out_dir / "visualizations"

    assert anomalies_csv.is_file()
    assert summary_csv.is_file()
    assert comparison_csv.is_file()
    assert report_json.is_file()

    for plot_name in (
        "temp_forecast_7day.html",
        "rainfall_forecast.html",
        "wind_speed_trends.html",
        "forecast_anomaly_timeline.html",
        "historical_vs_forecast_comparison.html",
        "location_risk_visualization.html",
        "forecast_anomaly_map.html",
    ):
        plot_file = viz_dir / plot_name
        assert plot_file.is_file() and plot_file.stat().st_size > 0

    fc_anom_df = pd.read_csv(anomalies_csv)
    assert len(fc_anom_df) == 3 * 48
    assert "Extreme Risk" in set(fc_anom_df["risk_classification"])
    assert (fc_anom_df["is_official_weather_warning"] == False).all()  # noqa: E712

    report_data = json.loads(report_json.read_text(encoding="utf-8"))
    assert report_data["official_weather_warnings_issued"] is False
    assert report_data["model_used"] == "IsolationForest (pre-trained Module 4)"
    assert "MODULE 6: MEDIUM-RANGE WEATHER FORECAST ANALYSIS - SUMMARY REPORT" in result["cli_summary"]
