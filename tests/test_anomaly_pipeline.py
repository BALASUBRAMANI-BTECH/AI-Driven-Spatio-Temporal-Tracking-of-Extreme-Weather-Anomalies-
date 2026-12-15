"""End-to-end integration test from Module 3 features into Module 4 anomaly outputs."""

from __future__ import annotations

import json

import pandas as pd

from src.anomaly_detection.anomaly_pipeline import WeatherAnomalyDetectionPipeline
from src.data_collection.processor import WeatherDataProcessor
from src.data_collection.storage import WeatherStorage
from src.data_preprocessing.preprocessing_pipeline import WeatherPreprocessingPipeline
from src.feature_extraction.feature_pipeline import WeatherFeatureExtractionPipeline
from tests.conftest import make_open_meteo_payload


def test_module3_to_module4_pipeline_end_to_end(
    temp_settings, sample_locations
) -> None:
    # 1. Seed Module 1 -> Module 2 -> Module 3 offline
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

    # 2. Run Module 4
    models_dir = temp_settings.project_root / "models" / "anomaly_detection"
    result = WeatherAnomalyDetectionPipeline(
        settings=temp_settings, contamination=0.05
    ).run(models_dir=models_dir)

    anomalies_csv = temp_settings.data_processed_dir / "detected_weather_anomalies.csv"
    comparison_csv = temp_settings.data_processed_dir / "anomaly_model_comparison.csv"
    report_json = temp_settings.data_processed_dir / "anomaly_detection_report.json"
    reports_dir = temp_settings.data_processed_dir / "anomaly_reports"

    assert anomalies_csv.is_file()
    assert comparison_csv.is_file()
    assert report_json.is_file()
    assert (models_dir / "isolation_forest.joblib").is_file()
    assert (models_dir / "local_outlier_factor.joblib").is_file()
    assert (models_dir / "one_class_svm.joblib").is_file()
    assert (models_dir / "model_config.json").is_file()

    for plot_name in (
        "normal_vs_anomaly_distribution.png",
        "temperature_anomaly_graph.png",
        "rainfall_anomaly_graph.png",
        "wind_speed_anomaly_graph.png",
        "anomaly_score_distribution.png",
        "model_comparison_chart.png",
        "geographical_anomaly_distribution.png",
    ):
        plot_file = reports_dir / plot_name
        assert plot_file.is_file() and plot_file.stat().st_size > 0

    anomalies_df = pd.read_csv(anomalies_csv)
    comparison_df = pd.read_csv(comparison_csv)
    assert len(anomalies_df) == 3 * 48 * 2
    assert set(anomalies_df["anomaly_prediction"].unique()).issubset({0, 1})
    assert set(comparison_df["model_name"]) == {
        "IsolationForest",
        "LocalOutlierFactor",
        "OneClassSVM",
    }

    report_data = json.loads(report_json.read_text(encoding="utf-8"))
    assert report_data["primary_model"] == "IsolationForest"
    assert "MODULE 4: AI-BASED WEATHER ANOMALY DETECTION - SUMMARY REPORT" in result["cli_summary"]
