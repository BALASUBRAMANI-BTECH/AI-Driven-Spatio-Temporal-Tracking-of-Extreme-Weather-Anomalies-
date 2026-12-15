"""End-to-end tests for Module 2 WeatherPreprocessingPipeline and outputs."""

from __future__ import annotations

import json

import pandas as pd

from src.data_collection.processor import WeatherDataProcessor
from src.data_collection.storage import WeatherStorage
from src.data_preprocessing.preprocessing_pipeline import WeatherPreprocessingPipeline
from tests.conftest import make_open_meteo_payload


def test_preprocessing_pipeline_end_to_end_outputs(
    temp_settings, sample_locations
) -> None:
    # Seed Module 1 outputs via Module 1 processor & storage (without internet)
    storage = WeatherStorage(temp_settings)
    m1_processor = WeatherDataProcessor()

    hist_payloads = []
    fc_payloads = []
    for loc in sample_locations[:3]:
        hp = make_open_meteo_payload(loc, with_missing=True, start_date="2026-11-10")
        hp["_collection_metadata"] = {
            "collected_at": "2026-12-08T10:00:00+00:00",
            "dataset_type": "historical",
            "source": "open-meteo-archive",
            "location": loc.to_dict(),
        }
        hist_payloads.append(hp)

        fp = make_open_meteo_payload(loc, with_missing=False, start_date="2026-12-08")
        fp["_collection_metadata"] = {
            "collected_at": "2026-12-08T10:00:00+00:00",
            "dataset_type": "forecast",
            "source": "open-meteo-forecast",
            "location": loc.to_dict(),
        }
        fc_payloads.append(fp)

    hist_df, _ = m1_processor.responses_to_dataframe(hist_payloads, "historical")
    fc_df, _ = m1_processor.responses_to_dataframe(fc_payloads, "forecast")
    storage.save_processed_dataset(hist_df, "historical", export_netcdf=False)
    storage.save_processed_dataset(fc_df, "forecast", export_netcdf=False)

    # Run Module 2 pipeline
    pipeline = WeatherPreprocessingPipeline(settings=temp_settings)
    result = pipeline.run(source_mode="csv")

    cleaned_path = temp_settings.data_processed_dir / "cleaned_weather_data.csv"
    ml_path = temp_settings.data_processed_dir / "ml_ready_weather_data.csv"
    artifacts_dir = temp_settings.data_processed_dir / "preprocessing_artifacts"
    reports_dir = temp_settings.data_processed_dir / "reports"

    assert cleaned_path.is_file()
    assert ml_path.is_file()
    assert (artifacts_dir / "preprocessing_config.json").is_file()
    assert (artifacts_dir / "standard_scaler.joblib").is_file()
    assert (artifacts_dir / "minmax_scaler.joblib").is_file()
    assert (artifacts_dir / "location_encoder.joblib").is_file()

    assert (reports_dir / "data_quality_report.json").is_file()
    assert (reports_dir / "data_quality_report.md").is_file()
    for plot_name in (
        "missing_values_distribution.png",
        "temperature_distribution.png",
        "rainfall_distribution.png",
        "wind_speed_distribution.png",
        "correlation_heatmap.png",
    ):
        plot_file = reports_dir / plot_name
        assert plot_file.is_file() and plot_file.stat().st_size > 0

    cleaned_loaded = pd.read_csv(cleaned_path)
    ml_loaded = pd.read_csv(ml_path)
    assert len(cleaned_loaded) == 3 * 48 * 2
    assert len(ml_loaded) == len(cleaned_loaded)

    report_json = json.loads(
        (reports_dir / "data_quality_report.json").read_text(encoding="utf-8")
    )
    assert report_json["records_processed_successfully"] == len(cleaned_loaded)
    assert "MODULE 2: WEATHER DATA PREPROCESSING - SUMMARY REPORT" in result["cli_summary"]
