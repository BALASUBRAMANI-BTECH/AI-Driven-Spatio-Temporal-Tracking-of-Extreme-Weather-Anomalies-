"""End-to-end integration test from Module 2 outputs into Module 3 outputs."""

from __future__ import annotations

import json

import pandas as pd

from src.data_collection.processor import WeatherDataProcessor
from src.data_collection.storage import WeatherStorage
from src.data_preprocessing.preprocessing_pipeline import WeatherPreprocessingPipeline
from src.feature_extraction.feature_pipeline import WeatherFeatureExtractionPipeline
from tests.conftest import make_open_meteo_payload


def test_module2_to_module3_pipeline_end_to_end(
    temp_settings, sample_locations
) -> None:
    # 1. Seed Module 1 outputs (offline)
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

    # 2. Run Module 2
    WeatherPreprocessingPipeline(settings=temp_settings).run(source_mode="csv")

    # 3. Run Module 3 directly on Module 2's ml_ready_weather_data.csv
    result = WeatherFeatureExtractionPipeline(settings=temp_settings).run()

    assert result["recovered_physical_units"] is True

    features_csv = temp_settings.data_processed_dir / "extracted_weather_features.csv"
    dict_csv = temp_settings.data_processed_dir / "feature_dictionary.csv"
    reports_dir = temp_settings.data_processed_dir / "feature_reports"

    assert features_csv.is_file()
    assert dict_csv.is_file()
    assert (reports_dir / "feature_analysis_report.json").is_file()
    assert (reports_dir / "feature_analysis_report.md").is_file()
    assert (reports_dir / "statistical_summary.csv").is_file()
    assert (reports_dir / "feature_extraction_config.json").is_file()

    for plot_name in (
        "temperature_feature_distribution.png",
        "rainfall_feature_distribution.png",
        "wind_variation_graphs.png",
        "temporal_trend_graphs.png",
        "feature_correlation_heatmap.png",
        "spatial_distribution_visualization.png",
    ):
        plot_path = reports_dir / plot_name
        assert plot_path.is_file() and plot_path.stat().st_size > 0

    out_df = pd.read_csv(features_csv)
    assert len(out_df) == 3 * 48 * 2
    # Confirm physical units were recovered (surface_pressure ~ 1012 hPa, not ~0)
    assert out_df["surface_pressure"].mean() > 900.0
    assert "wind_u_component" in out_df.columns
    assert "composite_anomaly_zscore" in out_df.columns

    cfg = json.loads(
        (reports_dir / "feature_extraction_config.json").read_text(encoding="utf-8")
    )
    assert cfg["spatial_metadata"]["spatial_topology"] == "isolated_city_stations"
    assert "MODULE 3: WEATHER FEATURE EXTRACTION - SUMMARY REPORT" in result["cli_summary"]
