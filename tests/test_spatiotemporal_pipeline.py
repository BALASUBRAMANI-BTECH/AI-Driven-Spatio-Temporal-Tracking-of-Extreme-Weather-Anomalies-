"""End-to-end integration test from Module 4 anomalies into Module 5 outputs."""

from __future__ import annotations

import json

import pandas as pd

from src.anomaly_detection.anomaly_pipeline import WeatherAnomalyDetectionPipeline
from src.data_collection.processor import WeatherDataProcessor
from src.data_collection.storage import WeatherStorage
from src.data_preprocessing.preprocessing_pipeline import WeatherPreprocessingPipeline
from src.feature_extraction.feature_pipeline import WeatherFeatureExtractionPipeline
from src.spatiotemporal_tracking.tracking_pipeline import SpatioTemporalTrackingPipeline
from tests.conftest import make_open_meteo_payload


def test_module4_to_module5_pipeline_end_to_end(
    temp_settings, sample_locations
) -> None:
    # Seed Modules 1 -> 2 -> 3 -> 4 offline
    storage = WeatherStorage(temp_settings)
    m1_proc = WeatherDataProcessor()
    hist_payloads, fc_payloads = [], []
    for loc in sample_locations[:4]:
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
    WeatherAnomalyDetectionPipeline(
        settings=temp_settings, contamination=0.08
    ).run(models_dir=temp_settings.project_root / "models" / "anomaly_detection")

    # Run Module 5
    out_dir = temp_settings.data_processed_dir / "spatiotemporal"
    result = SpatioTemporalTrackingPipeline(settings=temp_settings).run(
        output_dir=out_dir
    )

    tracks_csv = out_dir / "anomaly_tracks.csv"
    clusters_csv = out_dir / "anomaly_clusters.csv"
    summary_json = out_dir / "tracking_summary.json"
    viz_dir = out_dir / "visualizations"

    assert tracks_csv.is_file()
    assert clusters_csv.is_file()
    assert summary_json.is_file()

    for viz_name in (
        "geographical_anomaly_map.html",
        "geographical_anomaly_map.png",
        "time_based_tracking_map.html",
        "anomaly_intensity_timeline.html",
        "anomaly_intensity_timeline.png",
        "anomaly_cluster_visualization.html",
        "movement_trajectory_visualization.html",
        "location_anomaly_comparison.html",
        "location_anomaly_comparison.png",
    ):
        viz_file = viz_dir / viz_name
        assert viz_file.is_file() and viz_file.stat().st_size > 0

    tracks_df = pd.read_csv(tracks_csv)
    assert len(tracks_df) > 0
    for id_col in ("track_id", "anomaly_id", "location_id", "timestamp", "cluster_id"):
        assert id_col in tracks_df.columns

    summary = json.loads(summary_json.read_text(encoding="utf-8"))
    assert summary["anomalies_tracked"] == len(tracks_df)
    assert summary["movement_analysis"]["status"] == "insufficient_spatial_coverage"
    assert "MODULE 5: SPATIO-TEMPORAL WEATHER ANOMALY TRACKING - SUMMARY REPORT" in result["cli_summary"]
