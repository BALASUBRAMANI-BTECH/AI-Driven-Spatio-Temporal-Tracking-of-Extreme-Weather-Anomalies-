"""End-to-end orchestration pipeline for Module 5: Spatio-Temporal Anomaly Tracking."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from config.settings import Settings, get_settings
from src.data_collection.logger import get_logger
from src.spatiotemporal_tracking.anomaly_association import AnomalyAssociator
from src.spatiotemporal_tracking.anomaly_clustering import AnomalyClusterer
from src.spatiotemporal_tracking.exceptions import TrackingInputValidationError
from src.spatiotemporal_tracking.movement_estimation import MovementEstimator
from src.spatiotemporal_tracking.spatial_analysis import SpatialAnalyzer
from src.spatiotemporal_tracking.temporal_analysis import TemporalTracker
from src.spatiotemporal_tracking.tracking_visualization import TrackingVisualizer


class SpatioTemporalTrackingPipeline:
    """Connects Module 4 anomaly outputs to spatial, temporal, cluster & track outputs."""

    def __init__(
        self,
        settings: Settings | None = None,
        neighborhood_radius_km: float = 350.0,
        max_time_gap_hours: float = 6.0,
        min_cluster_samples: int = 2,
        dense_station_threshold: int = 10,
        include_hazards: bool = False,
        logger: logging.Logger | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.include_hazards = bool(include_hazards)
        self.logger = logger or get_logger(
            name="spatiotemporal_tracking",
            logs_dir=self.settings.logs_dir,
            log_level=self.settings.log_level,
        )
        self.spatial_analyzer = SpatialAnalyzer(
            neighborhood_radius_km=neighborhood_radius_km,
            dense_station_threshold=dense_station_threshold,
            logger=self.logger,
        )
        self.clusterer = AnomalyClusterer(
            eps_km=neighborhood_radius_km,
            max_time_gap_hours=max_time_gap_hours,
            min_samples=min_cluster_samples,
            logger=self.logger,
        )
        self.associator = AnomalyAssociator(
            max_time_gap_hours=max_time_gap_hours,
            max_link_distance_km=neighborhood_radius_km,
            logger=self.logger,
        )
        self.temporal_tracker = TemporalTracker(logger=self.logger)
        self.movement_estimator = MovementEstimator(logger=self.logger)
        self.visualizer = TrackingVisualizer(logger=self.logger)

    def run(
        self,
        input_csv_path: str | Path | None = None,
        output_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """Execute Module 5 spatio-temporal tracking end-to-end."""
        source_path = (
            Path(input_csv_path)
            if input_csv_path
            else (self.settings.data_processed_dir / "detected_weather_anomalies.csv")
        )
        if not source_path.is_file():
            raise TrackingInputValidationError(
                f"Module 4 input dataset not found: {source_path}"
            )

        out_dir = (
            Path(output_dir)
            if output_dir
            else (self.settings.data_processed_dir / "spatiotemporal")
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        viz_dir = out_dir / "visualizations"

        self.logger.info(
            "Starting Module 5: Spatio-Temporal Anomaly Tracking from %s",
            source_path,
        )

        # 1. Read & validate Module 4 output
        raw_df = pd.read_csv(source_path, encoding="utf-8")
        all_valid_df, anomalies_df, validation_stats = (
            self.spatial_analyzer.validate_and_filter_anomalies(
                raw_df, include_hazards=self.include_hazards
            )
        )

        # 2. Spatial analysis (GeoDataFrame, Haversine neighborhoods, station coverage)
        anomalies_gdf = self.spatial_analyzer.analyze_spatial_relationships(anomalies_df)
        anomalies_spatial_df = pd.DataFrame(anomalies_gdf.drop(columns=["geometry"]))

        # 3. Spatio-temporal DBSCAN clustering
        clustered_df, clusters_df = self.clusterer.cluster(anomalies_spatial_df)

        # 4. Associate observations chronologically into Track IDs
        associated_df = self.associator.associate(clustered_df)

        # 5. Temporal lifecycle & intensity evolution
        tracked_df = self.temporal_tracker.analyze(associated_df)

        # 6. Movement estimation (with sparse-coverage safeguard)
        sufficient_coverage = bool(
            self.spatial_analyzer.spatial_coverage_summary.get(
                "spatial_coverage_sufficient_for_movement", False
            )
        )
        final_tracks_df = self.movement_estimator.estimate(
            tracked_df, spatial_coverage_sufficient=sufficient_coverage
        )

        # 7. Save output CSVs
        tracks_csv_path = out_dir / "anomaly_tracks.csv"
        self._save_dataframe_csv(final_tracks_df, tracks_csv_path)

        clusters_csv_path = out_dir / "anomaly_clusters.csv"
        clusters_df.to_csv(clusters_csv_path, index=False, encoding="utf-8")
        self.logger.info("Saved %s (%d clusters)", clusters_csv_path, len(clusters_df))

        # 8. Generate interactive & static visualizations
        viz_paths = self.visualizer.generate_all(
            tracks_df=final_tracks_df,
            clusters_df=clusters_df,
            all_records_df=all_valid_df,
            movement_summary=self.movement_estimator.movement_summary,
            viz_dir=viz_dir,
        )

        # 9. Save tracking summary JSON
        summary_json_path = out_dir / "tracking_summary.json"
        summary_payload = self._build_summary_payload(
            source_path=source_path,
            validation_stats=validation_stats,
            final_tracks_df=final_tracks_df,
            clusters_df=clusters_df,
            viz_paths=viz_paths,
        )
        with summary_json_path.open("w", encoding="utf-8") as fh:
            json.dump(summary_payload, fh, indent=2)

        cli_summary = self._format_cli_summary(
            final_tracks_df=final_tracks_df,
            clusters_df=clusters_df,
            tracks_csv_path=tracks_csv_path,
            clusters_csv_path=clusters_csv_path,
            summary_json_path=summary_json_path,
            viz_count=len(viz_paths),
        )

        return {
            "anomaly_tracks_csv": str(tracks_csv_path),
            "anomaly_clusters_csv": str(clusters_csv_path),
            "tracking_summary_json": str(summary_json_path),
            "visualizations": {k: str(v) for k, v in viz_paths.items()},
            "summary": summary_payload,
            "cli_summary": cli_summary,
        }

    def _build_summary_payload(
        self,
        source_path: Path,
        validation_stats: dict[str, int],
        final_tracks_df: pd.DataFrame,
        clusters_df: pd.DataFrame,
        viz_paths: dict[str, Path],
    ) -> dict[str, Any]:
        if final_tracks_df.empty:
            track_summary = []
            unique_tracks = 0
            by_location = []
        else:
            unique_tracks = int(final_tracks_df["track_id"].nunique())
            track_summary = (
                final_tracks_df.groupby("track_id", as_index=False)
                .agg(
                    dataset_type=("dataset_type", "first"),
                    locations=("location_name", lambda s: ", ".join(sorted(set(s)))),
                    steps=("anomaly_id", "count"),
                    duration_hours=("track_duration_hours", "first"),
                    max_score=("anomaly_score", "max"),
                    score_trend=("score_trend", "first"),
                    severity_progression=("severity_progression", "first"),
                )
                .sort_values(by=["steps", "max_score"], ascending=[False, False])
                .head(15)
                .to_dict(orient="records")
            )
            by_location = (
                final_tracks_df.groupby("location_name", as_index=False)
                .agg(
                    location_id=("location_id", "first"),
                    anomalies_tracked=("anomaly_id", "count"),
                    unique_tracks=("track_id", "nunique"),
                    max_anomaly_score=("anomaly_score", "max"),
                    hazards=("is_meteorological_hazard", "sum"),
                )
                .to_dict(orient="records")
            )

        return {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "source_input": str(source_path),
            "validation": validation_stats,
            "anomalies_tracked": int(len(final_tracks_df)),
            "unique_tracks": unique_tracks,
            "spatial_clusters_count": int(len(clusters_df)),
            "spatial_coverage": self.spatial_analyzer.spatial_coverage_summary,
            "movement_analysis": self.movement_estimator.movement_summary,
            "by_location": by_location,
            "top_tracks": track_summary,
            "network_turnover_sample": self.temporal_tracker.timestamp_turnover[:10],
            "visualizations": {k: str(v) for k, v in viz_paths.items()},
        }

    def _save_dataframe_csv(self, df: pd.DataFrame, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        serializable = df.copy()
        for dt_col in (
            "timestamp",
            "collected_at",
            "track_start_time",
            "track_last_observed_time",
        ):
            if dt_col in serializable.columns:
                serializable[dt_col] = pd.to_datetime(
                    serializable[dt_col], utc=True, errors="coerce"
                ).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        serializable.to_csv(path, index=False, encoding="utf-8")
        self.logger.info(
            "Saved %s (%d rows, %d cols)", path, len(serializable), serializable.shape[1]
        )

    def _format_cli_summary(
        self,
        final_tracks_df: pd.DataFrame,
        clusters_df: pd.DataFrame,
        tracks_csv_path: Path,
        clusters_csv_path: Path,
        summary_json_path: Path,
        viz_count: int,
    ) -> str:
        n_tracks = int(final_tracks_df["track_id"].nunique()) if not final_tracks_df.empty else 0
        cov = self.spatial_analyzer.spatial_coverage_summary.get("coverage_status", "N/A")
        mov = self.movement_estimator.movement_summary.get("status", "N/A")
        lines = [
            "=" * 76,
            "MODULE 5: SPATIO-TEMPORAL WEATHER ANOMALY TRACKING - SUMMARY REPORT",
            "=" * 76,
            f"Anomalies Tracked            : {len(final_tracks_df)}",
            f"Unique Tracks Assigned       : {n_tracks}",
            f"Spatio-Temporal Clusters     : {len(clusters_df)}",
            f"Spatial Coverage Status      : {cov}",
            f"Movement Analysis Status     : {mov}",
            "-" * 76,
            f"Anomaly Tracks CSV           : {tracks_csv_path}",
            f"Anomaly Clusters CSV         : {clusters_csv_path}",
            f"Tracking Summary JSON        : {summary_json_path}",
            f"Visualizations Generated     : {viz_count} files (Folium, Plotly, Matplotlib)",
            "=" * 76,
        ]
        return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for Module 5 spatio-temporal tracking."""
    parser = argparse.ArgumentParser(
        description="Module 5: Spatio-temporal tracking of weather anomalies."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Optional path to Module 4 detected_weather_anomalies.csv.",
    )
    parser.add_argument(
        "--include-hazards",
        action="store_true",
        help="Also track meteorological hazards even if primary ML prediction == 0.",
    )
    args = parser.parse_args(argv)

    pipeline = SpatioTemporalTrackingPipeline(include_hazards=args.include_hazards)
    result = pipeline.run(input_csv_path=args.input)
    print(result["cli_summary"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
