"""Interactive (Folium, Plotly) and static (Matplotlib) tracking visualizations."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import folium
import matplotlib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SEVERITY_COLORS: dict[str, str] = {
    "Normal": "#2563eb",
    "Moderate": "#f59e0b",
    "Severe": "#ea580c",
    "Extreme": "#dc2626",
}


class TrackingVisualizer:
    """Generates all 6 interactive & static spatio-temporal tracking visualizations."""

    def __init__(self, logger: logging.Logger | None = None) -> None:
        self.logger = logger or logging.getLogger(__name__)

    def generate_all(
        self,
        tracks_df: pd.DataFrame,
        clusters_df: pd.DataFrame,
        all_records_df: pd.DataFrame,
        movement_summary: dict[str, Any],
        viz_dir: str | Path,
    ) -> dict[str, Path]:
        """Generate Folium, Plotly, and Matplotlib outputs in ``visualizations/``."""
        out_dir = Path(viz_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        artifacts: dict[str, Path] = {}
        artifacts["geographical_anomaly_map_html"] = self._create_folium_map(
            tracks_df, clusters_df, out_dir / "geographical_anomaly_map.html"
        )
        artifacts["geographical_anomaly_map_png"] = self._plot_static_geo_map(
            tracks_df, out_dir / "geographical_anomaly_map.png"
        )
        artifacts["time_based_tracking_map_html"] = self._create_time_tracking_map(
            tracks_df, out_dir / "time_based_tracking_map.html"
        )
        artifacts["anomaly_intensity_timeline_html"] = self._create_intensity_timeline(
            tracks_df, out_dir / "anomaly_intensity_timeline.html"
        )
        artifacts["anomaly_intensity_timeline_png"] = self._plot_static_timeline(
            tracks_df, out_dir / "anomaly_intensity_timeline.png"
        )
        artifacts["anomaly_cluster_visualization_html"] = self._create_cluster_chart(
            tracks_df, out_dir / "anomaly_cluster_visualization.html"
        )
        artifacts["movement_trajectory_visualization_html"] = (
            self._create_movement_visualization(
                tracks_df,
                movement_summary,
                out_dir / "movement_trajectory_visualization.html",
            )
        )
        artifacts["location_anomaly_comparison_html"] = (
            self._create_location_comparison(
                all_records_df,
                tracks_df,
                out_dir / "location_anomaly_comparison.html",
            )
        )
        artifacts["location_anomaly_comparison_png"] = (
            self._plot_static_location_comparison(
                all_records_df,
                tracks_df,
                out_dir / "location_anomaly_comparison.png",
            )
        )

        self.logger.info(
            "Generated %d spatio-temporal visualization artifact(s) in %s",
            len(artifacts),
            out_dir,
        )
        return artifacts

    @staticmethod
    def _create_folium_map(
        tracks_df: pd.DataFrame, clusters_df: pd.DataFrame, output_path: Path
    ) -> Path:
        if tracks_df.empty:
            fmap = folium.Map(location=[20.5937, 78.9629], zoom_start=5)
            fmap.save(str(output_path))
            return output_path

        center_lat = float(tracks_df["latitude"].mean())
        center_lon = float(tracks_df["longitude"].mean())
        fmap = folium.Map(
            location=[center_lat, center_lon], zoom_start=5, tiles="OpenStreetMap"
        )

        # Aggregate per station for clean, non-overlapping map markers
        station_agg = tracks_df.groupby("location_name", as_index=False).agg(
            latitude=("latitude", "first"),
            longitude=("longitude", "first"),
            anomaly_count=("anomaly_id", "count"),
            max_score=("anomaly_score", "max"),
            mean_score=("anomaly_score", "mean"),
            hazards=("is_meteorological_hazard", "sum"),
            tracks=("track_id", "nunique"),
            dominant_severity=("severity_level", lambda s: s.mode().iloc[0]),
        )

        for _, row in station_agg.iterrows():
            sev = str(row["dominant_severity"])
            color = SEVERITY_COLORS.get(sev, "#2563eb")
            popup_html = (
                f"<b>{row['location_name']}</b><br>"
                f"Anomalies: {int(row['anomaly_count'])}<br>"
                f"Tracks: {int(row['tracks'])}<br>"
                f"Met. Hazards: {int(row['hazards'])}<br>"
                f"Max Score: {row['max_score']:.3f}<br>"
                f"Dominant Severity: {sev}"
            )
            folium.CircleMarker(
                location=[float(row["latitude"]), float(row["longitude"])],
                radius=8 + min(22, int(row["anomaly_count"]) * 0.35),
                color=color,
                fill=True,
                fill_color=color,
                fill_opacity=0.75,
                popup=folium.Popup(popup_html, max_width=240),
                tooltip=f"{row['location_name']}: {int(row['anomaly_count'])} anomalies",
            ).add_to(fmap)

        if not clusters_df.empty:
            for _, clu in clusters_df.head(15).iterrows():
                folium.Circle(
                    location=[
                        float(clu["centroid_latitude"]),
                        float(clu["centroid_longitude"]),
                    ],
                    radius=max(15000.0, float(clu["spatial_span_km"]) * 500.0),
                    color="#7c3aed",
                    weight=1.2,
                    fill=False,
                    dash_array="5,5",
                    tooltip=f"{clu['cluster_id']} ({clu['anomaly_count']} anomalies)",
                ).add_to(fmap)

        fmap.save(str(output_path))
        return output_path

    @staticmethod
    def _create_time_tracking_map(tracks_df: pd.DataFrame, output_path: Path) -> Path:
        if tracks_df.empty:
            fig = go.Figure()
            fig.update_layout(title="Time-Based Anomaly Tracking Map (No Anomalies)")
            fig.write_html(str(output_path))
            return output_path

        plot_df = tracks_df.copy()
        plot_df["time_bucket"] = (
            pd.to_datetime(plot_df["timestamp"], utc=True)
            .dt.strftime("%Y-%m-%d %H:00")
        )
        plot_df = plot_df.sort_values("time_bucket")

        fig = px.scatter_geo(
            plot_df,
            lat="latitude",
            lon="longitude",
            color="severity_level",
            size="anomaly_score",
            hover_name="location_name",
            hover_data=["track_id", "cluster_id", "dataset_type", "anomaly_drivers"],
            animation_frame="time_bucket",
            color_discrete_map=SEVERITY_COLORS,
            title="Time-Based Spatio-Temporal Anomaly Tracking Map",
            scope="asia",
        )
        fig.update_geos(
            fitbounds="locations",
            showcountries=True,
            showcoastlines=True,
            lataxis_range=[6, 34],
            lonaxis_range=[68, 90],
        )
        fig.write_html(str(output_path))
        return output_path

    @staticmethod
    def _create_intensity_timeline(tracks_df: pd.DataFrame, output_path: Path) -> Path:
        if tracks_df.empty:
            fig = go.Figure()
            fig.update_layout(title="Anomaly Intensity Timeline (No Anomalies)")
            fig.write_html(str(output_path))
            return output_path

        plot_df = tracks_df.sort_values("timestamp").copy()
        plot_df["timestamp_str"] = pd.to_datetime(plot_df["timestamp"], utc=True).dt.strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
        fig = px.scatter(
            plot_df,
            x="timestamp_str",
            y="anomaly_score",
            color="location_name",
            symbol="severity_level",
            hover_data=["track_id", "cluster_id", "lifecycle_status", "anomaly_drivers"],
            title="Anomaly Intensity & Lifecycle Timeline Across Locations",
            labels={"timestamp_str": "UTC Timestamp", "anomaly_score": "Anomaly Score [0, 1]"},
        )
        fig.write_html(str(output_path))
        return output_path

    @staticmethod
    def _create_cluster_chart(tracks_df: pd.DataFrame, output_path: Path) -> Path:
        if tracks_df.empty:
            fig = go.Figure()
            fig.update_layout(title="Anomaly Cluster Visualization (No Anomalies)")
            fig.write_html(str(output_path))
            return output_path

        plot_df = tracks_df.copy()
        plot_df["timestamp_str"] = pd.to_datetime(plot_df["timestamp"], utc=True).dt.strftime(
            "%Y-%m-%d %H:%M"
        )
        fig = px.scatter(
            plot_df,
            x="longitude",
            y="latitude",
            color="spatial_cluster_id",
            size="anomaly_score",
            hover_name="location_name",
            hover_data=["cluster_id", "track_id", "timestamp_str", "severity_level"],
            title="DBSCAN Spatial Anomaly Clusters",
            labels={"longitude": "Longitude (°E)", "latitude": "Latitude (°N)"},
        )
        fig.write_html(str(output_path))
        return output_path

    @staticmethod
    def _create_movement_visualization(
        tracks_df: pd.DataFrame,
        movement_summary: dict[str, Any],
        output_path: Path,
    ) -> Path:
        sufficient = bool(movement_summary.get("spatial_coverage_sufficient", False))
        fig = go.Figure()

        if sufficient and not tracks_df.empty:
            moving = tracks_df[tracks_df["movement_status"] == "estimated"]
            for tid, grp in tracks_df.groupby("track_id"):
                if len(grp) < 2:
                    continue
                ordered = grp.sort_values("timestamp")
                fig.add_trace(
                    go.Scattergeo(
                        lat=ordered["latitude"],
                        lon=ordered["longitude"],
                        mode="lines+markers",
                        name=str(tid),
                        text=ordered["location_name"],
                    )
                )
            title = f"Estimated Anomaly Movement Trajectories ({len(moving)} moving step(s))"
        else:
            if not tracks_df.empty:
                stations = tracks_df.groupby("location_name", as_index=False).agg(
                    latitude=("latitude", "first"),
                    longitude=("longitude", "first"),
                    anomalies=("anomaly_id", "count"),
                )
                fig.add_trace(
                    go.Scattergeo(
                        lat=stations["latitude"],
                        lon=stations["longitude"],
                        mode="markers+text",
                        text=stations["location_name"],
                        textposition="top center",
                        marker=dict(
                            size=10 + stations["anomalies"] * 0.25,
                            color="#dc2626",
                        ),
                        name="Isolated Stations",
                    )
                )
            title = (
                "Anomaly Movement Analysis: Insufficient Spatial Coverage "
                "(Isolated City Stations — No Cyclone Trajectory Inferred)"
            )

        fig.update_layout(title=title)
        fig.update_geos(
            showcountries=True,
            showcoastlines=True,
            lataxis_range=[6, 34],
            lonaxis_range=[68, 90],
        )
        fig.write_html(str(output_path))
        return output_path

    @staticmethod
    def _create_location_comparison(
        all_records_df: pd.DataFrame,
        tracks_df: pd.DataFrame,
        output_path: Path,
    ) -> Path:
        base_locs = all_records_df.groupby("location_name", as_index=False).agg(
            total_records=("anomaly_prediction", "count"),
            meteorological_hazards=("is_meteorological_hazard", "sum"),
        )
        if not tracks_df.empty:
            trk_locs = tracks_df.groupby("location_name", as_index=False).agg(
                detected_anomalies=("anomaly_id", "count"),
                unique_tracks=("track_id", "nunique"),
            )
            merged = base_locs.merge(trk_locs, on="location_name", how="left").fillna(0)
        else:
            merged = base_locs.copy()
            merged["detected_anomalies"] = 0
            merged["unique_tracks"] = 0

        melted = merged.melt(
            id_vars="location_name",
            value_vars=["detected_anomalies", "meteorological_hazards", "unique_tracks"],
            var_name="Metric",
            value_name="Count",
        )
        fig = px.bar(
            melted,
            x="location_name",
            y="Count",
            color="Metric",
            barmode="group",
            title="Location-Wise Weather Anomaly & Track Comparison",
            labels={"location_name": "Location"},
        )
        fig.write_html(str(output_path))
        return output_path

    @staticmethod
    def _plot_static_geo_map(tracks_df: pd.DataFrame, output_path: Path) -> Path:
        fig, ax = plt.subplots(figsize=(8.5, 6))
        if not tracks_df.empty:
            geo = tracks_df.groupby("location_name", as_index=False).agg(
                latitude=("latitude", "first"),
                longitude=("longitude", "first"),
                count=("anomaly_id", "count"),
                max_score=("anomaly_score", "max"),
            )
            sc = ax.scatter(
                geo["longitude"],
                geo["latitude"],
                s=110 + geo["count"] * 6,
                c=geo["max_score"],
                cmap="YlOrRd",
                edgecolors="#0f172a",
                linewidth=1.1,
            )
            for _, row in geo.iterrows():
                ax.annotate(
                    f"{row['location_name']} ({int(row['count'])})",
                    (row["longitude"], row["latitude"]),
                    textcoords="offset points",
                    xytext=(7, 4),
                    fontsize=8.5,
                )
            fig.colorbar(sc, ax=ax, label="Max Anomaly Score")
        ax.set_title("Geographical Anomaly Distribution Map")
        ax.set_xlabel("Longitude (°E)")
        ax.set_ylabel("Latitude (°N)")
        fig.tight_layout()
        fig.savefig(output_path, dpi=150)
        plt.close(fig)
        return output_path

    @staticmethod
    def _plot_static_timeline(tracks_df: pd.DataFrame, output_path: Path) -> Path:
        fig, ax = plt.subplots(figsize=(11, 4.8))
        if not tracks_df.empty:
            plot_df = tracks_df.copy()
            plot_df["timestamp"] = pd.to_datetime(plot_df["timestamp"], utc=True)
            for loc, grp in plot_df.groupby("location_name"):
                ax.scatter(grp["timestamp"], grp["anomaly_score"], s=22, alpha=0.8, label=loc)
            ax.legend(loc="best", fontsize=8)
        ax.set_title("Anomaly Intensity Timeline Across Locations")
        ax.set_xlabel("UTC Timestamp")
        ax.set_ylabel("Anomaly Score [0, 1]")
        fig.tight_layout()
        fig.savefig(output_path, dpi=150)
        plt.close(fig)
        return output_path

    @staticmethod
    def _plot_static_location_comparison(
        all_records_df: pd.DataFrame, tracks_df: pd.DataFrame, output_path: Path
    ) -> Path:
        base_locs = all_records_df.groupby("location_name", as_index=False).agg(
            meteorological_hazards=("is_meteorological_hazard", "sum")
        )
        if not tracks_df.empty:
            trk_locs = tracks_df.groupby("location_name", as_index=False).agg(
                detected_anomalies=("anomaly_id", "count"),
                unique_tracks=("track_id", "nunique"),
            )
            merged = base_locs.merge(trk_locs, on="location_name", how="left").fillna(0)
        else:
            merged = base_locs.copy()
            merged["detected_anomalies"] = 0
            merged["unique_tracks"] = 0

        fig, ax = plt.subplots(figsize=(10, 5))
        merged.set_index("location_name")[
            ["detected_anomalies", "meteorological_hazards", "unique_tracks"]
        ].plot(kind="bar", ax=ax)
        ax.set_title("Location-Wise Anomaly, Hazard & Track Comparison")
        ax.set_xlabel("Location")
        ax.set_ylabel("Count")
        ax.tick_params(axis="x", rotation=20)
        fig.tight_layout()
        fig.savefig(output_path, dpi=150)
        plt.close(fig)
        return output_path
