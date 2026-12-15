"""Module 5: Spatio-Temporal Weather Anomaly Tracking package."""

from src.spatiotemporal_tracking.anomaly_association import AnomalyAssociator
from src.spatiotemporal_tracking.anomaly_clustering import AnomalyClusterer
from src.spatiotemporal_tracking.distance_calculation import (
    bearing_to_compass,
    calculate_bearing_deg,
    haversine_distance_km,
    pairwise_haversine_matrix,
)
from src.spatiotemporal_tracking.exceptions import (
    SpatialAnalysisError,
    SpatioTemporalTrackingError,
    TrackingInputValidationError,
)
from src.spatiotemporal_tracking.movement_estimation import MovementEstimator
from src.spatiotemporal_tracking.spatial_analysis import SpatialAnalyzer
from src.spatiotemporal_tracking.temporal_analysis import TemporalTracker
from src.spatiotemporal_tracking.tracking_pipeline import SpatioTemporalTrackingPipeline
from src.spatiotemporal_tracking.tracking_visualization import TrackingVisualizer

__all__ = [
    "AnomalyAssociator",
    "AnomalyClusterer",
    "MovementEstimator",
    "SpatialAnalysisError",
    "SpatialAnalyzer",
    "SpatioTemporalTrackingError",
    "SpatioTemporalTrackingPipeline",
    "TemporalTracker",
    "TrackingInputValidationError",
    "TrackingVisualizer",
    "bearing_to_compass",
    "calculate_bearing_deg",
    "haversine_distance_km",
    "pairwise_haversine_matrix",
]
