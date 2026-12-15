"""Module 3: Weather Feature Extraction package."""

from src.feature_extraction.exceptions import (
    FeatureExtractionError,
    FeatureInputValidationError,
    FeatureValidationError,
)
from src.feature_extraction.feature_pipeline import WeatherFeatureExtractionPipeline
from src.feature_extraction.feature_validation import (
    FeatureValidationResult,
    FeatureValidator,
)
from src.feature_extraction.feature_visualization import FeatureVisualizer
from src.feature_extraction.meteorological_features import (
    MeteorologicalFeatureExtractor,
)
from src.feature_extraction.spatial_features import SpatialFeatureExtractor, haversine_km
from src.feature_extraction.statistical_features import StatisticalFeatureExtractor
from src.feature_extraction.temporal_features import TemporalFeatureExtractor

__all__ = [
    "FeatureExtractionError",
    "FeatureInputValidationError",
    "FeatureValidationError",
    "FeatureValidationResult",
    "FeatureValidator",
    "FeatureVisualizer",
    "MeteorologicalFeatureExtractor",
    "SpatialFeatureExtractor",
    "StatisticalFeatureExtractor",
    "TemporalFeatureExtractor",
    "WeatherFeatureExtractionPipeline",
    "haversine_km",
]
