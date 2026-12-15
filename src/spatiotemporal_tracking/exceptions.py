"""Custom exceptions for Module 5: Spatio-Temporal Weather Anomaly Tracking."""


class SpatioTemporalTrackingError(Exception):
    """Base exception for all Module 5 tracking errors."""


class TrackingInputValidationError(SpatioTemporalTrackingError):
    """Raised when Module 4 input records or coordinates fail validation."""


class SpatialAnalysisError(SpatioTemporalTrackingError):
    """Raised when geospatial construction or distance analysis fails."""
