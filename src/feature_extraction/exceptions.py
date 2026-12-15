"""Custom exceptions for Module 3: Weather Feature Extraction."""


class FeatureExtractionError(Exception):
    """Base exception for all Module 3 feature extraction errors."""


class FeatureInputValidationError(FeatureExtractionError):
    """Raised when Module 2 input data is missing required columns or invalid."""


class FeatureValidationError(FeatureExtractionError):
    """Raised when extracted features fail integrity or leakage checks."""
