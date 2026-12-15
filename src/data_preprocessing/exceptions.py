"""Custom exceptions for Module 2: Weather Data Preprocessing."""


class PreprocessingError(Exception):
    """Base exception for all weather preprocessing errors."""


class DataLoadingError(PreprocessingError):
    """Raised when Module 1 weather datasets cannot be discovered or read."""


class DataValidationError(PreprocessingError):
    """Raised when incoming weather datasets fail structural validation."""


class DataCleaningError(PreprocessingError):
    """Raised when weather data cleaning cannot proceed."""


class FeatureEngineeringError(PreprocessingError):
    """Raised when feature computation fails."""


class TransformationError(PreprocessingError):
    """Raised when scaling, encoding, or artifact persistence fails."""
