"""Custom exceptions for Module 6: Medium-Range Weather Forecast Analysis."""


class ForecastAnalysisError(Exception):
    """Base exception for all Module 6 forecast analysis errors."""


class ForecastInputValidationError(ForecastAnalysisError):
    """Raised when forecast or historical input data fails validation."""


class ForecastModelError(ForecastAnalysisError):
    """Raised when loading or running Module 4 trained anomaly models fails."""
