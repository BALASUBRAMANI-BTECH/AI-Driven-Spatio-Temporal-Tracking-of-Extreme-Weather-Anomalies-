"""Custom exceptions for Module 1: Weather Data Collection."""


class WeatherCollectionError(Exception):
    """Base exception for all weather data collection errors."""


class WeatherAPIError(WeatherCollectionError):
    """Raised when an external weather API request fails or returns an error."""


class APIConnectionError(WeatherAPIError):
    """Raised when the weather API cannot be reached or times out."""


class APIResponseValidationError(WeatherCollectionError):
    """Raised when an API payload fails schema or content validation."""


class DataProcessingError(WeatherCollectionError):
    """Raised when weather data transformation or validation fails."""


class ERA5IngestionError(WeatherCollectionError):
    """Raised when loading or parsing an ECMWF/ERA5 NetCDF dataset fails."""
