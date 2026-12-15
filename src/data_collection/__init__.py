"""Module 1: Weather Data Collection package."""

from src.data_collection.era5_loader import ERA5NetCDFLoader, export_dataframe_to_netcdf
from src.data_collection.exceptions import (
    APIConnectionError,
    APIResponseValidationError,
    DataProcessingError,
    ERA5IngestionError,
    WeatherAPIError,
    WeatherCollectionError,
)
from src.data_collection.open_meteo_client import OpenMeteoClient
from src.data_collection.pipeline import WeatherCollectionPipeline
from src.data_collection.processor import ProcessingStats, WeatherDataProcessor
from src.data_collection.reporter import format_cli_report, write_status_html_preview
from src.data_collection.storage import WeatherStorage

__all__ = [
    "APIConnectionError",
    "APIResponseValidationError",
    "DataProcessingError",
    "ERA5IngestionError",
    "ERA5NetCDFLoader",
    "OpenMeteoClient",
    "ProcessingStats",
    "WeatherAPIError",
    "WeatherCollectionError",
    "WeatherCollectionPipeline",
    "WeatherDataProcessor",
    "WeatherStorage",
    "export_dataframe_to_netcdf",
    "format_cli_report",
    "write_status_html_preview",
]
