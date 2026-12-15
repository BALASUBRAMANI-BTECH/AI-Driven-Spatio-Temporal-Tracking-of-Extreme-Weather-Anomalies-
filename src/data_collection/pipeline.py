"""End-to-end orchestration pipeline for Module 1: Weather Data Collection."""

from __future__ import annotations

import logging
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from config.locations import Location, load_locations
from config.settings import ALL_WEATHER_PARAMETERS, Settings, get_settings
from src.data_collection.era5_loader import ERA5NetCDFLoader
from src.data_collection.exceptions import WeatherCollectionError
from src.data_collection.logger import get_logger
from src.data_collection.open_meteo_client import OpenMeteoClient
from src.data_collection.processor import WeatherDataProcessor
from src.data_collection.reporter import format_cli_report, write_status_html_preview
from src.data_collection.storage import WeatherStorage


class WeatherCollectionPipeline:
    """Coordinates API checks, forecast/historical collection, processing, and storage."""

    def __init__(
        self,
        settings: Settings | None = None,
        locations: list[Location] | None = None,
        client: OpenMeteoClient | None = None,
        processor: WeatherDataProcessor | None = None,
        storage: WeatherStorage | None = None,
        era5_loader: ERA5NetCDFLoader | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.logger = logger or get_logger(
            logs_dir=self.settings.logs_dir,
            log_level=self.settings.log_level,
        )
        self.locations = (
            locations
            if locations is not None
            else load_locations(self.settings.locations_config_path)
        )
        self.client = client or OpenMeteoClient(self.settings, logger=self.logger)
        self.processor = processor or WeatherDataProcessor(logger=self.logger)
        self.storage = storage or WeatherStorage(self.settings, logger=self.logger)
        self.era5_loader = era5_loader or ERA5NetCDFLoader(logger=self.logger)

    def run(
        self,
        include_forecast: bool = True,
        include_historical: bool = True,
        forecast_days: int | None = None,
        historical_start_date: date | None = None,
        historical_end_date: date | None = None,
        era5_netcdf_path: str | Path | None = None,
        export_netcdf: bool = True,
    ) -> dict[str, Any]:
        """Execute the full Module 1 collection pipeline.

        Forecast data and historical data are collected from separate endpoints,
        validated independently, and stored in separate CSV/JSON outputs.
        """
        if not self.locations:
            raise WeatherCollectionError("No geographical locations configured.")

        run_ts = datetime.now(timezone.utc)
        self.logger.info(
            "Starting Module 1 Weather Data Collection for %d locations",
            len(self.locations),
        )

        # Save configured location reference table
        loc_json_path, loc_csv_path = self.storage.save_locations(self.locations)

        # Check API connectivity
        api_status = self.client.check_connectivity(self.locations[0])
        self.logger.info(
            "API connectivity status: connected=%s, status_code=%s, latency=%sms",
            api_status.get("connected"),
            api_status.get("status_code"),
            api_status.get("latency_ms"),
        )

        collected_locations: set[str] = set()
        datasets_summary: dict[str, dict[str, Any]] = {}
        errors: list[str] = []

        # 1. Medium-range forecast collection (Open-Meteo Forecast API)
        if include_forecast:
            forecast_payloads: list[dict[str, Any]] = []
            for loc in self.locations:
                try:
                    payload = self.client.fetch_forecast(
                        loc, forecast_days=forecast_days
                    )
                    forecast_payloads.append(payload)
                    collected_locations.add(loc.name)
                except WeatherCollectionError as exc:
                    msg = f"Forecast collection failed for {loc.name}: {exc}"
                    self.logger.error(msg)
                    errors.append(msg)

            if forecast_payloads:
                raw_paths = self.storage.save_raw_responses(
                    forecast_payloads, dataset_type="forecast", run_timestamp=run_ts
                )
                forecast_df, forecast_stats = self.processor.responses_to_dataframe(
                    forecast_payloads, dataset_type="forecast"
                )
                csv_path, nc_path = self.storage.save_processed_dataset(
                    forecast_df, dataset_type="forecast", export_netcdf=export_netcdf
                )
                datasets_summary["forecast"] = {
                    "records": forecast_stats.processed_records,
                    "locations": forecast_stats.locations_count,
                    "duplicates_removed": forecast_stats.duplicates_removed,
                    "missing_values_detected": forecast_stats.missing_values_detected,
                    "missing_values_handled": forecast_stats.missing_values_handled,
                    "raw_files_count": len(raw_paths),
                    "csv_path": str(csv_path),
                    "netcdf_path": str(nc_path) if nc_path else None,
                }

        # 2. Historical archive collection (Open-Meteo Archive API)
        if include_historical:
            end_dt = historical_end_date or (
                run_ts.date() - timedelta(days=self.settings.historical_lag_days)
            )
            start_dt = historical_start_date or (
                end_dt - timedelta(days=self.settings.historical_lookback_days - 1)
            )
            historical_payloads: list[dict[str, Any]] = []
            for loc in self.locations:
                try:
                    payload = self.client.fetch_historical(
                        loc, start_date=start_dt, end_date=end_dt
                    )
                    historical_payloads.append(payload)
                    collected_locations.add(loc.name)
                except WeatherCollectionError as exc:
                    msg = f"Historical collection failed for {loc.name}: {exc}"
                    self.logger.error(msg)
                    errors.append(msg)

            if historical_payloads:
                raw_paths = self.storage.save_raw_responses(
                    historical_payloads, dataset_type="historical", run_timestamp=run_ts
                )
                hist_df, hist_stats = self.processor.responses_to_dataframe(
                    historical_payloads, dataset_type="historical"
                )
                csv_path, nc_path = self.storage.save_processed_dataset(
                    hist_df, dataset_type="historical", export_netcdf=export_netcdf
                )
                datasets_summary["historical"] = {
                    "records": hist_stats.processed_records,
                    "locations": hist_stats.locations_count,
                    "date_range": f"{start_dt.isoformat()} to {end_dt.isoformat()}",
                    "duplicates_removed": hist_stats.duplicates_removed,
                    "missing_values_detected": hist_stats.missing_values_detected,
                    "missing_values_handled": hist_stats.missing_values_handled,
                    "raw_files_count": len(raw_paths),
                    "csv_path": str(csv_path),
                    "netcdf_path": str(nc_path) if nc_path else None,
                }

        # 3. Optional ECMWF / ERA5 NetCDF historical ingestion
        nc_source = era5_netcdf_path or self.settings.era5_netcdf_path
        if nc_source:
            try:
                raw_era5_df = self.era5_loader.load_locations_from_netcdf(
                    nc_source, self.locations
                )
                if not raw_era5_df.empty:
                    era5_df, era5_stats = self.processor.process_dataframe(
                        raw_era5_df, dataset_type="historical_era5"
                    )
                    csv_path, nc_path = self.storage.save_processed_dataset(
                        era5_df,
                        dataset_type="historical_era5",
                        export_netcdf=export_netcdf,
                    )
                    collected_locations.update(era5_df["location_name"].unique().tolist())
                    datasets_summary["historical_era5"] = {
                        "records": era5_stats.processed_records,
                        "locations": era5_stats.locations_count,
                        "duplicates_removed": era5_stats.duplicates_removed,
                        "missing_values_detected": era5_stats.missing_values_detected,
                        "missing_values_handled": era5_stats.missing_values_handled,
                        "csv_path": str(csv_path),
                        "netcdf_path": str(nc_path) if nc_path else None,
                    }
            except WeatherCollectionError as exc:
                msg = f"ERA5 NetCDF ingestion failed: {exc}"
                self.logger.error(msg)
                errors.append(msg)

        summary: dict[str, Any] = {
            "module": "Module 1: Weather Data Collection",
            "latest_collection_timestamp": run_ts.isoformat(),
            "api_connection": api_status,
            "locations_configured": len(self.locations),
            "locations_collected": len(collected_locations),
            "collected_location_names": sorted(collected_locations),
            "weather_parameters": list(ALL_WEATHER_PARAMETERS),
            "locations_files": {
                "json": str(loc_json_path),
                "csv": str(loc_csv_path),
            },
            "datasets": datasets_summary,
            "errors": errors,
        }

        status_json_path = self.storage.save_collection_status(summary)
        status_html_path = write_status_html_preview(
            summary, self.settings.data_processed_dir / "status_preview.html"
        )
        summary["status_files"] = {
            "json": str(status_json_path),
            "html": str(status_html_path),
        }
        summary["cli_report"] = format_cli_report(summary)
        return summary
