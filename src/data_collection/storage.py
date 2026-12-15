"""Storage persistence utilities for raw JSON, processed CSV, NetCDF, and metadata."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from config.locations import Location
from config.settings import Settings
from src.data_collection.era5_loader import export_dataframe_to_netcdf
from src.data_collection.processor import build_locations_dataframe

PROCESSED_FILENAMES: dict[str, str] = {
    "forecast": "forecast_weather.csv",
    "historical": "historical_weather.csv",
    "historical_era5": "era5_historical_weather.csv",
}


class WeatherStorage:
    """Persists raw API payloads, processed datasets, and location metadata."""

    def __init__(
        self,
        settings: Settings,
        logger: logging.Logger | None = None,
    ) -> None:
        self.settings = settings
        self.logger = logger or logging.getLogger(__name__)
        self.settings.ensure_directories()

    def save_raw_responses(
        self,
        raw_payloads: list[dict[str, Any]],
        dataset_type: str,
        run_timestamp: datetime | None = None,
    ) -> list[Path]:
        """Save raw Open-Meteo JSON payloads under ``data/raw/{dataset_type}/``."""
        ts = (run_timestamp or datetime.now(timezone.utc)).strftime("%Y%m%dT%H%M%SZ")
        target_dir = self.settings.data_raw_dir / dataset_type
        target_dir.mkdir(parents=True, exist_ok=True)

        saved_paths: list[Path] = []
        for payload in raw_payloads:
            loc_name = (
                payload.get("_collection_metadata", {})
                .get("location", {})
                .get("name", "unknown")
            )
            slug = (
                str(loc_name)
                .strip()
                .lower()
                .replace(" ", "_")
                .replace(",", "")
                .replace("/", "_")
            )
            file_path = target_dir / f"{slug}_{ts}.json"
            with file_path.open("w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2, ensure_ascii=False)
            saved_paths.append(file_path)

        self.logger.info(
            "Saved %d raw %s JSON file(s) to %s",
            len(saved_paths),
            dataset_type,
            target_dir,
        )
        return saved_paths

    def save_processed_dataset(
        self,
        df: pd.DataFrame,
        dataset_type: str,
        export_netcdf: bool = True,
    ) -> tuple[Path, Path | None]:
        """Save a processed dataset to CSV (and optionally NetCDF) keeping datasets separate."""
        if dataset_type not in PROCESSED_FILENAMES:
            raise ValueError(f"Unsupported dataset_type '{dataset_type}'.")

        csv_path = self.settings.data_processed_dir / PROCESSED_FILENAMES[dataset_type]
        serializable = df.copy()
        for dt_col in ("timestamp", "collected_at"):
            if dt_col in serializable.columns:
                serializable[dt_col] = pd.to_datetime(
                    serializable[dt_col], utc=True
                ).dt.strftime("%Y-%m-%dT%H:%M:%SZ")

        serializable.to_csv(csv_path, index=False, encoding="utf-8")
        self.logger.info(
            "Saved processed %s CSV (%d rows) to %s",
            dataset_type,
            len(serializable),
            csv_path,
        )

        nc_path: Path | None = None
        if export_netcdf and not df.empty:
            nc_filename = PROCESSED_FILENAMES[dataset_type].replace(".csv", ".nc")
            nc_path = self.settings.data_processed_dir / nc_filename
            export_dataframe_to_netcdf(df, nc_path)
            self.logger.info("Exported %s NetCDF dataset to %s", dataset_type, nc_path)

        return csv_path, nc_path

    def save_locations(self, locations: list[Location]) -> tuple[Path, Path]:
        """Persist configured location metadata as JSON and CSV."""
        json_path = self.settings.data_raw_dir / "locations.json"
        csv_path = self.settings.data_processed_dir / "locations.csv"

        with json_path.open("w", encoding="utf-8") as fh:
            json.dump([loc.to_dict() for loc in locations], fh, indent=2)

        loc_df = build_locations_dataframe(locations)
        loc_df.to_csv(csv_path, index=False, encoding="utf-8")

        self.logger.info(
            "Saved %d location records to %s and %s",
            len(locations),
            json_path,
            csv_path,
        )
        return json_path, csv_path

    def save_collection_status(self, status_summary: dict[str, Any]) -> Path:
        """Persist collection summary JSON for Module 1 preview and Module 2 handoff."""
        status_path = self.settings.data_processed_dir / "collection_status.json"
        with status_path.open("w", encoding="utf-8") as fh:
            json.dump(status_summary, fh, indent=2, ensure_ascii=False)
        self.logger.info("Saved collection status summary to %s", status_path)
        return status_path
