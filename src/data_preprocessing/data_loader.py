"""Data discovery and loading utilities for Module 1 weather outputs (CSV & JSON)."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from config.settings import DAILY_PARAMETERS, HOURLY_PARAMETERS
from src.data_preprocessing.exceptions import DataLoadingError

KNOWN_MODULE1_CSVS: dict[str, str] = {
    "historical_weather.csv": "historical",
    "forecast_weather.csv": "forecast",
    "era5_historical_weather.csv": "historical_era5",
}

IGNORED_JSON_NAMES: frozenset[str] = frozenset(
    {"locations.json", "collection_status.json"}
)


@dataclass
class DiscoveredInputs:
    """Paths discovered in Module 1 raw and processed directories."""

    csv_files: list[Path] = field(default_factory=list)
    json_files: list[Path] = field(default_factory=list)


class WeatherDataLoader:
    """Loads weather datasets produced by Module 1 from CSV and JSON files."""

    def __init__(
        self,
        raw_dir: str | Path,
        processed_dir: str | Path,
        logger: logging.Logger | None = None,
    ) -> None:
        self.raw_dir = Path(raw_dir)
        self.processed_dir = Path(processed_dir)
        self.logger = logger or logging.getLogger(__name__)

    def discover_input_files(self) -> DiscoveredInputs:
        """Scan Module 1 directories for valid CSV and JSON weather datasets."""
        discovered = DiscoveredInputs()

        if self.processed_dir.exists():
            for filename in KNOWN_MODULE1_CSVS:
                candidate = self.processed_dir / filename
                if candidate.is_file():
                    discovered.csv_files.append(candidate)

        if self.raw_dir.exists():
            for json_path in sorted(self.raw_dir.rglob("*.json")):
                if json_path.name in IGNORED_JSON_NAMES:
                    continue
                discovered.json_files.append(json_path)

        self.logger.info(
            "Discovered %d Module 1 CSV file(s) and %d raw JSON file(s)",
            len(discovered.csv_files),
            len(discovered.json_files),
        )
        return discovered

    def load_weather_data(
        self,
        source_mode: str = "auto",
        explicit_files: list[str | Path] | None = None,
    ) -> tuple[pd.DataFrame, list[Path]]:
        """Load Module 1 weather datasets into a unified DataFrame with provenance.

        Args:
            source_mode: ``'auto'`` (prefer Module 1 processed CSVs, fallback to raw JSON),
                ``'csv'``, ``'json'``, or ``'both'``.
            explicit_files: Optional explicit list of CSV/JSON files to load.

        Returns:
            Tuple of ``(combined_dataframe, loaded_file_paths)``.
        """
        valid_modes = {"auto", "csv", "json", "both"}
        if source_mode not in valid_modes:
            raise DataLoadingError(
                f"Unsupported source_mode '{source_mode}'. Choose from {sorted(valid_modes)}."
            )

        if explicit_files:
            files_to_load = [Path(p) for p in explicit_files]
        else:
            discovered = self.discover_input_files()
            if source_mode == "csv":
                files_to_load = discovered.csv_files
            elif source_mode == "json":
                files_to_load = discovered.json_files
            elif source_mode == "both":
                files_to_load = [*discovered.csv_files, *discovered.json_files]
            else:  # auto
                files_to_load = (
                    discovered.csv_files
                    if discovered.csv_files
                    else discovered.json_files
                )

        if not files_to_load:
            raise DataLoadingError(
                f"No weather input files found in '{self.processed_dir}' or '{self.raw_dir}'."
            )

        frames: list[pd.DataFrame] = []
        loaded_paths: list[Path] = []
        for path in files_to_load:
            suffix = path.suffix.lower()
            if suffix == ".csv":
                df = self.load_csv(path)
            elif suffix == ".json":
                df = self.load_json(path)
            else:
                self.logger.warning("Skipping unsupported input file: %s", path)
                continue

            if not df.empty:
                df["_source_file"] = path.name
                frames.append(df)
                loaded_paths.append(path)

        if not frames:
            raise DataLoadingError("All discovered weather input files were empty.")

        combined = pd.concat(frames, ignore_index=True)
        self.logger.info(
            "Loaded %d total weather records from %d file(s)",
            len(combined),
            len(loaded_paths),
        )
        return combined, loaded_paths

    def load_csv(self, path: str | Path) -> pd.DataFrame:
        """Load and validate a CSV weather file."""
        file_path = Path(path)
        if not file_path.is_file():
            raise DataLoadingError(f"CSV file not found: {file_path}")

        try:
            df = pd.read_csv(file_path, encoding="utf-8")
        except Exception as exc:
            raise DataLoadingError(f"Failed to read CSV '{file_path}': {exc}") from exc

        if "dataset_type" not in df.columns:
            inferred_type = KNOWN_MODULE1_CSVS.get(file_path.name, "unknown")
            df["dataset_type"] = inferred_type
        if "data_source" not in df.columns:
            df["data_source"] = "module1-csv"

        return df

    def load_json(self, path: str | Path) -> pd.DataFrame:
        """Load a weather JSON file (supports Module 1 Open-Meteo payloads or record lists)."""
        file_path = Path(path)
        if not file_path.is_file():
            raise DataLoadingError(f"JSON file not found: {file_path}")

        try:
            with file_path.open("r", encoding="utf-8") as fh:
                payload = json.load(fh)
        except Exception as exc:
            raise DataLoadingError(f"Failed to parse JSON '{file_path}': {exc}") from exc

        if isinstance(payload, list):
            if not payload:
                return pd.DataFrame()
            return pd.DataFrame(payload)

        if not isinstance(payload, dict):
            raise DataLoadingError(
                f"JSON '{file_path}' must be an Open-Meteo object or a list of records."
            )

        if "records" in payload and isinstance(payload["records"], list):
            return pd.DataFrame(payload["records"])

        if "hourly" in payload:
            return self._parse_open_meteo_json(payload, file_path)

        raise DataLoadingError(
            f"Unrecognized JSON structure in '{file_path}': missing 'hourly' or 'records'."
        )

    @staticmethod
    def _parse_open_meteo_json(
        payload: dict[str, Any], file_path: Path
    ) -> pd.DataFrame:
        """Flatten a raw Open-Meteo JSON response into tabular hourly records."""
        hourly = payload.get("hourly")
        if not isinstance(hourly, dict) or not hourly.get("time"):
            raise DataLoadingError(
                f"Invalid Open-Meteo JSON in '{file_path}': missing 'hourly.time'."
            )

        meta = payload.get("_collection_metadata", {})
        loc_meta = meta.get("location", {})
        dataset_type = str(
            meta.get("dataset_type")
            or ("historical" if "historical" in str(file_path).lower() else "forecast")
        )
        data_source = str(meta.get("source") or f"open-meteo-{dataset_type}")

        df = pd.DataFrame({"timestamp": hourly["time"]})
        for param in HOURLY_PARAMETERS:
            if param in hourly:
                df[param] = hourly[param]

        daily = payload.get("daily")
        if isinstance(daily, dict) and daily.get("time"):
            daily_df = pd.DataFrame({"_date": daily["time"]})
            for param in DAILY_PARAMETERS:
                if param in daily:
                    daily_df[param] = daily[param]
            parsed_ts = pd.to_datetime(df["timestamp"], errors="coerce")
            df["_date"] = parsed_ts.dt.strftime("%Y-%m-%d")
            df = df.merge(daily_df, on="_date", how="left").drop(columns=["_date"])

        df["location_name"] = str(loc_meta.get("name") or file_path.stem.split("_")[0].title())
        df["state"] = str(loc_meta.get("state", ""))
        df["country"] = str(loc_meta.get("country", "India"))
        df["latitude"] = loc_meta.get("latitude", payload.get("latitude"))
        df["longitude"] = loc_meta.get("longitude", payload.get("longitude"))
        df["dataset_type"] = dataset_type
        df["data_source"] = data_source
        df["collected_at"] = str(meta.get("collected_at", ""))
        return df
