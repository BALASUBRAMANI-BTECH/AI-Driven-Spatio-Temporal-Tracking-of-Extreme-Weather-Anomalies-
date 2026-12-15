"""CLI entry point for Module 1: Weather Data Collection."""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

from config.settings import get_settings
from src.data_collection.pipeline import WeatherCollectionPipeline


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for weather data collection."""
    parser = argparse.ArgumentParser(
        description="Module 1: Collect forecast and historical weather data."
    )
    parser.add_argument(
        "--forecast-days",
        type=int,
        default=None,
        help="Number of forecast days to request (1-16, default from env/7).",
    )
    parser.add_argument(
        "--skip-forecast",
        action="store_true",
        help="Skip medium-range forecast collection.",
    )
    parser.add_argument(
        "--skip-historical",
        action="store_true",
        help="Skip Open-Meteo historical archive collection.",
    )
    parser.add_argument(
        "--historical-start",
        type=date.fromisoformat,
        default=None,
        help="Optional historical start date (YYYY-MM-DD).",
    )
    parser.add_argument(
        "--historical-end",
        type=date.fromisoformat,
        default=None,
        help="Optional historical end date (YYYY-MM-DD).",
    )
    parser.add_argument(
        "--era5-netcdf",
        type=Path,
        default=None,
        help="Optional path to an ECMWF/ERA5 NetCDF (.nc) file.",
    )
    parser.add_argument(
        "--no-netcdf-export",
        action="store_true",
        help="Disable exporting processed datasets to NetCDF (.nc).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Execute Module 1 collection and print the CLI status summary."""
    args = parse_args(argv)
    settings = get_settings()
    pipeline = WeatherCollectionPipeline(settings=settings)

    summary = pipeline.run(
        include_forecast=not args.skip_forecast,
        include_historical=not args.skip_historical,
        forecast_days=args.forecast_days,
        historical_start_date=args.historical_start,
        historical_end_date=args.historical_end,
        era5_netcdf_path=args.era5_netcdf,
        export_netcdf=not args.no_netcdf_export,
    )

    print(summary["cli_report"])
    print(f"Status preview HTML : {summary['status_files']['html']}")
    print(f"Status metadata JSON: {summary['status_files']['json']}")

    return 0 if summary["locations_collected"] > 0 and not summary["errors"] else 1


if __name__ == "__main__":
    sys.exit(main())
