"""Convenience CLI entry point for Module 6: Medium-Range Forecast Analysis."""

from __future__ import annotations

import sys

from src.forecast_analysis.forecast_pipeline import main

if __name__ == "__main__":
    sys.exit(main())
