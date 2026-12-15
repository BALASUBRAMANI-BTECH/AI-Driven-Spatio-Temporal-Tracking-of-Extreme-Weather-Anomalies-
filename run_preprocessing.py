"""Convenience entry point to execute Module 2: Weather Data Preprocessing."""

from __future__ import annotations

import sys

from src.data_preprocessing.preprocessing_pipeline import main

if __name__ == "__main__":
    sys.exit(main())
