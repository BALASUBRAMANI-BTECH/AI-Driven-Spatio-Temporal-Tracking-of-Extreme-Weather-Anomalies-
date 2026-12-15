"""Convenience CLI entry point for Module 3: Weather Feature Extraction."""

from __future__ import annotations

import sys

from src.feature_extraction.feature_pipeline import main

if __name__ == "__main__":
    sys.exit(main())
