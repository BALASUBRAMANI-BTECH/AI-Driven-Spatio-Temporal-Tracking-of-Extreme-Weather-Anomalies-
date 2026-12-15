"""Convenience CLI entry point for Module 4: AI-Based Weather Anomaly Detection."""

from __future__ import annotations

import sys

from src.anomaly_detection.anomaly_pipeline import main

if __name__ == "__main__":
    sys.exit(main())
