"""Convenience CLI entry point for Module 5: Spatio-Temporal Anomaly Tracking."""

from __future__ import annotations

import sys

from src.spatiotemporal_tracking.tracking_pipeline import main

if __name__ == "__main__":
    sys.exit(main())
