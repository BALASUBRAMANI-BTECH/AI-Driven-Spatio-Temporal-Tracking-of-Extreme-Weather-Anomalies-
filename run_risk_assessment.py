"""Convenience CLI entry point for Module 7: Risk Assessment & Alert Generation."""

from __future__ import annotations

import sys

from src.risk_assessment.risk_pipeline import main

if __name__ == "__main__":
    sys.exit(main())
