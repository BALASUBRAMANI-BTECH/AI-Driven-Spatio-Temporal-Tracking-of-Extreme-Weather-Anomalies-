"""Configuration package for the Weather Anomaly Tracking project."""

from config.locations import DEFAULT_LOCATIONS, Location, load_locations
from config.settings import Settings, get_settings

__all__ = [
    "DEFAULT_LOCATIONS",
    "Location",
    "Settings",
    "get_settings",
    "load_locations",
]
