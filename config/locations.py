"""Geographical location models and loader utilities."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class Location:
    """Represents a monitored geographical location."""

    name: str
    latitude: float
    longitude: float
    state: str = ""
    country: str = "India"
    climate_zone: str = ""

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("Location name cannot be empty.")
        if not (-90.0 <= float(self.latitude) <= 90.0):
            raise ValueError(f"Invalid latitude {self.latitude} for {self.name}.")
        if not (-180.0 <= float(self.longitude) <= 180.0):
            raise ValueError(f"Invalid longitude {self.longitude} for {self.name}.")

    @property
    def slug(self) -> str:
        """Filesystem-safe lowercase identifier for the location."""
        return (
            self.name.strip()
            .lower()
            .replace(" ", "_")
            .replace(",", "")
            .replace("/", "_")
        )

    def to_dict(self) -> dict:
        """Return a JSON-serializable dictionary representation."""
        return asdict(self)


DEFAULT_LOCATIONS: list[Location] = [
    Location(
        name="Chennai",
        state="Tamil Nadu",
        country="India",
        latitude=13.0827,
        longitude=80.2707,
        climate_zone="Tropical wet and dry (coastal)",
    ),
    Location(
        name="Coimbatore",
        state="Tamil Nadu",
        country="India",
        latitude=11.0168,
        longitude=76.9558,
        climate_zone="Tropical semi-arid",
    ),
    Location(
        name="Madurai",
        state="Tamil Nadu",
        country="India",
        latitude=9.9252,
        longitude=78.1198,
        climate_zone="Tropical wet and dry",
    ),
    Location(
        name="Bengaluru",
        state="Karnataka",
        country="India",
        latitude=12.9716,
        longitude=77.5946,
        climate_zone="Tropical savanna (highland)",
    ),
    Location(
        name="Mumbai",
        state="Maharashtra",
        country="India",
        latitude=19.0760,
        longitude=72.8777,
        climate_zone="Tropical monsoon (coastal)",
    ),
    Location(
        name="Delhi",
        state="Delhi",
        country="India",
        latitude=28.6139,
        longitude=77.2090,
        climate_zone="Humid subtropical / semi-arid",
    ),
]


def load_locations(config_path: str | Path | None = None) -> list[Location]:
    """Load locations from a JSON file, falling back to DEFAULT_LOCATIONS.

    Args:
        config_path: Optional path to a JSON file containing a list of location dicts.

    Returns:
        Validated list of Location objects.
    """
    if config_path is None:
        return list(DEFAULT_LOCATIONS)

    path = Path(config_path)
    if not path.exists():
        return list(DEFAULT_LOCATIONS)

    with path.open("r", encoding="utf-8") as fh:
        raw_items = json.load(fh)

    if not isinstance(raw_items, list) or not raw_items:
        raise ValueError(f"Locations config at {path} must be a non-empty JSON list.")

    return validate_locations(
        Location(
            name=str(item["name"]),
            latitude=float(item["latitude"]),
            longitude=float(item["longitude"]),
            state=str(item.get("state", "")),
            country=str(item.get("country", "India")),
            climate_zone=str(item.get("climate_zone", "")),
        )
        for item in raw_items
    )


def validate_locations(locations: Iterable[Location]) -> list[Location]:
    """Deduplicate and validate an iterable of Location objects."""
    seen_names: set[str] = set()
    validated: list[Location] = []
    for loc in locations:
        key = loc.name.strip().lower()
        if key in seen_names:
            continue
        seen_names.add(key)
        validated.append(loc)
    return validated
