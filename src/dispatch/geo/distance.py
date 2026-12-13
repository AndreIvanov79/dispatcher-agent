from __future__ import annotations

from math import asin, cos, radians, sin, sqrt

EARTH_RADIUS_MILES = 3958.8
ROAD_FACTOR = 1.18  # road miles per straight-line mile, on average over US freight lanes


def haversine_miles(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Great-circle miles between two (lat, lon) points."""
    lat1, lon1, lat2, lon2 = map(radians, (*a, *b))
    h = sin((lat2 - lat1) / 2) ** 2 + cos(lat1) * cos(lat2) * sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_MILES * asin(min(1.0, sqrt(h)))


def road_miles_estimate(a: tuple[float, float], b: tuple[float, float]) -> int:
    """Road miles guessed offline: the straight line times the usual detour."""
    return round(haversine_miles(a, b) * ROAD_FACTOR)
