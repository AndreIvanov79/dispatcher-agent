"""Offline lat/lon for US places: a 5-digit ZIP, else "City, ST".

The tables in `data/` come from the Census Gazetteer (public domain, see
data/SOURCE.txt) and are built by scripts/build_geo.py. They load on first use.
Cities, towns and CDPs, plus towns and townships that are local governments
("Edison, NJ"); a township name found in several counties of a state is left out,
so it is not found rather than placed in the wrong county.
"""

from __future__ import annotations

import gzip
import re
import unicodedata
from functools import cache
from importlib import resources

from dispatch.geo.distance import haversine_miles
from dispatch.ports.base import NotFoundError

LatLon = tuple[float, float]

STATES = {
    "AL": "Alabama", "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas", "CA": "California",
    "CO": "Colorado", "CT": "Connecticut", "DE": "Delaware", "DC": "District of Columbia",
    "FL": "Florida", "GA": "Georgia", "HI": "Hawaii", "ID": "Idaho", "IL": "Illinois",
    "IN": "Indiana", "IA": "Iowa", "KS": "Kansas", "KY": "Kentucky", "LA": "Louisiana",
    "ME": "Maine", "MD": "Maryland", "MA": "Massachusetts", "MI": "Michigan",
    "MN": "Minnesota", "MS": "Mississippi", "MO": "Missouri", "MT": "Montana",
    "NE": "Nebraska", "NV": "Nevada", "NH": "New Hampshire", "NJ": "New Jersey",
    "NM": "New Mexico", "NY": "New York", "NC": "North Carolina", "ND": "North Dakota",
    "OH": "Ohio", "OK": "Oklahoma", "OR": "Oregon", "PA": "Pennsylvania", "PR": "Puerto Rico",
    "RI": "Rhode Island", "SC": "South Carolina", "SD": "South Dakota", "TN": "Tennessee",
    "TX": "Texas", "UT": "Utah", "VT": "Vermont", "VA": "Virginia", "WA": "Washington",
    "WV": "West Virginia", "WI": "Wisconsin", "WY": "Wyoming",
}  # fmt: skip
_STATE_CODES = {code.lower(): code for code in STATES} | {
    name.lower(): code for code, name in STATES.items()
}

_ZIP = re.compile(r"(?<!\d)(\d{5})(?:-\d{4})?(?!\d)")
_COUNTRY = re.compile(r"[\s,]*\b(?:usa|us|u\.s\.a?\.?|united states(?: of america)?)\W*$", re.I)
# One spelling for words that are written both ways in place names.
_WORDS = {"saint": "st", "sainte": "ste", "fort": "ft", "mount": "mt"}
# A kind of place people add to the name; tried without it when the full name is unknown.
_KINDS = {"city", "town", "township", "twp", "village", "borough"}


def normalize(name: str) -> str:
    """Matching key for a place name: no accents, case, punctuation or St./Saint split."""
    text = unicodedata.normalize("NFKD", name)
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    text = re.sub(r"[.'’]", "", text)
    words = re.sub(r"[^a-z0-9]+", " ", text).split()
    return " ".join(_WORDS.get(w, w) for w in words)


def state_code(text: str) -> str | None:
    """Two-letter code from "NY", "N.Y." or "New York"."""
    key = " ".join(text.replace(".", " ").split()).lower()
    if len(key) == 3 and key[1] == " ":  # "n y" from "N.Y."
        key = key.replace(" ", "")
    return _STATE_CODES.get(key)


def _rows(name: str) -> list[list[str]]:
    blob = resources.files("dispatch.geo").joinpath("data", name).read_bytes()
    return [line.split("\t") for line in gzip.decompress(blob).decode("utf-8").splitlines()]


@cache
def _zips() -> dict[str, LatLon]:
    return {z: (float(lat), float(lon)) for z, lat, lon in _rows("zcta.tsv.gz")}


@cache
def _places() -> dict[tuple[str, str], LatLon]:
    found: dict[tuple[str, str], LatLon] = {}
    for state, name, lat, lon in _rows("places.tsv.gz"):
        # Rows come in priority order (incorporated, then larger): the first one wins.
        found.setdefault((state, normalize(name)), (float(lat), float(lon)))
    return found


@cache
def _named_places() -> list[tuple[str, str, LatLon]]:
    return [(state, name, (float(lat), float(lon)))
            for state, name, lat, lon in _rows("places.tsv.gz")]  # fmt: skip


def nearest_place(at: LatLon) -> str:
    """ "City, ST" of the place in the tables nearest to a position (an ELD's)."""
    state, name, _ = min(_named_places(), key=lambda row: haversine_miles(at, row[2]))
    return f"{name}, {state}"


def split_city_state(text: str) -> tuple[str, str] | None:
    """("Baldwinsville", "NY") from "Baldwinsville, NY 13027", "Taunton MA" and the like."""
    text = _COUNTRY.sub("", _ZIP.sub(" ", text))
    parts = [p.strip() for p in text.split(",") if p.strip()]
    if not parts:
        return None
    if len(parts) >= 2 and (state := state_code(parts[-1])):
        return parts[-2], state
    words = parts[-1].split()
    for size in (3, 2, 1):  # "Fort Worth TX", "Raleigh North Carolina", "District of Columbia"
        if len(words) > size and (state := state_code(" ".join(words[-size:]))):
            return " ".join(words[:-size]), state
    return None


def find_city(city: str, state: str) -> LatLon | None:
    places = _places()
    key = normalize(city)
    if (state, key) in places:
        return places[(state, key)]
    # "New York City" is "New York" in the tables, "Edison Township" is "Edison".
    head, _, last = key.rpartition(" ")
    if head and last in _KINDS:
        return places.get((state, head.removesuffix(" charter")))
    return None


def locate(place: str) -> LatLon:
    """(lat, lon) of a US place from its ZIP if it has one, else from "City, ST".

    Raises NotFoundError when neither is in the tables.
    """
    zips = _ZIP.findall(place)
    if zips and zips[-1] in _zips():  # the last one: a street number comes first
        return _zips()[zips[-1]]
    if (parsed := split_city_state(place)) and (found := find_city(*parsed)):
        return found
    raise NotFoundError(f"cannot place {place!r}: no known US ZIP or 'City, ST'")
