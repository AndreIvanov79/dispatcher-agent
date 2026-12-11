"""Offline place lookup (Census Gazetteer tables) and straight-line miles."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

from dispatch.geo import haversine_miles, locate
from dispatch.ports.base import NotFoundError

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "build_geo.py"


def near(a: tuple[float, float], b: tuple[float, float], degrees: float = 0.2) -> bool:
    return abs(a[0] - b[0]) < degrees and abs(a[1] - b[1]) < degrees


# --- ZIP ------------------------------------------------------------------------------


def test_zip_alone() -> None:
    assert near(locate("13027"), (43.17, -76.36))


def test_zip_wins_over_the_street_number_and_the_city() -> None:
    assert locate("4500 Main St, Taunton, MA 02780-1234") == locate("02780")


def test_unknown_zip_falls_back_to_the_city() -> None:
    assert locate("Taunton, MA 00000") == locate("Taunton, MA")


# --- City, ST ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("place", "where"),
    [
        ("Baldwinsville, NY", (43.16, -76.34)),
        ("Taunton MA", (41.90, -71.10)),
        ("Raleigh, North Carolina", (35.83, -78.64)),
        ("Dallas, TX, USA", (32.79, -96.77)),
        ("Washington, D.C.", (38.90, -77.02)),
    ],
)
def test_city_and_state(place: str, where: tuple[float, float]) -> None:
    assert near(locate(place), where)


@pytest.mark.parametrize(
    ("place", "same_as"),
    [
        ("Saint Louis, MO", "St. Louis, MO"),
        ("St Louis, Missouri", "St. Louis, MO"),
        ("Ft. Worth, TX", "Fort Worth, TX"),
        ("Canon City, CO", "Cañon City, CO"),
        ("New York City, NY", "New York, NY"),
        ("NASHVILLE, tn", "Nashville-Davidson, TN"),
    ],
)
def test_spellings_of_one_place(place: str, same_as: str) -> None:
    assert locate(place) == locate(same_as)


@pytest.mark.parametrize(
    ("place", "where"),
    [
        ("Kansas City, MO", (39.13, -94.55)),  # "Kansas City city"
        ("Carson City, NV", (39.15, -119.75)),  # "City" is part of the name
        ("Juneau, AK", (58.37, -134.18)),  # "city and borough"
        ("Mayaguez, PR", (18.20, -67.14)),  # "Mayagüez zona urbana"
        ("Louisville, KY", (38.17, -85.65)),  # "Louisville/Jefferson County metro government"
        ("Honolulu, HI", (21.32, -157.85)),  # "Urban Honolulu CDP"
    ],
)
def test_census_descriptors_are_stripped(place: str, where: tuple[float, float]) -> None:
    assert near(locate(place), where)


@pytest.mark.parametrize(
    ("place", "where"),
    [
        ("Edison, NJ", (40.50, -74.35)),
        ("Piscataway, NJ", (40.55, -74.46)),
        ("Bensalem, PA", (40.11, -74.94)),
    ],
)
def test_townships_that_are_not_census_places(place: str, where: tuple[float, float]) -> None:
    assert near(locate(place), where)


@pytest.mark.parametrize(
    ("place", "same_as"),
    [
        ("Edison Township, NJ", "Edison, NJ"),
        ("Bensalem Twp, PA", "Bensalem, PA"),
        ("Canton Charter Township, MI", "Canton, MI"),
    ],
)
def test_the_word_township_is_optional(place: str, same_as: str) -> None:
    assert locate(place) == locate(same_as)


@pytest.mark.parametrize(
    "place", ["Atlantis, NY", "Springfield", "Toronto, ON", "", "NY", "Nowhere Special, TX"]
)
def test_unknown_place(place: str) -> None:
    with pytest.raises(NotFoundError):
        locate(place)


# --- distance ---------------------------------------------------------------------------


def test_haversine_miles() -> None:
    assert haversine_miles((0.0, 0.0), (0.0, 1.0)) == pytest.approx(69.09, abs=0.01)
    a, b = locate("Baldwinsville, NY"), locate("Taunton, MA")
    assert haversine_miles(a, b) == pytest.approx(haversine_miles(b, a))
    assert 270 < haversine_miles(a, b) < 290
    assert haversine_miles(a, a) == 0


# --- the table builder -----------------------------------------------------------------


@pytest.fixture(scope="module")
def build_geo() -> ModuleType:
    spec = importlib.util.spec_from_file_location("build_geo", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("census", "name"),
    [
        ("Kansas City city", "Kansas City"),
        ("Carson City", "Carson City"),
        ("Abanda CDP", "Abanda"),
        ("Addison town", "Addison"),
        ("Juneau city and borough", "Juneau"),
        ("Indianapolis city (balance)", "Indianapolis"),
        ("Echols County consolidated government", "Echols County"),
        ("Juana Díaz zona urbana", "Juana Díaz"),
        ("Canton charter township", "Canton"),
    ],
)
def test_build_strips_descriptors(build_geo: ModuleType, census: str, name: str) -> None:
    assert build_geo.strip_descriptor(census) == name


def test_build_orders_places_so_the_reader_keeps_the_right_one(
    build_geo: ModuleType, tmp_path: Path
) -> None:
    header = "USPS\tGEOID\tANSICODE\tNAME\tLSAD\tFUNCSTAT\tALAND\tAWATER\tALAND_SQMI\t" \
             "AWATER_SQMI\tINTPTLAT\tINTPTLONG"  # fmt: skip
    rows = [
        "ZZ\t1\t1\tTestville CDP\t57\tS\t9000\t0\t0\t0\t40.1\t-75.1",
        "ZZ\t2\t2\tTestville city\t25\tA\t100\t0\t0\t0\t40.2\t-75.2",
        "ZZ\t3\t3\tOakmoor-Fen unified government (balance)\t00\tF\t50\t0\t0\t0\t41.0\t-76.0",
        "ZZ\t4\t4\tOakmoor CDP\t57\tS\t10\t0\t0\t0\t42.0\t-77.0",
    ]
    source = tmp_path / "places.txt"
    source.write_text("\n".join([header, *rows]) + "\n", encoding="utf-8")
    cousubs = tmp_path / "cousubs.txt"
    cousubs.write_text(
        "\n".join(
            [
                "USPS\tGEOID\tANSICODE\tNAME\tFUNCSTAT\tALAND\tAWATER\tALAND_SQMI\t"
                "AWATER_SQMI\tINTPTLAT\tINTPTLONG",
                "ZZ\t9900100001\t1\tBrinmark township\tA\t500\t0\t0\t0\t43.0\t-78.0",
                "ZZ\t9900100002\t2\tTestville township\tA\t900\t0\t0\t0\t43.1\t-78.1",
                "ZZ\t9900100003\t3\tLantern township\tA\t500\t0\t0\t0\t43.2\t-78.2",
                "ZZ\t9900300004\t4\tLantern township\tA\t700\t0\t0\t0\t44.2\t-79.2",
                "ZZ\t9900100005\t5\tQuillby CCD\tS\t500\t0\t0\t0\t43.3\t-78.3",
                "ZZ\t9900100006\t6\tMarrow township\tN\t500\t0\t0\t0\t43.4\t-78.4",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    assert build_geo.place_lines(source, cousubs) == [
        "ZZ\tTestville\t40.2000\t-75.2000",  # incorporated beats a larger CDP
        "ZZ\tOakmoor-Fen\t41.0000\t-76.0000",
        "ZZ\tOakmoor\t42.0000\t-77.0000",  # the real place before the short name below
        "ZZ\tOakmoor\t41.0000\t-76.0000",
        # Townships last. Not: a place's name, a name in two counties, a census county
        # division (statistical), a township without a government.
        "ZZ\tBrinmark\t43.0000\t-78.0000",
    ]
