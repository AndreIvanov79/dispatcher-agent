"""Build the offline place tables in src/dispatch/geo/data/ from the Census Gazetteer.

    uv run python -I scripts/build_geo.py 2024_Gaz_zcta_national.zip \
        2024_Gaz_place_national.zip 2024_Gaz_cousubs_national.zip

Inputs (public domain, US Census Bureau):
https://www2.census.gov/geo/docs/maps-data/data/gazetteer/2024_Gazetteer/
Either the .zip as downloaded or the .txt inside it.

Outputs, gzipped tab-separated text, rebuilt byte for byte from the same input:
  zcta.tsv.gz    ZIP  lat  lon
  places.tsv.gz  ST   name lat  lon   (descriptors such as "city", "CDP" removed)

Several places of one state can share a name once the descriptor is gone ("Abbeville
city" and "Abbeville CDP"). The reader keeps the first row for a name, so rows are
written in priority order:
  1. places: incorporated first, then larger land area first;
  2. short names of consolidated governments ("Nashville" for "Nashville-Davidson
     metropolitan government") and "Honolulu" for "Urban Honolulu";
  3. towns and townships that are not places ("Edison township", NJ), from the county
     subdivision file: local governments only, and only names that occur in one county
     of the state ("Washington township" is in dozens of PA counties: no row at all,
     rather than a guess a hundred miles off).
"""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import zipfile
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "src" / "dispatch" / "geo" / "data"
SOURCE = (
    "Public domain: US Census Bureau, 2024 Gazetteer Files (ZCTA, Places, County "
    "Subdivisions), "
    "https://www2.census.gov/geo/docs/maps-data/data/gazetteer/2024_Gazetteer/\n"
)

# Census writes the legal/statistical descriptor in lower case after the name
# ("Kansas City city", "Echols County consolidated government"); real names are
# capitalized ("Carson City"), so the match is case-sensitive. Longest first.
DESCRIPTORS = (
    "city and borough",
    "consolidated government",
    "metropolitan government",
    "unified government",
    "metro government",
    "metro township",
    "charter township",
    "urban county",
    "zona urbana",
    "comunidad",
    "municipality",
    "corporation",
    "plantation",
    "borough",
    "township",
    "village",
    "town",
    "city",
    "CDP",
)
CONSOLIDATED_LSAD = {"00", "UG", "CG", "MG", "UC"}
INCORPORATED = {"A", "F"}  # FUNCSTAT: active government / fictitious (balance) entity
# County subdivisions kept: governments (FUNCSTAT A, B, C, G) that are towns or
# townships. Not census county divisions, precincts, barrios or unorganized territory
# (statistical), nor townships without a government (N).
GOVERNMENT = {"A", "B", "C", "G"}
TOWNSHIP_KINDS = {"", "town", "township", "charter township", "plantation"}


def split_descriptor(name: str) -> tuple[str, str]:
    """("Kansas City", "city") from "Kansas City city"."""
    name = name.strip().removesuffix(" (balance)")
    for descriptor in DESCRIPTORS:
        if name.endswith(" " + descriptor):
            return name[: -len(descriptor) - 1].rstrip(), descriptor
    return name, ""


def strip_descriptor(name: str) -> str:
    return split_descriptor(name)[0]


def short_name(name: str, lsad: str) -> str | None:
    """The name people use when the Census name is longer.

    "Athens" for the consolidated "Athens-Clarke County"; "Honolulu" for "Urban Honolulu".
    """
    if name.startswith("Urban "):
        return name.removeprefix("Urban ")
    if lsad in CONSOLIDATED_LSAD:
        for sep in ("-", "/", ","):
            if sep in name:
                return name.split(sep, 1)[0].strip() or None
    return None


def rows(path: Path) -> Iterator[dict[str, str]]:
    """Gazetteer rows from the .zip or the .txt; values and headers stripped."""
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as archive:
            (member,) = [n for n in archive.namelist() if n.endswith(".txt")]
            text = archive.read(member).decode("utf-8")
    else:
        text = path.read_text(encoding="utf-8")
    reader = csv.reader(io.StringIO(text), delimiter="\t")
    header = [h.strip() for h in next(reader)]
    for values in reader:
        if values:
            yield dict(zip(header, (v.strip() for v in values), strict=True))


def coord(value: str) -> str:
    return f"{float(value):.4f}"


def zcta_lines(path: Path) -> list[str]:
    found = {
        r["GEOID"]: f"{r['GEOID']}\t{coord(r['INTPTLAT'])}\t{coord(r['INTPTLONG'])}"
        for r in rows(path)
        if len(r["GEOID"]) == 5 and r["GEOID"].isdigit()
    }
    return [found[z] for z in sorted(found)]


def place_lines(path: Path, cousubs: Path | None = None) -> list[str]:
    places = []
    for r in rows(path):
        places.append(
            (
                r["USPS"],
                r["FUNCSTAT"] not in INCORPORATED,
                -int(r["ALAND"] or 0),
                strip_descriptor(r["NAME"]),
                r["LSAD"],
                coord(r["INTPTLAT"]),
                coord(r["INTPTLONG"]),
            )
        )
    places.sort()
    seen: set[tuple[str, str]] = set()
    lines: list[str] = []
    aliases: list[str] = []
    for state, _, _, name, lsad, lat, lon in places:
        key = (state, name.casefold())
        if key in seen:
            continue
        seen.add(key)
        lines.append(f"{state}\t{name}\t{lat}\t{lon}")
        if short := short_name(name, lsad):
            aliases.append(f"{state}\t{short}\t{lat}\t{lon}")
    return lines + aliases + (township_lines(cousubs, seen) if cousubs else [])


def township_lines(path: Path, taken: set[tuple[str, str]]) -> list[str]:
    """Towns and townships whose name is unique in the state and not already a place."""
    kept = []
    for r in rows(path):
        name, kind = split_descriptor(r["NAME"])
        if r["FUNCSTAT"] in GOVERNMENT and kind in TOWNSHIP_KINDS:
            lat, lon = coord(r["INTPTLAT"]), coord(r["INTPTLONG"])
            kept.append((r["USPS"], -int(r["ALAND"] or 0), name, lat, lon))
    kept.sort()
    counts = Counter((state, name.casefold()) for state, _, name, _, _ in kept)
    return [
        f"{state}\t{name}\t{lat}\t{lon}"
        for state, _, name, lat, lon in kept
        if counts[(state, name.casefold())] == 1 and (state, name.casefold()) not in taken
    ]


def write_gz(path: Path, lines: list[str]) -> int:
    data = ("\n".join(lines) + "\n").encode("utf-8")
    with (
        path.open("wb") as raw,
        gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=9, mtime=0) as out,
    ):
        out.write(data)
    return path.stat().st_size


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("zcta", type=Path, help="2024_Gaz_zcta_national .zip or .txt")
    parser.add_argument("places", type=Path, help="2024_Gaz_place_national .zip or .txt")
    parser.add_argument("cousubs", type=Path, help="2024_Gaz_cousubs_national .zip or .txt")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    zips = zcta_lines(args.zcta)
    places = place_lines(args.places, args.cousubs)
    size_z = write_gz(args.out / "zcta.tsv.gz", zips)
    size_p = write_gz(args.out / "places.tsv.gz", places)
    (args.out / "SOURCE.txt").write_text(SOURCE, encoding="utf-8")
    print(f"zcta.tsv.gz    {len(zips):>6} ZIPs    {size_z / 1024:7.0f} KiB")
    print(f"places.tsv.gz  {len(places):>6} places  {size_p / 1024:7.0f} KiB")


if __name__ == "__main__":
    main()
