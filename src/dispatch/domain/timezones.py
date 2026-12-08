"""Timezone resolution for appointment times quoted in local time."""

from __future__ import annotations

import re
from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

_LABELS: dict[str, str] = {
    "EASTERN": "America/New_York",
    "CENTRAL": "America/Chicago",
    "MOUNTAIN": "America/Denver",
    "PACIFIC": "America/Los_Angeles",
    "ALASKA": "America/Anchorage",
    "HAWAII": "Pacific/Honolulu",
}
_ABBREVIATIONS: dict[str, str] = {
    "ET": "EASTERN", "EST": "EASTERN", "EDT": "EASTERN",
    "CT": "CENTRAL", "CST": "CENTRAL", "CDT": "CENTRAL",
    "MT": "MOUNTAIN", "MST": "MOUNTAIN", "MDT": "MOUNTAIN",
    "PT": "PACIFIC", "PST": "PACIFIC", "PDT": "PACIFIC",
}  # fmt: skip

# Primary zone per state. States split across zones (TX, FL, TN, KY, IN, MI, ND, SD,
# NE, KS, OR, ID) map to the zone covering most freight; results derived from this
# table are therefore flagged as low confidence by callers.
_EASTERN = ["CT", "DE", "DC", "FL", "GA", "IN", "KY", "ME", "MD", "MA", "MI"]
_EASTERN += ["NH", "NJ", "NY", "NC", "OH", "PA", "RI", "SC", "VT", "VA", "WV"]
_CENTRAL = ["AL", "AR", "IL", "IA", "KS", "LA", "MN", "MS", "MO", "NE", "ND", "OK", "SD"]
_CENTRAL += ["TN", "TX", "WI"]
STATE_TZ: dict[str, str] = {
    **dict.fromkeys(_EASTERN, "America/New_York"),
    **dict.fromkeys(_CENTRAL, "America/Chicago"),
    **dict.fromkeys(["CO", "MT", "NM", "UT", "WY", "ID"], "America/Denver"),
    "AZ": "America/Phoenix",
    **dict.fromkeys(["CA", "NV", "OR", "WA"], "America/Los_Angeles"),
    "AK": "America/Anchorage",
    "HI": "Pacific/Honolulu",
}


def tz_from_label(text: str | None) -> ZoneInfo | None:
    """'EASTERN TIME', 'Central', 'CST', 'PT' → ZoneInfo. Unknown → None."""
    if not text:
        return None
    for word in re.findall(r"[A-Za-z]+", text.upper()):
        name = _LABELS.get(word) or _LABELS.get(_ABBREVIATIONS.get(word, ""))
        if name:
            return ZoneInfo(name)
    return None


def tz_from_name(name: str | None) -> ZoneInfo | None:
    """IANA name ('America/Chicago') → ZoneInfo; falls back to label parsing."""
    if not name:
        return None
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError):
        return tz_from_label(name)


def tz_for_state(state: str | None) -> ZoneInfo | None:
    zone = STATE_TZ.get((state or "").upper())
    return ZoneInfo(zone) if zone else None


def localize(naive: datetime, tz: ZoneInfo) -> datetime:
    if naive.tzinfo is not None:
        return naive
    return naive.replace(tzinfo=tz)
