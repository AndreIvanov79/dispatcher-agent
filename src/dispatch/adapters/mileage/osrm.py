"""Road miles from an OSRM server; a marked straight-line estimate when it is down.

    providers:
      mileage:
        - provider: osrm
          options:
            base_url: https://routing.openstreetmap.de/routed-car  # default; or your own server
            circuity: 1.18   # road miles per straight-line mile, for the fallback

Places are located offline (`dispatch.geo`: ZIP, else "City, ST"), so the server sees
two coordinates and nothing else. The default is the public FOSSGIS server: free,
at most one request a second, and it wants a User-Agent that names the application.

Hours are OSRM's car-profile driving time. When the server cannot be reached (network
error, 429 or 5xx after the retries) the route is haversine × circuity at 50 mph and
`estimated=True`, so callers can say it is an estimate.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, ClassVar

import httpx

from dispatch.geo import LatLon, haversine_miles, locate
from dispatch.ports.base import (
    Capability,
    NotFoundError,
    Port,
    PortError,
    ProviderUnavailableError,
)
from dispatch.ports.mileage import RouteEstimate
from dispatch.registry import register

log = logging.getLogger(__name__)

PUBLIC_SERVER = "https://routing.openstreetmap.de/routed-car"
USER_AGENT = "dispatch-agent/0.1 (freight dispatch; road miles)"
METERS_PER_MILE = 1609.344
FALLBACK_MPH = 50
_NO_ROUTE = {"NoRoute", "NoSegment"}


@register(Port.MILEAGE, "osrm")
class OsrmMileage:
    provider: ClassVar[str] = "osrm"
    capabilities: ClassVar[frozenset[Capability]] = frozenset({Capability.MILEAGE})

    def __init__(
        self,
        *,
        tenant_id: str,
        base_url: str = PUBLIC_SERVER,
        circuity: float = 1.18,
        timeout: float = 15.0,
        retry_delays: tuple[float, ...] = (1.0, 2.0),
        user_agent: str = USER_AGENT,
        transport: httpx.AsyncBaseTransport | None = None,  # tests
    ) -> None:
        self.tenant_id = tenant_id
        self.base_url = base_url.rstrip("/")
        self.circuity = circuity
        self.retry_delays = tuple(retry_delays)
        self.client = httpx.AsyncClient(
            timeout=timeout, transport=transport, headers={"User-Agent": user_agent}
        )

    async def get_route(self, origin: str, destination: str) -> RouteEstimate:
        a, b = locate(origin), locate(destination)  # NotFoundError: nothing is sent
        try:
            meters, seconds = await self.route(a, b)
        except ProviderUnavailableError as exc:
            miles = round(haversine_miles(a, b) * self.circuity)
            log.warning("OSRM unavailable, straight-line estimate %s → %s: %s",
                        origin, destination, exc)  # fmt: skip
            return RouteEstimate(
                provider=self.provider,
                origin=origin,
                destination=destination,
                miles=miles,
                drive_hours=round(miles / FALLBACK_MPH, 1),
                estimated=True,
            )
        return RouteEstimate(
            provider=self.provider,
            origin=origin,
            destination=destination,
            miles=round(meters / METERS_PER_MILE),
            drive_hours=round(seconds / 3600, 1),
        )

    async def route(self, a: LatLon, b: LatLon) -> tuple[float, float]:
        """(meters, seconds) by road between two (lat, lon) points."""
        url = f"{self.base_url}/route/v1/driving/{a[1]:.5f},{a[0]:.5f};{b[1]:.5f},{b[0]:.5f}"
        delays = iter(self.retry_delays)
        while True:
            problem = await self._try(url)
            if isinstance(problem, tuple):
                return problem
            delay = next(delays, None)
            if delay is None:
                raise ProviderUnavailableError(f"OSRM: {problem}")
            await asyncio.sleep(delay)

    async def _try(self, url: str) -> tuple[float, float] | str:
        """The route, or why it is worth trying again; raises when it is not."""
        try:
            response = await self.client.get(url, params={"overview": "false"})
        except httpx.TransportError as exc:
            return repr(exc)
        status = response.status_code
        if status == 429 or status >= 500:
            return f"HTTP {status}"
        try:
            body: dict[str, Any] = response.json()
        except ValueError:
            body = {}
        code = body.get("code")
        if status == 200 and code == "Ok":
            try:
                route = body["routes"][0]
                return float(route["distance"]), float(route["duration"])
            except (KeyError, IndexError, TypeError, ValueError):
                return "unreadable route in the response"
        if status == 200 and not body:
            return "unreadable response"  # a proxy page instead of JSON
        detail = f"{code}: {body.get('message', '')}" if code else response.text[:200]
        if code in _NO_ROUTE:
            raise NotFoundError(f"OSRM: no road route ({detail})")
        raise PortError(f"OSRM: HTTP {status} {detail}")

    async def aclose(self) -> None:
        await self.client.aclose()
