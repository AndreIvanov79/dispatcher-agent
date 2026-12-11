"""A fake OSRM route service behind httpx.MockTransport."""

from __future__ import annotations

import re

import httpx

BASE_URL = "https://osrm.test/routed-car"
DOWN = "down"  # in `fail`: the connection is refused


class FakeOsrm:
    def __init__(self, meters: float = 490_850.0, seconds: float = 19_800.0) -> None:
        self.meters = meters
        self.seconds = seconds
        self.requests: list[httpx.Request] = []
        self.fail: list[int | str] = []  # HTTP statuses (or DOWN) for the next calls
        self.answer: tuple[int, dict[str, object]] | None = None  # a fixed reply instead

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handle)

    def points(self, request: httpx.Request) -> list[tuple[float, float]]:
        """The (lat, lon) pairs a request asked for."""
        path = request.url.path.rsplit("/", 1)[-1]
        pairs = [tuple(map(float, p.split(","))) for p in path.split(";")]
        return [(lat, lon) for lon, lat in pairs]

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        assert re.fullmatch(r"/routed-car/route/v1/driving/[-\d.]+,[-\d.]+;[-\d.]+,[-\d.]+",
                            request.url.path), request.url.path  # fmt: skip
        if self.fail:
            failure = self.fail.pop(0)
            if failure == DOWN:
                raise httpx.ConnectError("connection refused", request=request)
            return httpx.Response(int(failure), text="<html>Service Unavailable</html>")
        if self.answer:
            status, body = self.answer
            return httpx.Response(status, json=body)
        return httpx.Response(
            200,
            json={
                "code": "Ok",
                "routes": [
                    {
                        "distance": self.meters,
                        "duration": self.seconds,
                        "weight": self.seconds,
                        "weight_name": "routability",
                        "legs": [{"distance": self.meters, "duration": self.seconds}],
                    }
                ],
                "waypoints": [{"location": [lon, lat]} for lat, lon in self.points(request)],
            },
        )
