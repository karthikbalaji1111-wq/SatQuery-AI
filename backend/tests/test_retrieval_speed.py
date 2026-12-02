"""Scene retrieval: windows fetched at once, and settled answers kept.

A run used to search the catalog and download a preview for each time window
in turn, then do all of it again for a repeated question. These pin the three
things that make retrieval quick without changing what it returns:

* every window is searched and previewed concurrently, in the order asked;
* a catalog answer for a settled period is kept, a recent one never is;
* a preview already rendered is reused, and a failure is never kept.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, date, datetime, timedelta
from typing import Any

import httpx
import pytest
from app.core.errors import UpstreamServiceError
from app.services.geospatial.schemas import BoundingBox
from app.services.query.execution import QueryExecutionService
from app.services.query.schemas import QueryExecutionRequest
from app.services.query.service import QueryService
from app.services.satellite import ImageryRequest, ImageryService, SatelliteService
from app.services.satellite.cache import ModelCache
from app.services.satellite.schemas import SceneSearchRequest, SceneSearchResponse

from tests.test_imagery import RecordingFetcher, RecordingReader
from tests.test_query_execution import (
    COMPARISON,
    FakeGeospatialService,
    FakeImageryService,
    make_intent,
    make_scene,
    make_search_response,
)
from tests.test_satellite import SCENE_FEATURE, feature_collection

BBOX = BoundingBox(west=80.20, south=13.00, east=80.24, north=13.04)


# --------------------------------------------------------------------------- #
# Windows run concurrently
# --------------------------------------------------------------------------- #


class GatedSatellite:
    """A catalog that answers only once every window has asked."""

    def __init__(self, expected: int) -> None:
        self.started: list[str] = []
        self._expected = expected
        self._all_asked = asyncio.Event()

    async def search(self, request: SceneSearchRequest) -> SceneSearchResponse:
        self.started.append(request.start_date.isoformat())
        if len(self.started) == self._expected:
            self._all_asked.set()
        # Run in turn, the second search would never start while the first
        # waits here, and the run would time out.
        await asyncio.wait_for(self._all_asked.wait(), timeout=2)
        return make_search_response(
            make_scene(f"S-{request.start_date.isoformat()}", cloud_cover=1.0)
        )


def test_every_window_is_searched_at_once_and_kept_in_order() -> None:
    satellite = GatedSatellite(expected=2)
    service = QueryExecutionService(
        query_service=QueryService(geospatial_service=FakeGeospatialService()),  # type: ignore[arg-type]
        satellite_service=satellite,  # type: ignore[arg-type]
        imagery_service=FakeImageryService(),  # type: ignore[arg-type]
    )
    intent = make_intent(temporal_mode="compare", time_windows=COMPARISON)

    result = asyncio.run(
        service.execute(QueryExecutionRequest(intent=intent, include_imagery=True))
    )

    assert sorted(satellite.started) == ["2023-01-01", "2024-01-01"]
    assert [w.label for w in result.windows] == ["baseline", "target"]
    assert [w.selected_scene_id for w in result.windows] == ["S-2023-01-01", "S-2024-01-01"]
    assert all(w.imagery is not None for w in result.windows)


class OneWindowFails:
    async def search(self, request: SceneSearchRequest) -> SceneSearchResponse:
        if request.start_date.year == 2023:
            raise UpstreamServiceError("The satellite catalog timed out.")
        return make_search_response(make_scene("S-2024", cloud_cover=1.0))


def test_one_failed_window_still_leaves_the_others() -> None:
    service = QueryExecutionService(
        query_service=QueryService(geospatial_service=FakeGeospatialService()),  # type: ignore[arg-type]
        satellite_service=OneWindowFails(),  # type: ignore[arg-type]
        imagery_service=FakeImageryService(),  # type: ignore[arg-type]
    )
    intent = make_intent(temporal_mode="compare", time_windows=COMPARISON)

    result = asyncio.run(service.execute(QueryExecutionRequest(intent=intent)))

    baseline, target = result.windows
    assert baseline.error == "The satellite catalog timed out."
    assert target.selected_scene_id == "S-2024"


# --------------------------------------------------------------------------- #
# Catalog answers
# --------------------------------------------------------------------------- #


def counting_catalog() -> tuple[
    SatelliteService, list[httpx.Request], ModelCache[SceneSearchResponse]
]:
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json=feature_collection(SCENE_FEATURE))

    cache: ModelCache[SceneSearchResponse] = ModelCache(max_entries=8)
    service = SatelliteService(transport=httpx.MockTransport(handler), cache=cache)
    return service, calls, cache


def search(service: SatelliteService, start: date, end: date, **extra: Any) -> SceneSearchResponse:
    request = SceneSearchRequest(bbox=BBOX, start_date=start, end_date=end, limit=10, **extra)
    return asyncio.run(service.search(request))


def test_a_settled_period_is_asked_of_the_catalog_once() -> None:
    service, calls, cache = counting_catalog()

    first = search(service, date(2024, 1, 1), date(2024, 1, 31))
    again = search(service, date(2024, 1, 1), date(2024, 1, 31))

    assert len(calls) == 1
    assert again == first
    assert len(cache) == 1


def test_a_different_period_or_filter_is_asked_afresh() -> None:
    service, calls, _ = counting_catalog()

    search(service, date(2024, 1, 1), date(2024, 1, 31))
    search(service, date(2024, 2, 1), date(2024, 2, 29))
    search(service, date(2024, 1, 1), date(2024, 1, 31), max_cloud_cover=10)

    assert len(calls) == 3


def test_a_recent_period_is_never_kept() -> None:
    # Scenes for the last few days are still being published.
    service, calls, cache = counting_catalog()
    today = datetime.now(UTC).date()

    search(service, today - timedelta(days=20), today - timedelta(days=3))
    search(service, today - timedelta(days=20), today - timedelta(days=3))

    assert len(calls) == 2
    assert len(cache) == 0


def test_a_failed_search_is_never_kept() -> None:
    outcomes = iter(
        [
            httpx.Response(500),
            httpx.Response(500),
            httpx.Response(200, json=feature_collection(SCENE_FEATURE)),
        ]
    )
    cache: ModelCache[SceneSearchResponse] = ModelCache(max_entries=8)
    service = SatelliteService(transport=httpx.MockTransport(lambda _: next(outcomes)), cache=cache)

    with pytest.raises(UpstreamServiceError):
        search(service, date(2024, 1, 1), date(2024, 1, 31))
    assert len(cache) == 0
    assert search(service, date(2024, 1, 1), date(2024, 1, 31)).scene_count == 1


def test_an_edited_answer_does_not_change_the_kept_one() -> None:
    service, _, _ = counting_catalog()

    first = search(service, date(2024, 1, 1), date(2024, 1, 31))
    first.scenes.clear()

    assert search(service, date(2024, 1, 1), date(2024, 1, 31)).scene_count == 1


# --------------------------------------------------------------------------- #
# Previews
# --------------------------------------------------------------------------- #


def preview_service() -> tuple[ImageryService, RecordingFetcher, RecordingReader]:
    fetcher, reader = RecordingFetcher(), RecordingReader()
    service = ImageryService(
        stac_item_fetcher=fetcher,
        raster_reader=reader,
        preview_cache=ModelCache(max_entries=4),
    )
    return service, fetcher, reader


def preview(scene_id: str = "S2A_44PMV_20240214_0_L2A", bbox: BoundingBox = BBOX) -> ImageryRequest:
    return ImageryRequest(scene_id=scene_id, bbox=bbox, asset="visual")


def test_a_preview_is_rendered_once_for_the_same_scene_and_area() -> None:
    service, fetcher, reader = preview_service()

    first = service.retrieve(preview())
    again = service.retrieve(preview())

    assert len(reader.calls) == 1
    assert len(fetcher.scene_ids) == 1
    assert again == first


def test_another_scene_or_area_is_rendered_afresh() -> None:
    service, _, reader = preview_service()

    service.retrieve(preview())
    service.retrieve(preview(scene_id="S2B_44PMV_20240219_0_L2A"))
    service.retrieve(preview(bbox=BoundingBox(west=80.21, south=13.00, east=80.24, north=13.04)))

    assert len(reader.calls) == 3


def test_a_failed_preview_is_never_kept() -> None:
    attempts: list[int] = []
    working = RecordingReader()

    def flaky(href: str, bbox: BoundingBox, **kwargs: Any) -> Any:
        attempts.append(1)
        if len(attempts) == 1:
            raise UpstreamServiceError("The image server timed out.")
        return working(href, bbox, **kwargs)

    service = ImageryService(
        stac_item_fetcher=RecordingFetcher(),
        raster_reader=flaky,
        preview_cache=ModelCache(max_entries=4),
    )

    with pytest.raises(UpstreamServiceError):
        service.retrieve(preview())
    service.retrieve(preview())
    service.retrieve(preview())

    assert len(attempts) == 2


def test_the_cache_is_bounded_and_expires() -> None:
    now = [0.0]
    cache: ModelCache[SceneSearchResponse] = ModelCache(
        max_entries=2, ttl_seconds=60, clock=lambda: now[0]
    )
    response = make_search_response()
    for name in ("a", "b", "c"):
        cache.put(name, response)

    assert cache.get("a") is None  # the least recently used went first
    assert cache.get("c") is not None
    now[0] = 61
    assert cache.get("c") is None
    assert len(ModelCache(max_entries=0)) == 0
