"""The analysis result cache: what is kept, for how long, and what it saves.

The same archived scenes give the same numbers, so a repeated request is
answered without re-reading them. Only complete results are kept, only for an
identical request, and a reader can always tell a reused measurement apart.
"""

from __future__ import annotations

import asyncio
import copy
from typing import Any

import pytest
from app.core.config import Settings
from app.core.observability import Progress, progress_to
from app.services.analysis import AnalysisRequest, AnalysisService
from app.services.analysis.cache import AnalysisCache, keepable
from app.services.analysis.schemas import AnalysisOutcome, AnalysisResult
from app.services.satellite.imagery import ImageryService
from app.services.satellite.raster import read_band_window

from tests.test_flood_service import EARLIER_RTC_ID, flood_files  # noqa: F401 - fixture
from tests.test_scene_validation import RTC_ID, execution, window


def result(*statuses: str) -> AnalysisResult:
    return AnalysisResult(
        status="ok",
        task="visualize",
        answer="Measured.",
        windows_considered=[],
        analysis_outcomes=[
            AnalysisOutcome(name=f"a{i}", status=s)  # type: ignore[arg-type]
            for i, s in enumerate(statuses)
        ],
    )


def request(label: str = "target") -> AnalysisRequest:
    from tests.test_scene_validation import SCENE_ID, client_scene

    return AnalysisRequest(
        execution=execution([window(client_scene(SCENE_ID), label=label)]), include_ndwi=True
    )


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


# --------------------------------------------------------------------------- #
# The store
# --------------------------------------------------------------------------- #


def test_only_a_complete_result_is_kept() -> None:
    assert keepable(result("completed", "completed"))
    assert not keepable(result("completed", "unavailable"))
    assert not keepable(result())  # nothing was requested, nothing measured


def test_a_kept_result_comes_back_as_a_copy() -> None:
    cache = AnalysisCache()
    key = cache.key(request())
    stored = result("completed")
    assert cache.put(key, stored)
    first = cache.get(key)
    assert first == stored and first is not stored
    assert first is not None
    first.answer = "edited by a caller"
    assert cache.get(key).answer == "Measured."  # type: ignore[union-attr]


def test_a_different_request_is_a_different_key() -> None:
    assert AnalysisCache.key(request("target")) != AnalysisCache.key(request("baseline"))
    assert AnalysisCache.key(request()) == AnalysisCache.key(request())


def test_an_incomplete_result_is_not_kept() -> None:
    cache = AnalysisCache()
    key = cache.key(request())
    assert not cache.put(key, result("unavailable"))
    assert cache.get(key) is None


def test_the_oldest_entry_goes_first_when_full() -> None:
    cache = AnalysisCache(max_entries=2)
    for key in ("a", "b"):
        cache.put(key, result("completed"))
    cache.get("a")  # used: "b" is now the least recent
    cache.put("c", result("completed"))
    assert cache.get("b") is None
    assert cache.get("a") is not None and cache.get("c") is not None
    assert len(cache) == 2


def test_an_entry_expires() -> None:
    clock = Clock()
    cache = AnalysisCache(ttl_seconds=60, clock=clock)
    cache.put("k", result("completed"))
    clock.now = 59
    assert cache.get("k") is not None
    clock.now = 121
    assert cache.get("k") is None


def test_zero_entries_turns_it_off() -> None:
    cache = AnalysisCache(max_entries=0)
    assert not cache.put("k", result("completed"))
    assert cache.get("k") is None


# --------------------------------------------------------------------------- #
# Through the real analysis service
# --------------------------------------------------------------------------- #


def _service(
    files_fixture: dict[str, Any], monkeypatch: pytest.MonkeyPatch, reads: list[str],
    cache: AnalysisCache | None,
) -> AnalysisService:
    import app.services.satellite.imagery as imagery_mod

    monkeypatch.setattr(imagery_mod, "sign_rtc_asset", lambda href, **_: href)
    files, items = files_fixture["files"], files_fixture["items"]

    def read(href: str, bbox: Any, **kwargs: Any) -> Any:
        key = "after" if "after_vv" in href else "before"
        reads.append(key)
        return read_band_window(str(files[key]), bbox, **kwargs)

    return AnalysisService(
        imagery_service=ImageryService(
            Settings(_env_file=None),  # type: ignore[call-arg]
            stac_item_fetcher=lambda sid, _: copy.deepcopy(items[sid]),
            band_reader=read,
        ),
        cache=cache,
    )


def _flood_request() -> AnalysisRequest:
    from app.services.satellite.rtc import RTC_COLLECTION
    from app.services.satellite.schemas import Scene

    def scene(scene_id: str, when: str) -> Scene:
        return Scene(
            id=scene_id, datetime=when, bbox=None, geometry=None, cloud_cover=None,
            collection=RTC_COLLECTION, platform="sentinel-1a", processing_level="L1",
            thumbnail_url=None, assets=[],
        )

    earlier = window(
        scene(EARLIER_RTC_ID, "2025-01-05T00:32:04Z"), modality="sentinel-1-sar",
        label="baseline", start="2025-01-01", end="2025-01-10",
    )
    later = window(
        scene(RTC_ID, "2025-01-23T00:32:04Z"), modality="sentinel-1-sar",
        label="target", start="2025-01-11", end="2025-01-31",
    )
    return AnalysisRequest(
        execution=execution([earlier, later], temporal=True), include_flood_mapping=True
    )


def test_a_repeated_flood_map_reads_nothing_and_says_so(
    flood_files: dict[str, Any], monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    reads: list[str] = []
    service = _service(flood_files, monkeypatch, reads, AnalysisCache())
    first = asyncio.run(service.analyze(_flood_request()))
    assert sorted(reads) == ["after", "before"]

    seen: list[Progress] = []

    async def again() -> AnalysisResult:
        with progress_to(seen.append):
            return await service.analyze(_flood_request())

    second = asyncio.run(again())
    assert sorted(reads) == ["after", "before"], "the archive was read again"
    assert second == first
    assert [p.message for p in seen] == [
        "Using the measurement already made for these same scenes"
    ]


def test_without_a_cache_every_request_is_measured(
    flood_files: dict[str, Any], monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    reads: list[str] = []
    service = _service(flood_files, monkeypatch, reads, None)
    asyncio.run(service.analyze(_flood_request()))
    asyncio.run(service.analyze(_flood_request()))
    assert len(reads) == 4
