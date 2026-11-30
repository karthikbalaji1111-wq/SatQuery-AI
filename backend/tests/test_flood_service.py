"""Radar flood mapping through the real analysis service and raster reader.

Two synthetic Sentinel-1 RTC VV images on disk (before and after a flood),
read through the REAL ImageryService - catalog validation, radiometry, grid
checks, tiling - with only the catalog fetch and file locations substituted.
"""

from __future__ import annotations

import asyncio
import copy
import math
from typing import Any

import numpy as np
import pytest
from app.core.config import Settings
from app.services.analysis import AnalysisRequest, AnalysisService
from app.services.satellite.imagery import ImageryService
from app.services.satellite.raster import aoi_window, read_band_window

from tests.test_scene_validation import AOI, RTC_ID, execution, rtc_item, window
from tests.test_tiled_analysis import TILE, _local_grid, _write

EARLIER_RTC_ID = "S1A_IW_GRDH_1SDV_20250105T003152_20250105T003217_057389_071055_rtc"
LAND_DB, WATER_DB = -8.0, -24.0


@pytest.fixture(scope="module")
def flood_files(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    root = tmp_path_factory.mktemp("flood")
    t10, w, h = _local_grid()
    rng = np.random.default_rng(3)

    def image(flood_rows: int) -> np.ndarray:
        db = np.full((h, w), LAND_DB) + rng.normal(0, 1.0, (h, w))
        db[:, : w // 5] = WATER_DB + rng.normal(0, 1.0, (h, w // 5))  # a river
        if flood_rows:
            db[:flood_rows, :] = WATER_DB + rng.normal(0, 1.0, (flood_rows, w))
        power = (10 ** (db / 10)).astype(np.float32)
        power[rng.random((h, w)) < 0.005] = -32768.0  # nodata
        return power

    files = {"before": root / "before_vv.tif", "after": root / "after_vv.tif"}
    _write(files["before"], image(0), t10, -32768.0)
    _write(files["after"], image(h // 3), t10, -32768.0)

    items = {}
    for key, scene_id, when in (
        ("before", EARLIER_RTC_ID, "2025-01-05T00:32:04.5Z"),
        ("after", RTC_ID, "2025-01-23T00:32:04.5Z"),
    ):
        item = copy.deepcopy(rtc_item())
        item["id"] = scene_id
        item["properties"]["datetime"] = when
        item["properties"]["proj:epsg"] = 32644
        item["bbox"] = [79.9, 12.6, 80.9, 13.6]
        for pol in ("vv", "vh"):
            item["assets"][pol]["proj:transform"] = list(t10)[:6]
            item["assets"][pol]["proj:shape"] = [h, w]
            item["assets"][pol]["href"] = item["assets"][pol]["href"].replace(
                "/vv", f"/{key}_vv"
            )
        items[scene_id] = item
    # The question's area is a window inside the file: the expected areas are
    # counted inside it.
    area = aoi_window(AOI, crs="EPSG:32644", transform=t10, width=w, height=h)
    col0, row0 = int(area.col_off), int(area.row_off)
    aw, ah = int(area.width), int(area.height)
    river = max(0, w // 5 - col0)
    flood_rows = max(0, h // 3 - row0)
    expected = {
        "permanent": ah * river * 100 / 1e6,
        "flooded": flood_rows * (aw - river) * 100 / 1e6,
        "water_after": (ah * river + flood_rows * (aw - river)) * 100 / 1e6,
    }
    return {"files": files, "items": items, "shape": (h, w), "expected": expected}


def _run(flood_files: dict[str, Any], tile: int, monkeypatch: pytest.MonkeyPatch, *, pair=True):
    import app.services.satellite.imagery as imagery_mod
    from app.services.satellite.rtc import RTC_COLLECTION
    from app.services.satellite.schemas import Scene

    monkeypatch.setattr(imagery_mod, "sign_rtc_asset", lambda href, **_: href)
    files, items = flood_files["files"], flood_files["items"]

    def read(href: str, bbox: Any, **kwargs: Any) -> Any:
        key = "after" if "after_vv" in href else "before"
        return read_band_window(str(files[key]), bbox, **kwargs)

    settings = Settings(  # type: ignore[call-arg]
        _env_file=None, imagery_hard_max_dimension=tile, imagery_tiled_max_dimension=5000
    )
    service = AnalysisService(
        imagery_service=ImageryService(
            settings,
            stac_item_fetcher=lambda sid, _: copy.deepcopy(items[sid]),
            band_reader=read,
        )
    )

    def scene(scene_id: str, when: str) -> Scene:
        return Scene(
            id=scene_id, datetime=when, bbox=None, geometry=None, cloud_cover=None,
            collection=RTC_COLLECTION, platform="sentinel-1a", processing_level="L1",
            thumbnail_url=None, assets=[],
        )

    if pair:
        earlier = window(
            scene(EARLIER_RTC_ID, "2025-01-05T00:32:04Z"), modality="sentinel-1-sar",
            label="baseline", start="2025-01-01", end="2025-01-10",
        )
        later = window(
            scene(RTC_ID, "2025-01-23T00:32:04Z"), modality="sentinel-1-sar",
            label="target", start="2025-01-11", end="2025-01-31",
        )
        exec_result = execution([earlier, later], temporal=True)
    else:
        only = window(scene(RTC_ID, "2025-01-23T00:32:04Z"), modality="sentinel-1-sar")
        exec_result = execution([only])
    return asyncio.run(
        service.analyze(AnalysisRequest(execution=exec_result, include_flood_mapping=True))
    )


def test_a_flood_map_is_made_from_two_radar_dates(
    flood_files: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    result = _run(flood_files, 2048, monkeypatch)
    flood = result.flood
    assert flood is not None and flood.mode == "pair"
    assert [o.status for o in result.analysis_outcomes] == ["completed"]
    expected = flood_files["expected"]
    assert expected["flooded"] > 0 and expected["permanent"] > 0
    assert flood.flooded_area_km2 == pytest.approx(expected["flooded"], rel=0.05)
    assert flood.permanent_water_km2 == pytest.approx(expected["permanent"], rel=0.05)
    assert flood.threshold_method == "automatic"
    assert -24.0 <= flood.threshold_db <= -12.0
    assert flood.overlay is not None
    names = {m.name for m in result.measurements}
    assert {"flood_flooded_area_km2", "flood_permanent_water_km2", "flood_threshold_db"} <= names
    assert any(g.analysis == "flood_mapping" and g.status == "valid" for g in result.grids)


def test_a_tiled_flood_map_equals_one_read(
    flood_files: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    tiled = _run(flood_files, TILE, monkeypatch)
    whole = _run(flood_files, 2048, monkeypatch)
    assert tiled.flood is not None and whole.flood is not None
    assert any("native-resolution tiles" in w for w in tiled.flood.warnings)
    assert tiled.flood.analysed_pixel_count == whole.flood.analysed_pixel_count
    assert tiled.flood.threshold_db == whole.flood.threshold_db
    for name in ("flooded_area_km2", "permanent_water_km2", "receded_area_km2"):
        assert math.isclose(getattr(tiled.flood, name), getattr(whole.flood, name)), name


def test_one_radar_date_gives_water_extent(
    flood_files: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    result = _run(flood_files, 2048, monkeypatch, pair=False)
    flood = result.flood
    assert flood is not None and flood.mode == "single"
    assert flood.flooded_area_km2 is None
    assert flood.water_area_km2 == pytest.approx(
        flood_files["expected"]["water_after"], rel=0.05
    )
    assert "water_area_km2" in {m.name for m in result.measurements}


def test_no_radar_window_is_reported_not_invented() -> None:
    from tests.test_scene_validation import SCENE_ID, client_scene

    service = AnalysisService(imagery_service=ImageryService(Settings(_env_file=None)))  # type: ignore[call-arg]
    exec_result = execution([window(client_scene(SCENE_ID))])
    result = asyncio.run(
        service.analyze(AnalysisRequest(execution=exec_result, include_flood_mapping=True))
    )
    assert result.flood is None
    assert result.analysis_outcomes[0].status == "unavailable"
    assert "no Sentinel-1 window" in (result.analysis_outcomes[0].reason or "")


def test_the_flag_off_reads_nothing_and_returns_no_flood() -> None:
    from tests.test_scene_validation import SCENE_ID, client_scene

    service = AnalysisService(imagery_service=ImageryService(Settings(_env_file=None)))  # type: ignore[call-arg]
    exec_result = execution([window(client_scene(SCENE_ID))])
    result = asyncio.run(service.analyze(AnalysisRequest(execution=exec_result)))
    assert result.flood is None
    assert result.analysis_outcomes == []



# --------------------------------------------------------------------------- #
# Radar scene selection: the frame that covers the area
# --------------------------------------------------------------------------- #


def _sar_scene(scene_id: str, when: str, bbox: tuple[float, float, float, float] | None):
    from app.services.satellite.rtc import RTC_COLLECTION
    from app.services.satellite.schemas import Scene

    geometry = None
    if bbox is not None:
        w, s, e, n = bbox
        geometry = {"type": "Polygon", "coordinates": [[[w, s], [e, s], [e, n], [w, n], [w, s]]]}
    return Scene(
        id=scene_id, datetime=when, bbox=None, geometry=geometry, cloud_cover=None,
        collection=RTC_COLLECTION, platform="sentinel-1a", processing_level="L1",
        thumbnail_url=None, assets=[],
    )


def test_the_radar_frame_covering_most_of_the_area_is_chosen_over_an_earlier_one() -> None:
    from app.services.geospatial.schemas import BoundingBox
    from app.services.query.execution import _select_scene_sar

    area = BoundingBox(west=76.35, south=9.30, east=76.50, north=9.50)
    corner = _sar_scene("A_earlier_frame", "2018-08-21T00:40:43Z", (76.0, 9.45, 76.40, 10.0))
    whole = _sar_scene("B_next_frame", "2018-08-21T00:41:08Z", (76.0, 9.0, 77.0, 9.48))
    assert _select_scene_sar([corner, whole], area).id == "B_next_frame"


def test_equal_coverage_falls_back_to_the_earliest() -> None:
    from app.services.geospatial.schemas import BoundingBox
    from app.services.query.execution import _select_scene_sar

    area = BoundingBox(west=76.35, south=9.30, east=76.50, north=9.50)
    later = _sar_scene("B", "2018-08-21T00:41:08Z", (76.0, 9.0, 77.0, 10.0))
    earlier = _sar_scene("A", "2018-08-09T00:41:08Z", (76.0, 9.0, 77.0, 10.0))
    assert _select_scene_sar([later, earlier], area).id == "A"


def test_without_footprints_the_rule_is_unchanged() -> None:
    from app.services.query.execution import _select_scene_sar

    later = _sar_scene("B", "2018-08-21T00:41:08Z", None)
    earlier = _sar_scene("A", "2018-08-09T00:41:08Z", None)
    assert _select_scene_sar([later, earlier]).id == "A"
