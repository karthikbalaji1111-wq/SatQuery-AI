"""Phase 14 - Temporal NDWI Statistics.

Two Sentinel-2 observations, each indexed **independently** at native 10 m
resolution, reported side by side with the Phase 13 compatibility report. The
only derived value is ``mean_ndwi_difference = second.ndwi_mean -
first.ndwi_mean``, a difference between two aggregate statistics.

Nothing here is a spatial comparison: no pixel is ever compared against
another pixel, no grid is aligned, no raster is resampled. The forbidden-
characterisation scan in section A is the machine-checked form of that promise.

No test contacts Gemini, Nominatim, STAC, or real imagery.
"""

from __future__ import annotations

import asyncio
import dataclasses
import pathlib
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pytest
import rasterio
from app.api.routes.query import get_analysis_service
from app.core.errors import (
    ImageryError,
    InvalidInputError,
    NotFoundError,
    UpstreamServiceError,
)
from app.main import create_app
from app.services.analysis import AnalysisRequest, AnalysisResult, AnalysisService
from app.services.analysis import service as service_mod
from app.services.analysis.engines import (
    HIGH_CLOUD_COVER_PERCENT,
    MEAN_NDWI_DIFFERENCE,
    NDWI_CHANGE_DISPLAY_RANGE,
    compare_ndwi_observations,
    compute_ndwi_measurements,
    compute_ndwi_temporal_change,
)
from app.services.analysis.schemas import (
    Measurement,
    NdwiTemporalChange,
    ObservationIndexResult,
    TemporalIndexComparison,
)
from app.services.geospatial.schemas import BoundingBox
from app.services.query.compatibility import compute_compatibility
from app.services.query.schemas import (
    ExecutedWindow,
    Observation,
    QueryExecutionResult,
    ResolvedQueryPlan,
    SatQueryIntent,
    TimeRange,
)
from app.services.satellite import ImageryService
from app.services.satellite.raster import BandWindow, image_corners_wgs84
from app.services.satellite.schemas import Scene
from fastapi.testclient import TestClient
from rasterio.io import MemoryFile
from rasterio.transform import from_origin
from rasterio.warp import transform_bounds
from rasterio.windows import Window
from rasterio.windows import bounds as window_bounds

ANALYZE_URL = "/api/v1/query/analyze"

DEFAULT_BBOX = BoundingBox(west=80.10, south=12.90, east=80.30, north=13.20)
CATALOG = "https://earth-search.aws.element84.com/v1"
S2 = "sentinel-2-optical"
S1 = "sentinel-1-sar"

#: Phrases that would mischaracterise the aggregate difference. A disclaimer is
#: written so that it never needs any of them, which keeps this scan strict.
FORBIDDEN_PHRASES = (
    "per-pixel",
    "per pixel",
    "change detection",
    "change mask",
    "land-cover change",
    "land cover change",
    "detected change",
    "spatial change",
    "changed pixels",
    "pixel-level",
)


# --------------------------------------------------------------------------- #
# Builders
# --------------------------------------------------------------------------- #


def clear_scl(like: BandWindow) -> BandWindow:
    """Every pixel SCL class 4 (vegetation, usable) on ``like``'s grid.

    The default quality layer for tests written before pixel quality control:
    it masks nothing, so their pixels stay governed by the spectral bands.
    """

    values = np.full(like.values.shape, 4, dtype=np.uint8)
    return dataclasses.replace(like, values=values, valid=values != 0, nodata=0.0)


def band(
    values: list[float] | np.ndarray,
    *,
    dtype: str = "uint16",
    nodata: float | None = 0.0,
    crs: str = "EPSG:32644",
) -> BandWindow:
    array = np.asarray(values, dtype=dtype).reshape(1, -1)
    valid = (
        np.isfinite(array)
        if np.issubdtype(array.dtype, np.floating)
        else np.ones(array.shape, dtype=bool)
    )
    if nodata is not None:
        valid = valid & (array != nodata)
    return BandWindow(
        values=array,
        valid=valid,
        width=array.shape[1],
        height=1,
        crs=crs,
        transform=from_origin(399960.0, 1500000.0, 10.0, 10.0),
        resolution=10.0,
        nodata=nodata,
        window={"col_off": 0, "row_off": 0, "width": array.shape[1], "height": 1},
        source_shape=[1, array.shape[1]],
    )


def named(measurements: list[Measurement]) -> dict[str, float]:
    return {m.name: m.value for m in measurements}


def make_scene(
    scene_id: str,
    *,
    datetime_: str | None = "2024-01-15T05:00:00Z",
    cloud_cover: float | None = 1.0,
    bbox: BoundingBox | None = DEFAULT_BBOX,
    collection: str | None = "sentinel-2-l2a",
) -> Scene:
    return Scene(
        id=scene_id,
        datetime=datetime_,
        bbox=bbox,
        geometry=None,
        cloud_cover=cloud_cover,
        collection=collection,
        platform=None,
        processing_level="L2A",
        thumbnail_url=None,
        assets=[],
    )


def make_observation(
    *,
    scene_id: str = "scene-a",
    window_label: str = "baseline",
    modality: str = S2,
    datetime_: str | None = "2024-01-15T05:00:00Z",
    cloud_cover: float | None = 1.0,
    bbox: BoundingBox | None = DEFAULT_BBOX,
) -> Observation:
    return Observation(
        modality=modality,  # type: ignore[arg-type]
        window_label=window_label,
        requested_window=TimeRange.model_validate(
            {"start_date": "2024-01-01", "end_date": "2024-01-31"}
        ),
        scene=make_scene(
            scene_id, datetime_=datetime_, cloud_cover=cloud_cover, bbox=bbox
        ),
        imagery=None,
    )


def index_result(
    *,
    window_label: str = "baseline",
    scene_id: str = "scene-a",
    mean: float | None = 0.2,
    count: float = 100.0,
    cloud_cover: float | None = 1.0,
) -> ObservationIndexResult:
    measurements = [
        Measurement(name="ndwi_valid_pixel_count", value=count, unit="pixels")
    ]
    if mean is not None:
        measurements.append(Measurement(name="ndwi_mean", value=mean, unit="index"))
    return ObservationIndexResult(
        window_label=window_label,
        scene_id=scene_id,
        acquired_at=None,
        cloud_cover=cloud_cover,
        measurements=measurements,
    )


def compat(
    *,
    first: Observation | None = None,
    second: Observation | None = None,
):
    return compute_compatibility(
        first or make_observation(scene_id="a", window_label="baseline"),
        second or make_observation(scene_id="b", window_label="target"),
    )


def compare(
    *,
    first: ObservationIndexResult | None = None,
    second: ObservationIndexResult | None = None,
    compatibility: Any = None,
) -> tuple[list[Measurement], list[str]]:
    return compare_ndwi_observations(
        first=first or index_result(mean=0.2, scene_id="a"),
        second=second or index_result(mean=0.5, scene_id="b", window_label="target"),
        compatibility=compatibility if compatibility is not None else compat(),
    )


def make_window(
    *,
    modality: str = S2,
    label: str = "baseline",
    scene: Scene,
    start: str = "2024-01-01",
    end: str = "2024-01-31",
) -> ExecutedWindow:
    return ExecutedWindow(
        modality=modality,  # type: ignore[arg-type]
        label=label,
        time_range=TimeRange.model_validate({"start_date": start, "end_date": end}),
        scene_count=1,
        scenes=[scene],
        selected_scene_id=scene.id,
        imagery=None,
        imagery_error=None,
    )


def make_execution(
    *, windows: list[ExecutedWindow], task: str = "visualize"
) -> QueryExecutionResult:
    # The intent requests whatever the windows executed, in order of first
    # appearance: `/query/analyze` refuses a result whose windows name a
    # modality the intent never asked for, and a SAR window under an
    # optical-only intent describes a run that could not have happened.
    modalities: list[str] = []
    for window in windows:
        if window.modality not in modalities:
            modalities.append(window.modality)
    intent = SatQueryIntent.model_validate(
        {
            "location_query": "Chennai",
            "temporal_mode": "single",
            "time_windows": [{"start_date": "2024-01-01", "end_date": "2024-01-31"}],
            "modalities": modalities or [S2],
            "task": task,
        }
    )
    return QueryExecutionResult(
        plan=ResolvedQueryPlan(intent=intent, bbox=DEFAULT_BBOX),
        executed_modalities=list(intent.modalities),
        skipped_modalities=[],
        windows=windows,
        catalog=CATALOG,
    )


def two_window_execution() -> QueryExecutionResult:
    return make_execution(
        windows=[
            make_window(
                label="baseline",
                scene=make_scene("scene-a", datetime_="2024-01-05T05:00:00Z"),
            ),
            make_window(
                label="target",
                scene=make_scene("scene-b", datetime_="2024-03-05T05:00:00Z"),
            ),
        ]
    )


class FakeImageryService:
    """Records read_band calls; returns canned bands or raises."""

    def __init__(
        self,
        *,
        bands: dict[str, dict[str, BandWindow]] | None = None,
        error: Exception | None = None,
        error_on_scene: str | None = None,
    ) -> None:
        self.calls: list[dict[str, Any]] = []
        self.retrieve_calls = 0
        self._bands = bands
        self._error = error
        self._error_on_scene = error_on_scene

    def retrieve(self, *_args: Any, **_kwargs: Any) -> Any:  # pragma: no cover
        self.retrieve_calls += 1
        raise AssertionError("the temporal path must never call retrieve()")

    def read_band(
        self,
        *,
        scene_id: str,
        bbox: Any,
        asset: str,
        collection: str | None = None,
    ) -> BandWindow:
        self.calls.append(
            {
                "scene_id": scene_id,
                "bbox": bbox,
                "asset": asset,
                "collection": collection,
            }
        )
        if self._error is not None and (
            self._error_on_scene is None or self._error_on_scene == scene_id
        ):
            raise self._error
        if self._bands is not None:
            scene = self._bands[scene_id]
            if asset == "scl" and "scl" not in scene:
                return clear_scl(scene["green"])
            return scene[asset]
        # scene-a -> NDWI 0.5 ; scene-b -> NDWI 0.0
        if asset == "scl":
            return clear_scl(band([1]))
        if scene_id == "scene-a":
            return band([3]) if asset == "green" else band([1])
        return band([5]) if asset == "green" else band([5])


def analyze_temporal(
    execution: QueryExecutionResult,
    imagery: FakeImageryService | None = None,
    *,
    include_ndwi: bool = False,
) -> tuple[AnalysisResult, FakeImageryService]:
    imagery = imagery or FakeImageryService()
    service = AnalysisService(imagery_service=imagery)  # type: ignore[arg-type]
    result = asyncio.run(
        service.analyze(
            AnalysisRequest(
                execution=execution,
                include_ndwi=include_ndwi,
                include_temporal_ndwi=True,
            )
        )
    )
    return result, imagery


def all_strings(result: AnalysisResult) -> list[str]:
    strings = [result.answer, *result.warnings]
    comparison = result.temporal_comparison
    if comparison is not None:
        strings.extend(comparison.warnings)
        strings.extend(comparison.compatibility.limitations)
        strings.extend(m.name for m in comparison.differences)
        for side in (comparison.first, comparison.second):
            strings.extend(m.name for m in side.measurements)
    return strings


# =========================================================================== #
# A. Pure engine - compare_ndwi_observations
# =========================================================================== #


def test_difference_is_second_minus_first() -> None:
    differences, _ = compare(
        first=index_result(mean=0.2, scene_id="a"),
        second=index_result(mean=0.5, scene_id="b"),
    )
    assert named(differences)[MEAN_NDWI_DIFFERENCE] == pytest.approx(0.3)


def test_difference_sign_is_negative_when_the_index_falls() -> None:
    differences, _ = compare(
        first=index_result(mean=0.5, scene_id="a"),
        second=index_result(mean=0.2, scene_id="b"),
    )
    assert named(differences)[MEAN_NDWI_DIFFERENCE] == pytest.approx(-0.3)


def test_difference_is_zero_for_identical_means() -> None:
    differences, _ = compare(
        first=index_result(mean=0.4, scene_id="a"),
        second=index_result(mean=0.4, scene_id="b"),
    )
    assert named(differences)[MEAN_NDWI_DIFFERENCE] == pytest.approx(0.0)


def test_difference_is_named_and_carries_the_index_unit() -> None:
    differences, _ = compare()
    assert len(differences) == 1
    assert differences[0].name == MEAN_NDWI_DIFFERENCE
    assert differences[0].unit == "index"


def test_no_difference_when_the_first_observation_has_no_mean() -> None:
    differences, warnings = compare(
        first=index_result(mean=None, count=0.0, scene_id="a"),
        second=index_result(mean=0.5, scene_id="b"),
    )
    assert differences == []
    assert any("valid pixels" in w for w in warnings)


def test_no_difference_when_the_second_observation_has_no_mean() -> None:
    differences, warnings = compare(
        first=index_result(mean=0.5, scene_id="a"),
        second=index_result(mean=None, count=0.0, scene_id="b"),
    )
    assert differences == []
    assert any("valid pixels" in w for w in warnings)


def test_difference_suppressed_when_footprints_do_not_overlap() -> None:
    far = make_observation(
        scene_id="b",
        window_label="target",
        bbox=BoundingBox(west=90.0, south=20.0, east=90.5, north=20.5),
    )
    differences, warnings = compare(
        compatibility=compat(second=far),
    )
    assert differences == []
    assert any("do not overlap" in w for w in warnings)


def test_difference_emitted_with_a_warning_for_partial_overlap() -> None:
    shifted = make_observation(
        scene_id="b",
        window_label="target",
        bbox=BoundingBox(west=80.20, south=12.95, east=80.40, north=13.30),
    )
    differences, warnings = compare(compatibility=compat(second=shifted))

    assert len(differences) == 1
    assert any("partially" in w for w in warnings)


def test_difference_suppressed_when_both_observations_share_a_scene() -> None:
    differences, warnings = compare(
        first=index_result(mean=0.2, scene_id="same"),
        second=index_result(mean=0.5, scene_id="same"),
    )
    assert differences == []
    assert any("same scene" in w for w in warnings)


def test_every_suppression_explains_itself() -> None:
    for kwargs in (
        {"first": index_result(mean=None, count=0.0, scene_id="a")},
        {
            "first": index_result(mean=0.2, scene_id="s"),
            "second": index_result(mean=0.5, scene_id="s"),
        },
    ):
        differences, warnings = compare(**kwargs)  # type: ignore[arg-type]
        assert differences == []
        assert warnings


def test_warnings_always_frame_the_value_as_an_aggregate_difference() -> None:
    _, warnings = compare()
    assert any("aggregate statistics" in w for w in warnings)


def test_engine_output_never_mischaracterises_the_difference() -> None:
    differences, warnings = compare()
    for text in [*warnings, *(m.name for m in differences)]:
        lowered = text.lower()
        for phrase in FORBIDDEN_PHRASES:
            assert phrase not in lowered, f"{phrase!r} in {text!r}"


def test_high_cloud_cover_warns_on_the_affected_observation() -> None:
    _, warnings = compare(
        first=index_result(
            mean=0.2, scene_id="a", cloud_cover=HIGH_CLOUD_COVER_PERCENT + 10
        )
    )
    assert any("cloud" in w and "baseline" in w for w in warnings)


def test_unknown_cloud_cover_is_reported_as_unknown_not_clear() -> None:
    _, warnings = compare(first=index_result(mean=0.2, scene_id="a", cloud_cover=None))
    assert any("cloud" in w and "unknown" in w for w in warnings)


def test_low_cloud_cover_produces_no_cloud_warning() -> None:
    _, warnings = compare(
        first=index_result(mean=0.2, scene_id="a", cloud_cover=1.0),
        second=index_result(mean=0.5, scene_id="b", cloud_cover=2.0),
    )
    assert not any("cloud cover" in w for w in warnings)


def test_single_valid_pixel_warns_that_statistics_are_not_meaningful() -> None:
    _, warnings = compare(first=index_result(mean=0.2, count=1.0, scene_id="a"))
    assert any("not meaningful" in w for w in warnings)


def test_engine_does_not_mutate_its_inputs() -> None:
    first = index_result(mean=0.2, scene_id="a")
    second = index_result(mean=0.5, scene_id="b")
    before = (first.model_dump(), second.model_dump())

    compare(first=first, second=second)

    assert (first.model_dump(), second.model_dump()) == before


def test_engine_is_deterministic() -> None:
    a = compare()
    b = compare()
    assert [m.model_dump() for m in a[0]] == [m.model_dump() for m in b[0]]
    assert a[1] == b[1]


# =========================================================================== #
# B. AnalysisService dispatch
# =========================================================================== #


def test_flag_off_performs_no_band_reads_and_yields_no_comparison() -> None:
    imagery = FakeImageryService()
    service = AnalysisService(imagery_service=imagery)  # type: ignore[arg-type]
    result = asyncio.run(
        service.analyze(AnalysisRequest(execution=two_window_execution()))
    )

    assert imagery.calls == []
    assert result.temporal_comparison is None
    assert result.status == "ok"


def test_two_optical_observations_produce_one_comparison() -> None:
    result, _ = analyze_temporal(two_window_execution())
    comparison = result.temporal_comparison

    assert comparison is not None
    assert (comparison.first.scene_id, comparison.second.scene_id) == (
        "scene-a",
        "scene-b",
    )
    # scene-a NDWI 0.5, scene-b NDWI 0.0 -> difference -0.5
    assert named(comparison.differences)[MEAN_NDWI_DIFFERENCE] == pytest.approx(-0.5)


def test_exactly_four_band_reads_two_per_observation() -> None:
    _, imagery = analyze_temporal(two_window_execution())

    # Three per observation: the scene classification layer (Stage 3 pixel
    # quality), then the two bands. Still no batching and no caching.
    assert len(imagery.calls) == 6
    assert [c["asset"] for c in imagery.calls] == [
        "scl", "green", "nir", "scl", "green", "nir"
    ]
    assert [c["scene_id"] for c in imagery.calls] == [
        "scene-a",
        "scene-a",
        "scene-a",
        "scene-b",
        "scene-b",
        "scene-b",
    ]


def test_reads_use_the_scene_collection_and_the_plan_bbox() -> None:
    _, imagery = analyze_temporal(two_window_execution())

    assert {c["collection"] for c in imagery.calls} == {"sentinel-2-l2a"}
    assert all(c["bbox"] == DEFAULT_BBOX for c in imagery.calls)


def test_the_temporal_path_never_calls_retrieve() -> None:
    _, imagery = analyze_temporal(two_window_execution())
    assert imagery.retrieve_calls == 0


def test_observations_carry_acquisition_time_and_cloud_cover() -> None:
    result, _ = analyze_temporal(two_window_execution())
    comparison = result.temporal_comparison

    assert comparison is not None
    assert comparison.first.acquired_at is not None
    assert comparison.first.cloud_cover == 1.0
    assert comparison.first.window_label == "baseline"
    assert comparison.second.window_label == "target"


def test_compatibility_report_is_attached() -> None:
    result, _ = analyze_temporal(two_window_execution())
    comparison = result.temporal_comparison

    assert comparison is not None
    assert comparison.compatibility.same_modality is True
    assert comparison.compatibility.co_registration_status == "not_evaluated"
    assert comparison.compatibility.limitations


def test_zero_optical_observations_warns_and_reads_nothing() -> None:
    result, imagery = analyze_temporal(make_execution(windows=[]))

    assert result.temporal_comparison is None
    assert imagery.calls == []
    assert any("Temporal NDWI" in w for w in result.warnings)


def test_one_optical_observation_warns_and_reads_nothing() -> None:
    execution = make_execution(
        windows=[make_window(label="single", scene=make_scene("scene-a"))]
    )
    result, imagery = analyze_temporal(execution)

    assert result.temporal_comparison is None
    assert imagery.calls == []
    assert any("Temporal NDWI" in w for w in result.warnings)


def test_three_observations_analyse_the_first_pair_and_warn_about_the_rest() -> None:
    execution = make_execution(
        windows=[
            make_window(
                label="series[0]",
                scene=make_scene("scene-a", datetime_="2024-01-05T05:00:00Z"),
            ),
            make_window(
                label="series[1]",
                scene=make_scene("scene-b", datetime_="2024-02-05T05:00:00Z"),
            ),
            make_window(
                label="series[2]",
                scene=make_scene("scene-c", datetime_="2024-03-05T05:00:00Z"),
            ),
        ]
    )
    result, imagery = analyze_temporal(execution)
    comparison = result.temporal_comparison

    assert comparison is not None
    assert (comparison.first.scene_id, comparison.second.scene_id) == (
        "scene-a",
        "scene-b",
    )
    assert len(imagery.calls) == 6  # only the first pair is read (3 reads each)
    assert any("not analysed" in w for w in result.warnings)


def test_sar_observations_are_excluded_from_pairing() -> None:
    execution = make_execution(
        windows=[
            make_window(label="baseline", scene=make_scene("scene-a")),
            make_window(
                label="target",
                scene=make_scene("scene-b", datetime_="2024-03-05T05:00:00Z"),
            ),
            make_window(
                modality=S1,
                label="baseline",
                scene=make_scene("sar-a", collection="sentinel-1-grd"),
            ),
        ]
    )
    result, imagery = analyze_temporal(execution)
    comparison = result.temporal_comparison

    assert comparison is not None
    assert {c["scene_id"] for c in imagery.calls} == {"scene-a", "scene-b"}
    assert comparison.compatibility.same_modality is True


def test_sar_only_execution_warns_and_reads_nothing() -> None:
    execution = make_execution(
        windows=[
            make_window(
                modality=S1,
                label="baseline",
                scene=make_scene("sar-a", collection="sentinel-1-grd"),
            ),
            make_window(
                modality=S1,
                label="target",
                scene=make_scene("sar-b", collection="sentinel-1-grd"),
            ),
        ]
    )
    result, imagery = analyze_temporal(execution)

    assert result.temporal_comparison is None
    assert imagery.calls == []


@pytest.mark.parametrize(
    "error",
    [
        NotFoundError("Asset 'green' is not available on this scene."),
        InvalidInputError("The requested bbox does not intersect the selected scene."),
        UpstreamServiceError("Could not open the remote raster."),
        ImageryError("Failed to read the requested raster window."),
    ],
)
def test_band_read_failure_warns_instead_of_raising(error: Exception) -> None:
    result, _ = analyze_temporal(
        two_window_execution(), FakeImageryService(error=error)
    )

    assert result.temporal_comparison is None
    assert any(str(error) in w for w in result.warnings)
    assert result.status == "ok"  # the analysis itself still succeeded


def test_oversized_window_rejection_surfaces_the_actionable_message() -> None:
    error = InvalidInputError(
        "The requested window exceeds the maximum quantitative read dimension "
        "(4096 px > 2048 px). Quantitative reads are not decimated; use a "
        "smaller bbox."
    )
    result, _ = analyze_temporal(
        two_window_execution(), FakeImageryService(error=error)
    )

    assert result.temporal_comparison is None
    assert any("smaller bbox" in w for w in result.warnings)


def test_failure_on_the_second_observation_produces_no_comparison() -> None:
    imagery = FakeImageryService(
        error=NotFoundError("Asset 'nir' is not available on this scene."),
        error_on_scene="scene-b",
    )
    result, _ = analyze_temporal(two_window_execution(), imagery)

    assert result.temporal_comparison is None
    assert any("nir" in w for w in result.warnings)


def test_answer_mentions_temporal_ndwi_statistics() -> None:
    result, _ = analyze_temporal(two_window_execution())
    assert "Temporal NDWI statistics" in result.answer


def test_answer_is_untouched_when_no_comparison_was_produced() -> None:
    baseline = asyncio.run(
        AnalysisService(imagery_service=FakeImageryService()).analyze(  # type: ignore[arg-type]
            AnalysisRequest(execution=two_window_execution())
        )
    )
    result, _ = analyze_temporal(
        two_window_execution(), FakeImageryService(error=NotFoundError("nope"))
    )
    assert result.answer == baseline.answer


def test_service_output_never_mischaracterises_the_difference() -> None:
    result, _ = analyze_temporal(two_window_execution())
    for text in all_strings(result):
        lowered = text.lower()
        for phrase in FORBIDDEN_PHRASES:
            assert phrase not in lowered, f"{phrase!r} in {text!r}"


def test_the_two_ndwi_flags_are_independent() -> None:
    result, imagery = analyze_temporal(two_window_execution(), include_ndwi=True)

    assert result.measurements  # single-scene NDWI still produced
    assert result.temporal_comparison is not None
    assert len(imagery.calls) == 9  # 3 single-scene + 6 temporal (scl included)


def test_computed_temporal_change_reports_success() -> None:
    execution = make_execution(
        windows=[
            make_window(label="baseline", scene=make_scene("scene-a")),
            make_window(
                label="target",
                scene=make_scene("scene-b", datetime_="2024-03-05T05:00:00Z"),
            ),
        ],
        task="change_detection",
    )
    result, _ = analyze_temporal(execution)

    assert result.status == "ok"
    assert "not implemented" not in result.answer.lower()
    assert result.temporal_comparison is not None


def test_service_performs_no_pixel_arithmetic() -> None:
    source = pathlib.Path(service_mod.__file__).read_text()

    assert "import numpy" not in source
    assert "np." not in source
    assert "compare_index_observations" in source


def test_service_does_not_modify_the_phase_13_compatibility_module() -> None:
    source = pathlib.Path(service_mod.__file__).read_text()

    # Read-only collaborator: imported and called, never reached into.
    assert "compute_compatibility" in source
    assert "pair_observations" in source
    assert "compatibility." not in source.replace("query.compatibility", "")


# =========================================================================== #
# C. Integration - raw values survive to the engine
# =========================================================================== #

_ORIGIN_X, _ORIGIN_Y, _RES = 399960.0, 1500000.0, 10.0


@contextmanager
def synthetic_band(fill: int) -> Iterator[MemoryFile]:
    """A single-band uint16 GeoTIFF whose every pixel is ``fill``."""

    with MemoryFile() as mem:
        with mem.open(
            driver="GTiff",
            width=200,
            height=200,
            count=1,
            dtype="uint16",
            crs="EPSG:32644",
            transform=from_origin(_ORIGIN_X, _ORIGIN_Y, _RES, _RES),
            nodata=0,
        ) as dataset:
            dataset.write(np.full((200, 200), fill, dtype=np.uint16), 1)
        yield mem


def bbox_for_window(window: Window) -> BoundingBox:
    transform = from_origin(_ORIGIN_X, _ORIGIN_Y, _RES, _RES)
    left, bottom, right, top = window_bounds(window, transform)
    west, south, east, north = transform_bounds(
        "EPSG:32644", "EPSG:4326", left, bottom, right, top
    )
    return BoundingBox(west=west, south=south, east=east, north=north)


def test_raw_uint16_values_reach_the_engine_at_native_resolution(
    monkeypatch: Any,
) -> None:
    """Green 3000 / NIR 1000 must give the raw-DN NDWI of 0.5, not a display value."""

    import app.services.satellite.raster as raster_mod

    item = {
        "type": "Feature",
        "id": "scene-a",
        "collection": "sentinel-2-l2a",
        "bbox": [80.0, 12.5, 81.1, 13.6],
        "properties": {"datetime": "2024-02-14T05:15:10Z"},
        "assets": {
            "green": {
                "href": "https://example.test/B03.tif",
                "type": "image/tiff; application=geotiff; profile=cloud-optimized",
            },
            "nir": {
                "href": "https://example.test/B08.tif",
                "type": "image/tiff; application=geotiff; profile=cloud-optimized",
            },
        },
    }
    service = ImageryService(stac_item_fetcher=lambda _s, _c: item)
    aoi = bbox_for_window(Window(col_off=10, row_off=10, width=40, height=40))

    with synthetic_band(3000) as green_mem, synthetic_band(1000) as nir_mem:
        def open_raster(href: str) -> Any:
            return (green_mem if href.endswith("B03.tif") else nir_mem).open()

        monkeypatch.setattr(raster_mod, "_open_raster", open_raster)

        green = service.read_band(
            scene_id="scene-a", bbox=aoi, asset="green", collection="sentinel-2-l2a"
        )
        nir = service.read_band(
            scene_id="scene-a", bbox=aoi, asset="nir", collection="sentinel-2-l2a"
        )

    assert green.values.dtype == np.uint16
    assert green.resolution == 10.0
    assert int(green.values.max()) == 3000  # never normalised to 0..255

    from app.services.analysis.engines import compute_ndwi_measurements

    values = named(compute_ndwi_measurements(green, nir))
    assert values["ndwi_mean"] == pytest.approx((3000 - 1000) / (3000 + 1000))


# =========================================================================== #
# D. API - /query/analyze
# =========================================================================== #


def make_client(imagery: FakeImageryService | None = None) -> TestClient:
    app = create_app()
    service = AnalysisService(imagery_service=imagery or FakeImageryService())  # type: ignore[arg-type]
    app.dependency_overrides[get_analysis_service] = lambda: service
    return TestClient(app)


def analyze_body(execution: QueryExecutionResult, **extra: Any) -> dict[str, Any]:
    return {"execution": execution.model_dump(mode="json"), **extra}


def test_flag_off_keeps_every_existing_field_and_adds_a_null_comparison() -> None:
    response = make_client().post(
        ANALYZE_URL, json=analyze_body(two_window_execution())
    )
    body = response.json()

    assert response.status_code == 200
    assert set(body) == {
        "status",
        "task",
        "answer",
        "windows_considered",
        "warnings",
        "measurements",
        "temporal_comparison",
        # Phase 17.1, additive on the same principle as temporal_comparison.
        "ndwi_overlay",
        # Phase 17.2, additive: null unless the intent stated a threshold and
        # there were valid pixels to count.
        "spatial_measurement",
        # Sentinel-1 quantitative backscatter, additive on the same principle:
        # always serialized, null unless SAR statistics were requested.
        "sar_backscatter",
        "flood",
        # Completeness, additive: what was ASKED FOR and what came of it.
        # `status` answers a different question and is unchanged.
        "analysis_outcomes",
        "completeness",
        # Stage 3, additive: empty when no single-scene optical index ran.
        "pixel_quality",
        # Stage 4, additive: the radiometric state of each analysis assessed.
        "radiometry",
        # Stage 5, additive: the grid of each analysis attempted.
        "grids",
    }
    # The only intentional serialized differences, both null when unrequested.
    assert body["temporal_comparison"] is None
    assert body["pixel_quality"] == []
    assert body["radiometry"] == []
    assert body["grids"] == []
    assert body["ndwi_overlay"] is None
    assert body["status"] == "ok"
    assert body["task"] == "visualize"
    assert body["measurements"] == []
    assert len(body["windows_considered"]) == 2


def test_flag_on_returns_a_populated_comparison() -> None:
    response = make_client().post(
        ANALYZE_URL,
        json=analyze_body(two_window_execution(), include_temporal_ndwi=True),
    )
    body = response.json()

    assert response.status_code == 200
    comparison = body["temporal_comparison"]
    assert comparison is not None
    assert comparison["first"]["scene_id"] == "scene-a"
    assert comparison["second"]["scene_id"] == "scene-b"
    assert comparison["differences"][0]["name"] == MEAN_NDWI_DIFFERENCE
    assert comparison["compatibility"]["co_registration_status"] == "not_evaluated"
    assert comparison["warnings"]


def test_invalid_body_still_returns_422() -> None:
    response = make_client().post(ANALYZE_URL, json={"execution": {"plan": {}}})
    assert response.status_code == 422


def test_flag_is_optional_in_the_request_contract() -> None:
    request = AnalysisRequest.model_validate(
        {"execution": two_window_execution().model_dump(mode="json")}
    )
    assert request.include_temporal_ndwi is False


def test_comparison_model_is_optional_on_the_result() -> None:
    assert TemporalIndexComparison is not None
    result = AnalysisResult(
        status="ok",
        task="visualize",
        answer="x",
        windows_considered=[],
    )
    assert result.temporal_comparison is None


def test_rasterio_is_not_imported_by_the_analysis_service() -> None:
    source = pathlib.Path(service_mod.__file__).read_text()
    assert "rasterio" not in source
    assert rasterio is not None  # the import above is for the integration test only


# =========================================================================== #
# Phase 14.1 - AOI coverage evidence
#
# Scene footprint overlap is NOT AOI coverage. Two observations can have
# identical footprints (bbox_overlap == "full") and still have analysed very
# different numbers of AOI pixels, because the quantitative read clamps to the
# source and masks nodata independently for each scene. The evidence needed to
# say so already exists in the BandWindow; these tests pin that it reaches the
# report instead of being discarded.
#
# No threshold is invented and no new suppression rule is introduced: the
# correction is to state the coverage, not to judge it.
# =========================================================================== #


def index_result_with_evidence(
    *,
    window_label: str = "baseline",
    scene_id: str = "scene-a",
    mean: float | None = 0.2,
    valid: float = 4200.0,
    window_pixels: int | None = 4489,
    crs: str | None = "EPSG:32644",
    resolution: float | None = 10.0,
) -> ObservationIndexResult:
    measurements = [
        Measurement(name="ndwi_valid_pixel_count", value=valid, unit="pixels")
    ]
    if mean is not None:
        measurements.append(Measurement(name="ndwi_mean", value=mean, unit="index"))
    return ObservationIndexResult(
        window_label=window_label,
        scene_id=scene_id,
        acquired_at=None,
        cloud_cover=1.0,
        measurements=measurements,
        crs=crs,
        resolution=resolution,
        window_pixel_count=window_pixels,
    )


def test_coverage_is_reported_even_when_footprints_fully_overlap() -> None:
    """The adversarial case: identical footprints, wildly different coverage."""

    differences, warnings = compare_ndwi_observations(
        first=index_result_with_evidence(scene_id="a", valid=4200.0),
        second=index_result_with_evidence(
            window_label="target", scene_id="b", mean=0.5, valid=210.0
        ),
        compatibility=compat(),
    )

    assert compat().bbox_overlap == "full"  # footprints say "fully overlapping"
    # ...yet the analysed samples differ by an order of magnitude, and the
    # report must say so with the actual numbers.
    coverage = [w for w in warnings if "coverage" in w.lower()]
    assert coverage, "expected an explicit AOI-coverage statement"
    assert "4200" in coverage[0] and "210" in coverage[0]
    assert "4489" in coverage[0]
    # No invented threshold: the difference is still reported, not suppressed.
    assert len(differences) == 1


def test_coverage_statement_names_both_window_labels() -> None:
    _, warnings = compare_ndwi_observations(
        first=index_result_with_evidence(window_label="baseline", scene_id="a"),
        second=index_result_with_evidence(
            window_label="target", scene_id="b", mean=0.5
        ),
        compatibility=compat(),
    )
    coverage = [w for w in warnings if "coverage" in w.lower()][0]
    assert "baseline" in coverage and "target" in coverage


def test_actual_read_crs_and_resolution_are_reported_when_known() -> None:
    _, warnings = compare_ndwi_observations(
        first=index_result_with_evidence(scene_id="a", crs="EPSG:32644"),
        second=index_result_with_evidence(
            window_label="target", scene_id="b", mean=0.5, crs="EPSG:32643"
        ),
        compatibility=compat(),
    )
    # The metadata-only compatibility report cannot know this; the reads can.
    assert compat().crs_match == "unknown"
    grid = [w for w in warnings if "EPSG:32644" in w and "EPSG:32643" in w]
    assert grid, "expected the actual read CRSs to be reported"


def test_coverage_statement_is_absent_when_evidence_is_missing() -> None:
    _, warnings = compare(
        first=index_result(mean=0.2, scene_id="a"),
        second=index_result(mean=0.5, scene_id="b"),
    )
    # Nothing is fabricated when the BandWindow evidence was not carried.
    assert not [w for w in warnings if "AOI pixels" in w]


def test_service_carries_band_window_evidence_into_the_result() -> None:
    result, _ = analyze_temporal(two_window_execution())
    comparison = result.temporal_comparison

    assert comparison is not None
    for side in (comparison.first, comparison.second):
        assert side.crs == "EPSG:32644"
        assert side.resolution == 10.0
        assert side.window_pixel_count == 1  # the 1x1 synthetic band fixture


# =========================================================================== #
# Phase 16 - the observation index carries the affine of the read it performed
# =========================================================================== #
#
# The transform must be the one the raster layer computed, not a reconstruction
# from the requested bbox, and each observation keeps its own: two observations
# are not co-registered and may sit on different grids.


def band_on_grid(
    values: list[float], *, origin: tuple[float, float], res: float
) -> BandWindow:
    """``band`` relocated onto a different grid, so two reads can differ."""

    return dataclasses.replace(
        band(values),
        transform=from_origin(origin[0], origin[1], res, res),
        resolution=res,
    )


def test_observation_index_result_exposes_a_transform() -> None:
    assert "transform" in ObservationIndexResult.model_fields


def test_observation_index_transform_defaults_to_none() -> None:
    assert ObservationIndexResult.model_fields["transform"].default is None


def test_the_index_receives_exactly_the_band_window_transform() -> None:
    """Identity with BandWindow.transform - never a recomputed affine."""

    green = band([3])
    imagery = FakeImageryService(
        bands={
            "scene-a": {"green": green, "nir": band([1])},
            "scene-b": {"green": band([5]), "nir": band([5])},
        }
    )
    result, _ = analyze_temporal(two_window_execution(), imagery)

    comparison = result.temporal_comparison
    assert comparison is not None
    assert comparison.first.transform == list(green.transform)[:6]
    assert comparison.first.crs == green.crs
    assert comparison.first.resolution == green.resolution


def test_the_transform_is_not_derived_from_the_requested_bbox() -> None:
    """The plan bbox is request metadata; it must not reach the affine."""

    green = band_on_grid([3], origin=(500000.0, 1600000.0), res=20.0)
    imagery = FakeImageryService(
        bands={
            "scene-a": {
                "green": green,
                "nir": band_on_grid([1], origin=(500000.0, 1600000.0), res=20.0),
            },
            "scene-b": {"green": band([5]), "nir": band([5])},
        }
    )
    result, _ = analyze_temporal(two_window_execution(), imagery)

    comparison = result.temporal_comparison
    assert comparison is not None
    # Exactly the read's affine, unrelated to DEFAULT_BBOX.
    assert comparison.first.transform == [20.0, 0.0, 500000.0, 0.0, -20.0, 1600000.0]


def test_each_observation_keeps_its_own_transform() -> None:
    """Two observations are never collapsed onto one shared affine."""

    first_green = band([3])
    second_green = band_on_grid([5], origin=(500000.0, 1600000.0), res=20.0)
    imagery = FakeImageryService(
        bands={
            "scene-a": {"green": first_green, "nir": band([1])},
            "scene-b": {
                "green": second_green,
                "nir": band_on_grid([5], origin=(500000.0, 1600000.0), res=20.0),
            },
        }
    )
    result, _ = analyze_temporal(two_window_execution(), imagery)

    comparison = result.temporal_comparison
    assert comparison is not None
    assert comparison.first.transform == list(first_green.transform)[:6]
    assert comparison.second.transform == list(second_green.transform)[:6]
    assert comparison.first.transform != comparison.second.transform
    assert comparison.first.resolution != comparison.second.resolution


# =========================================================================== #
# Phase 17.3 - georeferenced multitemporal NDWI change
# =========================================================================== #
#
# The first thing in SatQuery that compares two observations PIXEL BY PIXEL -
# and therefore the first that must refuse to. Two scenes sharing a requested
# bbox are not thereby on the same grid: each was reprojected and clamped on
# its own, so subtracting them without checking would paint change wherever the
# grids disagree.
#
# Compatibility is checked before any arithmetic, and a mismatch produces no
# difference at all. Nothing is resampled: co-registration stays out of scope,
# so the honest outcome for an incompatible pair is a refusal with a reason.


def change_band(
    values: list[list[float]],
    *,
    dtype: str = "uint16",
    nodata: float | None = 0.0,
    transform: Any = None,
    crs: str | None = "EPSG:32644",
) -> BandWindow:
    array = np.asarray(values, dtype=dtype)
    valid = np.isfinite(array) if np.issubdtype(array.dtype, np.floating) else (
        np.ones(array.shape, dtype=bool)
    )
    if nodata is not None:
        valid = valid & (array != nodata)
    return BandWindow(
        values=array,
        valid=valid,
        width=array.shape[1],
        height=array.shape[0],
        crs=crs,
        transform=transform or from_origin(399960.0, 1500000.0, 10.0, 10.0),
        resolution=10.0,
        nodata=nodata,
        window={
            "col_off": 0,
            "row_off": 0,
            "width": array.shape[1],
            "height": array.shape[0],
        },
        source_shape=[array.shape[0], array.shape[1]],
    )


def change_of(
    base_g: list[list[float]],
    base_n: list[list[float]],
    targ_g: list[list[float]],
    targ_n: list[list[float]],
    **kwargs: Any,
) -> Any:
    bands = {k: kwargs.pop(k, None) for k in ("baseline_kwargs", "target_kwargs")}
    bk = bands["baseline_kwargs"] or {}
    tk = bands["target_kwargs"] or {}
    return compute_ndwi_temporal_change(
        first_green=change_band(base_g, **bk),
        first_nir=change_band(base_n, **bk),
        second_green=change_band(targ_g, **tk),
        second_nir=change_band(targ_n, **tk),
        first_scene_id=kwargs.pop("first_scene_id", "scene-a"),
        second_scene_id=kwargs.pop("second_scene_id", "scene-b"),
        first_acquired_at=kwargs.pop("first_acquired_at", None),
        second_acquired_at=kwargs.pop("second_acquired_at", None),
        window_label=kwargs.pop("window_label", "baseline→target"),
    )


def decode_change(overlay: Any) -> np.ndarray:
    import base64
    import io

    from PIL import Image

    raw = base64.b64decode(overlay.image_base64)
    return np.array(Image.open(io.BytesIO(raw)).convert("RGBA"))


# NDWI 0.5 everywhere in the baseline; the target varies.
#   baseline: (3-1)/4 = 0.5
BASE_G, BASE_N = [[3, 3], [3, 3]], [[1, 1], [1, 1]]


# --- 1-4. the arithmetic --------------------------------------------------- #


def test_change_is_target_minus_baseline() -> None:
    # target NDWI: (9-1)/10 = 0.8 ; change = 0.8 - 0.5 = +0.3
    c = change_of(BASE_G, BASE_N, [[9, 9], [9, 9]], [[1, 1], [1, 1]])

    assert c is not None
    assert c.change_mean == pytest.approx(0.3)


def test_a_rising_index_is_positive() -> None:
    c = change_of(BASE_G, BASE_N, [[9, 9], [9, 9]], [[1, 1], [1, 1]])
    assert c is not None and c.change_mean > 0


def test_a_falling_index_is_negative() -> None:
    # target NDWI: (1-3)/4 = -0.5 ; change = -0.5 - 0.5 = -1.0
    c = change_of(BASE_G, BASE_N, [[1, 1], [1, 1]], [[3, 3], [3, 3]])

    assert c is not None
    assert c.change_mean == pytest.approx(-1.0)


def test_an_unchanged_index_is_zero() -> None:
    c = change_of(BASE_G, BASE_N, BASE_G, BASE_N)

    assert c is not None
    assert c.change_mean == 0.0
    assert c.change_min == 0.0
    assert c.change_max == 0.0


def test_min_and_max_span_the_actual_change() -> None:
    # per-pixel targets: 0.8, 0.5, -0.5, 0.5 -> changes +0.3, 0.0, -1.0, 0.0
    c = change_of(BASE_G, BASE_N, [[9, 3], [1, 3]], [[1, 1], [3, 1]])

    assert c is not None
    assert c.change_max == pytest.approx(0.3)
    assert c.change_min == pytest.approx(-1.0)
    assert c.change_mean == pytest.approx((0.3 + 0.0 - 1.0 + 0.0) / 4)


# --- 5-10. paired validity ------------------------------------------------- #


def test_only_pixels_valid_in_both_observations_are_paired() -> None:
    """A pixel measured once is not evidence of change."""

    c = change_of([[3, 0], [3, 3]], [[1, 1], [1, 1]], [[9, 9], [0, 9]], [[1, 1], [1, 1]])

    assert c is not None
    assert c.paired_valid_pixel_count == 2  # one nodata each side


def test_nodata_is_excluded_from_the_pairing() -> None:
    c = change_of([[3, 0]], [[1, 1]], [[9, 9]], [[1, 1]])

    assert c is not None
    assert c.paired_valid_pixel_count == 1


def test_non_finite_samples_are_excluded() -> None:
    c = compute_ndwi_temporal_change(
        first_green=change_band(
            [[3.0, float("nan"), float("inf")]], dtype="float32", nodata=None
        ),
        first_nir=change_band([[1.0, 1.0, 1.0]], dtype="float32", nodata=None),
        second_green=change_band([[9.0, 9.0, 9.0]], dtype="float32", nodata=None),
        second_nir=change_band([[1.0, 1.0, 1.0]], dtype="float32", nodata=None),
        first_scene_id="a",
        second_scene_id="b",
        first_acquired_at=None,
        second_acquired_at=None,
        window_label="w",
    )

    assert c is not None
    assert c.paired_valid_pixel_count == 1


def test_a_zero_denominator_pixel_is_excluded() -> None:
    c = compute_ndwi_temporal_change(
        first_green=change_band([[-1.0, 3.0]], dtype="float32", nodata=None),
        first_nir=change_band([[1.0, 1.0]], dtype="float32", nodata=None),
        second_green=change_band([[9.0, 9.0]], dtype="float32", nodata=None),
        second_nir=change_band([[1.0, 1.0]], dtype="float32", nodata=None),
        first_scene_id="a",
        second_scene_id="b",
        first_acquired_at=None,
        second_acquired_at=None,
        window_label="w",
    )

    assert c is not None
    assert c.paired_valid_pixel_count == 1


def test_no_paired_pixel_yields_no_change_result() -> None:
    """Nothing comparable means no comparison - not a zero change."""

    # One pixel valid on both sides -> a comparison exists.
    assert change_of([[3, 3]], [[1, 1]], [[0, 9]], [[1, 1]]) is not None
    # Disjoint validity: each pixel measured once, so nothing is comparable.
    assert change_of([[3, 0]], [[1, 1]], [[0, 9]], [[1, 1]]) is None
    # Nothing valid at all.
    assert change_of([[0, 0]], [[1, 1]], [[9, 9]], [[1, 1]]) is None


# --- 11-15. grid compatibility, checked before any subtraction ------------- #


def test_matching_grids_are_compared() -> None:
    c = change_of(BASE_G, BASE_N, [[9, 9], [9, 9]], [[1, 1], [1, 1]])
    assert c is not None and c.overlay is not None


def test_mismatched_dimensions_are_refused() -> None:
    assert change_of(BASE_G, BASE_N, [[9, 9]], [[1, 1]]) is None


def test_a_mismatched_crs_is_refused() -> None:
    assert (
        change_of(
            BASE_G,
            BASE_N,
            [[9, 9], [9, 9]],
            [[1, 1], [1, 1]],
            target_kwargs={"crs": "EPSG:32645"},
        )
        is None
    )


def test_a_mismatched_resolution_is_refused() -> None:
    coarse = from_origin(399960.0, 1500000.0, 20.0, 20.0)
    assert (
        change_of(
            BASE_G,
            BASE_N,
            [[9, 9], [9, 9]],
            [[1, 1], [1, 1]],
            target_kwargs={"transform": coarse},
        )
        is None
    )


def test_a_shifted_affine_is_refused() -> None:
    """Same size, same CRS, same resolution - different ground. Still refused."""

    shifted = from_origin(399970.0, 1500000.0, 10.0, 10.0)
    assert (
        change_of(
            BASE_G,
            BASE_N,
            [[9, 9], [9, 9]],
            [[1, 1], [1, 1]],
            target_kwargs={"transform": shifted},
        )
        is None
    )


def test_an_absent_crs_is_refused() -> None:
    assert (
        change_of(
            BASE_G,
            BASE_N,
            [[9, 9], [9, 9]],
            [[1, 1], [1, 1]],
            baseline_kwargs={"crs": None},
            target_kwargs={"crs": None},
        )
        is None
    )


# --- 16-18. provenance and georeferencing ---------------------------------- #


def test_the_change_carries_both_scenes_and_their_dates() -> None:
    base_at = datetime(2025, 1, 4, 5, 0, tzinfo=UTC)
    targ_at = datetime(2025, 7, 12, 5, 0, tzinfo=UTC)
    c = change_of(
        BASE_G,
        BASE_N,
        [[9, 9], [9, 9]],
        [[1, 1], [1, 1]],
        first_scene_id="S2_BASE",
        second_scene_id="S2_TARGET",
        first_acquired_at=base_at,
        second_acquired_at=targ_at,
        window_label="baseline→target",
    )

    assert c is not None
    assert (c.first_scene_id, c.second_scene_id) == ("S2_BASE", "S2_TARGET")
    assert c.first_acquired_at == base_at
    assert c.second_acquired_at == targ_at
    assert c.window_label == "baseline→target"


def test_the_transform_is_preserved_exactly() -> None:
    c = change_of(BASE_G, BASE_N, [[9, 9], [9, 9]], [[1, 1], [1, 1]])

    assert c is not None
    assert c.crs == "EPSG:32644"
    assert c.transform == [10.0, 0.0, 399960.0, 0.0, -10.0, 1500000.0]


def test_corners_come_from_the_authoritative_transform() -> None:
    c = change_of(BASE_G, BASE_N, [[9, 9], [9, 9]], [[1, 1], [1, 1]])

    assert c is not None
    assert c.corners_wgs84 == image_corners_wgs84(
        from_origin(399960.0, 1500000.0, 10.0, 10.0),
        width=2,
        height=2,
        crs="EPSG:32644",
    )


# --- 19-22. the overlay ---------------------------------------------------- #


def test_the_overlay_matches_the_compared_grid() -> None:
    c = change_of(
        [[3, 3, 3]], [[1, 1, 1]], [[9, 9, 9]], [[1, 1, 1]]
    )

    assert c is not None and c.overlay is not None
    assert (c.overlay.width, c.overlay.height) == (3, 1)
    assert decode_change(c.overlay).shape == (1, 3, 4)


def test_unpaired_pixels_are_transparent() -> None:
    c = change_of([[3, 0]], [[1, 1]], [[9, 9]], [[1, 1]])

    assert c is not None and c.overlay is not None
    rgba = decode_change(c.overlay)
    assert rgba[0, 1, 3] == 0
    assert rgba[0, 0, 3] > 0


def test_zero_change_is_visually_neutral_and_signs_differ() -> None:
    """A diverging ramp: no change reads as neutral, +/- are distinguishable."""

    c = change_of([[3, 3, 3]], [[1, 1, 1]], [[9, 3, 1]], [[1, 1, 3]])

    assert c is not None and c.overlay is not None
    rgba = decode_change(c.overlay)
    rise, none, fall = rgba[0, 0], rgba[0, 1], rgba[0, 2]

    assert tuple(rise[:3]) != tuple(fall[:3])
    assert abs(int(none[0]) - int(none[2])) < 40  # neutral: red ~= blue
    assert int(rise[2]) > int(none[2])  # rising index -> bluer
    assert int(fall[0]) > int(none[0])  # falling index -> redder


def test_the_display_range_is_fixed_not_per_scene() -> None:
    """Identical change must colour identically regardless of the other pixels."""

    small = change_of([[3, 3]], [[1, 1]], [[9, 3]], [[1, 1]])
    large = change_of([[3, 3]], [[1, 1]], [[9, 1]], [[1, 3]])

    assert small is not None and large is not None
    assert small.overlay is not None and large.overlay is not None
    # Pixel 0 is +0.3 in both; a per-scene stretch would colour them differently.
    assert tuple(decode_change(small.overlay)[0, 0]) == tuple(
        decode_change(large.overlay)[0, 0]
    )


def test_the_change_display_range_is_symmetric_about_zero() -> None:
    assert NDWI_CHANGE_DISPLAY_RANGE == (-1.0, 1.0)


# --- 23-24. determinism and non-interference ------------------------------- #


def test_the_change_is_deterministic() -> None:
    first = change_of(BASE_G, BASE_N, [[9, 9], [9, 9]], [[1, 1], [1, 1]])
    second = change_of(BASE_G, BASE_N, [[9, 9], [9, 9]], [[1, 1], [1, 1]])

    assert first is not None and second is not None
    assert first.model_dump() == second.model_dump()


def test_rendering_does_not_disturb_the_per_observation_statistics() -> None:
    base_g, base_n = change_band(BASE_G), change_band(BASE_N)
    before = named(compute_ndwi_measurements(base_g, base_n))
    change_of(BASE_G, BASE_N, [[9, 9], [9, 9]], [[1, 1], [1, 1]])
    after = named(compute_ndwi_measurements(base_g, base_n))

    assert before == after


def test_the_change_contract_carries_no_raster_arrays() -> None:
    c = change_of(BASE_G, BASE_N, [[9, 9], [9, 9]], [[1, 1], [1, 1]])

    assert c is not None
    dumped = c.model_dump()
    assert not any(isinstance(v, (list, bytes)) and len(str(v)) > 5000 for v in dumped.values())


# --- service wiring: the change rides the existing temporal reads ---------- #


def analyze_change(
    execution: QueryExecutionResult, imagery: FakeImageryService | None = None
) -> tuple[AnalysisResult, FakeImageryService]:
    return analyze_temporal(execution, imagery)


def paired_imagery(
    *, target_transform: Any = None, target_crs: str = "EPSG:32644"
) -> FakeImageryService:
    """scene-a NDWI 0.5 everywhere; scene-b NDWI 0.8 -> change +0.3."""

    tk: dict[str, Any] = {"crs": target_crs}
    if target_transform is not None:
        tk["transform"] = target_transform
    return FakeImageryService(
        bands={
            "scene-a": {
                "green": change_band([[3, 3]]),
                "nir": change_band([[1, 1]]),
            },
            "scene-b": {
                "green": change_band([[9, 9]], **tk),
                "nir": change_band([[1, 1]], **tk),
            },
        }
    )


def test_a_compatible_pair_produces_the_change() -> None:
    result, _ = analyze_change(two_window_execution(), paired_imagery())
    comparison = result.temporal_comparison

    assert comparison is not None
    assert comparison.change is not None
    assert comparison.change.change_mean == pytest.approx(0.3)
    assert comparison.change.paired_valid_pixel_count == 2


def test_the_change_uses_the_same_four_band_reads() -> None:
    """No second retrieval path: still two reads per observation."""

    _, imagery = analyze_change(two_window_execution(), paired_imagery())

    # Three per observation: the scene classification layer (Stage 3 pixel
    # quality), then the two bands. Still no batching and no caching.
    assert len(imagery.calls) == 6
    assert [c["asset"] for c in imagery.calls] == [
        "scl", "green", "nir", "scl", "green", "nir"
    ]


def test_an_incompatible_grid_produces_no_change_but_keeps_the_statistics() -> None:
    shifted = from_origin(399970.0, 1500000.0, 10.0, 10.0)
    result, _ = analyze_change(
        two_window_execution(), paired_imagery(target_transform=shifted)
    )
    comparison = result.temporal_comparison

    assert comparison is not None
    assert comparison.change is None
    # The per-observation statistics survive intact.
    assert named(comparison.first.measurements)["ndwi_mean"] == pytest.approx(0.5)
    assert named(comparison.second.measurements)["ndwi_mean"] == pytest.approx(0.8)


def test_an_incompatible_grid_explains_itself() -> None:
    shifted = from_origin(399970.0, 1500000.0, 10.0, 10.0)
    result, _ = analyze_change(
        two_window_execution(), paired_imagery(target_transform=shifted)
    )
    comparison = result.temporal_comparison

    assert comparison is not None
    text = " ".join(comparison.warnings).lower()
    # Says what was wrong...
    assert "grid" in text or "transform" in text
    # ...and explicitly denies the thing a reader might otherwise assume.
    assert "nothing was resampled" in text
    assert "not co-registered" in text


def test_a_mismatched_crs_explains_itself() -> None:
    result, _ = analyze_change(
        two_window_execution(), paired_imagery(target_crs="EPSG:32645")
    )
    comparison = result.temporal_comparison

    assert comparison is not None
    assert comparison.change is None
    assert any("crs" in w.lower() for w in comparison.warnings)


def test_the_change_carries_both_scenes() -> None:
    result, _ = analyze_change(two_window_execution(), paired_imagery())
    comparison = result.temporal_comparison

    assert comparison is not None and comparison.change is not None
    assert comparison.change.first_scene_id == "scene-a"
    assert comparison.change.second_scene_id == "scene-b"


def test_the_aggregate_difference_is_unchanged_by_the_paired_change() -> None:
    """Phase 14's statistic still means what it meant; the two coexist."""

    result, _ = analyze_change(two_window_execution(), paired_imagery())
    comparison = result.temporal_comparison

    assert comparison is not None
    assert named(comparison.differences)[MEAN_NDWI_DIFFERENCE] == pytest.approx(0.3)


def test_the_comparison_serializes_with_the_change() -> None:
    result, _ = analyze_change(two_window_execution(), paired_imagery())
    restored = AnalysisResult.model_validate_json(result.model_dump_json())

    assert restored.temporal_comparison is not None
    assert restored.temporal_comparison.change is not None
    assert restored.temporal_comparison.change.corners_wgs84 is not None


# --------------------------------------------------------------------------- #
# Acquisition order vs requested role
# --------------------------------------------------------------------------- #
#
# `TemporalComparison` does not require the baseline window to precede the
# target - nothing validates that, and a user may legitimately ask to compare
# December against the previous June. Pairing orders by ACQUISITION time, so in
# that case the window labelled "target" is the earlier one.
#
# The change result must therefore never name its sides after the requested
# roles. It names them `first` (earlier) and `second` (later), and the
# requested roles stay readable in `window_label`. These tests pin that, because
# an inverted request previously reported the target scene as the baseline.


def inverted_execution() -> QueryExecutionResult:
    """A 'baseline' window acquired AFTER the 'target' window."""

    return make_execution(
        windows=[
            make_window(
                label="baseline",
                scene=make_scene("scene-b", datetime_="2024-03-05T05:00:00Z"),
            ),
            make_window(
                label="target",
                scene=make_scene("scene-a", datetime_="2024-01-05T05:00:00Z"),
            ),
        ]
    )


def test_first_and_second_follow_acquisition_not_the_requested_role() -> None:
    result, _ = analyze_temporal(inverted_execution())
    change = result.temporal_comparison.change
    assert change is not None

    # scene-a was acquired in January, scene-b in March. Whatever the request
    # called them, the earlier one is first.
    assert change.first_scene_id == "scene-a"
    assert change.second_scene_id == "scene-b"
    assert change.first_acquired_at < change.second_acquired_at

    # The requested roles are not lost - they are just not the axis names.
    assert change.window_label == "target→baseline"


def test_the_change_sign_is_later_minus_earlier_in_both_request_orders() -> None:
    """The number must describe time, not the order the user typed windows in.

    scene-a indexes to NDWI 0.5 and scene-b to 0.0, and scene-a is the earlier
    acquisition, so the index FELL over time. The reported change must be
    negative whichever way round the request named the windows.
    """

    normal, _ = analyze_temporal(two_window_execution())
    inverted, _ = analyze_temporal(inverted_execution())

    assert normal.temporal_comparison.change is not None
    assert inverted.temporal_comparison.change is not None
    assert normal.temporal_comparison.change.change_mean < 0
    assert (
        normal.temporal_comparison.change.change_mean
        == inverted.temporal_comparison.change.change_mean
    )


def test_no_axis_is_named_after_a_requested_role() -> None:
    """A structural guard against reintroducing baseline/target field names.

    The naming, not the arithmetic, was the defect: the value was right and the
    label was wrong, which is the harder kind to notice.
    """

    fields = set(NdwiTemporalChange.model_fields)
    assert not {f for f in fields if "baseline" in f or "target" in f}
    assert {"first_scene_id", "second_scene_id"} <= fields


# --------------------------------------------------------------------------- #
# The paired-pixel change must be citable
# --------------------------------------------------------------------------- #
#
# These are the numbers the interface shows for a temporal query. If they are
# not offered as evidence, an answer quoting the mean change is judged
# ungrounded and withheld - a real, pixel-derived measurement rejected because
# nothing had presented it. The failure is silent and in the worst direction,
# so it is pinned here.


def test_paired_pixel_change_reaches_agent_evidence() -> None:
    from app.services.agent.executor import _analysis_items

    result, _ = analyze_temporal(two_window_execution())
    assert result.temporal_comparison.change is not None

    ids = {item.id for item in _analysis_items(result)}
    assert "temporal_ndwi.change.ndwi_change_mean" in ids
    assert "temporal_ndwi.change.paired_valid_pixel_count" in ids
    assert "temporal_ndwi.change.pair" in ids


def test_the_change_evidence_is_numerically_authoritative() -> None:
    """Its source must be one grounding accepts, or the answer is withheld."""

    from app.services.agent.executor import _analysis_items
    from app.services.agent.grounding import _NUMERIC_AUTHORITIES

    result, _ = analyze_temporal(two_window_execution())
    change_items = [
        item
        for item in _analysis_items(result)
        if item.id.startswith("temporal_ndwi.change.")
        and item.measurement is not None
    ]

    assert change_items
    for item in change_items:
        assert item.source in _NUMERIC_AUTHORITIES


def test_no_change_evidence_when_the_grids_were_refused() -> None:
    """Nothing may be cited for a comparison that was declined."""

    from app.services.agent.executor import _analysis_items

    bands = {
        "scene-a": {"green": band([3]), "nir": band([1])},
        "scene-b": {
            "green": band([5], crs="EPSG:32643"),
            "nir": band([5], crs="EPSG:32643"),
        },
    }
    result, _ = analyze_temporal(
        two_window_execution(), FakeImageryService(bands=bands)
    )

    assert result.temporal_comparison.change is None
    ids = {item.id for item in _analysis_items(result)}
    assert not any(i.startswith("temporal_ndwi.change.") for i in ids)


def test_the_aggregate_warning_is_scoped_to_its_own_value() -> None:
    """It ships beside the paired-pixel change, so it must not read as a claim
    about the whole result. Observed live: "No pixels were compared against one
    another" sat next to a change computed over 33,600 paired pixels."""

    from app.services.agent.grounding import find_forbidden_phrases
    from app.services.analysis.engines import _WARN_AGGREGATE

    assert _WARN_AGGREGATE.startswith("mean_ndwi_difference ")
    assert "No pixels were compared" not in _WARN_AGGREGATE
    assert "This value compares no pixel" in _WARN_AGGREGATE
    assert find_forbidden_phrases(_WARN_AGGREGATE) == []
