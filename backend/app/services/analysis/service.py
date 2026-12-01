"""Analysis service: interpretation of an already-computed query execution.

    QueryExecutionResult -> AnalysisService.analyze() -> AnalysisResult

This service performs no discovery, no STAC calls of its own, and no LLM/VLM
inference. It is the **dispatcher**: it reads the supplied execution result,
decides what to compute, obtains any pixels it needs through
:class:`~app.services.satellite.imagery.ImageryService`, and delegates all
arithmetic to the pure functions in :mod:`app.services.analysis.engines`. It
never performs pixel arithmetic itself.

(Amends the Phase 10 docstring, which stated this service holds no collaborators
and performs no imagery/raster I/O. Since Phase 11 it holds exactly one
collaborator - ``ImageryService`` - and reads bands through it. Discovery, scene
selection and STAC access remain outside this service.)

``visualize`` is answered with a deterministic, templated summary of what the
execution actually retrieved; every other task is reported as
``not_implemented`` (see ``analysis/schemas.py`` for why that is a 200 body
rather than a 501 error). Independently of the task, ``include_ndwi`` opts in to
single-scene Sentinel-2 NDWI statistics, and ``include_temporal_ndwi`` opts in
to Temporal NDWI Statistics for one deterministic Sentinel-2 pair - two
observations indexed independently, never compared pixel by pixel.
``include_sar_backscatter`` opts in to quantitative Sentinel-1 RTC gamma-naught
statistics in decibels for one SAR window. Future engines are dispatched from
here without changing this contract.
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import Mapping
from datetime import datetime

from fastapi.concurrency import run_in_threadpool

from app.core.errors import AppError
from app.core.logging import get_logger
from app.core.observability import report_progress, tracked
from app.services.analysis import geometry
from app.services.analysis.cache import AnalysisCache
from app.services.analysis.engines import (
    _grids_are_comparable,
    compare_index_observations,
    compute_index_measurements,
    compute_ndwi_measurements,
    compute_ndwi_temporal_change,
    compute_ndwi_threshold_measurement,
    coregister_to_finer_grid,
    render_ndwi_overlay,
)
from app.services.analysis.flood import HALO, WaterAccumulator, filtered_db, halo_read
from app.services.analysis.indices import NDWI, SpectralIndex, bands_for, resolve_index
from app.services.analysis.pixel_quality import (
    align_scl_to_grid,
    mask_with_scl,
    merge_quality,
    quality_measurements,
    temporal_quality_note,
)
from app.services.analysis.sar import (
    SAR_POLARIZATIONS,
    assemble_sar_result,
    compare_polarizations,
    compute_polarization_statistics,
    compute_sar_backscatter,
)
from app.services.analysis.schemas import (
    AnalysisOutcome,
    AnalysisRequest,
    AnalysisResult,
    AnalysisWindowRef,
    FloodMapResult,
    GridInput,
    GridState,
    Measurement,
    NdwiOverlay,
    NdwiTemporalChange,
    ObservationIndexResult,
    PixelQuality,
    SarBackscatterResult,
    SarPolarizationDifference,
    SarPolarizationStatistics,
    SpatialMeasurement,
    TemporalIndexComparison,
)
from app.services.analysis.tiling import (
    ChangeAccumulator,
    Tile,
    TilePlan,
    merge_difference,
    merge_grid_state,
    merge_index_measurements,
    merge_polarization,
    plan_tiles,
    require_tile_read,
    same_area_grid,
)
from app.services.analysis.validation import (
    DeclaresReadLimits,
    check_operations_area,
    operations_for_flags,
    requested_operations,
    validate_execution_analysis,
)
from app.services.base import DomainService
from app.services.geospatial.schemas import BoundingBox
from app.services.query.compatibility import (
    ObservationPair,
    compute_compatibility,
    pair_observations,
)
from app.services.query.schemas import (
    ExecutedWindow,
    Modality,
    Observation,
    ObservationSet,
    QueryExecutionResult,
    QueryTask,
)
from app.services.satellite import ImageryService
from app.services.satellite.imagery import QuantitativeReadLimits
from app.services.satellite.radiometry import (
    RadiometricState,
    RadiometricValidationError,
    assess_radiometry,
    radiometric_pair_problem,
    require_usable,
)
from app.services.satellite.raster import BandWindow
from app.services.satellite.scene_validation import (
    SceneValidator,
    ValidatedScene,
    validate_scene_pair,
)

logger = get_logger("analysis")

_IMPLEMENTED_TASK: QueryTask = "visualize"

_OPTICAL_MODALITY: Modality = "sentinel-2-optical"
_SAR_MODALITY: Modality = "sentinel-1-sar"
#: Radar water mapping reads the VV polarization only: open water contrasts
#: most strongly with land in VV.
_FLOOD_ASSETS: tuple[str, ...] = ("vv",)
#: Earth Search STAC asset keys (common names) for the two 10 m bands NDWI
#: needs: "green" is band B03, "nir" is band B08. Both come from the SAME scene,
#: so they share one grid and need no resampling or co-registration.
_NDWI_GREEN_ASSET = "green"
_NDWI_NIR_ASSET = "nir"
#: Sentinel-2's Scene Classification Layer: the pixel-quality source (Stage 3).
_SCL_ASSET = "scl"


def _window_ref(window: ExecutedWindow) -> AnalysisWindowRef:
    """Project an executed window onto its slim, traceable reference."""

    return AnalysisWindowRef(
        modality=window.modality,
        label=window.label,
        time_range=window.time_range,
        selected_scene_id=window.selected_scene_id,
    )


def _collect_warnings(execution: QueryExecutionResult) -> list[str]:
    """Surface execution defects that limit any interpretation of the result.

    Ordered by window so the output is deterministic.
    """

    warnings: list[str] = []

    if not execution.windows:
        warnings.append(
            "The execution produced no windows; there is nothing to interpret."
        )

    for window in execution.windows:
        if window.selected_scene_id is None:
            warnings.append(
                f"No scene was selected for the {window.modality} window "
                f"{window.label!r}; that window contributes no observation."
            )
        if window.imagery_error is not None:
            warnings.append(
                f"Imagery was unavailable for the {window.modality} window "
                f"{window.label!r}: {window.imagery_error}"
            )

    for skipped in execution.skipped_modalities:
        warnings.append(f"Modality {skipped.modality} was skipped: {skipped.reason}")

    return warnings


def _describe_window(ref: AnalysisWindowRef) -> str:
    scene = ref.selected_scene_id if ref.selected_scene_id is not None else "no scene"
    return (
        f"{ref.modality} {ref.label} "
        f"({ref.time_range.start_date.isoformat()} to "
        f"{ref.time_range.end_date.isoformat()}) -> {scene}"
    )


def _visualize_answer(
    execution: QueryExecutionResult, refs: list[AnalysisWindowRef]
) -> str:
    """Deterministic templated summary of what the execution retrieved.

    Derived only from the supplied execution result - no inference, no model.
    """

    location = execution.plan.intent.location_query
    if not refs:
        return f"No imagery windows were executed for {location!r}."

    parts = "; ".join(_describe_window(ref) for ref in refs)
    return (
        f"Retrieved {len(refs)} window(s) for {location!r} from "
        f"{execution.catalog}: {parts}."
    )


def _not_implemented_answer(task: QueryTask, window_count: int) -> str:
    return (
        f"The {task!r} analysis is not implemented in this phase. The query "
        f"executed and {window_count} window(s) were retrieved, but no "
        f"{task!r} was performed and no result is claimed."
    )


def _selected_acquisition(
    execution: QueryExecutionResult, window: ExecutedWindow
) -> datetime | None:
    """When the window's selected scene was actually acquired.

    The REAL acquisition time, not the requested window - the distinction
    Phase 12 exists to draw. Read through the derived observations, which
    already own that parsing, rather than re-parsing the timestamp here.
    ``None`` when the scene carries no usable timestamp, which is reported as
    unknown rather than filled in.
    """

    for observation in execution.observations.observations:
        if (
            observation.window_label == window.label
            and observation.scene.id == window.selected_scene_id
        ):
            return observation.acquired_at
    return None


def _scene_collection(window: ExecutedWindow) -> str | None:
    """STAC collection of the window's selected scene, from discovery itself.

    ``ExecutedWindow`` does not carry the collection, but each discovered
    :class:`Scene` does, so it is recovered by matching the selected id. ``None``
    lets ``ImageryService`` fall back to its configured default, which is exactly
    what ``QueryExecutionService`` passes for an optical window.
    """

    for scene in window.scenes:
        if scene.id == window.selected_scene_id:
            return scene.collection
    return None


def _outcome(name: str, *, produced: bool, reason: str | None) -> AnalysisOutcome:
    """What became of one requested analysis.

    The reason is the step's OWN warning that explains the absence, carried
    verbatim rather than rewritten here: a second explanation could disagree
    with the one the reader sees beside it, and then neither would be
    trustworthy. It is chosen by the step, never as "the first warning": a
    step's first warnings are records of checks that PASSED (radiometric state,
    AOI coverage), and a passed check is not why nothing was measured.
    """

    return AnalysisOutcome(
        name=name,
        status="completed" if produced else "unavailable",
        reason=None if produced else reason,
    )


def _quality_cause(label: str, quality: PixelQuality | None) -> str | None:
    """The pixel-quality note that explains an index with no usable pixel.

    ``_notes`` states the empty-grid or no-usable-pixel fact FIRST whenever no
    pixel is valid, so it is the first of the index's quality warnings.
    """

    if quality is None or quality.valid_pixels > 0:
        return None
    notes = _quality_warnings(label, quality)
    return notes[0] if notes else None


def _merge_outcomes(outcomes: list[AnalysisOutcome]) -> list[AnalysisOutcome]:
    """One entry per analysis, in the order first requested.

    ``include_ndwi`` and ``indices=["ndwi"]`` ask for the same measurements, so
    a request carrying both would otherwise report NDWI twice - and could
    report it as unavailable AND completed. A produced result wins: the
    measurements exist either way.
    """

    merged: dict[str, AnalysisOutcome] = {}
    for outcome in outcomes:
        existing = merged.get(outcome.name)
        if existing is None or (
            existing.status == "unavailable" and outcome.status == "completed"
        ):
            merged[outcome.name] = outcome
    return list(merged.values())


def _ndwi_candidates(execution: QueryExecutionResult) -> list[ExecutedWindow]:
    """Optical windows that actually have a scene to read."""

    return [
        window
        for window in execution.windows
        if window.modality == _OPTICAL_MODALITY and window.selected_scene_id is not None
    ]


def _sar_candidates(execution: QueryExecutionResult) -> list[ExecutedWindow]:
    """Sentinel-1 windows that actually have a scene to read."""

    return [
        window
        for window in execution.windows
        if window.modality == _SAR_MODALITY and window.selected_scene_id is not None
    ]


def _scl_metadata_status(scene: ValidatedScene | None) -> str:
    """Whether Stage 2 confirmed the SCL's encoding from its catalog item."""

    asset = scene.asset(_SCL_ASSET) if scene is not None else None
    return asset.metadata_status if asset is not None else "not_validated"


def _scl_unavailable(what: str, window: ExecutedWindow, reason: str) -> str:
    return (
        f"{what} was not computed for the {window.modality} window "
        f"{window.label!r}: the scene classification layer (SCL) is unavailable, "
        f"so no pixel can be established as clear. {reason}"
    )


def _radiometry_summary(label: str, state: RadiometricState) -> str:
    """One citable line: what representation was consumed, and on whose word."""

    scales = sorted({e.scale for e in state.encodings if e.scale is not None})
    units = sorted({e.unit for e in state.encodings if e.unit is not None})
    return (
        f"{label} radiometric state: {state.status} - {state.representation}. "
        f"Processing baseline {state.processing_baseline or 'not published'}; "
        f"reflectance offset {state.offset_state.replace('_', ' ')}; declared "
        f"scale {', '.join(map(str, scales)) or 'not declared'}; unit "
        f"{', '.join(units) or 'not declared'}; source: the catalog item."
    )


def _source_geometry(
    scene: ValidatedScene | None, scientific: tuple[str, ...], placed: tuple[str, ...]
) -> tuple[geometry.Problem, list[str]]:
    """Stage 5 before any read: the catalog's source grids for these assets."""

    if scene is None:
        return None, []
    assets = {
        key: asset
        for key in (*scientific, *placed)
        if (asset := scene.asset(key)) is not None
    }
    return geometry.source_problem(assets, None, scientific=scientific)


def _geometry_refusal(
    analysis: str,
    scene_id: str | None,
    problem: tuple[str, str],
    stage: str,
) -> tuple[GridState, str]:
    """The refused GridState and the warning text, for one geometric refusal."""

    code, reason = problem
    state = geometry.grid_state(
        analysis=analysis, scene_id=scene_id, grid=None, refusal=f"{code}: {reason}",
        stage=stage,  # type: ignore[arg-type]
    )
    return state, f"Geometric validation failed ({code}): {reason}."


def _quality_warnings(label: str, quality: PixelQuality) -> list[str]:
    return [f"{label} pixel quality: {note}" for note in quality.quality_notes]


def _coverage_warnings(scene: ValidatedScene | None, label: str) -> list[str]:
    """A partial footprint is reported, not hidden: the statistics shrink with it."""

    if scene is None or scene.aoi_coverage.status == "full":
        return []
    return [
        f"Scene {scene.scene_id} ({label!r}) covers about "
        f"{scene.aoi_coverage.fraction:.1%} of the requested area by its catalog "
        f"{scene.aoi_coverage.basis}; its statistics describe only the part it covers."
    ]


def _on_finer_grid(high: BandWindow, low: BandWindow) -> tuple[BandWindow, BandWindow]:
    """A band pair on the finer of its two grids, by whole-cell assignment.

    NDBI pairs 20 m SWIR with 10 m NIR; this is the same explicit placement the
    single-date indices use (``coregister_to_finer_grid``). Same-grid pairs
    pass through untouched.
    """

    if high.values.shape == low.values.shape:
        return high, low
    if (high.resolution or 0) > (low.resolution or 0):
        return coregister_to_finer_grid(high, low), low
    return high, coregister_to_finer_grid(low, high)


def _observation_measurements(
    index: SpectralIndex, high: BandWindow, low: BandWindow
) -> list[Measurement]:
    """One observation's statistics: NDWI keeps its index-threshold share."""

    if index.key == NDWI.key:
        return compute_ndwi_measurements(high, low)
    return compute_index_measurements(index, high, low)


class AnalysisService(DomainService):
    """Interprets a :class:`QueryExecutionResult` into an :class:`AnalysisResult`.

    The generic :meth:`run` hook stays unimplemented; :meth:`analyze` is the
    typed entry point. ``ImageryService`` is injected with a real default, so
    zero-argument construction keeps working (the ``DomainService`` contract
    test relies on it) while tests can substitute a fake.
    """

    name = "analysis"

    def __init__(
        self,
        *,
        imagery_service: ImageryService | None = None,
        cache: AnalysisCache | None = None,
    ) -> None:
        self._imagery = imagery_service or ImageryService()
        #: Results already measured for an identical request (see ``cache``).
        #: None - the default, and in every test - measures every time.
        self._cache = cache

    def _declared_read_limits(self) -> QuantitativeReadLimits | None:
        """The window the reader refuses beyond, if it declares one.

        The real :class:`ImageryService` does, and enforces the same numbers in
        ``read_band``. A reader that declares none gets no early size check -
        the rule is the reader's, and the gate only moves it earlier.
        """

        if isinstance(self._imagery, DeclaresReadLimits):
            return self._imagery.quantitative_read_limits()
        return None

    def precheck_plan(
        self,
        bbox: BoundingBox,
        *,
        indices: tuple[str, ...] | list[str] = (),
        include_ndwi: bool = False,
        include_temporal_ndwi: bool = False,
        include_sar_backscatter: bool = False,
        include_flood_mapping: bool = False,
    ) -> None:
        """The request-stage area rule, applied before discovery.

        The agent knows which analyses it will ask for before it searches the
        catalog, so an area this service would refuse is refused THEN - after
        geocoding, which is how the area is known, and before any STAC search.
        The same rule :meth:`analyze` applies, from the same reader limits.
        """

        operations = operations_for_flags(
            indices,
            include_ndwi=include_ndwi,
            include_temporal_ndwi=include_temporal_ndwi,
            include_sar_backscatter=include_sar_backscatter,
            include_flood_mapping=include_flood_mapping,
        )
        if operations:
            check_operations_area(
                bbox,
                operations,
                self._declared_read_limits(),
                "plan.bbox",
                tiled=not include_ndwi,
            )

    async def _validated_scene(
        self,
        *,
        scene_id: str,
        collection: str | None,
        modality: Modality,
        assets: tuple[str, ...],
        bbox: BoundingBox,
        require_all_assets: bool = True,
    ) -> ValidatedScene | None:
        """Stage 2: the catalog's own item for this scene, checked before any read.

        ``None`` when the reader does not validate scenes (a test double); the
        real ``ImageryService`` always does. Raises ``SceneValidationError``.
        """

        if not isinstance(self._imagery, SceneValidator):
            return None
        return await run_in_threadpool(
            self._imagery.validate_scene,
            scene_id=scene_id,
            collection=collection,
            modality=modality,
            assets=assets,
            bbox=bbox,
            require_all_assets=require_all_assets,
        )

    def describe(self) -> str:
        return (
            "Deterministic interpretation of an executed SatQuery result: "
            "status, templated answer, window traceability, warnings, "
            "opt-in single-scene Sentinel-2 NDWI statistics, opt-in "
            "Temporal NDWI Statistics for one Sentinel-2 observation pair, and "
            "opt-in Sentinel-1 RTC backscatter statistics in decibels."
        )

    # -- tiling ------------------------------------------------------------- #

    def _tile_size(self) -> int | None:
        """The largest tile this reader reads in one piece, if it tiles at all."""

        limits = self._declared_read_limits()
        if limits is None or limits.tiled_max_dimension is None:
            return None
        return limits.max_dimension

    def _tile_plan(
        self,
        scene: ValidatedScene | None,
        assets: tuple[str, ...],
        bbox: BoundingBox,
        *,
        margin: int = 0,
    ) -> TilePlan | None:
        """The area's tiles on the finest of ``assets``' grids, or ``None``.

        ``margin`` shrinks each tile by that many pixels, so a tile read with
        a halo of ``margin / 2`` on each side still fits the reader's limit.
        """

        size = self._tile_size()
        if scene is None or size is None:
            return None
        size -= margin
        published = [
            asset
            for key in assets
            if (asset := scene.asset(key)) is not None
            and asset.proj_epsg is not None
            and asset.proj_transform is not None
            and asset.proj_shape is not None
        ]
        if not published:
            return None
        finest = min(published, key=lambda a: abs(a.proj_transform[0]))  # type: ignore[index]
        return plan_tiles(
            bbox=bbox,
            epsg=finest.proj_epsg,
            transform=finest.proj_transform,
            shape=finest.proj_shape,
            tile_size=size,
        )

    async def _read_tile(
        self,
        *,
        scene_id: str,
        bbox: BoundingBox,
        asset: str,
        collection: str | None,
        plan: TilePlan,
        tile: Tile,
    ) -> BandWindow:
        band = await run_in_threadpool(
            self._imagery.read_band,
            scene_id=scene_id,
            bbox=bbox,
            asset=asset,
            collection=collection,
            native_bounds=tile.bounds,
            native_crs=plan.crs,
        )
        if band.resolution is not None and math.isclose(
            band.resolution, abs(plan.transform.a)
        ):
            require_tile_read(plan, tile, band)
        return band

    @staticmethod
    def _tiling_note(plan: TilePlan) -> str:
        return (
            f"This area ({plan.width} x {plan.height} px at "
            f"{abs(plan.transform.a):g} m) was measured in {len(plan.tiles)} "
            f"native-resolution tiles of at most {plan.tile_size} px. Every pixel "
            "was read once at full resolution; the tile statistics were combined "
            "exactly (counts add, means are pixel-weighted)."
        )

    def _measure_index(
        self,
        index: SpectralIndex,
        bands: dict[str, BandWindow],
        scl: BandWindow,
        scene: ValidatedScene | None,
        window: ExecutedWindow,
        scl_on_grid: dict[tuple[object, ...], BandWindow],
    ) -> tuple[list[Measurement], PixelQuality, GridState] | None:
        """One index on bands already read: co-register, mask, measure.

        Shared by an area read at once and by each tile of a larger one, so the
        two cannot measure differently. ``None`` when a band is missing.
        """

        high = bands.get(index.high_band)
        low = bands.get(index.low_band)
        if high is None or low is None:
            return None
        high_source, low_source = high, low
        # Bands of different native resolution are placed on the finer grid by
        # explicit whole-cell assignment, never implicitly.
        if high.values.shape != low.values.shape:
            if (high.resolution or 0) > (low.resolution or 0):
                high = coregister_to_finer_grid(high, low)
            else:
                low = coregister_to_finer_grid(low, high)
        # Stage 3, on the FINAL grid: the mask is applied to the pair before
        # the engine sees it, so every statistic is masked.
        grid_key = (high.crs, high.values.shape, tuple(high.transform)[:6])
        if grid_key not in scl_on_grid:
            scl_on_grid[grid_key] = align_scl_to_grid(scl, high)
        masked = mask_with_scl(
            high,
            low,
            scl_on_grid[grid_key],
            index=index.key,
            label=index.label,
            scene_id=window.selected_scene_id,
            window_label=window.label,
            scl_metadata_status=_scl_metadata_status(scene),
        )
        analysis_grid = geometry.Grid.of(high)
        state = geometry.grid_state(
            analysis=index.key,
            scene_id=window.selected_scene_id,
            grid=analysis_grid,
            inputs=[
                geometry.grid_input(index.high_band, high_source, analysis_grid),
                geometry.grid_input(index.low_band, low_source, analysis_grid),
                geometry.grid_input(_SCL_ASSET, scl, analysis_grid),
            ],
        )
        return (
            compute_index_measurements(index, masked.high, masked.low),
            masked.quality,
            state,
        )

    @staticmethod
    def _emit_index(
        index: SpectralIndex,
        index_measurements: list[Measurement],
        quality: PixelQuality,
        state: GridState,
        measurements: list[Measurement],
        warnings: list[str],
        qualities: list[PixelQuality],
        grids: list[GridState],
        absent: dict[str, str],
    ) -> None:
        """Report one measured index, in the order one read always used."""

        measurements.extend(index_measurements)
        measurements.extend(quality_measurements(quality))
        qualities.append(quality)
        warnings.extend(_quality_warnings(index.label, quality))
        if (cause := _quality_cause(index.label, quality)) is not None:
            absent.setdefault(index.key, cause)
        grids.append(state)
        warnings.append(geometry.summary(index.label, state))
        if index.limiting_resolution_m > 10.0:
            warnings.append(
                f"{index.label} uses a {index.limiting_resolution_m:.0f} m "
                f"band, so it is sampled on the 10 m grid but resolves "
                f"detail no finer than {index.limiting_resolution_m:.0f} m."
            )

    async def _tiled_indices(
        self,
        plan: TilePlan,
        window: ExecutedWindow,
        bbox: BoundingBox,
        collection: str | None,
        keys: tuple[str, ...],
        scene: ValidatedScene | None,
        missing_assets: Mapping[str, str],
        warnings: list[str],
        absent: dict[str, str],
        grids: list[GridState],
    ) -> tuple[list[Measurement], list[str], list[PixelQuality], dict[str, str]]:
        """Spectral indices over an area read in tiles.

        Each tile goes through exactly the steps of one read (SCL first, each
        band once, then per index: co-register, mask, measure). An index that
        fails on ANY tile is reported as not computed: a statistic over part of
        the area is never presented as one over all of it.
        """

        failed: dict[str, str] = {}

        def fail(text: str, affected: tuple[str, ...]) -> None:
            for key in affected:
                failed.setdefault(key, text)

        for asset in bands_for(keys):
            if asset in missing_assets:
                fail(
                    f"The {asset} band could not be read, so any index needing "
                    f"it was not computed: {missing_assets[asset]}",
                    tuple(
                        k for k in keys
                        if asset in (resolve_index(k).high_band, resolve_index(k).low_band)
                    ),
                )

        parts: dict[str, list[tuple[list[Measurement], PixelQuality, GridState]]] = {
            key: [] for key in keys
        }
        for tile in tracked(plan.tiles, "Reading image tiles"):
            live = tuple(k for k in keys if k not in failed)
            if not live:
                break
            # The tile's bands are read concurrently: a remote read is bound by
            # latency, not memory - every band of the tile is held until it is
            # measured either way - and the raster gate still caps how many
            # reads the process runs at once.
            assets = (_SCL_ASSET, *bands_for(live))
            reads = await asyncio.gather(
                *(
                    self._read_tile(
                        scene_id=window.selected_scene_id, bbox=bbox, asset=asset,
                        collection=collection, plan=plan, tile=tile,
                    )
                    for asset in assets
                ),
                return_exceptions=True,
            )
            outcome = dict(zip(assets, reads, strict=True))
            scl_read = outcome.pop(_SCL_ASSET)
            if isinstance(scl_read, AppError):
                fail(_scl_unavailable("Spectral indices", window, scl_read.message), live)
                break
            if isinstance(scl_read, BaseException):
                raise scl_read
            scl = scl_read
            bands: dict[str, BandWindow] = {}
            for asset, read in outcome.items():
                if isinstance(read, AppError):
                    fail(
                        f"The {asset} band could not be read, so any index needing "
                        f"it was not computed: {read.message}",
                        tuple(
                            k for k in live
                            if asset in (resolve_index(k).high_band, resolve_index(k).low_band)
                        ),
                    )
                elif isinstance(read, BaseException):
                    raise read
                else:
                    bands[asset] = read
            scl_on_grid: dict[tuple[object, ...], BandWindow] = {}
            for key in live:
                if key in failed:
                    continue
                index = resolve_index(key)
                try:
                    measured = self._measure_index(
                        index, bands, scl, scene, window, scl_on_grid
                    )
                except geometry.GeometryError as exc:
                    refused, text = _geometry_refusal(
                        index.key, window.selected_scene_id, (exc.code, exc.reason),
                        "post_read",
                    )
                    grids.append(refused)
                    fail(f"{index.label} could not be computed: {text}", (key,))
                    continue
                except AppError as exc:
                    fail(f"{index.label} could not be computed: {exc.message}", (key,))
                    continue
                if measured is not None:
                    parts[key].append(measured)
            del bands, scl, scl_on_grid

        measurements: list[Measurement] = []
        qualities: list[PixelQuality] = []
        warnings.append(self._tiling_note(plan))
        for key in keys:
            index = resolve_index(key)
            if key in failed:
                warnings.append(failed[key])
                absent.setdefault(key, failed[key])
                continue
            tiles = parts[key]
            if len(tiles) != len(plan.tiles):
                text = (
                    f"{index.label} could not be computed: not every tile of the "
                    "area was measured."
                )
                warnings.append(text)
                absent.setdefault(key, text)
                continue
            quality = merge_quality(
                [q for _, q, _ in tiles],
                grid_width=plan.width,
                grid_height=plan.height,
                grid_crs=plan.crs,
            )
            state = merge_grid_state(
                [g for _, _, g in tiles], plan,
                analysis=index.key, scene_id=window.selected_scene_id,
            )
            self._emit_index(
                index,
                merge_index_measurements(index.key, [m for m, _, _ in tiles]),
                quality, state, measurements, warnings, qualities, grids, absent,
            )
        return measurements, warnings, qualities, absent

    async def _tiled_sar(
        self,
        plan: TilePlan,
        window: ExecutedWindow,
        bbox: BoundingBox,
        collection: str | None,
        unavailable: Mapping[str, str],
        execution: QueryExecutionResult,
        warnings: list[str],
        grids: list[GridState],
    ) -> tuple[SarBackscatterResult | None, list[str]]:
        """SAR backscatter over an area read in tiles.

        Per tile, exactly the statistics one read computes; merged in linear
        power. A polarization that fails on any tile is not reported at all.
        """

        failed: dict[str, str] = {
            p: (
                f"The {p} polarization could not be read for the "
                f"{window.modality} window {window.label!r}, so no "
                f"{p} statistics were computed: {unavailable[p]}"
            )
            for p in SAR_POLARIZATIONS
            if p in unavailable
        }
        stats: dict[str, list[SarPolarizationStatistics]] = {p: [] for p in SAR_POLARIZATIONS}
        differences: list[SarPolarizationDifference] = []
        difference_refusals: list[str] = []
        states: list[GridState] = []
        for tile in tracked(plan.tiles, "Reading radar tiles"):
            wanted = [p for p in SAR_POLARIZATIONS if p not in failed]
            reads = await asyncio.gather(
                *(
                    self._read_tile(
                        scene_id=window.selected_scene_id, bbox=bbox, asset=polarization,
                        collection=collection, plan=plan, tile=tile,
                    )
                    for polarization in wanted
                ),
                return_exceptions=True,
            )
            bands: dict[str, BandWindow] = {}
            for polarization, read in zip(wanted, reads, strict=True):
                if isinstance(read, AppError):
                    failed[polarization] = (
                        f"The {polarization} polarization could not be read for the "
                        f"{window.modality} window {window.label!r}, so no "
                        f"{polarization} statistics were computed: {read.message}"
                    )
                elif isinstance(read, BaseException):
                    raise read
                else:
                    bands[polarization] = read
            for polarization, band in bands.items():
                stats[polarization].append(
                    compute_polarization_statistics(band, polarization=polarization)
                )
            if "vv" in bands and "vh" in bands:
                difference, refusal = compare_polarizations(bands["vv"], bands["vh"])
                if difference is not None:
                    differences.append(difference)
                elif refusal and "no pixel carried" not in refusal[0]:
                    difference_refusals.extend(refusal)
            present = [p for p in SAR_POLARIZATIONS if p in bands]
            if present:
                base = geometry.Grid.of(bands[present[0]])
                states.append(
                    geometry.grid_state(
                        analysis="sar_backscatter",
                        scene_id=window.selected_scene_id,
                        grid=base,
                        inputs=[geometry.grid_input(p, bands[p], base) for p in present],
                    )
                )
            del bands

        warnings.append(self._tiling_note(plan))
        warnings.extend(failed[p] for p in SAR_POLARIZATIONS if p in failed)
        read = [
            p for p in SAR_POLARIZATIONS
            if p not in failed and len(stats[p]) == len(plan.tiles)
        ]
        if not read:
            return None, warnings
        statistics = [merge_polarization(stats[p], plan) for p in read]
        both = len(read) == 2
        difference = None
        difference_warnings: list[str] = []
        if both:
            if difference_refusals:
                difference_warnings = difference_refusals[:1]
            else:
                difference = merge_difference(differences, plan)
                if difference is None:
                    difference_warnings = [
                        "VV and VH were not compared because no pixel carried a "
                        "valid, strictly positive sample in both polarizations."
                    ]
        sar_grid = merge_grid_state(
            states, plan, analysis="sar_backscatter", scene_id=window.selected_scene_id
        )
        grids.append(sar_grid)
        warnings.append(geometry.summary("Sentinel-1 backscatter", sar_grid))
        return (
            assemble_sar_result(
                statistics=statistics,
                difference=difference,
                difference_warnings=difference_warnings,
                both_read=both,
                vv_read="vv" in read,
                scene_id=window.selected_scene_id,
                window_label=window.label,
                acquired_at=_selected_acquisition(execution, window),
                collection=collection,
            ),
            warnings,
        )

    def _tiling_note_temporal(self, plans: list[TilePlan | None]) -> str:
        tiled = [plan for plan in plans if plan is not None and plan.tiled]
        return self._tiling_note(tiled[0])

    async def _observation_tile(
        self,
        observation: Observation,
        bbox: BoundingBox,
        plan: TilePlan,
        tile: Tile,
        scl_metadata_status: str,
        index: SpectralIndex = NDWI,
    ) -> tuple[tuple[list[Measurement], PixelQuality, GridState], BandWindow, BandWindow]:
        """One tile of one observation: the steps of :meth:`_observation_index`."""

        async def read(asset: str) -> BandWindow:
            return await self._read_tile(
                scene_id=observation.scene_id, bbox=bbox, asset=asset,
                collection=observation.collection, plan=plan, tile=tile,
            )

        scl, high_source, low_source = await asyncio.gather(
            read(_SCL_ASSET), read(index.high_band), read(index.low_band)
        )
        high, low = _on_finer_grid(high_source, low_source)
        masked = mask_with_scl(
            high,
            low,
            scl,
            index=index.key,
            label=index.label,
            scene_id=observation.scene_id,
            window_label=observation.window_label,
            scl_metadata_status=scl_metadata_status,
        )
        grid = geometry.Grid.of(masked.high)
        state = geometry.grid_state(
            analysis=index.key,
            scene_id=observation.scene_id,
            grid=grid,
            inputs=[
                geometry.grid_input(index.high_band, high_source, grid),
                geometry.grid_input(index.low_band, low_source, grid),
                geometry.grid_input(_SCL_ASSET, scl, grid),
            ],
        )
        return (
            (_observation_measurements(index, masked.high, masked.low), masked.quality, state),
            masked.high,
            masked.low,
        )

    @staticmethod
    def _merge_observation(
        observation: Observation,
        parts: list[tuple[list[Measurement], PixelQuality, GridState]],
        plan: TilePlan,
        radiometry: RadiometricState | None,
        index: SpectralIndex = NDWI,
    ) -> ObservationIndexResult:
        quality = merge_quality(
            [q for _, q, _ in parts],
            grid_width=plan.width,
            grid_height=plan.height,
            grid_crs=plan.crs,
        )
        return ObservationIndexResult(
            window_label=observation.window_label,
            scene_id=observation.scene_id,
            acquired_at=observation.acquired_at,
            cloud_cover=observation.scene.cloud_cover,
            measurements=[
                *merge_index_measurements(index.key, [m for m, _, _ in parts]),
                *quality_measurements(quality),
            ],
            pixel_quality=quality,
            radiometry=radiometry,
            grid=merge_grid_state(
                [g for _, _, g in parts], plan,
                analysis=index.key, scene_id=observation.scene_id,
            ),
            crs=plan.crs,
            resolution=abs(plan.transform.a),
            window_pixel_count=plan.width * plan.height,
            transform=list(plan.transform)[:6],
        )

    async def _tiled_temporal(
        self,
        pair: ObservationPair,
        bbox: BoundingBox,
        plans: list[TilePlan | None],
        scenes: tuple[ValidatedScene | None, ValidatedScene | None],
        states: list[RadiometricState | None],
        index: SpectralIndex = NDWI,
    ) -> tuple[
        ObservationIndexResult,
        ObservationIndexResult,
        NdwiTemporalChange | None,
        GridState,
        str | None,
    ]:
        """Temporal NDWI over an area read in tiles.

        When both observations sit on the same grid, each tile is read once per
        observation and yields both sides' statistics AND the paired change, so
        nothing is read twice. Otherwise each observation is measured on its
        own grid and the paired change is withheld, exactly as for one read.
        """

        statuses = [_scl_metadata_status(scene) for scene in scenes]
        observations = (pair.first, pair.second)
        first_plan, second_plan = plans
        joint = (
            first_plan is not None
            and second_plan is not None
            and same_area_grid(first_plan, second_plan)
        )
        if joint:
            assert first_plan is not None
            accumulator = ChangeAccumulator(first_plan, index=index.key, label=index.label)
            sides: list[list[tuple[list[Measurement], PixelQuality, GridState]]] = [[], []]
            for tile in tracked(first_plan.tiles, "Reading both dates, tile by tile"):
                both = await asyncio.gather(
                    *(
                        self._observation_tile(
                            observation, bbox, first_plan, tile, statuses[side], index
                        )
                        for side, observation in enumerate(observations)
                    )
                )
                read = []
                for side, (part, green, nir) in enumerate(both):
                    sides[side].append(part)
                    read.append((green, nir))
                accumulator.add(
                    tile,
                    first_green=read[0][0],
                    first_nir=read[0][1],
                    second_green=read[1][0],
                    second_nir=read[1][1],
                )
                del read
            first = self._merge_observation(
                pair.first, sides[0], first_plan, states[0], index
            )
            second = self._merge_observation(
                pair.second, sides[1], first_plan, states[1], index
            )
            change = accumulator.result(
                first_scene_id=first.scene_id,
                second_scene_id=second.scene_id,
                first_acquired_at=first.acquired_at,
                second_acquired_at=second.acquired_at,
                window_label=f"{first.window_label}\u2192{second.window_label}",
            )
            grid = first_plan.grid
            inputs = [
                GridInput(
                    role=role, crs=grid.crs, width=grid.width, height=grid.height,
                    resolution_x=grid.res_x, resolution_y=grid.res_y,
                    relationship="identical",
                )
                for role in ("earlier", "later")
            ]
            pair_grid = geometry.grid_state(
                analysis=f"temporal_{index.key}_pair",
                scene_id=None,
                grid=grid,
                inputs=inputs,
                notes=[
                    f"Paired tile by tile over {len(first_plan.tiles)} tiles of the "
                    "same grid; every pixel valid on both dates was compared once."
                ],
            )
            return first, second, change, pair_grid, None

        results: list[ObservationIndexResult] = []
        grids: list[geometry.Grid] = []
        for side, observation in enumerate(observations):
            plan = plans[side]
            if plan is not None and plan.tiled:
                parts = [
                    (await self._observation_tile(
                        observation, bbox, plan, tile, statuses[side], index
                    ))[0]
                    for tile in plan.tiles
                ]
                results.append(
                    self._merge_observation(observation, parts, plan, states[side], index)
                )
                grids.append(plan.grid)
            else:
                result, green, _ = await self._observation_index(
                    observation, bbox, scl_metadata_status=statuses[side],
                    radiometry=states[side], index=index,
                )
                results.append(result)
                grids.append(geometry.Grid.of(green))
        problem = geometry.same_grid_problem(grids[0], grids[1])
        incomparable = (
            problem[1].replace("they ", "the observations ", 1)
            if problem is not None
            else "the observations were read on different tile plans"
        )
        pair_grid = geometry.grid_state(
            analysis=f"temporal_{index.key}_pair",
            scene_id=None,
            grid=None,
            refusal=f"paired change not computed: {incomparable}",
        )
        return results[0], results[1], None, pair_grid, incomparable

    async def _read_scl(
        self, *, scene_id: str, bbox: BoundingBox, collection: str | None
    ) -> BandWindow:
        return await run_in_threadpool(
            self._imagery.read_band,
            scene_id=scene_id,
            bbox=bbox,
            asset=_SCL_ASSET,
            collection=collection,
        )

    async def _index_measurements(
        self,
        execution: QueryExecutionResult,
        keys: tuple[str, ...],
        radiometry: list[RadiometricState],
        grids: list[GridState],
    ) -> tuple[list[Measurement], list[str], list[PixelQuality], dict[str, str]]:
        """Compute several spectral indices over one optical window.

        Each distinct band is read ONCE and shared: NIR appears in all three
        indices, so NDVI + NDWI + NDBI costs four reads rather than six. The
        arithmetic is delegated to the pure engine; this method performs none.

        A per-index failure degrades that index alone - the others still
        report - because a missing SWIR asset is no reason to withhold a
        perfectly good NDVI. The fourth element maps each index that was not
        computed to the warning that says why, so one index's absence is never
        explained by another's record.
        """

        warnings: list[str] = []
        absent: dict[str, str] = {}

        def unavailable(text: str, affected: tuple[str, ...]) -> None:
            warnings.append(text)
            for affected_key in affected:
                absent.setdefault(affected_key, text)

        candidates = _ndwi_candidates(execution)
        if not candidates:
            unavailable(
                "Spectral indices were requested but no Sentinel-2 optical "
                "window with a selected scene was available; nothing was "
                "computed.",
                keys,
            )
            return [], warnings, [], absent

        window = candidates[0]
        bbox = execution.plan.bbox
        collection = _scene_collection(window)
        if len(candidates) > 1:
            warnings.append(
                "Spectral indices are single-scene in this phase: they were "
                f"computed only for the {window.modality} window "
                f"{window.label!r}; {len(candidates) - 1} other optical "
                "window(s) were not analysed."
            )

        needed = bands_for(keys)
        try:
            # Partial availability is accepted here: a scene without SWIR still
            # has a perfectly good NDVI, exactly as a failed read already allowed.
            scene = await self._validated_scene(
                scene_id=window.selected_scene_id,
                collection=collection,
                modality=_OPTICAL_MODALITY,
                assets=(*needed, _SCL_ASSET),
                bbox=bbox,
                require_all_assets=False,
            )
        except AppError as exc:
            unavailable(
                "Spectral indices were not computed for the "
                f"{window.modality} window {window.label!r}: {exc.message}",
                keys,
            )
            return [], warnings, [], absent
        missing_assets = scene.unavailable_assets if scene is not None else {}
        if _SCL_ASSET in missing_assets:
            unavailable(
                _scl_unavailable("Spectral indices", window, missing_assets[_SCL_ASSET]),
                keys,
            )
            return [], warnings, [], absent
        warnings.extend(_coverage_warnings(scene, window.label))

        # Stage 4, before any read: an index whose bands are not on a
        # representation the engine can consume as-is is dropped here, so its
        # own bands are never read. Each index is judged on its own pair.
        runnable: list[str] = []
        for key in keys:
            index = resolve_index(key)
            if scene is not None:
                state = assess_radiometry(scene, (index.high_band, index.low_band))
                radiometry.append(state)
                try:
                    require_usable(state)
                except AppError as exc:
                    unavailable(
                        f"{index.label} was not computed: {exc.message}", (key,)
                    )
                    continue
                warnings.append(_radiometry_summary(index.label, state))
            # Stage 5, before any read: the catalog's source grids for this
            # index's bands and the SCL must be identical or exactly nested.
            problem, _ = _source_geometry(
                scene, (index.high_band, index.low_band), (_SCL_ASSET,)
            )
            if problem is not None:
                refused, text = _geometry_refusal(
                    index.key, window.selected_scene_id, problem, "pre_read"
                )
                grids.append(refused)
                unavailable(f"{index.label} was not computed: {text}", (key,))
                continue
            runnable.append(key)
        if not runnable:
            return [], warnings, [], absent
        keys = tuple(runnable)
        needed = bands_for(keys)

        plan = self._tile_plan(scene, needed, bbox)
        if plan is not None and plan.tiled:
            return await self._tiled_indices(
                plan, window, bbox, collection, keys, scene, missing_assets,
                warnings, absent, grids,
            )

        # Pixel quality first: without it no pixel can be used, so a failure
        # here costs no spectral band read.
        try:
            scl = await self._read_scl(
                scene_id=window.selected_scene_id, bbox=bbox, collection=collection
            )
        except AppError as exc:
            unavailable(
                _scl_unavailable("Spectral indices", window, exc.message), keys
            )
            return [], warnings, [], absent

        def needing(asset: str) -> tuple[str, ...]:
            return tuple(
                k
                for k in keys
                if asset in (resolve_index(k).high_band, resolve_index(k).low_band)
            )

        # One read per distinct band, keyed by asset.
        bands: dict[str, BandWindow] = {}
        for asset in needed:
            if asset in missing_assets:
                unavailable(
                    f"The {asset} band could not be read, so any index needing "
                    f"it was not computed: {missing_assets[asset]}",
                    needing(asset),
                )
                continue
            try:
                bands[asset] = await run_in_threadpool(
                    self._imagery.read_band,
                    scene_id=window.selected_scene_id,
                    bbox=bbox,
                    asset=asset,
                    collection=collection,
                )
            except AppError as exc:
                unavailable(
                    f"The {asset} band could not be read, so any index needing "
                    f"it was not computed: {exc.message}",
                    needing(asset),
                )

        measurements: list[Measurement] = []
        qualities: list[PixelQuality] = []
        # Every index here lands on the same 10 m grid, so the SCL is aligned
        # once per distinct grid and reused, not re-aligned per index.
        scl_on_grid: dict[tuple[object, ...], BandWindow] = {}
        for key in keys:
            index = resolve_index(key)
            try:
                measured = self._measure_index(
                    index, bands, scl, scene, window, scl_on_grid
                )
            except geometry.GeometryError as exc:
                refused, text = _geometry_refusal(
                    index.key, window.selected_scene_id, (exc.code, exc.reason),
                    "post_read",
                )
                grids.append(refused)
                unavailable(f"{index.label} could not be computed: {text}", (key,))
                continue
            except AppError as exc:
                unavailable(
                    f"{index.label} could not be computed: {exc.message}", (key,)
                )
                continue
            if measured is None:
                continue
            self._emit_index(
                index, *measured, measurements, warnings, qualities, grids, absent
            )

        return measurements, warnings, qualities, absent

    async def _ndwi_measurements(
        self,
        execution: QueryExecutionResult,
        radiometry: list[RadiometricState],
        grids: list[GridState],
        *,
        with_overlay: bool = False,
    ) -> tuple[
        list[Measurement],
        list[str],
        NdwiOverlay | None,
        SpatialMeasurement | None,
        PixelQuality | None,
    ]:
        """Single-scene NDWI for one optical window. Returns (measurements, warnings).

        Pixels are read server-side through ``ImageryService`` and the arithmetic
        is delegated to the pure engine; this method performs none itself.
        """

        candidates = _ndwi_candidates(execution)
        if not candidates:
            return (
                [],
                [
                    "NDWI was requested but no Sentinel-2 optical window with a "
                    "selected scene was available; no index was computed."
                ],
                None,
                None,
                None,
            )

        window = candidates[0]
        warnings: list[str] = []
        if len(candidates) > 1:
            warnings.append(
                "NDWI is single-scene in this phase: it was computed only for "
                f"the {window.modality} window {window.label!r}; "
                f"{len(candidates) - 1} other optical window(s) were not analysed."
            )

        bbox = execution.plan.bbox
        collection = _scene_collection(window)
        try:
            scene = await self._validated_scene(
                scene_id=window.selected_scene_id,
                collection=collection,
                modality=_OPTICAL_MODALITY,
                assets=(_NDWI_GREEN_ASSET, _NDWI_NIR_ASSET, _SCL_ASSET),
                bbox=bbox,
            )
            # Stage 4, before any read.
            radiometric: RadiometricState | None = None
            if scene is not None:
                radiometric = assess_radiometry(
                    scene, (_NDWI_GREEN_ASSET, _NDWI_NIR_ASSET)
                )
                radiometry.append(radiometric)
                require_usable(radiometric)
                # Stage 5, before any read.
                problem, _ = _source_geometry(
                    scene, (_NDWI_GREEN_ASSET, _NDWI_NIR_ASSET), (_SCL_ASSET,)
                )
                if problem is not None:
                    raise geometry.GeometryError(
                        problem[0], _geometry_refusal("ndwi", None, problem, "pre_read")[1],
                        stage="pre_read",
                    )
            scl = await self._read_scl(
                scene_id=window.selected_scene_id, bbox=bbox, collection=collection
            )
            green = await run_in_threadpool(
                self._imagery.read_band,
                scene_id=window.selected_scene_id,
                bbox=bbox,
                asset=_NDWI_GREEN_ASSET,
                collection=collection,
            )
            nir = await run_in_threadpool(
                self._imagery.read_band,
                scene_id=window.selected_scene_id,
                bbox=bbox,
                asset=_NDWI_NIR_ASSET,
                collection=collection,
            )
            masked = mask_with_scl(
                green,
                nir,
                scl,
                index="ndwi",
                label="NDWI",
                scene_id=window.selected_scene_id,
                window_label=window.label,
                scl_metadata_status=_scl_metadata_status(scene),
            )
            # Everything below reads the MASKED pair: the statistics, the
            # overlay and the threshold count describe the same usable pixels.
            green_source, nir_source = green, nir
            green, nir = masked.high, masked.low
            measurements = compute_ndwi_measurements(green, nir)
            measurements.extend(quality_measurements(masked.quality))
            # Same two band windows, so the picture and the numbers describe
            # exactly the same pixels; the engine positions it from their own
            # affine and returns None rather than a misplaced overlay.
            overlay = (
                render_ndwi_overlay(
                    green,
                    nir,
                    scene_id=window.selected_scene_id,
                    window_label=window.label,
                )
                if with_overlay
                else None
            )
            # The threshold travels on the intent, so no separate request path
            # is needed. The engine does the counting; nothing here computes it.
            threshold = execution.plan.intent.ndwi_threshold
            spatial = (
                compute_ndwi_threshold_measurement(
                    green,
                    nir,
                    threshold=threshold,
                    scene_id=window.selected_scene_id,
                    window_label=window.label,
                    acquired_at=_selected_acquisition(execution, window),
                )
                if threshold is not None
                else None
            )
        except AppError as exc:
            if isinstance(exc, geometry.GeometryError):
                grids.append(
                    geometry.grid_state(
                        analysis="ndwi", scene_id=window.selected_scene_id, grid=None,
                        refusal=f"{exc.code}: {exc.reason}", stage=exc.stage,
                    )
                )
            logger.info(
                "NDWI unavailable for window %s [%s]: %s",
                window.label,
                exc.code,
                exc.message,
            )
            warnings.append(
                f"NDWI could not be computed for the {window.modality} window "
                f"{window.label!r}: {exc.message}"
            )
            return [], warnings, None, None, None

        warnings.extend(_coverage_warnings(scene, window.label))
        if radiometric is not None:
            warnings.append(_radiometry_summary("NDWI", radiometric))
        warnings.extend(_quality_warnings("NDWI", masked.quality))
        analysis_grid = geometry.Grid.of(green)
        ndwi_grid = geometry.grid_state(
            analysis="ndwi",
            scene_id=window.selected_scene_id,
            grid=analysis_grid,
            inputs=[
                geometry.grid_input(_NDWI_GREEN_ASSET, green_source, analysis_grid),
                geometry.grid_input(_NDWI_NIR_ASSET, nir_source, analysis_grid),
                geometry.grid_input(_SCL_ASSET, scl, analysis_grid),
            ],
        )
        grids.append(ndwi_grid)
        warnings.append(geometry.summary("NDWI", ndwi_grid))
        warnings.append(
            "NDWI values are a spectral index computed from raw Sentinel-2 "
            "digital numbers; they are not a validated water or flood "
            "classification."
        )
        if with_overlay and overlay is None:
            warnings.append(
                "The NDWI overlay was requested but could not be positioned "
                "from the read window's own georeferencing, so no overlay was "
                "produced; the statistics above are unaffected."
            )
        if threshold is not None and spatial is None:
            warnings.append(
                "An NDWI threshold was requested but no valid pixel was "
                "available to count, so no percentage was produced."
            )
        return measurements, warnings, overlay, spatial, masked.quality

    async def _observation_index(
        self,
        observation: Observation,
        bbox: BoundingBox,
        *,
        scl_metadata_status: str = "not_validated",
        radiometry: RadiometricState | None = None,
        index: SpectralIndex = NDWI,
    ) -> tuple[ObservationIndexResult, BandWindow, BandWindow]:
        """Index ONE observation on its own pixels. Two reads, no comparison.

        Uses the unchanged ``ImageryService.read_band`` path - raw values at
        native resolution, never the display path. The collection comes straight
        off the acquired scene.

        The two band windows are returned alongside the result so a paired
        comparison can reuse them. They are already in memory; re-reading them
        would be a second retrieval path for the same pixels.
        """

        scl = await self._read_scl(
            scene_id=observation.scene_id, bbox=bbox, collection=observation.collection
        )
        green = await run_in_threadpool(
            self._imagery.read_band,
            scene_id=observation.scene_id,
            bbox=bbox,
            asset=index.high_band,
            collection=observation.collection,
        )
        nir = await run_in_threadpool(
            self._imagery.read_band,
            scene_id=observation.scene_id,
            bbox=bbox,
            asset=index.low_band,
            collection=observation.collection,
        )
        green_source, nir_source = green, nir
        green, nir = _on_finer_grid(green, nir)
        # Each observation is masked by ITS OWN classification; the returned
        # bands carry that mask, so the paired change can only use pixels
        # usable on both dates.
        masked = mask_with_scl(
            green,
            nir,
            scl,
            index=index.key,
            label=index.label,
            scene_id=observation.scene_id,
            window_label=observation.window_label,
            scl_metadata_status=scl_metadata_status,
        )
        green, nir = masked.high, masked.low
        observation_grid = geometry.Grid.of(green)
        result = ObservationIndexResult(
            window_label=observation.window_label,
            scene_id=observation.scene_id,
            acquired_at=observation.acquired_at,
            cloud_cover=observation.scene.cloud_cover,
            measurements=[
                *_observation_measurements(index, green, nir),
                *quality_measurements(masked.quality),
            ],
            pixel_quality=masked.quality,
            radiometry=radiometry,
            grid=geometry.grid_state(
                analysis=index.key,
                scene_id=observation.scene_id,
                grid=observation_grid,
                inputs=[
                    geometry.grid_input(index.high_band, green_source, observation_grid),
                    geometry.grid_input(index.low_band, nir_source, observation_grid),
                    geometry.grid_input(_SCL_ASSET, scl, observation_grid),
                ],
            ),
            # Evidence from the read itself. Both bands come from one scene and
            # share a grid, so ``green`` describes the read; carrying it lets
            # the engine state the AOI coverage and the grid actually used
            # instead of discarding what the read already established.
            crs=green.crs,
            resolution=green.resolution,
            window_pixel_count=green.width * green.height,
            # The affine the raster layer computed for this read, passed
            # through unchanged - not reconstructed from the plan bbox.
            transform=list(green.transform)[:6],
        )
        return result, green, nir

    async def _temporal_ndwi(
        self, execution: QueryExecutionResult, index: SpectralIndex = NDWI
    ) -> tuple[TemporalIndexComparison | None, list[str]]:
        """Temporal NDWI Statistics for ONE deterministic Sentinel-2 pair.

        Orchestration only: select the pair (Phase 13, read-only), read the
        bands (Phase 11, unchanged), then hand both summaries to the pure engine.
        Returns ``(comparison, orchestration_warnings)``; the comparison's own
        warnings live on the returned model.
        """

        observations = execution.observations
        # SAR is filtered out before pairing: Sentinel-1 is not comparable to
        # Sentinel-2 without terrain correction, and NDWI is optical-only.
        # ``for_modality`` is the domain model's own query for exactly this -
        # reused rather than reimplemented.
        pairs, failures = pair_observations(
            ObservationSet(
                requested_bbox=observations.requested_bbox,
                observations=observations.for_modality(_OPTICAL_MODALITY),
            )
        )

        warnings: list[str] = []
        if not pairs:
            reasons = [failure.reason for failure in failures] or [
                "no Sentinel-2 observation pair was available."
            ]
            warnings.extend(
                f"Temporal {index.label} statistics were requested but no Sentinel-2 pair "
                f"could be formed: {reason}"
                for reason in reasons
            )
            return None, warnings

        pair = pairs[0]
        if len(pairs) > 1:
            warnings.append(
                f"Temporal {index.label} statistics cover one observation pair "
                f"({pair.first.window_label!r} and {pair.second.window_label!r}); "
                f"{len(pairs) - 1} further consecutive pair(s) were not analysed."
            )

        bbox = execution.plan.bbox
        scene_pair = None
        try:
            # Both scenes are validated against the catalog, independently, and
            # then as a pair - all before the first of the four band reads.
            scenes = [
                await self._validated_scene(
                    scene_id=observation.scene_id,
                    collection=observation.collection,
                    modality=_OPTICAL_MODALITY,
                    assets=(index.high_band, index.low_band, _SCL_ASSET),
                    bbox=bbox,
                )
                for observation in (pair.first, pair.second)
            ]
            first_scene, second_scene = scenes
            states: list[RadiometricState | None] = [None, None]
            if first_scene is not None and second_scene is not None:
                scene_pair = validate_scene_pair(first_scene, second_scene)
                # Stage 4, before any of the six reads: each observation on
                # its own, then the pair. Nothing is corrected to make them agree.
                states = [
                    require_usable(
                        assess_radiometry(scene, (index.high_band, index.low_band))
                    )
                    for scene in (first_scene, second_scene)
                ]
                problem = radiometric_pair_problem(states[0], states[1])  # type: ignore[arg-type]
                if problem is not None:
                    raise RadiometricValidationError("radiometric_incompatible", problem)
                # Stage 5, before any of the six reads: each scene's source
                # grids for green, NIR and the SCL.
                for validated in (first_scene, second_scene):
                    source, _ = _source_geometry(
                        validated, (index.high_band, index.low_band), (_SCL_ASSET,)
                    )
                    if source is not None:
                        raise geometry.GeometryError(
                            source[0],
                            _geometry_refusal(
                                index.key, validated.scene_id, source, "pre_read"
                            )[1],
                            stage="pre_read",
                        )
            plans = [
                # On the finer band's grid: NDBI's 20 m SWIR is placed under it.
                self._tile_plan(scene, (index.high_band, index.low_band), bbox)
                for scene in (first_scene, second_scene)
            ]
            tiled = any(plan is not None and plan.tiled for plan in plans)
            if tiled:
                first, second, tiled_change, tiled_pair_grid, tiled_incomparable = (
                    await self._tiled_temporal(
                        pair, bbox, plans, (first_scene, second_scene), states, index
                    )
                )
            else:
                first, first_green, first_nir = await self._observation_index(
                    pair.first,
                    bbox,
                    scl_metadata_status=_scl_metadata_status(first_scene),
                    radiometry=states[0],
                    index=index,
                )
                second, second_green, second_nir = await self._observation_index(
                    pair.second,
                    bbox,
                    scl_metadata_status=_scl_metadata_status(second_scene),
                    radiometry=states[1],
                    index=index,
                )
        except AppError as exc:
            logger.info(
                "Temporal NDWI unavailable for pair %s/%s [%s]: %s",
                pair.first.window_label,
                pair.second.window_label,
                exc.code,
                exc.message,
            )
            warnings.append(
                f"Temporal {index.label} statistics could not be computed for the pair "
                f"{pair.first.window_label!r} / {pair.second.window_label!r}: "
                f"{exc.message}"
            )
            return None, warnings

        compatibility = compute_compatibility(pair.first, pair.second)
        differences, comparison_warnings = compare_index_observations(
            key=index.key,
            label=index.label,
            first=first,
            second=second,
            compatibility=compatibility,
        )
        if scene_pair is not None:
            for scene, label in (
                (scene_pair.earlier, first.window_label),
                (scene_pair.later, second.window_label),
            ):
                comparison_warnings.extend(_coverage_warnings(scene, label))
            comparison_warnings.extend(scene_pair.notes)

        if tiled:
            comparison_warnings.append(self._tiling_note_temporal(plans))
            incomparable, pair_grid, change = (
                tiled_incomparable, tiled_pair_grid, tiled_change
            )
            comparison_warnings.append(
                geometry.summary(f"Temporal {index.label} pair", pair_grid)
            )
        else:
            # Paired-pixel change, on the bands already read. The engine verifies
            # the two grids are identical and returns None when they are not; this
            # method never resamples to force a comparison.
            incomparable = _grids_are_comparable(first_green, second_green)
            # Stage 5: the paired change needs ONE grid. Each side's own statistics
            # never did, so a refusal here withholds the paired change only.
            common = geometry.Grid.of(first_green)
            pair_grid = geometry.grid_state(
                analysis=f"temporal_{index.key}_pair",
                scene_id=None,
                grid=common if incomparable is None else None,
                inputs=(
                    [
                        geometry.grid_input("earlier", first_green, common),
                        geometry.grid_input("later", second_green, common),
                    ]
                    if incomparable is None
                    else []
                ),
                refusal=(
                    None if incomparable is None
                    else f"paired change not computed: {incomparable}"
                ),
            )
            comparison_warnings.append(
                geometry.summary(f"Temporal {index.label} pair", pair_grid)
            )
            change = (
                compute_ndwi_temporal_change(
                    first_green=first_green,
                    first_nir=first_nir,
                    second_green=second_green,
                    second_nir=second_nir,
                    first_scene_id=first.scene_id,
                    second_scene_id=second.scene_id,
                    first_acquired_at=first.acquired_at,
                    second_acquired_at=second.acquired_at,
                    window_label=f"{first.window_label}\u2192{second.window_label}",
                    index=index.key,
                    label=index.label,
                )
                if incomparable is None
                else None
            )
        if incomparable is not None:
            comparison_warnings.append(
                f"Per-pixel {index.label} change was not computed because "
                f"{incomparable}. The observations are NOT co-registered and "
                "nothing was resampled onto a shared grid, so the aggregate "
                "statistics above remain the only comparison available."
            )
        elif change is None:
            comparison_warnings.append(
                f"Per-pixel {index.label} change was not computed because no pixel was "
                "valid in both observations."
            )
        if first.pixel_quality is not None and second.pixel_quality is not None:
            comparison_warnings.append(
                temporal_quality_note(
                    first.pixel_quality,
                    second.pixel_quality,
                    change.paired_valid_pixel_count if change is not None else None,
                )
            )

        return (
            TemporalIndexComparison(
                first=first,
                second=second,
                compatibility=compatibility,
                differences=differences,
                change=change,
                warnings=comparison_warnings,
                pair_grid=pair_grid,
            ),
            warnings,
        )

    async def _sar_backscatter(
        self,
        execution: QueryExecutionResult,
        radiometry: list[RadiometricState],
        grids: list[GridState],
    ) -> tuple[SarBackscatterResult | None, list[str]]:
        """Sentinel-1 RTC gamma-naught statistics for ONE SAR window.

        Orchestration only: pick the window, read each polarization through the
        unchanged quantitative band path, and hand the arrays to the pure
        engine. Every decibel conversion, exclusion rule and grid check lives
        there; this method computes nothing.

        A polarization that cannot be read degrades to a warning rather than
        failing the result - a missing VH is no reason to withhold a perfectly
        good VV - and both failing yields no result at all.
        """

        candidates = _sar_candidates(execution)
        if not candidates:
            return (
                None,
                [
                    "Sentinel-1 backscatter was requested but no SAR window "
                    "with a selected scene was available; nothing was measured."
                ],
            )

        window = candidates[0]
        warnings: list[str] = []
        if len(candidates) > 1:
            warnings.append(
                "Sentinel-1 backscatter is single-scene in this phase: it was "
                f"computed only for the {window.modality} window "
                f"{window.label!r}; {len(candidates) - 1} other SAR window(s) "
                "were not analysed."
            )

        bbox = execution.plan.bbox
        collection = _scene_collection(window)
        try:
            # A missing VH is no reason to withhold VV, as a failed read allows.
            scene = await self._validated_scene(
                scene_id=window.selected_scene_id,
                collection=collection,
                modality=_SAR_MODALITY,
                assets=tuple(SAR_POLARIZATIONS),
                bbox=bbox,
                require_all_assets=False,
            )
        except AppError as exc:
            warnings.append(
                "Sentinel-1 backscatter was not measured for the "
                f"{window.modality} window {window.label!r}: {exc.message}"
            )
            return None, warnings
        unavailable = scene.unavailable_assets if scene is not None else {}
        warnings.extend(_coverage_warnings(scene, window.label))
        # Stage 4, before any read and before any asset is signed: the
        # polarizations must be declared as linear power, or not declared at
        # all - never decibels, never scaled or offset.
        if scene is not None:
            state = assess_radiometry(
                scene, tuple(p for p in SAR_POLARIZATIONS if p not in unavailable)
            )
            radiometry.append(state)
            try:
                require_usable(state)
            except AppError as exc:
                warnings.append(
                    "Sentinel-1 backscatter was not measured for the "
                    f"{window.modality} window {window.label!r}: {exc.message}"
                )
                return None, warnings
            warnings.append(_radiometry_summary("Sentinel-1 backscatter", state))
            # Stage 5, before any read or signing: the polarizations' source
            # grid as published (Planetary Computer publishes it per item).
            readable = tuple(p for p in SAR_POLARIZATIONS if p not in unavailable)
            problem, _ = _source_geometry(scene, readable, ())
            if problem is not None:
                refused, text = _geometry_refusal(
                    "sar_backscatter", window.selected_scene_id, problem, "pre_read"
                )
                grids.append(refused)
                warnings.append(
                    "Sentinel-1 backscatter was not measured for the "
                    f"{window.modality} window {window.label!r}: {text}"
                )
                return None, warnings
        plan = self._tile_plan(
            scene, tuple(p for p in SAR_POLARIZATIONS if p not in unavailable), bbox
        )
        if plan is not None and plan.tiled:
            return await self._tiled_sar(
                plan, window, bbox, collection, unavailable, execution, warnings, grids
            )
        bands: dict[str, BandWindow] = {}
        for polarization in SAR_POLARIZATIONS:
            if polarization in unavailable:
                warnings.append(
                    f"The {polarization} polarization could not be read for the "
                    f"{window.modality} window {window.label!r}, so no "
                    f"{polarization} statistics were computed: "
                    f"{unavailable[polarization]}"
                )
                continue
            try:
                bands[polarization] = await run_in_threadpool(
                    self._imagery.read_band,
                    scene_id=window.selected_scene_id,
                    bbox=bbox,
                    asset=polarization,
                    collection=collection,
                )
            except AppError as exc:
                logger.info(
                    "SAR %s unavailable for window %s [%s]: %s",
                    polarization,
                    window.label,
                    exc.code,
                    exc.message,
                )
                warnings.append(
                    f"The {polarization} polarization could not be read for the "
                    f"{window.modality} window {window.label!r}, so no "
                    f"{polarization} statistics were computed: {exc.message}"
                )

        if not bands:
            return None, warnings

        # Stage 5: each polarization's statistics use only its own pixels; the
        # VV-VH difference needs ONE grid (checked again by the engine, which
        # withholds the difference - never the per-polarization statistics).
        present = [p for p in SAR_POLARIZATIONS if p in bands]
        base = geometry.Grid.of(bands[present[0]])
        mismatch = (
            geometry.same_grid_problem(base, geometry.Grid.of(bands[present[1]]))
            if len(present) == 2
            else None
        )
        sar_grid = geometry.grid_state(
            analysis="sar_backscatter",
            scene_id=window.selected_scene_id,
            grid=base if mismatch is None else None,
            inputs=(
                [geometry.grid_input(p, bands[p], base) for p in present]
                if mismatch is None
                else []
            ),
            refusal=(
                None if mismatch is None
                else f"VV-VH difference not computed: {mismatch[0]}: {mismatch[1]}"
            ),
        )
        grids.append(sar_grid)
        warnings.append(geometry.summary("Sentinel-1 backscatter", sar_grid))

        return (
            compute_sar_backscatter(
                vv=bands.get("vv"),
                vh=bands.get("vh"),
                scene_id=window.selected_scene_id,
                window_label=window.label,
                acquired_at=_selected_acquisition(execution, window),
                collection=collection,
            ),
            warnings,
        )

    # -- radar water and flood mapping --------------------------------------- #

    async def _flood_scene(
        self,
        window: ExecutedWindow,
        bbox: BoundingBox,
        radiometry: list[RadiometricState],
        grids: list[GridState],
        warnings: list[str],
    ) -> tuple[ValidatedScene | None, str | None] | None:
        """Stages 2, 4 and 5 for one date's VV, before any pixel is read.

        ``None`` when the date cannot be used; the reason is on ``warnings``.
        """

        collection = _scene_collection(window)
        what = f"Radar water mapping was not done for the window {window.label!r}"
        try:
            scene = await self._validated_scene(
                scene_id=window.selected_scene_id,
                collection=collection,
                modality=_SAR_MODALITY,
                assets=_FLOOD_ASSETS,
                bbox=bbox,
            )
        except AppError as exc:
            warnings.append(f"{what}: {exc.message}")
            return None
        warnings.extend(_coverage_warnings(scene, window.label))
        if scene is not None:
            state = assess_radiometry(scene, _FLOOD_ASSETS)
            radiometry.append(state)
            try:
                require_usable(state)
            except AppError as exc:
                warnings.append(f"{what}: {exc.message}")
                return None
            problem, _ = _source_geometry(scene, _FLOOD_ASSETS, ())
            if problem is not None:
                refused, text = _geometry_refusal(
                    "flood_mapping", window.selected_scene_id, problem, "pre_read"
                )
                grids.append(refused)
                warnings.append(f"{what}: {text}")
                return None
        return scene, collection

    async def _read_vv(
        self,
        window: ExecutedWindow,
        collection: str | None,
        bbox: BoundingBox,
        native: tuple[tuple[float, float, float, float], str] | None = None,
    ) -> BandWindow:
        return await run_in_threadpool(
            self._imagery.read_band,
            scene_id=window.selected_scene_id,
            bbox=bbox,
            asset="vv",
            collection=collection,
            **(
                {"native_bounds": native[0], "native_crs": native[1]}
                if native is not None
                else {}
            ),
        )

    async def _flood_mapping(
        self,
        execution: QueryExecutionResult,
        radiometry: list[RadiometricState],
        grids: list[GridState],
    ) -> tuple[FloodMapResult | None, list[str]]:
        """Radar water extent for one SAR date, or a flood map for two.

        Orchestration only: choose the dates, run the same scene, radiometric
        and grid checks as every other radar analysis, read VV (in tiles with a
        halo for a large area) and hand the values to the pure engine in
        ``flood.py``, which owns every threshold and every count.
        """

        candidates = _sar_candidates(execution)
        if not candidates:
            return None, [
                "Radar water mapping was requested but no Sentinel-1 window with "
                "a selected scene was available; nothing was measured."
            ]

        def when(window: ExecutedWindow) -> tuple[bool, float, str]:
            acquired = _selected_acquisition(execution, window)
            return (acquired is None, acquired.timestamp() if acquired else 0.0, window.label)

        ordered = sorted(candidates, key=when)
        warnings: list[str] = []
        dates = ordered[:2]
        if len(dates) == 2 and dates[0].selected_scene_id == dates[1].selected_scene_id:
            warnings.append(
                "Both periods selected the same radar scene, so only its water "
                "extent was measured; a flood map needs two different dates."
            )
            dates = dates[1:]
        if len(ordered) > 2:
            warnings.append(
                f"{len(ordered) - 2} further radar date(s) were not used: a flood "
                "map compares two dates."
            )
        paired = len(dates) == 2

        bbox = execution.plan.bbox
        prepared: list[tuple[ValidatedScene | None, str | None]] = []
        for window in dates:
            checked = await self._flood_scene(window, bbox, radiometry, grids, warnings)
            if checked is None:
                return None, warnings
            prepared.append(checked)

        plans = [
            self._tile_plan(scene, _FLOOD_ASSETS, bbox, margin=2 * HALO)
            for scene, _ in prepared
        ]
        if (
            paired
            and plans[0] is not None
            and plans[1] is not None
            and not same_area_grid(plans[0], plans[1])
        ):
            warnings.append(
                "No flood map was made: the two dates are not on the same "
                "pixel grid (for example, different map projections), and a "
                "pixel-by-pixel comparison would need resampling, which "
                "SatQuery does not do."
            )
            return None, warnings
        plan = plans[0] if all(p is not None for p in plans) else None

        try:
            if plan is not None:
                accumulator = WaterAccumulator(
                    crs=plan.crs,
                    transform=plan.transform,
                    width=plan.width,
                    height=plan.height,
                    paired=paired,
                )
                t = plan.transform
                reading = "Reading both radar dates" if paired else "Reading the radar image"
                for tile in tracked(plan.tiles, f"{reading}, tile by tile"):
                    read = halo_read(
                        row_off=tile.row_off,
                        col_off=tile.col_off,
                        height=tile.height,
                        width=tile.width,
                        area_height=plan.height,
                        area_width=plan.width,
                    )
                    left = t.c + read.col_off * t.a
                    top = t.f + read.row_off * t.e
                    bounds = (left, top + read.height * t.e, left + read.width * t.a, top)
                    bands = await asyncio.gather(
                        *(
                            self._read_vv(window, collection, bbox, (bounds, plan.crs))
                            for window, (_, collection) in zip(dates, prepared, strict=True)
                        )
                    )
                    for band in bands:
                        if band.values.shape != (read.height, read.width):
                            warnings.append(
                                "No radar water map was made: a tile read returned "
                                f"{band.values.shape[1]} x {band.values.shape[0]} px "
                                f"instead of the planned {read.width} x {read.height}."
                            )
                            return None, warnings
                    if paired:
                        problem = geometry.same_grid_problem(
                            geometry.Grid.of(bands[0]), geometry.Grid.of(bands[1])
                        )
                        if problem is not None:
                            warnings.append(
                                "No flood map was made: the two dates were read "
                                f"on different grids ({problem[0]}: {problem[1]})."
                            )
                            return None, warnings
                    filtered = [filtered_db(band)[read.crop] for band in bands]
                    accumulator.add(
                        first=filtered[0] if paired else None,
                        second=filtered[-1],
                        row_off=tile.row_off,
                        col_off=tile.col_off,
                    )
                if plan.tiled:
                    accumulator.notes.append(self._tiling_note(plan))
                area_grid = plan.grid
            else:
                report_progress(
                    "measurement",
                    "Reading both radar images" if paired else "Reading the radar image",
                )
                bands = await asyncio.gather(
                    *(
                        self._read_vv(window, collection, bbox)
                        for window, (_, collection) in zip(dates, prepared, strict=True)
                    )
                )
                report_progress("measurement", "Separating water from land")
                if paired:
                    problem = geometry.same_grid_problem(
                        geometry.Grid.of(bands[0]), geometry.Grid.of(bands[1])
                    )
                    if problem is not None:
                        warnings.append(
                            "No flood map was made: the two dates were read on "
                            f"different grids ({problem[0]}: {problem[1]})."
                        )
                        return None, warnings
                base = bands[-1]
                if base.crs is None:
                    warnings.append(
                        "No radar water map was made: the image has no map "
                        "projection, so its pixels have no known area."
                    )
                    return None, warnings
                accumulator = WaterAccumulator(
                    crs=base.crs,
                    transform=base.transform,
                    width=base.width,
                    height=base.height,
                    paired=paired,
                )
                filtered = [filtered_db(band) for band in bands]
                accumulator.add(
                    first=filtered[0] if paired else None, second=filtered[-1]
                )
                area_grid = geometry.Grid.of(base)
        except AppError as exc:
            warnings.append(
                "No radar water map was made: the radar image could not be read "
                f"({exc.message})."
            )
            return None, warnings

        later = dates[-1]
        earlier = dates[0] if paired else None
        result, why = accumulator.result(
            second_scene_id=later.selected_scene_id,
            second_acquired_at=_selected_acquisition(execution, later),
            window_label=later.label,
            first_scene_id=earlier.selected_scene_id if earlier else None,
            first_acquired_at=(
                _selected_acquisition(execution, earlier) if earlier else None
            ),
        )
        if result is None:
            return None, warnings + why
        grids.append(
            geometry.grid_state(
                analysis="flood_mapping",
                scene_id=later.selected_scene_id,
                grid=area_grid,
                notes=(
                    ["Both dates are the same pixels on one grid; nothing was resampled."]
                    if paired
                    else []
                ),
            )
        )
        return result, warnings

    async def analyze(self, request: AnalysisRequest) -> AnalysisResult:
        """Interpret ``request.execution``; the task comes from its intent.

        An identical request already measured in this process is answered from
        the cache - the same scenes give the same numbers - and the reader is
        told so in the progress it is shown.
        """

        if self._cache is None:
            return await self._analyze(request)
        key = self._cache.key(request)
        kept = self._cache.get(key)
        if kept is not None:
            logger.info("Analysis answered from the cache")
            report_progress(
                "measurement", "Using the measurement already made for these same scenes"
            )
            return kept
        result = await self._analyze(request)
        self._cache.put(key, result)
        return result

    async def _analyze(self, request: AnalysisRequest) -> AnalysisResult:

        # Stage 1 of the scientific pipeline, before the first read: a request
        # that cannot be measured is refused here, with a specific code, rather
        # than discovered after a catalog fetch and a remote open. The reader is
        # consulted only when something will be read: an interpretation with no
        # quantitative operation never touched it, and still does not.
        validate_execution_analysis(
            request,
            limits=self._declared_read_limits() if requested_operations(request) else None,
        )

        execution = request.execution
        task = execution.plan.intent.task
        refs = [_window_ref(window) for window in execution.windows]
        warnings = _collect_warnings(execution)

        if task == _IMPLEMENTED_TASK:
            status = "ok"
            answer = _visualize_answer(execution, refs)
        else:
            status = "not_implemented"
            answer = _not_implemented_answer(task, len(refs))

        measurements: list[Measurement] = []
        ndwi_overlay: NdwiOverlay | None = None
        spatial_measurement: SpatialMeasurement | None = None
        # What was ASKED FOR, and what came of it. `status` answers a different
        # question - whether the task has an engine - so on its own it reported
        # "ok" for a request whose analysis produced nothing at all.
        outcomes: list[AnalysisOutcome] = []
        # Multi-index runs share their band reads; NDWI keeps its own path
        # because it alone also produces the overlay and threshold statistic.
        pixel_quality: list[PixelQuality] = []
        radiometry: list[RadiometricState] = []
        grids: list[GridState] = []
        if request.indices:
            (
                index_measurements,
                index_warnings,
                index_qualities,
                index_absent,
            ) = await self._index_measurements(
                execution, tuple(request.indices), radiometry, grids
            )
            pixel_quality.extend(index_qualities)
            warnings.extend(index_warnings)
            measurements.extend(index_measurements)
            # Each index is judged on its own: a missing SWIR band costs NDBI
            # and leaves a perfectly good NDVI standing.
            names = {m.name for m in index_measurements}
            outcomes.extend(
                _outcome(
                    key, produced=f"{key}_mean" in names, reason=index_absent.get(key)
                )
                for key in request.indices
            )

        if request.include_ndwi:
            (
                ndwi_measurements,
                ndwi_warnings,
                ndwi_overlay,
                spatial_measurement,
                ndwi_quality,
            ) = await self._ndwi_measurements(
                execution, radiometry, grids, with_overlay=request.include_ndwi_overlay
            )
            # ``indices=["ndwi"]`` and ``include_ndwi`` assess the same grid.
            if ndwi_quality is not None and not any(
                q.index == ndwi_quality.index and q.scene_id == ndwi_quality.scene_id
                for q in pixel_quality
            ):
                pixel_quality.append(ndwi_quality)
            warnings.extend(ndwi_warnings)
            # Pixel counts alone are not an NDWI: a grid masked to the last
            # pixel produced counts and no statistic, exactly as for any index.
            ndwi_produced = any(m.name == "ndwi_mean" for m in ndwi_measurements)
            outcomes.append(
                _outcome(
                    "ndwi",
                    produced=ndwi_produced,
                    # A path that gave up said why last; a masked grid says it
                    # in its quality notes.
                    reason=(
                        _quality_cause("NDWI", ndwi_quality)
                        if ndwi_quality is not None
                        else (ndwi_warnings[-1] if ndwi_warnings else None)
                    ),
                )
            )
            # Names are unique per index, so a combined request reports both
            # rather than one replacing the other.
            existing = {m.name for m in measurements}
            measurements.extend(
                m for m in ndwi_measurements if m.name not in existing
            )
            if ndwi_measurements:
                answer = (
                    f"{answer} NDWI index statistics were computed for one "
                    "Sentinel-2 scene at native 10 m resolution."
                )

        sar_backscatter: SarBackscatterResult | None = None
        if request.include_sar_backscatter:
            sar_backscatter, sar_warnings = await self._sar_backscatter(
                execution, radiometry, grids
            )
            warnings.extend(sar_warnings)
            outcomes.append(
                _outcome(
                    "sar_backscatter",
                    # A result with no valid positive sample measured nothing,
                    # whatever object came back.
                    produced=sar_backscatter is not None
                    and any(
                        p.valid_pixel_count for p in sar_backscatter.polarizations
                    ),
                    # No result: the path said why last. A result with no
                    # sample: its engine said why first.
                    reason=(
                        (sar_warnings[-1] if sar_warnings else None)
                        if sar_backscatter is None
                        else next(iter(sar_backscatter.warnings), None)
                    ),
                )
            )
            if sar_backscatter is not None:
                existing = {m.name for m in measurements}
                measurements.extend(
                    m for m in sar_backscatter.measurements if m.name not in existing
                )
                if any(p.valid_pixel_count for p in sar_backscatter.polarizations):
                    answer = (
                        f"{answer} Sentinel-1 RTC gamma naught backscatter "
                        "statistics were computed in decibels for one SAR scene at "
                        "native resolution."
                    )
                else:
                    answer = (
                        f"{answer} No valid positive SAR samples were available, "
                        "so no backscatter statistics in decibels were computed."
                    )

        flood: FloodMapResult | None = None
        if request.include_flood_mapping:
            flood, flood_warnings = await self._flood_mapping(
                execution, radiometry, grids
            )
            warnings.extend(flood_warnings)
            outcomes.append(
                _outcome(
                    "flood_mapping",
                    produced=flood is not None,
                    reason=(flood_warnings[-1] if flood is None and flood_warnings else None),
                )
            )
            if flood is not None:
                existing = {m.name for m in measurements}
                measurements.extend(
                    m for m in flood.measurements if m.name not in existing
                )
                answer = (
                    f"{answer} A radar flood map was made from two Sentinel-1 dates."
                    if flood.mode == "pair"
                    else f"{answer} Radar water extent was measured on one Sentinel-1 date."
                )

        temporal_comparison: TemporalIndexComparison | None = None
        if request.include_temporal_ndwi:
            temporal_index = resolve_index(request.temporal_index)
            temporal_comparison, temporal_warnings = await self._temporal_ndwi(
                execution, temporal_index
            )
            warnings.extend(temporal_warnings)
            outcomes.append(
                _outcome(
                    f"temporal_{temporal_index.key}",
                    produced=temporal_comparison is not None,
                    # Every path that returns no comparison says why last.
                    reason=temporal_warnings[-1] if temporal_warnings else None,
                )
            )
            if temporal_comparison is not None:
                if task == "change_detection":
                    status = "ok"
                    answer = (
                        f"Temporal {temporal_index.label} comparison completed."
                        if temporal_comparison.change is not None
                        else f"Temporal {temporal_index.label} aggregate comparison "
                        "completed; a paired-pixel change map is unavailable."
                    )
                answer = (
                    f"{answer} Temporal {temporal_index.label} statistics were computed for two "
                    "Sentinel-2 observations, each indexed independently at "
                    "native 10 m resolution."
                )

        logger.info(
            "Analysed execution (task=%s, status=%s, windows=%d, warnings=%d, "
            "measurements=%d, temporal=%s)",
            task,
            status,
            len(refs),
            len(warnings),
            len(measurements),
            temporal_comparison is not None,
        )

        return AnalysisResult(
            status=status,
            task=task,
            answer=answer,
            windows_considered=refs,
            warnings=warnings,
            measurements=measurements,
            analysis_outcomes=_merge_outcomes(outcomes),
            ndwi_overlay=ndwi_overlay,
            spatial_measurement=spatial_measurement,
            temporal_comparison=temporal_comparison,
            pixel_quality=pixel_quality,
            radiometry=radiometry,
            grids=grids,
            sar_backscatter=sar_backscatter,
            flood=flood,
        )
