"""Query execution orchestration.

A thin composition layer over services that already exist:

    SatQueryIntent
      -> QueryService.build_plan()      (existing grounding, unchanged)
      -> SatelliteService.search()      (existing STAC discovery, single entry point)
      -> deterministic scene selection  (per-modality, pure)
      -> ImageryService.retrieve()      (existing bounded imagery, optional)

Every requested modality is executed independently against every expanded
temporal window. Optical windows retrieve the ``visual`` asset; SAR windows
retrieve the ``vv`` asset (display-normalized to grayscale by the raster
layer). This module owns *composition only*: it performs no HTTP, no STAC, no
raster I/O and no language-model calls, and must not import provider SDKs or the
low-level transport/raster helpers - only the public service entry points.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import date

from fastapi.concurrency import run_in_threadpool

from app.core.config import Settings, get_settings
from app.core.errors import AppError
from app.core.logging import get_logger
from app.core.observability import report_progress
from app.services.base import DomainService
from app.services.geospatial.schemas import BoundingBox
from app.services.query.schemas import (
    ExecutedWindow,
    Modality,
    QueryExecutionRequest,
    QueryExecutionResult,
    ResolvedQueryPlan,
    TimeRange,
    expand_windows,
)
from app.services.query.service import QueryService
from app.services.satellite import (
    ImageryRequest,
    ImageryService,
    SatelliteService,
    Scene,
    SceneSearchRequest,
)
from app.services.satellite.radiometry import offset_free_by_metadata
from app.services.satellite.scene_validation import aoi_coverage_fraction
from app.services.satellite.schemas import DEFAULT_IMAGERY_ASSET

logger = get_logger("query.execution")

_OPTICAL: Modality = "sentinel-2-optical"
_SAR: Modality = "sentinel-1-sar"


_SOURCE_NAME = {True: "Sentinel-2", False: "Sentinel-1 radar"}


def _period(time_range: TimeRange) -> str:
    """"1 Jan 2025 to 31 Jan 2025", or one date when the window is one day."""

    def day(value: date) -> str:
        return f"{value.day} {value:%b %Y}"

    start, end = time_range.start_date, time_range.end_date
    return day(start) if start == end else f"{day(start)} to {day(end)}"


def _collection_for(modality: Modality, settings: Settings) -> str | None:
    """STAC collection override for a modality, for ``SatelliteService.search``.

    ``None`` means "use SatelliteService's configured default" (the Sentinel-2
    collection). Sentinel-1 targets the configured S1 collection. Deliberately
    tiny - not a registry.
    """

    return settings.stac_s1_collection if modality == _SAR else None


#: The window expansion now lives on the contract, so the integrity validator
#: can check a client-supplied result against the same rule this service used
#: to produce one. Kept as a module-level name because it is this module's
#: vocabulary and several tests address it here.
_expand_windows = expand_windows


def _select_scene(scenes: list[Scene]) -> Scene | None:
    """Deterministically pick one optical scene from a discovery result.

    Ordering: scenes whose search metadata already establishes offset-free
    values first (``radiometry.offset_free_by_metadata``), then
    ``cloud_cover`` ascending, then ``datetime`` ascending, then ``id``
    lexicographically ascending. A ``None`` ``cloud_cover`` sorts after any
    numeric value; a ``None`` ``datetime`` sorts after any string. An empty
    list yields ``None`` and is not treated as a failure.

    The radiometric preference only REORDERS: no scene is dropped, and when no
    candidate is established offset-free the order is the cloud order alone.
    Without it the least-cloudy scene was chosen even where radiometric
    validation would then refuse it and a usable scene of the same month was
    available, so the user got "not computed" instead of a measurement.
    """

    if not scenes:
        return None

    def sort_key(
        scene: Scene,
    ) -> tuple[int, tuple[int, float], tuple[int, str], str]:
        verifiable = offset_free_by_metadata(
            scene.processing_baseline, scene.boa_offset_flag
        )
        radiometry_key = 0 if verifiable else 1
        cloud = scene.cloud_cover
        cloud_key = (1, 0.0) if cloud is None else (0, float(cloud))
        moment = scene.datetime
        datetime_key = (1, "") if moment is None else (0, moment)
        return (radiometry_key, cloud_key, datetime_key, scene.id)

    return min(scenes, key=sort_key)


def _select_scene_sar(scenes: list[Scene], aoi: BoundingBox | None = None) -> Scene | None:
    """Deterministically pick one Sentinel-1 (SAR) scene.

    Ordering: the share of the area the scene's footprint covers, largest
    first (to the nearest 1%); then ``datetime`` ascending; then ``id``
    lexicographically ascending. A scene whose footprint is unknown sorts after
    every scene whose coverage is known, and a ``None`` ``datetime`` after any
    string. Cloud cover is not a SAR concept and is never consulted.

    Coverage comes first because a Sentinel-1 pass is cut into frames: the
    earliest frame of a day can cover a small corner of the area while the next
    frame of the same pass covers most of it. An empty list yields ``None``.
    """

    if not scenes:
        return None

    def sort_key(scene: Scene) -> tuple[tuple[int, float], tuple[int, str], str]:
        share = (
            aoi_coverage_fraction(scene.geometry, aoi)
            if aoi is not None and scene.geometry
            else None
        )
        coverage_key = (1, 0.0) if share is None else (0, -round(share, 2))
        moment = scene.datetime
        datetime_key = (1, "") if moment is None else (0, moment)
        return (coverage_key, datetime_key, scene.id)

    return min(scenes, key=sort_key)


class QueryExecutionService(DomainService):
    """Composes existing grounding, discovery, selection and bounded imagery.

    The generic :meth:`run` hook stays unimplemented; :meth:`execute` is the
    typed entry point. Collaborators are injected (defaulting to the real
    services) so tests can substitute fakes. Every requested modality is
    executed independently per temporal window; this service adds no capability
    of its own beyond temporal-window expansion and deterministic per-modality
    scene selection.
    """

    name = "query.execution"

    def __init__(
        self,
        *,
        query_service: QueryService | None = None,
        satellite_service: SatelliteService | None = None,
        imagery_service: ImageryService | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._query = query_service or QueryService()
        self._satellite = satellite_service or SatelliteService()
        self._imagery = imagery_service or ImageryService()
        self._settings = settings or get_settings()

    def describe(self) -> str:
        return (
            "End-to-end execution of a SatQueryIntent: location grounding, "
            "Sentinel-1 and Sentinel-2 discovery, deterministic per-modality "
            "scene selection, and optional bounded Sentinel-2 imagery retrieval."
        )

    async def execute(
        self,
        request: QueryExecutionRequest,
        *,
        before_discovery: Callable[[ResolvedQueryPlan], None] | None = None,
    ) -> QueryExecutionResult:
        """Ground, then discover + select per (modality, temporal window).

        Geospatial and STAC failures propagate unchanged. A bounded-imagery
        failure is confined to its window via ``imagery_error`` and never aborts
        the whole execution.

        ``before_discovery`` runs on the grounded plan before the first catalog
        search, and whatever it raises propagates: it lets a caller that already
        knows what it will analyse refuse an area without paying for discovery.
        This service does not know what that check is - the query layer stays
        free of any analysis import.
        """

        intent = request.intent
        report_progress("location", f"Finding {intent.location_query}")
        plan = await self._query.build_plan(intent)
        box = plan.bbox
        report_progress(
            "location",
            f"Located {plan.matched_name or intent.location_query}",
            bbox=(box.west, box.south, box.east, box.north),
        )
        if before_discovery is not None:
            before_discovery(plan)

        executed_modalities: list[Modality] = list(intent.modalities)
        windows: list[ExecutedWindow] = []
        catalog: str | None = None
        first_failure: AppError | None = None

        for modality in executed_modalities:
            is_optical = modality == _OPTICAL
            collection = _collection_for(modality, self._settings)
            select = _select_scene if is_optical else _select_scene_sar

            for label, time_range in _expand_windows(intent):
                period = _period(time_range)
                report_progress(
                    "scenes", f"Searching {_SOURCE_NAME[is_optical]} scenes, {period}"
                )
                try:
                    search_response = await self._satellite.search(
                        SceneSearchRequest(
                            bbox=plan.bbox,
                            start_date=time_range.start_date,
                            end_date=time_range.end_date,
                            collection=collection,
                            max_cloud_cover=(
                                request.max_cloud_cover if is_optical else None
                            ),
                            limit=request.limit,
                        )
                    )
                except AppError as exc:
                    # One window's catalog failure used to abort the whole
                    # execution, discarding every window that had already
                    # succeeded - a request for three months lost two good
                    # months because the third could not be reached. The
                    # failure is recorded against the window it belongs to and
                    # the rest of the run continues.
                    first_failure = first_failure or exc
                    logger.info(
                        "Discovery failed for %s window %s [%s]: %s",
                        modality,
                        label,
                        exc.code,
                        exc.message,
                    )
                    windows.append(
                        ExecutedWindow(
                            modality=modality,
                            label=label,
                            time_range=time_range,
                            scene_count=0,
                            scenes=[],
                            selected_scene_id=None,
                            error=exc.message,
                        )
                    )
                    continue

                # The FIRST catalog to answer, not the last: the top-level
                # field is deterministic, and per-window provenance below is
                # what actually describes each observation.
                catalog = catalog or search_response.catalog
                selected = (
                    select(search_response.scenes)
                    if is_optical
                    else _select_scene_sar(search_response.scenes, plan.bbox)
                )
                found = len(search_response.scenes)
                report_progress(
                    "scenes",
                    f"{found} {_SOURCE_NAME[is_optical]} "
                    f"{'scene' if found == 1 else 'scenes'} found, {period}",
                )

                imagery = None
                imagery_error = None
                if request.include_imagery and selected is not None:
                    report_progress("scenes", "Fetching the scene preview")
                    asset = (
                        DEFAULT_IMAGERY_ASSET
                        if is_optical
                        else request.sar_polarization
                    )
                    try:
                        imagery = await run_in_threadpool(
                            self._imagery.retrieve,
                            ImageryRequest(
                                scene_id=selected.id,
                                bbox=plan.bbox,
                                asset=asset,
                                collection=collection,
                            ),
                        )
                    except AppError as exc:
                        imagery_error = exc.message
                        logger.info(
                            "Imagery retrieval failed for %s window %s [%s]: %s",
                            modality,
                            label,
                            exc.code,
                            exc.message,
                        )

                windows.append(
                    ExecutedWindow(
                        modality=modality,
                        label=label,
                        time_range=time_range,
                        scene_count=search_response.scene_count,
                        scenes=search_response.scenes,
                        selected_scene_id=(
                            selected.id if selected is not None else None
                        ),
                        imagery=imagery,
                        imagery_error=imagery_error,
                        # Provenance travels with the observation, so a mixed
                        # run stays attributable window by window.
                        catalog=search_response.catalog,
                        # And the scope of the choice travels with it too.
                        scenes_matched=search_response.scenes_matched,
                    )
                )

        if first_failure is not None and all(w.error is not None for w in windows):
            # NOTHING survived. Reporting a 200 carrying only failures would
            # dress a total outage as a result; the original error propagates
            # exactly as it did before partial results existed.
            raise first_failure

        result = QueryExecutionResult(
            plan=plan,
            executed_modalities=executed_modalities,
            skipped_modalities=[],
            windows=windows,
            catalog=catalog or self._settings.stac_base_url,
        )
        logger.info(
            "Executed query for %r: %d window(s) across modalities %s (status=%s)",
            intent.location_query,
            len(windows),
            executed_modalities,
            result.status,
        )
        return result
