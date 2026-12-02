"""Sentinel-2 scene-discovery service.

place name -> geospatial resolve -> validated bbox -> (this) STAC scene search.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any, Literal

import httpx

from app.core.config import Settings, get_settings
from app.core.errors import UpstreamServiceError
from app.core.logging import get_logger
from app.services.base import DomainService
from app.services.geospatial.schemas import BoundingBox
from app.services.satellite.cache import ModelCache
from app.services.satellite.rtc import RTC_COLLECTION, catalog_for
from app.services.satellite.schemas import (
    QueryEcho,
    Scene,
    SceneAsset,
    SceneSearchRequest,
    SceneSearchResponse,
)
from app.services.satellite.stac import search_page

logger = get_logger("satellite")

#: How long after a period ends before its catalog answer is treated as final.
#: Scenes are published days after they are taken (radar terrain correction
#: can lag a week), so only a period this far in the past is kept.
SETTLED_AFTER = timedelta(days=14)

# Curated, discovery-stage assets. Band rasters (B01..B12) are deliberately
# excluded - this phase never downloads or references pixel data.
_USEFUL_ASSET_KEYS = (
    "thumbnail",
    "overview",
    "visual",
    "granule_metadata",
    "tileinfo_metadata",
    "vv",
    "vh",
    "hh",
    "hv",
)
_THUMBNAIL_KEYS = ("thumbnail", "overview", "rendered_preview", "preview")


def _str_or_none(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def _str_list_or_none(value: object) -> list[str] | None:
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return value or None
    return None


def _normalize_bbox(raw: object) -> BoundingBox | None:
    if not isinstance(raw, (list, tuple)) or len(raw) < 4:
        return None
    try:
        west, south, east, north = (float(raw[i]) for i in range(4))
        return BoundingBox(west=west, south=south, east=east, north=north)
    except (TypeError, ValueError):
        return None


def _pick_thumbnail(assets: dict[str, Any]) -> str | None:
    for key in _THUMBNAIL_KEYS:
        entry = assets.get(key)
        if isinstance(entry, dict):
            href = _str_or_none(entry.get("href"))
            if href:
                return href
    return None


def _minimal_assets(assets: dict[str, Any]) -> list[SceneAsset]:
    result: list[SceneAsset] = []
    for key in _USEFUL_ASSET_KEYS:
        entry = assets.get(key)
        if not isinstance(entry, dict):
            continue
        href = _str_or_none(entry.get("href"))
        if not href:
            continue
        result.append(
            SceneAsset(
                key=key,
                href=href,
                type=_str_or_none(entry.get("type")),
                title=_str_or_none(entry.get("title")),
                roles=_str_list_or_none(entry.get("roles")),
            )
        )
    return result


def _processing_level(props: dict[str, Any], collection: str | None) -> str | None:
    level = _str_or_none(props.get("processing:level"))
    if level:
        return level
    if collection == RTC_COLLECTION:
        return "RTC (provider terrain-corrected gamma naught)"
    if collection == "sentinel-1-grd":
        return "GRD (uncalibrated radar geometry)"
    if collection == "sentinel-2-l2a":
        return "L2A"
    if collection == "sentinel-2-l1c":
        return "L1C"
    return None


def _boa_offset_flag(
    props: dict,
) -> Literal["true", "false", "absent", "unparseable"] | None:
    """The published offset flag, read exactly as scene validation reads it.

    ``None`` for an item with no processing baseline (Sentinel-1, or a catalog
    that does not publish one): the flag means nothing without it.
    """

    if "s2:processing_baseline" not in props:
        return None
    if "earthsearch:boa_offset_applied" not in props:
        return "absent"
    flag = props["earthsearch:boa_offset_applied"]
    return "true" if flag is True else "false" if flag is False else "unparseable"


def _normalize_scene(feature: object) -> Scene:
    if not isinstance(feature, dict):
        raise UpstreamServiceError("The satellite catalog returned a malformed scene.")

    scene_id = feature.get("id")
    if not isinstance(scene_id, str) or not scene_id:
        raise UpstreamServiceError(
            "The satellite catalog returned a scene without an id."
        )

    props = feature.get("properties")
    if not isinstance(props, dict):
        props = {}

    collection = _str_or_none(feature.get("collection"))
    geometry = feature.get("geometry")
    if not isinstance(geometry, dict):
        geometry = None

    cloud = props.get("eo:cloud_cover")
    cloud_cover = float(cloud) if isinstance(cloud, (int, float)) else None

    assets_raw = feature.get("assets")
    thumbnail_url: str | None = None
    assets: list[SceneAsset] = []
    if isinstance(assets_raw, dict):
        thumbnail_url = _pick_thumbnail(assets_raw)
        assets = _minimal_assets(assets_raw)

    return Scene(
        id=scene_id,
        datetime=_str_or_none(props.get("datetime")),
        bbox=_normalize_bbox(feature.get("bbox")),
        geometry=geometry,
        cloud_cover=cloud_cover,
        collection=collection,
        platform=_str_or_none(props.get("platform")),
        processing_level=_processing_level(props, collection),
        thumbnail_url=thumbnail_url,
        assets=assets,
        sar_polarizations=_str_list_or_none(props.get("sar:polarizations")),
        processing_baseline=_str_or_none(props.get("s2:processing_baseline")),
        boa_offset_flag=_boa_offset_flag(props),
        sar_instrument_mode=_str_or_none(props.get("sar:instrument_mode")),
        orbit_state=_str_or_none(props.get("sat:orbit_state")),
    )


class SatelliteService(DomainService):
    """Satellite scene discovery via a STAC API.

    The generic :meth:`run` hook stays unimplemented; :meth:`search` is the
    typed entry point. The collection is chosen by ``SceneSearchRequest``
    (Sentinel-2 by default, Sentinel-1 when overridden) and it also selects the
    catalog: ``sentinel-1-rtc`` is served by the Planetary Computer, everything
    else by the configured Earth Search deployment - see
    :func:`app.services.satellite.rtc.catalog_for`.

    Discovery is metadata only. Bounded SAR *imagery* retrieval lives in
    :class:`~app.services.satellite.imagery.ImageryService` and is available
    for the RTC collection; it is not available for ``sentinel-1-grd``, whose
    measurement assets Earth Search publishes on a requester-pays s3:// bucket.
    """

    name = "satellite"

    def __init__(
        self,
        settings: Settings | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        *,
        cache: ModelCache[SceneSearchResponse] | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._transport = transport
        self._cache = cache

    def describe(self) -> str:
        return (
            "Sentinel-1 SAR and Sentinel-2 optical scene discovery via STAC."
        )

    async def search(self, request: SceneSearchRequest) -> SceneSearchResponse:
        """Discover scenes for a bounding box and date range.

        ``request.collection`` overrides the STAC collection when set (e.g. to
        target Sentinel-1); otherwise the configured Sentinel-2 collection is
        used. The optical ``eo:cloud_cover`` filter is applied only to the
        configured Sentinel-2 collection.
        """

        collection = request.collection or self._settings.stac_collection
        collections = [collection]
        bbox = [
            request.bbox.west,
            request.bbox.south,
            request.bbox.east,
            request.bbox.north,
        ]
        datetime_interval = (
            f"{request.start_date.isoformat()}T00:00:00Z"
            f"/{request.end_date.isoformat()}T23:59:59Z"
        )

        stac_filter: dict[str, Any] | None = None
        if (
            request.max_cloud_cover is not None
            and collection == self._settings.stac_collection
        ):
            # Standard STAC "query" extension - supported by Earth Search.
            # eo:cloud_cover is optical-only; never sent for a non-optical
            # (e.g. Sentinel-1) collection.
            stac_filter = {"eo:cloud_cover": {"lte": request.max_cloud_cover}}

        body: dict[str, Any] = {
            "collections": collections,
            "bbox": bbox,
            "datetime": datetime_interval,
            "limit": request.limit,
        }
        if stac_filter is not None:
            body["query"] = stac_filter

        catalog = catalog_for(collection, self._settings)
        settled = (
            datetime.now(UTC).date() - request.end_date >= SETTLED_AFTER
        )
        key = ModelCache.key(catalog, body) if self._cache is not None and settled else None
        if key is not None and (kept := self._cache.get(key)) is not None:
            logger.info("STAC search (%s, %s) answered from memory", collection, datetime_interval)
            return kept

        page = await search_page(
            settings=self._settings,
            body=body,
            transport=self._transport,
        )

        scenes = [_normalize_scene(feature) for feature in page.features][
            : request.limit
        ]
        logger.info(
            "STAC search (%s, %s) returned %d scene(s)",
            collection,
            datetime_interval,
            len(scenes),
        )

        response = SceneSearchResponse(
            query=QueryEcho(
                collections=collections,
                bbox=bbox,
                datetime=datetime_interval,
                max_cloud_cover=request.max_cloud_cover,
                limit=request.limit,
                filter=stac_filter,
            ),
            scene_count=len(scenes),
            scenes=scenes,
            catalog=catalog,
            # What this page is a page OF. Selection happens over `scenes`, so
            # the two counts together are what makes the scope of a choice
            # readable instead of implied.
            scenes_matched=page.matched,
        )
        if key is not None:
            self._cache.put(key, response)
        return response
