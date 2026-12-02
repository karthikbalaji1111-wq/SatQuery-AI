"""Geospatial grounding service.

A place name is resolved in this order:

1. the places the deployment stored (``gazetteer.py``) - the geocoder's own
   recorded answers, so the example questions never wait on a public service;
2. the OpenStreetMap Nominatim geocoder (``nominatim.py``);
3. when Nominatim is refusing this server, the Photon backup over the same
   OpenStreetMap data (``photon.py``).

After Nominatim refuses, the backup is asked FIRST for a few minutes: asking a
service that has just refused this address only adds seconds of retries to
every question and spends a shared budget for nothing. A place that is simply
not found is reported as not found - the backup is for outages, not for second
opinions. Every answer records which of the three gave it.
"""

from __future__ import annotations

import time

import httpx

from app.core.config import Settings, get_settings
from app.core.errors import GeocodingUnavailableError, InvalidInputError
from app.core.logging import get_logger
from app.services.base import DomainService
from app.services.geospatial.gazetteer import stored_place
from app.services.geospatial.nominatim import NominatimPlace, geocode
from app.services.geospatial.photon import backup_geocode
from app.services.geospatial.schemas import PlaceSource, ResolveRequest, ResolveResponse

logger = get_logger("geospatial")

#: Until when (monotonic seconds) the backup is asked before Nominatim.
_PRIMARY_REFUSING_UNTIL: float | None = None


def reset_fallback_state() -> None:
    """Forget a recorded Nominatim refusal (tests)."""

    global _PRIMARY_REFUSING_UNTIL
    _PRIMARY_REFUSING_UNTIL = None


def _primary_refusing() -> bool:
    return _PRIMARY_REFUSING_UNTIL is not None and time.monotonic() < _PRIMARY_REFUSING_UNTIL


class GeospatialService(DomainService):
    """Geocoding, area-of-interest handling, and spatial grounding.

    The generic :meth:`run` hook stays unimplemented; :meth:`resolve` is the
    typed entry point for this phase.
    """

    name = "geospatial"

    def __init__(
        self,
        settings: Settings | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._transport = transport

    def describe(self) -> str:
        return "Geocoding, area-of-interest handling, and spatial grounding."

    async def resolve(self, request: ResolveRequest) -> ResolveResponse:
        """Resolve a place name or bounding box into a validated representation."""

        if request.bbox is not None:
            return ResolveResponse(
                query_type="bbox",
                display_name=None,
                center=request.bbox.center,
                bbox=request.bbox,
                source="input",
            )

        if request.place is None:  # defensive; ResolveRequest guarantees one input
            raise InvalidInputError("provide exactly one of 'place' or 'bbox'")

        place, source = await self._lookup(request.place)
        logger.info("Resolved place %r -> %s (%s)", request.place, place.display_name, source)
        return ResolveResponse(
            query_type="place",
            display_name=place.display_name,
            place_class=place.place_class,
            place_type=place.place_type,
            osm_type=place.osm_type,
            point_like=place.point_like,
            center=place.center,
            bbox=place.bbox,
            source=source,
        )

    async def _lookup(self, query: str) -> tuple[NominatimPlace, PlaceSource]:
        global _PRIMARY_REFUSING_UNTIL

        stored = stored_place(query, self._settings.geocoder_stored_places_file)
        if stored is not None:
            return stored, "gazetteer"

        backup = bool(self._settings.geocoder_backup_url)
        if backup and _primary_refusing():
            try:
                return await self._backup(query), "photon"
            except GeocodingUnavailableError:
                pass  # the primary may have recovered; ask it as usual

        try:
            return await self._primary(query), "nominatim"
        except GeocodingUnavailableError as refused:
            if not backup:
                raise
            _PRIMARY_REFUSING_UNTIL = (
                time.monotonic() + self._settings.geocoder_backup_first_seconds
            )
            logger.warning("Nominatim unavailable for %r; asking the backup geocoder", query)
            try:
                return await self._backup(query), "photon"
            except GeocodingUnavailableError:
                # The primary's own error is the one to report: it carries
                # any Retry-After the service gave.
                raise refused from None

    async def _primary(self, query: str) -> NominatimPlace:
        return await geocode(query, settings=self._settings, transport=self._transport)

    async def _backup(self, query: str) -> NominatimPlace:
        return await backup_geocode(query, settings=self._settings, transport=self._transport)
