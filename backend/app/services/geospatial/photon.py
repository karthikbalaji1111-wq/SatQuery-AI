"""The backup geocoder: Photon, a search over the same OpenStreetMap data.

Used only when the public Nominatim instance is refusing this server (see
``nominatim.py`` for why that happens to a shared cloud address). Photon is a
separate service run by Komoot on the same OpenStreetMap database, so where
it returns an outline it is the SAME outline Nominatim returns - the same way
or relation, with the same extent.

What it can and cannot answer here:

* only a candidate with a real extent (a way or relation) is used. Photon
  gives a bare point for a node, with no box at all, and this module does not
  draw one: a point is not an area to measure, and inventing a box would be
  inventing a location. A query whose candidates are all points is reported as
  unavailable, exactly as the primary geocoder's failure was;
* the first such candidate is taken when it is Photon's own first answer;
  a later one only when it carries the name that was asked for, so a search
  for one place never quietly lands on another;
* one request per lookup, no retries, and successful answers are kept for a
  day, so the backup is asked as little as possible.
"""

from __future__ import annotations

import time
from collections import OrderedDict
from typing import Any

import httpx

from app.core.config import Settings
from app.core.errors import GeocodingUnavailableError
from app.core.logging import get_logger
from app.services.geospatial.nominatim import (
    NominatimPlace,
    _names_the_query,
    _normalise,
    _optional_text,
)
from app.services.geospatial.schemas import BoundingBox, Coordinate

logger = get_logger("geospatial.photon")

_OSM_TYPES = {"N": "node", "W": "way", "R": "relation"}
_CANDIDATES = 5
_CACHE_TTL_SECONDS = 86_400.0
_CACHE_ENTRIES = 256
_CACHE: OrderedDict[str, tuple[float, NominatimPlace]] = OrderedDict()


def reset_backup_state() -> None:
    """Forget cached answers (tests)."""

    _CACHE.clear()


def _display_name(props: dict[str, Any]) -> str:
    """The name and where it is: name, district, city, county, state, country."""

    parts: list[str] = []
    for field in ("name", "district", "city", "county", "state", "country"):
        value = props.get(field)
        if isinstance(value, str) and value.strip() and value.strip() not in parts:
            parts.append(value.strip())
    return ", ".join(parts)


def _parse(feature: object) -> NominatimPlace | None:
    """A candidate with a real extent, or None for a point or a malformed one."""

    if not isinstance(feature, dict):
        return None
    props = feature.get("properties")
    geometry = feature.get("geometry")
    if not isinstance(props, dict) or not isinstance(geometry, dict):
        return None
    extent = props.get("extent")
    if not isinstance(extent, list) or len(extent) != 4:
        return None
    try:
        # Photon's extent is [west, north, east, south].
        west, north, east, south = (float(v) for v in extent)
        lon, lat = (float(v) for v in geometry["coordinates"][:2])
        bbox = BoundingBox(west=west, south=south, east=east, north=north)
        center = Coordinate(lat=lat, lon=lon)
    except (KeyError, TypeError, ValueError):
        return None
    osm_type = _OSM_TYPES.get(str(props.get("osm_type")))
    if osm_type not in {"way", "relation"}:
        return None
    return NominatimPlace(
        display_name=_display_name(props),
        center=center,
        bbox=bbox,
        place_class=_optional_text(props.get("osm_key")),
        place_type=_optional_text(props.get("osm_value")),
        osm_type=osm_type,
        name=_optional_text(props.get("name")),
    )


def _choose(query: str, features: list[object]) -> NominatimPlace | None:
    for position, feature in enumerate(features[:_CANDIDATES]):
        place = _parse(feature)
        if place is None:
            continue
        if position == 0 or _names_the_query(query, place):
            return place
    return None


async def backup_geocode(
    query: str,
    *,
    settings: Settings,
    transport: httpx.AsyncBaseTransport | None = None,
) -> NominatimPlace:
    """Resolve ``query`` with the backup geocoder, or raise unavailable."""

    key = f"{settings.geocoder_backup_url}|{_normalise(query)}"
    entry = _CACHE.get(key)
    if entry is not None and time.monotonic() - entry[0] <= _CACHE_TTL_SECONDS:
        _CACHE.move_to_end(key)
        return entry[1].model_copy(deep=True)

    try:
        async with httpx.AsyncClient(
            base_url=settings.geocoder_backup_url,
            timeout=settings.http_timeout_seconds,
            headers={"User-Agent": settings.nominatim_user_agent},
            transport=transport,
        ) as client:
            response = await client.get("/api/", params={"q": query, "limit": _CANDIDATES})
        payload = response.json() if response.status_code == httpx.codes.OK else None
    except (httpx.HTTPError, ValueError) as exc:
        logger.warning("Backup geocoder failed for %r: %s", query, type(exc).__name__)
        payload = None
    else:
        if payload is None:
            logger.warning(
                "Backup geocoder responded with HTTP %s for %r", response.status_code, query
            )

    features = payload.get("features") if isinstance(payload, dict) else None
    place = _choose(query, features) if isinstance(features, list) else None
    if place is None:
        raise GeocodingUnavailableError(
            "Location lookup is temporarily unavailable: the OpenStreetMap geocoder "
            "is refusing this server and the backup could not outline this place. "
            "Nothing was searched."
        )

    _CACHE[key] = (time.monotonic(), place.model_copy(deep=True))
    _CACHE.move_to_end(key)
    while len(_CACHE) > _CACHE_ENTRIES:
        _CACHE.popitem(last=False)
    logger.info("Backup geocoder resolved %r -> %s", query, place.display_name)
    return place
