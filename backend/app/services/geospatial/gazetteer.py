"""Stored place answers, so chosen places never wait on a public geocoder.

The public OpenStreetMap geocoder limits requests per IP address, and a cloud
host's address is shared with strangers: it has refused this server for long
stretches (HTTP 429, and 629 "bandwidth limit exceeded") while the same request
from another network succeeded. A deployment whose example questions must
always work can list their places in a file, named by
``SATQUERY_GEOCODER_STORED_PLACES_FILE``.

The file holds the geocoder's OWN answers, recorded from it and copied
unchanged - the display name, centre, bounding box and OpenStreetMap
classification a live lookup returns - with where and when they were recorded.
This code names no place and invents no coordinate: with no file configured
there are no stored places, and a name not in the file is looked up live as
before. An answer from the file says so in its ``source`` ("gazetteer").

A file that cannot be read or does not validate is ignored with a warning:
a deployment without its stored places still answers, live.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, ValidationError

from app.core.logging import get_logger
from app.services.geospatial.nominatim import NominatimPlace, _normalise

logger = get_logger("geospatial.gazetteer")


class StoredPlaces(BaseModel):
    """The file's shape."""

    recorded_from: str
    recorded_on: str
    note: str | None = None
    places: dict[str, NominatimPlace]


@lru_cache(maxsize=4)
def _load(path: str) -> dict[str, NominatimPlace]:
    if not path:
        return {}
    try:
        stored = StoredPlaces.model_validate(json.loads(Path(path).read_text("utf-8")))
    except (OSError, ValueError, ValidationError) as exc:
        logger.warning("Stored places file %s ignored: %s", path, type(exc).__name__)
        return {}
    logger.info(
        "Loaded %d stored place(s) recorded from %s on %s",
        len(stored.places),
        stored.recorded_from,
        stored.recorded_on,
    )
    return {_normalise(name): place for name, place in stored.places.items()}


def stored_place(query: str, path: str) -> NominatimPlace | None:
    """The stored answer for exactly this place name (any case or spacing)."""

    place = _load(path).get(_normalise(query))
    return place.model_copy(deep=True) if place is not None else None


def reset_stored_places() -> None:
    """Forget loaded files (tests)."""

    _load.cache_clear()
