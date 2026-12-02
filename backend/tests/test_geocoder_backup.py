"""Place lookup that survives the public geocoder refusing this server.

Render's shared address has been refused by OpenStreetMap's Nominatim for long
stretches (HTTP 429 and 629) while the same lookup from elsewhere succeeded.
These pin the two things that keep the site answering, without ever inventing
a location:

* places the deployment stored - the geocoder's own recorded answers - are
  answered with no lookup at all;
* when Nominatim refuses, Photon (the same OpenStreetMap data) is asked, and
  only an answer with a real outline is used.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from app.core.config import Settings
from app.core.errors import GeocodingUnavailableError, NotFoundError
from app.services.geospatial import ResolveRequest
from app.services.geospatial.gazetteer import StoredPlaces
from app.services.geospatial.service import GeospatialService

NOMINATIM = "nominatim.example"
PHOTON = "photon.example"
SHIPPED = Path(__file__).resolve().parent.parent / "places" / "stored_places.json"

NOMINATIM_BEACH = {
    "lat": "13.05",
    "lon": "80.28",
    "boundingbox": ["13.039", "13.066", "80.279", "80.289"],
    "display_name": "Marina Beach, Chennai, Tamil Nadu, India",
    "class": "natural",
    "type": "beach",
    "osm_type": "way",
    "name": "Marina Beach",
}


def photon_feature(
    name: str,
    *,
    osm_type: str = "W",
    extent: list[float] | None = None,
    key: str = "natural",
    value: str = "beach",
) -> dict[str, Any]:
    props: dict[str, Any] = {
        "name": name,
        "osm_type": osm_type,
        "osm_key": key,
        "osm_value": value,
        "city": "Chennai",
        "state": "Tamil Nadu",
        "country": "India",
    }
    if extent is not None:
        props["extent"] = extent  # [west, north, east, south]
    return {
        "type": "Feature",
        "geometry": {"type": "Point", "coordinates": [80.2833, 13.0533]},
        "properties": props,
    }


BEACH_OUTLINE = photon_feature("Marina Beach", extent=[80.2797, 13.0661, 80.2899, 13.0391])
BEACH_POINT = photon_feature("Marina Beach", osm_type="N")


class Upstreams:
    """Both geocoders behind one fake transport, with every request recorded."""

    def __init__(
        self,
        *,
        nominatim: int | list[Any] = 629,
        photon: list[dict[str, Any]] | int | None = None,
    ) -> None:
        self.nominatim = nominatim
        self.photon = [BEACH_OUTLINE] if photon is None else photon
        self.asked: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.asked.append(request.url.host)
        if request.url.host == NOMINATIM:
            if isinstance(self.nominatim, int):
                return httpx.Response(self.nominatim)
            return httpx.Response(200, json=self.nominatim)
        if isinstance(self.photon, int):
            return httpx.Response(self.photon)
        return httpx.Response(200, json={"type": "FeatureCollection", "features": self.photon})

    def count(self, host: str) -> int:
        return self.asked.count(host)


def service(upstreams: Upstreams, **settings: Any) -> GeospatialService:
    options: dict[str, Any] = {
        "nominatim_base_url": f"https://{NOMINATIM}",
        "geocoder_backup_url": f"https://{PHOTON}",
        "geocoder_min_interval_seconds": 0,
        "geocoder_backoff_base_seconds": 0,
    }
    options.update(settings)
    return GeospatialService(settings=Settings(**options), transport=httpx.MockTransport(upstreams))


def resolve(geo: GeospatialService, place: str = "Marina Beach, Chennai") -> Any:
    return asyncio.run(geo.resolve(ResolveRequest(place=place)))


# --------------------------------------------------------------------------- #
# The backup
# --------------------------------------------------------------------------- #


def test_a_refusing_geocoder_is_answered_by_the_backup() -> None:
    upstreams = Upstreams()
    answer = resolve(service(upstreams))

    assert answer.source == "photon"
    assert answer.display_name == "Marina Beach, Chennai, Tamil Nadu, India"
    assert answer.bbox.model_dump() == {
        "west": 80.2797,
        "south": 13.0391,
        "east": 80.2899,
        "north": 13.0661,
    }
    assert answer.point_like is False
    assert upstreams.count(PHOTON) == 1


def test_after_a_refusal_the_backup_is_asked_first() -> None:
    upstreams = Upstreams()
    geo = service(upstreams)
    resolve(geo)
    refused = upstreams.count(NOMINATIM)

    resolve(geo, "Elliot's Beach, Chennai")

    assert upstreams.count(NOMINATIM) == refused  # not asked again
    assert upstreams.count(PHOTON) == 2


def test_a_working_geocoder_never_reaches_the_backup() -> None:
    upstreams = Upstreams(nominatim=[NOMINATIM_BEACH])
    answer = resolve(service(upstreams))

    assert answer.source == "nominatim"
    assert upstreams.count(PHOTON) == 0


def test_a_place_that_is_not_found_is_not_asked_of_the_backup() -> None:
    upstreams = Upstreams(nominatim=[])
    with pytest.raises(NotFoundError):
        resolve(service(upstreams))
    assert upstreams.count(PHOTON) == 0


def test_a_point_is_never_turned_into_an_area() -> None:
    # Photon has only a point: no box is drawn, and the primary's own outage
    # is what the user is told.
    upstreams = Upstreams(photon=[BEACH_POINT])
    with pytest.raises(GeocodingUnavailableError) as raised:
        resolve(service(upstreams))
    assert "629" in raised.value.message


def test_the_outline_after_a_point_is_used_only_when_it_is_the_named_place() -> None:
    named = Upstreams(photon=[BEACH_POINT, BEACH_OUTLINE])
    assert resolve(service(named)).bbox.west == 80.2797

    elsewhere = photon_feature("Chennai Port", extent=[80.28, 13.11, 80.30, 13.08])
    other = Upstreams(photon=[BEACH_POINT, elsewhere])
    with pytest.raises(GeocodingUnavailableError):
        resolve(service(other), "Marina Beach")


@pytest.mark.parametrize("photon", [503, []])
def test_a_failing_backup_reports_the_primary_outage(photon: Any) -> None:
    upstreams = Upstreams(photon=photon)
    with pytest.raises(GeocodingUnavailableError):
        resolve(service(upstreams))


def test_the_backup_can_be_turned_off() -> None:
    upstreams = Upstreams()
    with pytest.raises(GeocodingUnavailableError):
        resolve(service(upstreams, geocoder_backup_url=""))
    assert upstreams.count(PHOTON) == 0


def test_a_backup_answer_is_kept() -> None:
    upstreams = Upstreams()
    geo = service(upstreams)
    resolve(geo)
    resolve(geo)
    assert upstreams.count(PHOTON) == 1


# --------------------------------------------------------------------------- #
# Stored places
# --------------------------------------------------------------------------- #


def stored_file(tmp_path: Path, places: dict[str, Any]) -> str:
    path = tmp_path / "places.json"
    path.write_text(
        json.dumps(
            {
                "recorded_from": "https://nominatim.example",
                "recorded_on": "2026-12-02",
                "places": places,
            }
        )
    )
    return str(path)


STORED_BEACH = {
    "display_name": "Marina Beach, recorded",
    "name": "Marina Beach",
    "center": {"lat": 13.05, "lon": 80.28},
    "bbox": {"west": 80.27, "south": 13.03, "east": 80.29, "north": 13.07},
    "place_class": "natural",
    "place_type": "beach",
    "osm_type": "way",
}


def test_a_stored_place_is_answered_without_any_lookup(tmp_path: Path) -> None:
    upstreams = Upstreams()
    geo = service(
        upstreams,
        geocoder_stored_places_file=stored_file(tmp_path, {"Marina Beach, Chennai": STORED_BEACH}),
    )

    answer = resolve(geo, "  marina BEACH,   chennai ")

    assert answer.source == "gazetteer"
    assert answer.display_name == "Marina Beach, recorded"
    assert answer.bbox.west == 80.27
    assert upstreams.asked == []


def test_a_name_not_stored_is_looked_up_live(tmp_path: Path) -> None:
    upstreams = Upstreams(nominatim=[NOMINATIM_BEACH])
    geo = service(
        upstreams,
        geocoder_stored_places_file=stored_file(tmp_path, {"Somewhere Else": STORED_BEACH}),
    )
    assert resolve(geo).source == "nominatim"


@pytest.mark.parametrize("content", ["not json", '{"places": {}}', ""])
def test_an_unreadable_file_is_ignored(tmp_path: Path, content: str) -> None:
    path = tmp_path / "broken.json"
    path.write_text(content)
    upstreams = Upstreams(nominatim=[NOMINATIM_BEACH])
    geo = service(upstreams, geocoder_stored_places_file=str(path))
    assert resolve(geo).source == "nominatim"


def test_the_shipped_file_holds_real_areas_for_the_example_places() -> None:
    stored = StoredPlaces.model_validate(json.loads(SHIPPED.read_text("utf-8")))

    assert stored.recorded_from == "https://nominatim.openstreetmap.org"
    assert len(stored.places) >= 4
    for place in stored.places.values():
        assert not place.point_like
        assert place.bbox.west < place.center.lon < place.bbox.east
        assert place.bbox.south < place.center.lat < place.bbox.north
