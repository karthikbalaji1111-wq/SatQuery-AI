"""The water and flood mapping engine, on synthetic radar images.

Every expected number is exact by construction: land is a constant backscatter
far above any water threshold, water a constant far below it, and each pixel
is 10 m x 10 m (100 m2).
"""

from __future__ import annotations

import base64
import io

import numpy as np
import pytest
from app.services.analysis.flood import (
    BOXCAR,
    STANDARD_THRESHOLD_DB,
    WaterAccumulator,
    choose_threshold,
    filtered_db,
    halo_read,
    otsu_threshold,
)
from app.services.satellite.raster import BandWindow
from PIL import Image
from rasterio.transform import from_origin

LAND = 10 ** (-8 / 10)  # -8 dB in linear power
WATER = 10 ** (-24 / 10)  # -24 dB
NODATA = -32768.0
ORIGIN = (534950.0, 1070280.0)


def band(array: np.ndarray, *, crs: str = "EPSG:32643", origin=ORIGIN) -> BandWindow:
    values = np.asarray(array, dtype="float32")
    valid = np.isfinite(values) & (values != np.float32(NODATA))
    h, w = values.shape
    return BandWindow(
        values=values,
        valid=valid,
        width=w,
        height=h,
        crs=crs,
        transform=from_origin(origin[0], origin[1], 10.0, 10.0),
        resolution=10.0,
        nodata=NODATA,
        window={"col_off": 0, "row_off": 0, "width": w, "height": h},
        source_shape=[h, w],
    )


def scene(rows: int = 60, cols: int = 80, water_cols: int = 0, flood_rows: int = 0) -> np.ndarray:
    """Land, with a permanent water strip on the left and a flooded block on top."""

    out = np.full((rows, cols), LAND, dtype=np.float64)
    out[:, :water_cols] = WATER
    out[:flood_rows, :] = WATER
    return out


def to_db(array: np.ndarray) -> np.ndarray:
    """Unfiltered dB, NaN where invalid: for exact class counts."""

    out = np.full(array.shape, np.nan, dtype=np.float32)
    ok = np.isfinite(array) & (array != NODATA) & (array > 0)
    out[ok] = 10 * np.log10(array[ok])
    return out


def accumulate(
    first: np.ndarray | None,
    second: np.ndarray,
    *,
    tile: int | None = None,
    filtered: bool = False,
):
    """Accumulate the area, in one piece or in tiles read with their halo."""

    h, w = second.shape
    acc = WaterAccumulator(
        crs="EPSG:32643",
        transform=from_origin(*ORIGIN, 10.0, 10.0),
        width=w,
        height=h,
        paired=first is not None,
    )
    size = tile or max(h, w)

    def prepare(image: np.ndarray, r: int, c: int, th: int, tw: int) -> np.ndarray:
        if not filtered:
            return to_db(image[r : r + th, c : c + tw])
        read = halo_read(row_off=r, col_off=c, height=th, width=tw, area_height=h, area_width=w)
        rows = slice(read.row_off, read.row_off + read.height)
        cols = slice(read.col_off, read.col_off + read.width)
        piece = image[rows, cols]
        return filtered_db(band(piece))[read.crop]

    for r in range(0, h, size):
        for c in range(0, w, size):
            th, tw = min(size, h - r), min(size, w - c)
            second_db = prepare(second, r, c, th, tw)
            first_db = None if first is None else prepare(first, r, c, th, tw)
            acc.add(first=first_db, second=second_db, row_off=r, col_off=c)
    return acc


# --------------------------------------------------------------------------- #
# Speckle filter
# --------------------------------------------------------------------------- #


def test_a_uniform_image_filters_to_its_own_decibels() -> None:
    out = filtered_db(band(np.full((7, 7), LAND)))
    assert np.allclose(out, -8.0, atol=1e-4)


def test_the_filter_averages_linear_power_not_decibels() -> None:
    # Two values in one 5 x 5 neighbourhood: the mean of the POWERS, then dB.
    values = np.full((5, 5), 0.01)
    values[0, 0] = 0.03
    out = filtered_db(band(values))
    expected = 10 * np.log10((24 * 0.01 + 0.03) / 25)
    assert out[2, 2] == pytest.approx(expected, abs=1e-4)


def test_an_invalid_pixel_stays_invalid_and_is_not_averaged_in() -> None:
    values = np.full((5, 5), LAND)
    values[2, 2] = NODATA
    values[0, 0] = 0.0  # no decibel value: excluded, never clamped
    out = filtered_db(band(values))
    assert np.isnan(out[2, 2])
    assert np.isnan(out[0, 0])
    assert out[1, 1] == pytest.approx(-8.0, abs=1e-4)


def test_the_filter_is_five_by_five() -> None:
    assert BOXCAR == 5


# --------------------------------------------------------------------------- #
# Threshold
# --------------------------------------------------------------------------- #


def _histogram(values_db: list[float], counts: list[int]) -> np.ndarray:
    from app.services.analysis.flood import N_BINS, _bins

    hist = np.zeros(N_BINS, dtype=np.int64)
    for value, count in zip(values_db, counts, strict=True):
        hist[_bins(np.array([value]))[0]] += count
    return hist


def test_otsu_splits_water_from_land() -> None:
    hist = _histogram([-24.0, -8.0], [300, 700])
    threshold = otsu_threshold(hist)
    assert threshold is not None
    assert -24.0 < threshold <= -8.0
    chosen, method = choose_threshold(hist)
    assert method == "automatic"
    assert -24.0 <= chosen <= -12.0


def test_an_implausible_threshold_falls_back_to_the_standard_one() -> None:
    # Two land-like modes, no water: Otsu splits them near -9 dB.
    hist = _histogram([-10.0, -7.0], [500, 500])
    chosen, method = choose_threshold(hist)
    assert method == "standard"
    assert chosen == STANDARD_THRESHOLD_DB


def test_an_empty_histogram_has_no_otsu_threshold() -> None:
    assert otsu_threshold(_histogram([], [])) is None


# --------------------------------------------------------------------------- #
# Single date: water extent
# --------------------------------------------------------------------------- #


def test_water_extent_counts_the_water_pixels_exactly() -> None:
    image = scene(water_cols=20)  # 60 x 20 water pixels of 100 m2
    result, why = accumulate(None, image).result(
        second_scene_id="S1A_after", second_acquired_at=None, window_label="single"
    )
    assert why == [] and result is not None
    assert result.mode == "single"
    assert result.pixel_area_m2 == pytest.approx(100.0)
    assert result.analysed_pixel_count == 60 * 80
    assert result.water_area_km2 == pytest.approx(60 * 20 * 100 / 1e6)
    assert result.water_percent == pytest.approx(25.0)
    names = {m.name: m.value for m in result.measurements}
    assert names["water_area_km2"] == pytest.approx(0.12)
    assert result.threshold_method == "automatic"


# --------------------------------------------------------------------------- #
# Two dates: flood map
# --------------------------------------------------------------------------- #


def test_the_flood_map_classes_are_exact() -> None:
    before = scene(water_cols=20)
    after = scene(water_cols=20, flood_rows=15)  # 15 more rows of water
    result, _ = accumulate(before, after).result(
        first_scene_id="S1A_before",
        first_acquired_at=None,
        second_scene_id="S1A_after",
        second_acquired_at=None,
        window_label="target",
    )
    assert result is not None and result.mode == "pair"
    permanent = 60 * 20
    flooded = 15 * 60  # the top 15 rows outside the permanent strip
    assert result.permanent_water_km2 == pytest.approx(permanent * 100 / 1e6)
    assert result.flooded_area_km2 == pytest.approx(flooded * 100 / 1e6)
    assert result.receded_area_km2 == pytest.approx(0.0)
    assert result.flooded_percent == pytest.approx(100 * flooded / (60 * 80))
    assert any("not inferred" in w for w in result.warnings)


def test_receded_water_is_counted_separately() -> None:
    before = scene(water_cols=30)
    after = scene(water_cols=20)
    result, _ = accumulate(before, after).result(
        first_scene_id="a", first_acquired_at=None,
        second_scene_id="b", second_acquired_at=None, window_label="target",
    )
    assert result is not None
    assert result.receded_area_km2 == pytest.approx(60 * 10 * 100 / 1e6)
    assert result.flooded_area_km2 == pytest.approx(0.0)


def test_a_pixel_missing_on_one_date_is_not_counted() -> None:
    before = scene(water_cols=20)
    after = scene(water_cols=20, flood_rows=15)
    after[40:, 70:] = NODATA  # 20 x 10 pixels missing on the later date only
    result, _ = accumulate(before, after).result(
        first_scene_id="a", first_acquired_at=None,
        second_scene_id="b", second_acquired_at=None, window_label="target",
    )
    assert result is not None
    assert result.analysed_pixel_count == 60 * 80 - 20 * 10


def test_tiles_give_exactly_the_one_read_answer() -> None:
    before = scene(rows=64, cols=96, water_cols=20)
    after = scene(rows=64, cols=96, water_cols=20, flood_rows=15)
    one, _ = accumulate(before, after, filtered=True).result(
        first_scene_id="a", first_acquired_at=None,
        second_scene_id="b", second_acquired_at=None, window_label="t",
    )
    tiled, _ = accumulate(before, after, tile=32, filtered=True).result(
        first_scene_id="a", first_acquired_at=None,
        second_scene_id="b", second_acquired_at=None, window_label="t",
    )
    assert one is not None and tiled is not None
    assert tiled.analysed_pixel_count == one.analysed_pixel_count
    assert tiled.threshold_db == one.threshold_db
    assert tiled.flooded_area_km2 == pytest.approx(one.flooded_area_km2)
    assert tiled.permanent_water_km2 == pytest.approx(one.permanent_water_km2)


def test_the_map_shows_flooded_pixels_in_red_and_land_transparent() -> None:
    before = scene(water_cols=20)
    after = scene(water_cols=20, flood_rows=15)
    result, _ = accumulate(before, after).result(
        first_scene_id="a", first_acquired_at=None,
        second_scene_id="b", second_acquired_at=None, window_label="t",
    )
    assert result is not None and result.overlay is not None
    png = Image.open(io.BytesIO(base64.b64decode(result.overlay.image_base64)))
    pixels = np.asarray(png)
    assert tuple(pixels[5, 40]) == (220, 38, 38, 200)  # flooded
    assert tuple(pixels[40, 5]) == (37, 99, 235, 170)  # permanent water
    assert pixels[40, 60][3] == 0  # dry land: transparent


def test_a_geographic_grid_is_refused_rather_than_given_a_made_up_area() -> None:
    acc = WaterAccumulator(
        crs="EPSG:4326",
        transform=from_origin(76.0, 9.5, 0.0001, 0.0001),
        width=10,
        height=10,
        paired=False,
    )
    acc.add(second=filtered_db(band(np.full((10, 10), WATER), crs="EPSG:4326")))
    result, why = acc.result(second_scene_id="x", second_acquired_at=None, window_label="t")
    assert result is None
    assert "projected" in why[0]


def test_the_halo_is_clipped_to_the_area_and_trimmed_back() -> None:
    read = halo_read(row_off=0, col_off=32, height=32, width=32, area_height=64, area_width=96)
    assert (read.row_off, read.col_off) == (0, 30)
    assert (read.height, read.width) == (34, 36)
    assert read.crop == (slice(0, 32), slice(2, 34))


def test_without_the_halo_tiles_would_differ_at_their_seams() -> None:
    # Guards the reason the halo exists: filtering each tile on its own
    # changes the values next to a tile edge.
    image = scene(rows=64, cols=64, water_cols=33)
    whole = filtered_db(band(image))
    left = filtered_db(band(image[:, :32]))
    assert not np.allclose(whole[:, 31], left[:, 31])
    read = halo_read(row_off=0, col_off=0, height=64, width=32, area_height=64, area_width=64)
    piece = image[:, read.col_off : read.col_off + read.width]
    assert np.allclose(whole[:, :32], filtered_db(band(piece))[read.crop])


def test_two_dates_of_different_shape_are_refused() -> None:
    acc = WaterAccumulator(
        crs="EPSG:32643",
        transform=from_origin(*ORIGIN, 10.0, 10.0),
        width=10,
        height=10,
        paired=True,
    )
    with pytest.raises(ValueError):
        acc.add(
            first=filtered_db(band(np.full((10, 10), LAND))),
            second=filtered_db(band(np.full((10, 9), LAND))),
        )


def test_nothing_valid_gives_no_result_and_a_reason() -> None:
    blank = np.full((10, 10), NODATA)
    result, why = accumulate(None, blank).result(
        second_scene_id="x", second_acquired_at=None, window_label="t"
    )
    assert result is None
    assert "no pixel" in why[0]
