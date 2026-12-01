"""Water and flood mapping from Sentinel-1 RTC VV backscatter.

Open water is a smooth surface: it reflects the radar pulse away from the
satellite and appears dark. Land, vegetation and buildings scatter energy back
and appear brighter. This engine turns that into:

* **water extent** for one date - the area whose VV backscatter is below a
  water threshold;
* **a flood map** for two dates of the same place - each pixel is permanent
  water, newly flooded, receded or dry, and each class is reported in km2.

Method, in order, and nothing else:

1. **Speckle reduction.** Radar images are grainy. Each pixel's VV power is
   replaced by the mean linear power of the valid pixels in its 5 x 5
   neighbourhood (a boxcar filter), then converted to decibels. Averaging is in
   linear power, as for every SAR mean in this project.
2. **Threshold.** Otsu's method on the histogram of filtered values (both dates
   together for a pair) gives an automatic threshold, the usual choice for
   SAR water mapping. It is used only when it falls between -24 and -12 dB,
   the range open water typically sits below in C-band VV. Otherwise the
   standard value of -18 dB is used, and the result says so.
3. **Classes.** A pixel is water when its filtered value is below the
   threshold. For a pair, both dates must be valid at that pixel; nothing is
   resampled, and the two reads must be the same pixels on one grid.
4. **Area.** Pixel count x pixel area. The pixel area comes from the
   projected grid (100 m2 for the 10 m RTC grid).

Tiled areas are exact: each tile adds its pixels to one joint histogram of
(before, after) values, the threshold is chosen once from the whole area's
histogram, and the class counts are read from the joint histogram. The map
picture is a reduced-size display; the numbers always use every pixel.

Known limits, stated with every result: radar shadow behind hills, dry sand,
runways and calm, wind-free surfaces can look like water; water under
vegetation or among buildings can be missed. This is a radar water-extent
estimate, not a validated flood map, and the terrain correction is the data
provider's, not SatQuery's.
"""

from __future__ import annotations

import base64
import io
import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

import numpy as np
from affine import Affine
from PIL import Image

from app.services.analysis.schemas import FloodMapResult, Measurement, NdwiOverlay
from app.services.satellite.raster import BandWindow, image_corners_wgs84

#: Histogram range and bin width for filtered VV values, in dB. Values outside
#: the range are clipped into the end bins; real RTC VV over land and water
#: lies well inside it.
DB_LOW = -40.0
DB_HIGH = 10.0
BIN_DB = 0.1
N_BINS = int(round((DB_HIGH - DB_LOW) / BIN_DB))

#: Side of the boxcar speckle filter, in pixels.
BOXCAR = 5

#: The standard water threshold used when the automatic one is not plausible.
STANDARD_THRESHOLD_DB = -18.0

#: The range an automatic (Otsu) threshold must fall in to be used.
PLAUSIBLE_THRESHOLD_DB = (-24.0, -12.0)

#: The flood map is drawn at most this many pixels on its long side.
MAP_MAX_PX = 1024

#: Display colours of the classes (RGBA). Dry land is left transparent.
_PERMANENT = (37, 99, 235, 170)
_FLOODED = (220, 38, 38, 200)
_RECEDED = (217, 119, 6, 170)

LIMITATIONS = (
    "Water is identified where the speckle-filtered Sentinel-1 VV backscatter "
    "is below the stated threshold. Radar shadow, dry sand, runways and calm "
    "surfaces can look like water, and water under vegetation or among "
    "buildings can be missed. This is a radar water-extent estimate, not a "
    "validated flood map. Terrain correction is the data provider's."
)


# --------------------------------------------------------------------------- #
# Pixel steps
# --------------------------------------------------------------------------- #


def _box_sum(values: np.ndarray, size: int) -> np.ndarray:
    """Sum over a ``size`` x ``size`` window centred on each pixel (zero-padded)."""

    pad = size // 2
    padded = np.pad(values, pad, mode="constant")
    integral = np.zeros(
        (padded.shape[0] + 1, padded.shape[1] + 1), dtype=np.float64
    )
    integral[1:, 1:] = padded.cumsum(axis=0).cumsum(axis=1)
    h, w = values.shape
    return (
        integral[size : size + h, size : size + w]
        - integral[0:h, size : size + w]
        - integral[size : size + h, 0:w]
        + integral[0:h, 0:w]
    )


def filtered_db(band: BandWindow) -> np.ndarray:
    """Speckle-reduced VV in dB; ``NaN`` where the pixel itself is not valid.

    The boxcar averages linear power over the valid pixels in each pixel's
    neighbourhood. An invalid pixel (nodata, non-finite, or non-positive power,
    which has no decibel value) stays invalid: its neighbours never fill it in.
    """

    power = np.asarray(band.values, dtype=np.float64)
    valid = np.asarray(band.valid, dtype=bool) & np.isfinite(power) & (power > 0.0)
    kept = np.where(valid, power, 0.0)
    total = _box_sum(kept, BOXCAR)
    count = _box_sum(valid.astype(np.float64), BOXCAR)
    out = np.full(power.shape, np.nan, dtype=np.float32)
    usable = valid & (count > 0) & (total > 0)
    out[usable] = (10.0 * np.log10(total[usable] / count[usable])).astype(np.float32)
    return out


#: Pixels of overlap a tile needs on each side so its filtered values equal
#: those of one read of the whole area.
HALO = BOXCAR // 2


@dataclass(frozen=True)
class HaloRead:
    """Where to read one tile with its halo, and how to trim it afterwards.

    Offsets are in pixels of the whole area window. The halo is clipped to the
    area, because a single read of the area has no neighbours beyond its own
    edge either - which is exactly what makes tiled and single reads equal.
    """

    row_off: int
    col_off: int
    height: int
    width: int
    crop: tuple[slice, slice]


def halo_read(
    *, row_off: int, col_off: int, height: int, width: int, area_height: int, area_width: int
) -> HaloRead:
    top = max(0, row_off - HALO)
    left = max(0, col_off - HALO)
    bottom = min(area_height, row_off + height + HALO)
    right = min(area_width, col_off + width + HALO)
    r0, c0 = row_off - top, col_off - left
    return HaloRead(
        row_off=top,
        col_off=left,
        height=bottom - top,
        width=right - left,
        crop=(slice(r0, r0 + height), slice(c0, c0 + width)),
    )


def _bins(db: np.ndarray) -> np.ndarray:
    index = np.floor((db - DB_LOW) / BIN_DB).astype(np.int64)
    return np.clip(index, 0, N_BINS - 1)


def _bin_centres() -> np.ndarray:
    return DB_LOW + (np.arange(N_BINS) + 0.5) * BIN_DB


def otsu_threshold(histogram: np.ndarray) -> float | None:
    """Otsu's threshold over a histogram of dB values; ``None`` if undefined.

    The threshold is the lower edge of the first bin of the "above" class, so
    "below the threshold" is exactly the bins the method put in the lower class.
    """

    counts = np.asarray(histogram, dtype=np.float64)
    total = counts.sum()
    if total <= 0:
        return None
    centres = _bin_centres()
    weight_low = np.cumsum(counts)
    weight_high = total - weight_low
    sum_low = np.cumsum(counts * centres)
    mean_low = np.divide(sum_low, weight_low, out=np.zeros_like(sum_low), where=weight_low > 0)
    mean_high = np.divide(
        sum_low[-1] - sum_low,
        weight_high,
        out=np.zeros_like(sum_low),
        where=weight_high > 0,
    )
    between = weight_low * weight_high * (mean_low - mean_high) ** 2
    between[(weight_low == 0) | (weight_high == 0)] = -1.0
    best = int(np.argmax(between))
    if between[best] <= 0:
        return None
    return float(DB_LOW + (best + 1) * BIN_DB)


def choose_threshold(histogram: np.ndarray) -> tuple[float, Literal["automatic", "standard"]]:
    """The automatic threshold when plausible, otherwise the standard one."""

    automatic = otsu_threshold(histogram)
    low, high = PLAUSIBLE_THRESHOLD_DB
    if automatic is not None and low <= automatic <= high:
        return round(automatic, 1), "automatic"
    return STANDARD_THRESHOLD_DB, "standard"


def _threshold_bin(threshold_db: float) -> int:
    """Bins strictly below this index are "below the threshold"."""

    return int(round((threshold_db - DB_LOW) / BIN_DB))


# --------------------------------------------------------------------------- #
# Accumulation over one area (one read, or many tiles)
# --------------------------------------------------------------------------- #


@dataclass
class WaterAccumulator:
    """Exact water statistics over an area read in one piece or in tiles.

    ``crs``/``transform``/``width``/``height`` describe the WHOLE area window.
    For a pair, each pixel's (before, after) bins go into one joint histogram;
    for a single date, one histogram. Reduced-size copies of the filtered
    values are kept only to draw the map once the threshold is known.
    """

    crs: str
    transform: Affine
    width: int
    height: int
    paired: bool
    stride: int = 1
    joint: np.ndarray | None = None
    single: np.ndarray | None = None
    canvas_first: np.ndarray | None = None
    canvas_second: np.ndarray | None = None
    tiles: int = 0
    notes: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.stride = max(1, math.ceil(max(self.width, self.height) / MAP_MAX_PX))
        rows = math.ceil(self.height / self.stride)
        cols = math.ceil(self.width / self.stride)
        self.canvas_second = np.full((rows, cols), np.nan, dtype=np.float32)
        if self.paired:
            self.joint = np.zeros((N_BINS, N_BINS), dtype=np.int64)
            self.canvas_first = np.full((rows, cols), np.nan, dtype=np.float32)
        else:
            self.single = np.zeros(N_BINS, dtype=np.int64)

    def _sample(self, values: np.ndarray, row_off: int, col_off: int, canvas: np.ndarray) -> None:
        s = self.stride
        r0 = (-row_off) % s
        c0 = (-col_off) % s
        sampled = values[r0::s, c0::s]
        top, left = (row_off + r0) // s, (col_off + c0) // s
        h, w = sampled.shape
        canvas[top : top + h, left : left + w] = sampled

    def add(
        self,
        *,
        second: np.ndarray,
        first: np.ndarray | None = None,
        row_off: int = 0,
        col_off: int = 0,
    ) -> None:
        """Add one tile's filtered dB values (``NaN`` = not measured)."""

        self.tiles += 1
        assert self.canvas_second is not None
        if self.paired:
            assert first is not None and self.joint is not None
            assert self.canvas_first is not None
            if first.shape != second.shape:
                raise ValueError("the two dates of a tile have different shapes")
            both = np.isfinite(first) & np.isfinite(second)
            if both.any():
                np.add.at(self.joint, (_bins(first[both]), _bins(second[both])), 1)
            self._sample(np.where(both, first, np.nan), row_off, col_off, self.canvas_first)
            self._sample(np.where(both, second, np.nan), row_off, col_off, self.canvas_second)
        else:
            assert self.single is not None
            ok = np.isfinite(second)
            if ok.any():
                self.single += np.bincount(_bins(second[ok]), minlength=N_BINS)
            self._sample(second, row_off, col_off, self.canvas_second)

    # -- result -------------------------------------------------------------- #

    def _pixel_area_m2(self) -> float | None:
        a, e = float(self.transform.a), float(self.transform.e)
        if not self.crs or self.crs.upper() in {"EPSG:4326", "OGC:CRS84"}:
            return None
        area = abs(a * e)
        return area if area > 0 else None

    def _map(
        self, threshold_db: float, *, scene_id: str, window_label: str
    ) -> NdwiOverlay | None:
        assert self.canvas_second is not None
        rgba = np.zeros((*self.canvas_second.shape, 4), dtype=np.uint8)
        second_water = self.canvas_second < threshold_db
        if self.paired:
            assert self.canvas_first is not None
            measured = np.isfinite(self.canvas_first) & np.isfinite(self.canvas_second)
            first_water = self.canvas_first < threshold_db
            rgba[measured & first_water & second_water] = _PERMANENT
            rgba[measured & ~first_water & second_water] = _FLOODED
            rgba[measured & first_water & ~second_water] = _RECEDED
        else:
            measured = np.isfinite(self.canvas_second)
            rgba[measured & second_water] = _PERMANENT
        if not measured.any():
            return None
        buffer = io.BytesIO()
        Image.fromarray(rgba, mode="RGBA").save(buffer, format="PNG")
        corners = image_corners_wgs84(
            self.transform, width=self.width, height=self.height, crs=self.crs
        )
        return NdwiOverlay(
            scene_id=scene_id,
            window_label=window_label,
            image_base64=base64.b64encode(buffer.getvalue()).decode("ascii"),
            width=int(rgba.shape[1]),
            height=int(rgba.shape[0]),
            crs=self.crs,
            transform=list(self.transform * Affine.scale(self.stride))[:6],
            corners_wgs84=corners,
            value_min=threshold_db,
            value_max=threshold_db,
            valid_pixel_count=int(measured.sum()),
        )

    def result(
        self,
        *,
        second_scene_id: str,
        second_acquired_at: datetime | None,
        window_label: str,
        first_scene_id: str | None = None,
        first_acquired_at: datetime | None = None,
    ) -> tuple[FloodMapResult | None, list[str]]:
        """The finished result, or ``None`` with the reason."""

        pixel_area = self._pixel_area_m2()
        if pixel_area is None:
            return None, [
                "Water area was not measured: the grid is not in a projected "
                "coordinate system, so a pixel has no fixed area in metres."
            ]
        if self.paired:
            assert self.joint is not None
            first_hist = self.joint.sum(axis=1)
            second_hist = self.joint.sum(axis=0)
            analysed = int(self.joint.sum())
            histogram = first_hist + second_hist
        else:
            assert self.single is not None
            analysed = int(self.single.sum())
            histogram = self.single
        if analysed == 0:
            return None, [
                "Water area was not measured: no pixel had a valid radar value"
                + (" on both dates." if self.paired else ".")
            ]

        threshold, method = choose_threshold(histogram)
        cut = _threshold_bin(threshold)
        km2 = pixel_area / 1_000_000.0
        analysed_km2 = analysed * km2
        warnings = list(self.notes)
        if method == "automatic":
            warnings.append(
                f"Water threshold: {threshold:g} dB, set automatically (Otsu's "
                "method) from this area's radar values."
            )
        else:
            warnings.append(
                f"Water threshold: the standard {threshold:g} dB. The automatic "
                "threshold was not in the range typical for water "
                f"({PLAUSIBLE_THRESHOLD_DB[0]:g} to {PLAUSIBLE_THRESHOLD_DB[1]:g} "
                "dB), which happens when the area has little or no open water."
            )
        warnings.append(LIMITATIONS)

        result_kwargs: dict[str, object] = {}
        if self.paired:
            assert self.joint is not None
            permanent = int(self.joint[:cut, :cut].sum())
            flooded = int(self.joint[cut:, :cut].sum())
            receded = int(self.joint[:cut, cut:].sum())
            water_after = permanent + flooded
            result_kwargs = {
                "permanent_water_km2": permanent * km2,
                "flooded_area_km2": flooded * km2,
                "receded_area_km2": receded * km2,
                "flooded_percent": 100.0 * flooded / analysed,
            }
            measurements = [
                Measurement(name="flood_flooded_area_km2", value=flooded * km2, unit="km2"),
                Measurement(name="flood_permanent_water_km2", value=permanent * km2, unit="km2"),
                Measurement(name="flood_receded_area_km2", value=receded * km2, unit="km2"),
                Measurement(name="flood_analysed_area_km2", value=analysed_km2, unit="km2"),
                Measurement(
                    name="flood_flooded_percent", value=100.0 * flooded / analysed, unit="%"
                ),
                Measurement(name="flood_threshold_db", value=threshold, unit="dB"),
                Measurement(name="flood_paired_pixel_count", value=float(analysed), unit="pixels"),
            ]
            warnings.append(
                "Newly flooded means water on the later date where there was "
                "none on the earlier one. It is a measured change; the cause is "
                "not inferred."
            )
        else:
            assert self.single is not None
            water_after = int(self.single[:cut].sum())
            measurements = [
                Measurement(name="water_area_km2", value=water_after * km2, unit="km2"),
                Measurement(name="water_analysed_area_km2", value=analysed_km2, unit="km2"),
                Measurement(name="water_percent", value=100.0 * water_after / analysed, unit="%"),
                Measurement(name="water_threshold_db", value=threshold, unit="dB"),
                Measurement(name="water_valid_pixel_count", value=float(analysed), unit="pixels"),
            ]

        result = FloodMapResult(
            mode="pair" if self.paired else "single",
            first_scene_id=first_scene_id,
            first_acquired_at=first_acquired_at,
            second_scene_id=second_scene_id,
            second_acquired_at=second_acquired_at,
            threshold_db=threshold,
            threshold_method=method,
            pixel_area_m2=pixel_area,
            analysed_pixel_count=analysed,
            analysed_area_km2=analysed_km2,
            water_area_km2=water_after * km2,
            water_percent=100.0 * water_after / analysed,
            crs=self.crs,
            transform=list(self.transform)[:6],
            corners_wgs84=image_corners_wgs84(
                self.transform, width=self.width, height=self.height, crs=self.crs
            ),
            overlay=self._map(threshold, scene_id=second_scene_id, window_label=window_label),
            measurements=measurements,
            warnings=warnings,
            **result_kwargs,  # type: ignore[arg-type]
        )
        return result, []


__all__ = [
    "BOXCAR",
    "HALO",
    "HaloRead",
    "halo_read",
    "LIMITATIONS",
    "PLAUSIBLE_THRESHOLD_DB",
    "STANDARD_THRESHOLD_DB",
    "FloodMapResult",
    "WaterAccumulator",
    "choose_threshold",
    "filtered_db",
    "otsu_threshold",
]
