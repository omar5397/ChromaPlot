"""Maximum-fidelity image -> marker paths -> G-code conversion.

This module is the deliberate opposite of the heuristic converter in
``vectorize.py``.  It performs no semantic guessing: no face detection, no
border/background heuristics, no mask cleaning, no small-component
absorption and no smoothing.  Every pixel is classified to the nearest
enabled marker by CIEDE2000 (ΔE00, the perceptual colour-difference
standard; paper white is excluded only when the caller asks for it).
The single exception to "no cleanup" is opt-out ambiguous-edge
reassignment: a pixel whose two nearest markers are within a small
ΔE00 margin *and* whose neighbours mostly belong to the runner-up is
reassigned to that runner-up, which removes anti-aliasing/JPEG speckle
without touching unambiguous detail.  Region boundaries otherwise
follow pixel edges, wide regions
are covered by contour-parallel passes on signed-distance levels spaced
below the pen tip (starting at the pen-radius-inset outline), thin
strokes become centre-lines, and any component whose primary strategy
produces nothing falls back to a centre-line mark with a warning.
Nothing is deleted for being small.

Accuracy is *measured*, not promised: the generated paths are rendered
back at pen-tip width on a fine grid and compared with the target masks,
producing IoU / recall / precision and boundary-deviation figures in an
:class:`ExactReport`.  A literal 100% reproduction of an arbitrary photo
is physically impossible with a finite set of marker colours and a round
pen tip; this module instead makes every approximation explicit, bounded
by a declared tolerance, and reported.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from calibration.profile import pen_commands
from image_processing.color_metrics import (
    classify_rgb_by_delta_e_2000,
    delta_e_2000,
    rgb_to_hex,
    rgb_to_lab as _rgb_to_lab,
)
from image_processing.palette import hex_to_rgb
from image_processing.vectorize_common import flip_image_y
from motion_planning.plan import Layer, capped_feed


# --------------------------------------------------------------------------
# Options and report objects
# --------------------------------------------------------------------------

@dataclass
class ExactOptions:
    """Explicit, validated options for exact conversion.

    ``simplify_tolerance_mm`` bounds how far a simplified polyline may
    deviate from the traced geometry (0 = only exactly-collinear points
    are removed).  ``max_pixels`` / ``max_dimension`` are safety limits:
    the original resolution is used unless they are exceeded, in which
    case the image is downscaled and the report says so.
    """

    width_mm: float = 140.0
    angle_degrees: float = 0.0
    flip_y: bool = False  # flip source vertically before conversion
    simplify_tolerance_mm: float = 0.01
    ignore_paper_white: bool = True
    paper_white_delta_e: float = 6.0  # CIEDE2000 (ΔE00) to paper white
    edge_cleanup: bool = True
    edge_cleanup_margin_delta_e: float = 2.0  # ΔE00 ambiguity margin
    fill_wide_regions: bool = True
    fill_spacing_mm: float | None = None
    tip_mm: float | None = None
    max_pixels: int = 25_000_000
    max_dimension: int = 10_000
    max_paths: int = 200_000
    fidelity_cell_mm: float | None = None
    bounds_mm: tuple | None = None

    def validate(self):
        def _finite(name, value):
            try:
                number = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f'Exact option {name} must be a number.') from exc
            if not math.isfinite(number):
                raise ValueError(f'Exact option {name} must be finite.')
            return number

        self.width_mm = _finite('width_mm', self.width_mm)
        if not 1.0 <= self.width_mm <= 2000.0:
            raise ValueError('Exact drawing width must be between 1 and 2000 mm.')
        self.angle_degrees = _finite('angle_degrees', self.angle_degrees)
        if not -360.0 <= self.angle_degrees <= 360.0:
            raise ValueError('Exact rotation angle must be between -360 and 360 degrees.')
        self.flip_y = bool(self.flip_y)
        self.simplify_tolerance_mm = _finite(
            'simplify_tolerance_mm', self.simplify_tolerance_mm)
        if not 0.0 <= self.simplify_tolerance_mm <= 2.0:
            raise ValueError('Exact simplify tolerance must be between 0 and 2 mm.')
        self.paper_white_delta_e = _finite(
            'paper_white_delta_e', self.paper_white_delta_e)
        if not 0.0 <= self.paper_white_delta_e <= 50.0:
            raise ValueError('Paper-white Delta E threshold must be between 0 and 50.')
        self.edge_cleanup = bool(self.edge_cleanup)
        self.edge_cleanup_margin_delta_e = _finite(
            'edge_cleanup_margin_delta_e', self.edge_cleanup_margin_delta_e)
        if not 0.0 <= self.edge_cleanup_margin_delta_e <= 20.0:
            raise ValueError(
                'Edge-cleanup margin must be between 0 and 20 ΔE00.')
        if self.fill_spacing_mm is not None:
            self.fill_spacing_mm = _finite('fill_spacing_mm', self.fill_spacing_mm)
            if not 0.01 <= self.fill_spacing_mm <= 10.0:
                raise ValueError('Exact fill spacing must be between 0.01 and 10 mm.')
        if self.tip_mm is not None:
            self.tip_mm = _finite('tip_mm', self.tip_mm)
            if not 0.05 <= self.tip_mm <= 10.0:
                raise ValueError('Exact pen tip must be between 0.05 and 10 mm.')
        if int(self.max_pixels) < 10_000:
            raise ValueError('Exact max_pixels safety limit is too small.')
        if int(self.max_dimension) < 128:
            raise ValueError('Exact max_dimension safety limit is too small.')
        if int(self.max_paths) < 100:
            raise ValueError('Exact max_paths safety limit is too small.')
        if self.fidelity_cell_mm is not None:
            self.fidelity_cell_mm = _finite('fidelity_cell_mm', self.fidelity_cell_mm)
            if not 0.005 <= self.fidelity_cell_mm <= 5.0:
                raise ValueError('Fidelity grid cell must be between 0.005 and 5 mm.')
        if self.bounds_mm is not None:
            try:
                bw, bh = float(self.bounds_mm[0]), float(self.bounds_mm[1])
            except (TypeError, ValueError, IndexError) as exc:
                raise ValueError('Exact bounds_mm must be a (width, height) pair.') from exc
            if not (math.isfinite(bw) and math.isfinite(bh) and bw > 0 and bh > 0):
                raise ValueError('Exact bounds_mm must be positive and finite.')
            self.bounds_mm = (bw, bh)
        return self


@dataclass
class LayerFidelity:
    """Measured agreement between one layer's paths and its target mask."""

    name: str
    color: str
    iou: float = 1.0
    recall: float = 1.0
    precision: float = 1.0
    target_area_mm2: float = 0.0
    rendered_area_mm2: float = 0.0
    boundary_mean_mm: float = 0.0
    boundary_max_mm: float = 0.0
    paths: int = 0
    points: int = 0


@dataclass
class GamutCluster:
    """A cluster of image colours no enabled marker covers well."""

    hex_color: str
    percent_of_ink: float = 0.0
    mean_delta_e: float = 0.0  # CIEDE2000 to the nearest enabled marker
    pixels: int = 0


@dataclass
class ExactReport:
    """Structured fidelity report for one exact conversion."""

    source_size: tuple = (0, 0)
    used_size: tuple = (0, 0)
    resized: bool = False
    scale_mm_per_px: float = 0.0
    extent_mm: tuple = (0.0, 0.0)
    simplify_tolerance_mm: float = 0.01
    fidelity_cell_mm: float = 0.0
    iou: float = 1.0
    recall: float = 1.0
    precision: float = 1.0
    boundary_mean_mm: float = 0.0
    boundary_max_mm: float = 0.0
    # Colour errors are CIEDE2000 (ΔE00), not CIE76.
    color_mean_delta_e: float = 0.0
    color_max_delta_e: float = 0.0
    color_pixels_over_delta_e_10: float = 0.0
    edge_cleanup_pixels: int = 0
    gamut_clusters: list = field(default_factory=list)
    gamut_suggestion: str = ''
    suggested_pen_hex: str = ''
    paper_pixels: int = 0
    ink_pixels: int = 0
    filled_components: int = 0
    centerline_components: int = 0
    tiny_components: int = 0
    thin_components: int = 0
    fallback_components: int = 0
    layers: list = field(default_factory=list)
    warnings: list = field(default_factory=list)

    def summary(self):
        """One-line human summary suitable for a status bar / G-code header."""
        return (
            f'Exact fidelity IoU {self.iou * 100:.1f}% · '
            f'coverage {self.recall * 100:.1f}% · '
            f'extra ink {(1.0 - self.precision) * 100:.1f}% · '
            f'colour ΔE00 mean {self.color_mean_delta_e:.1f} '
            f'max {self.color_max_delta_e:.1f} · '
            f'{self.color_pixels_over_delta_e_10 * 100:.1f}% of ink '
            f'over ΔE00 10'
        )


@dataclass
class ExactResult:
    """Result of :func:`convert_exact`."""

    image: object
    layers: list
    extent: tuple
    report: ExactReport
    labels: object = None
    markers: list = field(default_factory=list)


# --------------------------------------------------------------------------
# Image loading (original resolution; no heuristic preprocessing)
# --------------------------------------------------------------------------

def _load_image(source, options, report):
    """Load *source* (path / PIL image / RGB ndarray) without guessing.

    EXIF orientation is honoured and transparency is composited over
    paper white with the exact alpha formula.  No resizing happens
    unless the documented safety limits are exceeded.
    """
    if isinstance(source, np.ndarray):
        arr = np.asarray(source)
        if arr.ndim == 2:
            arr = np.repeat(arr[:, :, None], 3, axis=2)
        if arr.ndim != 3 or arr.shape[2] not in (3, 4):
            raise ValueError('Exact conversion needs an RGB/RGBA image array.')
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        image = Image.fromarray(arr, 'RGBA' if arr.shape[2] == 4 else 'RGB')
    elif isinstance(source, Image.Image):
        image = source.copy()
    else:
        path = Path(source)
        if path.suffix.lower() == '.svg':
            raise ValueError('Exact mode accepts raster images: PNG, JPG, BMP, WEBP, TIFF.')
        if not path.is_file():
            raise ValueError(f'Image file not found: {path}')
        try:
            with Image.open(path) as opened:
                image = ImageOps.exif_transpose(opened)
                image.load()
        except Image.DecompressionBombError as exc:
            raise ValueError('Image is too large to load safely.') from exc

    report.source_size = image.size
    if image.mode in ('RGBA', 'LA') or (image.mode == 'P' and 'transparency' in image.info):
        rgba = image.convert('RGBA')
        paper = Image.new('RGBA', rgba.size, (255, 255, 255, 255))
        image = Image.alpha_composite(paper, rgba).convert('RGB')
    else:
        image = image.convert('RGB')

    if options.flip_y:
        image = flip_image_y(image)

    if options.angle_degrees % 360:
        # Nearest-neighbour rotation preserves the exact source colours;
        # interpolation would invent new colours at every edge.
        image = image.rotate(
            -options.angle_degrees, expand=True, fillcolor=(255, 255, 255),
            resample=Image.Resampling.NEAREST,
        )
        report.warnings.append(
            'Image rotated with nearest-neighbour resampling to preserve '
            'exact colours; rotated edges are stair-stepped at pixel level.'
        )

    width, height = image.size
    factor = 1.0
    if width * height > options.max_pixels:
        factor = min(factor, math.sqrt(options.max_pixels / (width * height)))
    if max(width, height) > options.max_dimension:
        factor = min(factor, options.max_dimension / max(width, height))
    if factor < 1.0:
        new_size = (max(1, int(width * factor)), max(1, int(height * factor)))
        image = image.resize(new_size, Image.Resampling.LANCZOS)
        report.resized = True
        report.warnings.append(
            f'Image downscaled from {width}x{height} to '
            f'{new_size[0]}x{new_size[1]} by the exact-mode safety limit '
            f'(max {options.max_pixels:,} pixels / {options.max_dimension} px). '
            'Raise max_pixels for full resolution.'
        )
    report.used_size = image.size
    return image


# --------------------------------------------------------------------------
# Colour classification (nearest marker by CIEDE2000)
# --------------------------------------------------------------------------

def _cleanup_ambiguous_edges(labels, best_index, best, second_index,
                             second, white_dist, margin, allow_paper):
    """Reassign only genuinely ambiguous edge/noise pixels.

    A pixel moves to its runner-up marker (or to/from paper) only when
    that alternative is within *margin* ΔE00 of the winner **and** a
    strict majority of its 8 neighbours already have the alternative
    label.  Unambiguous pixels — including thin lines whose colour is
    clearly its own marker — are never touched.  One pass, based on
    the original labels, so cleanup cannot cascade.

    Returns (labels, final_delta_e_map, changed_count).
    """
    labels = labels.copy()
    final_dist = best.copy()
    if margin <= 0:
        return labels, final_dist, 0
    alt = np.full(labels.shape, -999, dtype=np.int32)
    alt_dist = np.full(labels.shape, np.inf, dtype=np.float32)
    ink = labels >= 0
    # Ink pixel -> runner-up marker.
    second_ok = ink & (second_index >= 0) & ((second - best) <= margin)
    alt[second_ok] = second_index[second_ok]
    alt_dist[second_ok] = second[second_ok]
    if allow_paper:
        # Ink pixel -> paper, when paper is the closer alternative.
        paper_ok = ink & ((white_dist - best) <= margin) & (
            white_dist < alt_dist)
        alt[paper_ok] = -1
        alt_dist[paper_ok] = white_dist[paper_ok]
        # Paper pixel -> its nearest marker (isolated paper-coloured
        # speckle inside ink, e.g. JPEG ringing).
        restore_ok = (~ink) & ((best - white_dist) <= margin)
        alt[restore_ok] = best_index[restore_ok]
        alt_dist[restore_ok] = best[restore_ok]

    candidate = (alt != -999) & (alt != labels)
    if not candidate.any():
        return labels, final_dist, 0
    # Strict majority of the (up to) 8 neighbours must already carry
    # the alternative label.
    padded = np.pad(labels, 1, constant_values=-999)
    valid = np.pad(np.ones(labels.shape, dtype=np.int32), 1)
    matches = np.zeros(labels.shape, dtype=np.int32)
    neighbours = np.zeros(labels.shape, dtype=np.int32)
    for dr in range(3):
        for dc in range(3):
            if dr == 1 and dc == 1:
                continue
            shifted = padded[dr:dr + labels.shape[0],
                             dc:dc + labels.shape[1]]
            matches += (shifted == alt)
            neighbours += valid[dr:dr + labels.shape[0],
                                dc:dc + labels.shape[1]]
    move = candidate & (matches * 2 > neighbours)
    changed = int(np.count_nonzero(move))
    if changed:
        labels[move] = alt[move]
        # ΔE00 of the final assignment (paper pixels are excluded
        # from colour statistics by the caller).
        final_dist[move] = alt_dist[move]
    return labels, final_dist, changed


def _gamut_analysis(classified, white_unique_dist, options, report,
                    all_markers, active):
    """Fill report gamut fields from the unique-colour classification.

    Reports the worst uncovered colour clusters (ΔE00 > 10), whether a
    disabled marker would materially improve coverage, and a suggested
    additional pen colour when coverage is poor.
    """
    counts = classified['counts'].astype(np.float64)
    best = classified['unique_best_dist'].astype(np.float64)
    if options.ignore_paper_white:
        ink_unique = white_unique_dist > options.paper_white_delta_e
    else:
        ink_unique = np.ones(len(counts), dtype=bool)
    ink_total = float(counts[ink_unique].sum())
    if ink_total <= 0:
        return
    suggestions = []

    # Worst uncovered clusters: quantise uncovered colours into
    # 32-wide RGB bins and aggregate with pixel weights.
    over = ink_unique & (best > 10.0)
    if over.any():
        rgb = classified['unique_rgb'][over].astype(np.float64)
        weights = counts[over]
        bins = (classified['unique_rgb'][over] // 32).astype(np.int64)
        keys = bins[:, 0] * 64 + bins[:, 1] * 8 + bins[:, 2]
        clusters = []
        for key in np.unique(keys):
            sel = keys == key
            w = weights[sel]
            centroid = (rgb[sel] * w[:, None]).sum(axis=0) / w.sum()
            clusters.append(GamutCluster(
                hex_color=rgb_to_hex(centroid),
                percent_of_ink=float(w.sum() / ink_total * 100.0),
                mean_delta_e=float(
                    (best[over][sel] * w).sum() / w.sum()),
                pixels=int(w.sum()),
            ))
        clusters.sort(key=lambda c: c.pixels, reverse=True)
        report.gamut_clusters = clusters[:3]

    # Would enabling a currently disabled marker help?
    disabled = [m for m in (all_markers or [])
                if not getattr(m, 'enabled', True)]
    best_disabled = None
    for marker in disabled:
        marker_lab = _rgb_to_lab(
            np.array([hex_to_rgb(marker.hex_color)], dtype=np.uint8)
            .reshape(1, 1, 3)).reshape(3)
        dist = delta_e_2000(
            classified['unique_lab'], marker_lab).astype(np.float64)
        improved = ink_unique & (dist < best - 2.0)
        improved_frac = float(counts[improved].sum() / ink_total)
        mean_gain = float(
            (np.maximum(best - dist, 0.0)[ink_unique]
             * counts[ink_unique]).sum() / ink_total)
        if best_disabled is None or mean_gain > best_disabled[2]:
            best_disabled = (marker, improved_frac, mean_gain)
    if best_disabled is not None:
        marker, improved_frac, mean_gain = best_disabled
        if improved_frac >= 0.01 or mean_gain >= 0.2:
            suggestions.append(
                f'Enable {marker.name} ({marker.hex_color}): it would '
                f'improve {improved_frac * 100:.1f}% of ink pixels '
                f'(mean colour error ΔE00 −{mean_gain:.1f}).')

    # Suggesting a new pen is redundant when enabling a disabled one
    # already covers the gap.
    if report.gamut_clusters and report.color_pixels_over_delta_e_10 >= 0.02:
        top = report.gamut_clusters[0]
        report.suggested_pen_hex = top.hex_color
        if not suggestions:
            suggestions.append(
                f'Add a marker near {top.hex_color}: '
                f'{top.percent_of_ink:.1f}% of ink is that colour family, '
                f'on average ΔE00 {top.mean_delta_e:.1f} from the nearest '
                f'enabled marker.')
    report.gamut_suggestion = ' '.join(suggestions)


def _classify(rgb, markers, options, report, all_markers=None):
    """Label every pixel with its nearest enabled marker (CIEDE2000).

    Returns (labels int32 with -1 = excluded paper, mean/max ΔE00 over
    ink pixels, fraction of ink pixels with ΔE00 > 10).  Also fills
    the report's edge-cleanup and gamut fields.
    """
    classified = classify_rgb_by_delta_e_2000(
        rgb, [hex_to_rgb(m.hex_color) for m in markers])
    labels = classified['labels']
    best = classified['best']
    white_lab = np.array([100.0, 0.0, 0.0], dtype=np.float32)
    white_unique = delta_e_2000(classified['unique_lab'], white_lab)
    white_dist = white_unique[classified['inverse']].reshape(labels.shape)

    if options.ignore_paper_white:
        labels = labels.copy()
        labels[white_dist <= options.paper_white_delta_e] = -1

    final_dist = best
    if options.edge_cleanup:
        labels, final_dist, changed = _cleanup_ambiguous_edges(
            labels, classified['labels'], best,
            classified['second_index'], classified['second'],
            white_dist, options.edge_cleanup_margin_delta_e,
            options.ignore_paper_white)
        report.edge_cleanup_pixels = changed

    ink = labels >= 0
    report.paper_pixels = int(np.count_nonzero(~ink))
    report.ink_pixels = int(np.count_nonzero(ink))
    if report.ink_pixels:
        ink_dist = final_dist[ink]
        mean_de = float(np.mean(ink_dist))
        max_de = float(np.max(ink_dist))
        over = float(np.count_nonzero(ink_dist > 10.0) / report.ink_pixels)
    else:
        mean_de = max_de = over = 0.0
    report.color_pixels_over_delta_e_10 = over
    _gamut_analysis(classified, white_unique, options, report,
                    all_markers, markers)
    return labels, mean_de, max_de, over


# --------------------------------------------------------------------------
# Geometry helpers
# --------------------------------------------------------------------------

def _remove_collinear(points, closed=False):
    """Remove duplicate and exactly-collinear points (zero shape change)."""
    pts = []
    for point in points:
        p = (float(point[0]), float(point[1]))
        if not pts or math.hypot(p[0] - pts[-1][0], p[1] - pts[-1][1]) > 1e-12:
            pts.append(p)
    if closed and len(pts) > 1 and math.hypot(
            pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) <= 1e-12:
        pts.pop()
    if len(pts) < 3:
        return pts + [pts[0]] if closed and pts else pts

    def _collinear(a, b, c):
        cross = ((b[0] - a[0]) * (c[1] - a[1])
                 - (b[1] - a[1]) * (c[0] - a[0]))
        if abs(cross) > 1e-12:
            return False
        dot = ((b[0] - a[0]) * (b[0] - c[0])
               + (b[1] - a[1]) * (b[1] - c[1]))
        return dot <= 1e-12  # b lies between a and c

    changed = True
    while changed and len(pts) >= 3:
        changed = False
        out = []
        n = len(pts)
        for i in range(n):
            if closed:
                a, b, c = pts[i - 1], pts[i], pts[(i + 1) % n]
                if n > 3 and _collinear(a, b, c):
                    changed = True
                    continue
            else:
                if 0 < i < n - 1 and _collinear(pts[i - 1], pts[i], pts[i + 1]):
                    changed = True
                    continue
            out.append(pts[i])
        pts = out
    if closed and pts:
        pts = pts + [pts[0]]
    return pts


def _rdp(points, tolerance):
    """Ramer-Douglas-Peucker simplification bounded by *tolerance* mm."""
    pts = _remove_collinear(points)
    if tolerance <= 0 or len(pts) < 3:
        return pts
    keep = np.zeros(len(pts), dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, len(pts) - 1)]
    arr = np.asarray(pts, dtype=np.float64)
    while stack:
        i0, i1 = stack.pop()
        if i1 <= i0 + 1:
            continue
        a, b = arr[i0], arr[i1]
        segment = b - a
        length = math.hypot(segment[0], segment[1])
        middle = arr[i0 + 1:i1]
        if length <= 1e-12:
            dists = np.hypot(middle[:, 0] - a[0], middle[:, 1] - a[1])
        else:
            dists = np.abs(
                segment[0] * (middle[:, 1] - a[1])
                - segment[1] * (middle[:, 0] - a[0])
            ) / length
        worst = int(np.argmax(dists))
        if dists[worst] > tolerance:
            idx = i0 + 1 + worst
            keep[idx] = True
            stack.append((i0, idx))
            stack.append((idx, i1))
    return _remove_collinear([pts[i] for i in range(len(pts)) if keep[i]])


def _simplify(points, tolerance, closed=False):
    """Simplify an open or closed polyline within *tolerance* mm."""
    if not points:
        return []
    if all(tuple(point) == tuple(points[0]) for point in points):
        point = (float(points[0][0]), float(points[0][1]))
        return [point, point]  # a dot is a real mark, never deleted
    if not closed:
        return _rdp(points, tolerance)
    pts = _remove_collinear(points, closed=True)
    if len(pts) < 4:
        return pts
    core = pts[:-1] if pts[0] == pts[-1] else pts
    if tolerance <= 0 or len(core) < 4:
        return core + [core[0]]
    # Split the ring at the point farthest from core[0] and simplify the
    # two open chains, so the deviation bound holds around the whole ring.
    anchor = core[0]
    far = max(range(len(core)),
              key=lambda i: (core[i][0] - anchor[0]) ** 2
              + (core[i][1] - anchor[1]) ** 2)
    if far == 0:
        return core + [core[0]]
    chain_a = _rdp(core[:far + 1], tolerance)
    chain_b = _rdp(core[far:] + [core[0]], tolerance)
    merged = chain_a + chain_b[1:]
    return _remove_collinear(merged, closed=True)


def _signed_distance_mm(mask, scale):
    """Signed distance (mm) to the pixel-edge boundary of *mask*.

    Positive inside.  ``cv2.distanceTransform`` measures to the nearest
    opposite pixel *centre*, so half a pixel is subtracted to reference
    the true pixel-square edge.
    """
    mask_u8 = (mask > 0).astype(np.uint8)
    if not mask_u8.any():
        return np.full(mask.shape, -1e6, dtype=np.float32)
    # Pad with a zero border: the image edge is a real boundary, and
    # without it a full-bleed mask (no background pixel at all) makes
    # distanceTransform return ~FLT_MAX, so fill levels would run
    # effectively forever and exhaust memory.
    padded = np.pad(mask_u8, 1)
    inside = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]
    outside = cv2.distanceTransform(
        1 - padded, cv2.DIST_L2, 5)[1:-1, 1:-1]
    field = np.where(
        mask_u8 > 0,
        (inside - 0.5) * scale,
        -(outside - 0.5) * scale,
    )
    return field.astype(np.float32)


def _marching_squares(field, level, scale, image_height):
    """Level-set contours of *field* (sampled at pixel centres), in mm.

    The field is padded with a below-level border so contours of regions
    touching the image edge close correctly inside the image.
    """
    height, width = field.shape
    pad_value = min(float(level) - 0.5 * scale, -0.5 * scale)
    padded = np.full((height + 2, width + 2), pad_value, dtype=np.float32)
    padded[1:-1, 1:-1] = field

    def _xy(col, row):
        # Padded grid point (col, row) is original pixel centre
        # (col-1, row-1); convert to mm with origin at bottom-left.
        return ((col - 0.5) * scale, (image_height - row + 0.5) * scale)

    def _cross(p0, p1, v0, v1):
        if abs(v1 - v0) < 1e-12:
            t = 0.5
        else:
            t = (level - v0) / (v1 - v0)
            t = min(1.0, max(0.0, t))
        return (p0[0] + (p1[0] - p0[0]) * t,
                p0[1] + (p1[1] - p0[1]) * t)

    # Cells whose corner range straddles the level.
    tl = padded[:-1, :-1]
    tr = padded[:-1, 1:]
    br = padded[1:, 1:]
    bl = padded[1:, :-1]
    cell_min = np.minimum(np.minimum(tl, tr), np.minimum(br, bl))
    cell_max = np.maximum(np.maximum(tl, tr), np.maximum(br, bl))
    rows, cols = np.where((cell_min < level) & (cell_max >= level))

    # Each grid edge's crossing is computed exactly once, in a canonical
    # direction, and shared by both adjacent cells.  Computing it per
    # cell (from opposite ends) gave endpoints differing by float
    # rounding, so stitching shattered one contour into hundreds of
    # two-point fragments.
    crossing_cache = {}

    def _edge_crossing(orientation, row, col):
        """Crossing on the grid edge starting at padded (col, row).

        ``'h'`` is the edge to (col+1, row); ``'v'`` to (col, row+1).
        """
        key = (orientation, row, col)
        if key not in crossing_cache:
            if orientation == 'h':
                ends = ((col, row), (col + 1, row))
            else:
                ends = ((col, row), (col, row + 1))
            crossing_cache[key] = _cross(
                _xy(*ends[0]), _xy(*ends[1]),
                padded[ends[0][1], ends[0][0]],
                padded[ends[1][1], ends[1][0]],
            )
        return crossing_cache[key]

    segments = []
    for row, col in zip(rows.tolist(), cols.tolist()):
        # Corners clockwise from top-left; edges: 0 top, 1 right,
        # 2 bottom, 3 left.
        values = [padded[row, col], padded[row, col + 1],
                  padded[row + 1, col + 1], padded[row + 1, col]]
        edge_ids = [('h', row, col), ('v', row, col + 1),
                    ('h', row + 1, col), ('v', row, col)]
        crossings = {}
        for edge in range(4):
            a = edge
            b = (edge + 1) % 4
            if (values[a] < level) != (values[b] < level):
                crossings[edge] = _edge_crossing(*edge_ids[edge])
        edges = sorted(crossings)
        if len(edges) == 2:
            segments.append((crossings[edges[0]], crossings[edges[1]]))
        elif len(edges) == 4:
            # Saddle: pair by the centre value so topology follows the field.
            centre = sum(values) / 4.0
            if (values[0] >= level) == (centre >= level):
                pairs = [(0, 1), (2, 3)]
            else:
                pairs = [(3, 0), (1, 2)]
            for e0, e1 in pairs:
                segments.append((crossings[e0], crossings[e1]))

    return _stitch_segments(segments)


def _stitch_segments(segments):
    """Join contour segments at shared endpoints into polylines."""
    if not segments:
        return []

    # Segment endpoints are shared objects from the crossing cache, so
    # the point tuple itself is an exact key (rounding every endpoint
    # dominated conversion time on large filled regions).
    def _key(point):
        return point

    adjacency = {}
    for idx, (a, b) in enumerate(segments):
        adjacency.setdefault(_key(a), []).append(idx)
        adjacency.setdefault(_key(b), []).append(idx)

    used = [False] * len(segments)
    paths = []
    for start_idx in range(len(segments)):
        if used[start_idx]:
            continue
        used[start_idx] = True
        a, b = segments[start_idx]
        path = [a, b]
        # Extend forward, then backward, until the chain closes or ends.
        for forward in (True, False):
            while True:
                tip = path[-1] if forward else path[0]
                if len(path) > 2 and _key(path[0]) == _key(path[-1]):
                    break
                nxt = None
                for cand in adjacency.get(_key(tip), []):
                    if not used[cand]:
                        nxt = cand
                        break
                if nxt is None:
                    break
                used[nxt] = True
                p, q = segments[nxt]
                other = q if _key(p) == _key(tip) else p
                if forward:
                    path.append(other)
                else:
                    path.insert(0, other)
        if len(path) >= 2:
            paths.append(path)
    return paths


def _thin(mask):
    """Zhang-Suen thinning of a boolean mask to a 1-pixel skeleton."""
    img = (mask > 0).astype(np.uint8)
    if not img.any():
        return img.astype(bool)

    def _neighbours(padded):
        return (
            padded[:-2, 1:-1], padded[:-2, 2:], padded[1:-1, 2:],
            padded[2:, 2:], padded[2:, 1:-1], padded[2:, :-2],
            padded[1:-1, :-2], padded[:-2, :-2],
        )  # P2..P9 clockwise from north

    changed = True
    iterations = 0
    while changed and iterations < 10000:
        changed = False
        iterations += 1
        for step in (0, 1):
            padded = np.pad(img, 1)
            p2, p3, p4, p5, p6, p7, p8, p9 = _neighbours(padded)
            neighbours = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            transitions = (
                ((p2 == 0) & (p3 == 1)).astype(np.uint8)
                + ((p3 == 0) & (p4 == 1)) + ((p4 == 0) & (p5 == 1))
                + ((p5 == 0) & (p6 == 1)) + ((p6 == 0) & (p7 == 1))
                + ((p7 == 0) & (p8 == 1)) + ((p8 == 0) & (p9 == 1))
                + ((p9 == 0) & (p2 == 1))
            )
            if step == 0:
                product_a = p2 * p4 * p6
                product_b = p4 * p6 * p8
            else:
                product_a = p2 * p4 * p8
                product_b = p2 * p6 * p8
            deletable = (
                (img == 1) & (neighbours >= 2) & (neighbours <= 6)
                & (transitions == 1) & (product_a == 0) & (product_b == 0)
            )
            if deletable.any():
                img[deletable] = 0
                changed = True
    # Zhang-Suen can erase a whole tiny component (e.g. a 2x2 block).
    # Exact mode never deletes a component: restore its most central
    # pixel as a dot.
    original = (mask > 0).astype(np.uint8)
    count, labels = cv2.connectedComponents(original, connectivity=8)
    if count > 1:
        distance = cv2.distanceTransform(original, cv2.DIST_L2, 5)
        for comp in range(1, count):
            comp_mask = labels == comp
            if not img[comp_mask].any():
                flat = int(np.argmax(np.where(comp_mask, distance, -1)))
                img.flat[flat] = 1
    return img.astype(bool)


def _trace_skeleton(skeleton, scale, image_height):
    """Trace a skeleton into polylines through pixel centres (mm)."""
    rows, cols = np.where(skeleton)
    pixels = set(zip(rows.tolist(), cols.tolist()))
    if not pixels:
        return []

    def _point(pixel):
        row, col = pixel
        return ((col + 0.5) * scale, (image_height - row - 0.5) * scale)

    adjacency = {pixel: [] for pixel in pixels}
    edges = set()
    for row, col in pixels:
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                other = (row + dr, col + dc)
                if other not in pixels:
                    continue
                if dr and dc and ((row + dr, col) in pixels
                                  or (row, col + dc) in pixels):
                    continue  # orthogonal route exists; avoid triangles
                edge = tuple(sorted(((row, col), other)))
                if edge not in edges:
                    edges.add(edge)
                    adjacency[(row, col)].append(other)
                    adjacency[other].append((row, col))

    paths = []
    used = set()

    def _walk(start, first):
        path = [start, first]
        used.add(tuple(sorted((start, first))))
        previous, current = start, first
        while True:
            candidates = [
                nxt for nxt in adjacency[current]
                if nxt != previous
                and tuple(sorted((current, nxt))) not in used
            ]
            if not candidates:
                break
            if len(candidates) == 1:
                nxt = candidates[0]
            else:
                # At a junction/staircase, continue as straight as
                # possible so one stroke stays one path; remaining
                # branches are traced as their own paths afterwards.
                incoming = (current[0] - previous[0],
                            current[1] - previous[1])
                in_len = math.hypot(*incoming) or 1.0

                def _straightness(nxt, current=current, incoming=incoming, in_len=in_len):
                    outgoing = (nxt[0] - current[0], nxt[1] - current[1])
                    out_len = math.hypot(*outgoing) or 1.0
                    return (incoming[0] * outgoing[0]
                            + incoming[1] * outgoing[1]) / (in_len * out_len)

                nxt = max(candidates, key=_straightness)
            used.add(tuple(sorted((current, nxt))))
            path.append(nxt)
            previous, current = current, nxt
            if current == start:
                break
        return [_point(p) for p in path]

    # Open chains first (from endpoints and junctions), then pure cycles.
    for pixel in pixels:
        if len(adjacency[pixel]) == 2:
            continue
        if not adjacency[pixel]:
            paths.append([_point(pixel), _point(pixel)])  # isolated dot
            continue
        for other in adjacency[pixel]:
            if tuple(sorted((pixel, other))) not in used:
                paths.append(_walk(pixel, other))
    for edge in list(edges):
        if edge not in used:
            paths.append(_walk(edge[0], edge[1]))
    return paths

def _arc_length(path):
    return sum(math.hypot(b[0] - a[0], b[1] - a[1])
               for a, b in zip(path, path[1:]))


def _join_fragment_paths(paths, tip_mm):
    """Join nearby contour fragments into continuous pen-down chains.

    Near-tip bands fragment into small contour dashes/diamonds around
    individual pixels.  Drawing each as its own path means hundreds of
    pen lifts; connecting each fragment to the nearest next fragment
    (within 1.5 pen tips) keeps the pen down along the band, and the
    short connectors lie inside the band the fragments came from.
    Long paths (real loops/outlines) are left untouched.
    """
    long_paths = [p for p in paths if _arc_length(p) >= 3.0 * tip_mm]
    fragments = [list(p) for p in paths if _arc_length(p) < 3.0 * tip_mm]
    if len(fragments) < 2:
        return paths
    max_gap = 1.5 * tip_mm
    joined = []
    while fragments:
        # Start each chain from its longest remaining fragment.
        start = max(range(len(fragments)),
                    key=lambda i: _arc_length(fragments[i]))
        chain = fragments.pop(start)
        if len(chain) > 2 and chain[0] == chain[-1]:
            chain = chain[:-1]
        while fragments:
            end = chain[-1]
            best = None  # (distance, fragment index, vertex index, flip)
            for idx, fragment in enumerate(fragments):
                closed = len(fragment) > 2 and fragment[0] == fragment[-1]
                vertices = fragment[:-1] if closed else fragment
                for vertex_index, vertex in enumerate(vertices):
                    if not closed and vertex_index not in (0, len(vertices) - 1):
                        continue
                    distance = math.hypot(vertex[0] - end[0],
                                          vertex[1] - end[1])
                    if best is None or distance < best[0]:
                        best = (distance, idx, vertex_index,
                                not closed and vertex_index != 0)
            if best is None or best[0] > max_gap:
                break
            _distance, idx, vertex_index, flip = best
            fragment = fragments.pop(idx)
            closed = len(fragment) > 2 and fragment[0] == fragment[-1]
            if closed:
                core = fragment[:-1]
                rotated = core[vertex_index:] + core[:vertex_index]
                chain.extend(rotated + [rotated[0]])
            elif flip:
                chain.extend(fragment[::-1])
            else:
                chain.extend(fragment)
        if len(chain) >= 2:
            joined.append(chain)
    return long_paths + joined


def _fill_levels(max_radius, tip_mm, scale, options):
    """Distance-field levels whose pen sweeps cover a component.

    A pen centred on the level set ``field = c`` (``c >= tip/2``) paints
    the band of points whose signed distance lies roughly in
    ``[c - tip/2, c + tip/2]`` and cannot paint outside the region.
    Levels therefore start at ``tip/2`` (the inset outline, covering the
    boundary band) and step inward by at most the fill spacing until
    the deepest point is within a pen radius of the last level.  This
    contour-parallel fill covers medium bands (a little wider than the
    tip up to several times it) exactly where the previous scheme
    failed: offset skeleton passes were rejected point-by-point where
    the staircase skeleton's field dipped, and horizontal hatch lines
    were phase-aligned to the eroded extent, so a band whose deep
    interior fell between scanlines got no hatch at all.
    """
    radius = tip_mm / 2.0
    # A quarter-pixel margin for medium bands: the sampled distance
    # field oscillates by up to a pixel along diagonal/curved edges, so
    # a level exactly at the pen radius fragments into dashes and
    # leaves scalloped gaps.  Large filled regions do not fragment, so
    # they keep the exact radius level and pay no extra-ink margin.
    margin = (0.25 * scale if max_radius <= 1.75 * tip_mm
              else 0.125 * scale)
    levels = [max(0.0, radius - margin)]
    if not options.fill_wide_regions:
        return levels
    # Medium bands need the tighter spacing; large filled regions
    # cover reliably at 0.75x tip with half the passes.
    default_spacing = (0.5 if max_radius <= 1.75 * tip_mm else 0.75) * tip_mm
    spacing = options.fill_spacing_mm or default_spacing
    # Wider spacing leaves uncovered stripes between passes once field
    # sampling error is included; exact mode caps it instead of
    # silently gapping.  (0.75x tip spacing measured recall ~0.93 on
    # curved bands; 0.5x tip measured >=0.96.)
    spacing = min(spacing, 0.6 * tip_mm)
    # Deepest point must end within a pen radius of the last level.
    needed = max_radius - radius
    while levels[-1] < needed - 1e-9:
        nxt = levels[-1] + spacing
        if nxt >= needed:
            # Final pass halfway into the remaining uncovered depth so
            # its sweep overlaps the previous band instead of merely
            # touching it, but keep the level below the sampled field
            # maximum so a contour actually exists there.
            nxt = min(needed + 0.5 * spacing,
                      max_radius - 0.25 * scale)
            if nxt <= levels[-1] + 1e-9:
                break
        levels.append(float(nxt))
    return levels


def _fallback_paths(mask, field, scale, image_height, tolerance):
    """Centre-line (or single dot) paths guaranteeing a component marks.

    Used whenever the primary strategy yields nothing for a component:
    exact mode must never lose a component silently.
    """
    paths = []
    for path in _trace_skeleton(_thin(mask), scale, image_height):
        simplified = _simplify(path, tolerance)
        if len(simplified) >= 2:
            paths.append(simplified)
    if paths:
        return paths
    if mask.any():
        row, col = np.unravel_index(int(np.argmax(field)), field.shape)
        point = ((col + 0.5) * scale, (image_height - row - 0.5) * scale)
        return [[point, point]]
    return []


def _component_paths(mask, tip_mm, scale, image_height, options):
    """Paths for one connected component (mask already cropped).

    Returns ``(paths, used_fallback)``.
    """
    field = _signed_distance_mm(mask, scale)
    radius = tip_mm / 2.0
    max_radius = float(field.max()) if mask.any() else 0.0
    tolerance = options.simplify_tolerance_mm
    paths = []
    if max_radius <= radius + 0.02 * scale:
        # Thin stroke (or barely tip-wide): one centre-line.  An inset
        # outline here would degenerate into tiny loops/dots.
        paths = _fallback_paths(mask, field, scale, image_height, tolerance)
        return paths, False

    # Contour-parallel passes: the inset outline plus, when filling,
    # deeper level sets.  A medium band (tip < width < ~2.5x tip) is
    # covered by the outline loop alone or with one inner loop, in any
    # orientation (horizontal, diagonal, curved ring), because the two
    # sides of the loop are exactly the parallel passes the band needs.
    contour_paths = []
    for level in _fill_levels(max_radius, tip_mm, scale, options):
        for contour in _marching_squares(field, level, scale, image_height):
            closed = len(contour) > 2 and math.hypot(
                contour[0][0] - contour[-1][0],
                contour[0][1] - contour[-1][1]) < 1e-6
            simplified = _simplify(contour, tolerance, closed=closed)
            if len(simplified) >= 2:
                contour_paths.append(simplified)
    contour_paths = _join_fragment_paths(contour_paths, tip_mm)
    paths.extend(contour_paths)
    # Medium bands also get their centre-line when the skeleton stays
    # at least a pen radius from the edge almost everywhere: the pen
    # disk then stays inside the band and fills scalloped gaps between
    # contour passes on curved/diagonal strokes.
    if options.fill_wide_regions and max_radius <= 1.75 * tip_mm:
        skeleton = _thin(mask)
        if skeleton.any():
            skeleton_field = field[skeleton]
            if float(np.percentile(skeleton_field, 10)) \
                    >= radius - 0.25 * scale:
                centreline = []
                for path in _trace_skeleton(skeleton, scale, image_height):
                    simplified = _simplify(path, tolerance)
                    if len(simplified) >= 2:
                        centreline.append(simplified)
                if centreline:
                    # Tiny contour dashes around individual pixels add
                    # hundreds of pen lifts for no coverage the
                    # centre-line does not already provide.
                    kept = [path for path in contour_paths
                            if _arc_length(path) >= tip_mm]
                    paths = kept + centreline
    # Thin protrusions farther than a pen radius from the filled region
    # still need their own centre-line; nothing is dropped.
    eroded = field >= radius - 1e-9
    dist_to_eroded = cv2.distanceTransform(
        (~eroded).astype(np.uint8), cv2.DIST_L2, 5)
    residual = mask & ~eroded & ((dist_to_eroded - 0.5) * scale
                                  > radius + 0.02 * scale)
    if residual.any():
        for path in _trace_skeleton(_thin(residual), scale, image_height):
            simplified = _simplify(path, tolerance)
            if len(simplified) >= 2:
                paths.append(simplified)
    if not paths:
        return _fallback_paths(mask, field, scale, image_height,
                               tolerance), True
    return paths, False


def _mask_paths(mask, tip_mm, scale, image_height, options, stats):
    """Convert one colour mask to paths; update component *stats*.

    The filled-vs-centre-line decision is made per connected component
    from its actual inscribed radius versus the pen tip, and documented
    in the report statistics.  No component is removed for being small.
    """
    mask = mask.astype(bool)
    if not mask.any():
        return []
    field = _signed_distance_mm(mask, scale)
    radius = tip_mm / 2.0
    count, comp_labels, comp_stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8)
    paths = []
    for comp in range(1, count):
        x0 = int(comp_stats[comp, cv2.CC_STAT_LEFT])
        y0 = int(comp_stats[comp, cv2.CC_STAT_TOP])
        comp_w = int(comp_stats[comp, cv2.CC_STAT_WIDTH])
        comp_h = int(comp_stats[comp, cv2.CC_STAT_HEIGHT])
        comp_mask_full = comp_labels == comp
        max_radius = float(field[comp_mask_full].max())
        filled = max_radius > radius + 0.02 * scale
        stats['filled' if filled else 'centerline'] += 1
        if max_radius < radius - 1e-9:
            stats['thin'] += 1
        if max(comp_w, comp_h) * scale < tip_mm:
            stats['tiny'] += 1
        # Crop with a 2px margin so distance/outline maths sees the
        # component's true surroundings, then offset paths back.
        pad = 2
        cx0, cy0 = max(0, x0 - pad), max(0, y0 - pad)
        cx1 = min(mask.shape[1], x0 + comp_w + pad)
        cy1 = min(mask.shape[0], y0 + comp_h + pad)
        local = comp_mask_full[cy0:cy1, cx0:cx1]
        local_h = cy1 - cy0
        dx = cx0 * scale
        dy = (image_height - cy1) * scale
        comp_paths, used_fallback = _component_paths(
            local, tip_mm, scale, local_h, options)
        if used_fallback:
            stats['fallback'] = stats.get('fallback', 0) + 1
        if not comp_paths:
            # Must not happen (_component_paths falls back to a
            # centre-line/dot), but never let a component vanish
            # silently if it somehow does.
            stats['fallback'] = stats.get('fallback', 0) + 1
            local_field = _signed_distance_mm(local, scale)
            comp_paths = _fallback_paths(
                local, local_field, scale, local_h,
                options.simplify_tolerance_mm)
        for path in comp_paths:
            paths.append([(x + dx, y + dy) for x, y in path])
    return paths


# --------------------------------------------------------------------------
# Fidelity measurement (render paths back and compare with target masks)
# --------------------------------------------------------------------------

def _render_mask(paths, tip_mm, extent, cell):
    """Rasterise *paths* at pen-tip width on a grid of *cell* mm.

    The pen is modelled as a disk swept along each segment: path
    centrelines are marked on a supersampled grid and a cell counts as
    painted when its centre lies within a pen radius of a centreline
    (distance transform).  PIL/OpenCV thick-line renderers either
    under-paint short zigzag segments or over-paint joints, which made
    the fidelity report misstate coverage by several percent.
    """
    grid_w = max(1, int(math.ceil(extent[0] / cell)))
    grid_h = max(1, int(math.ceil(extent[1] / cell)))
    # Odd supersampling so a subcell centre coincides with each cell
    # centre; reduced for very large grids to bound memory.
    supersample = 5
    while supersample > 1 and grid_w * grid_h * supersample ** 2 > 64_000_000:
        supersample -= 2
    sub = cell / supersample
    sub_w, sub_h = grid_w * supersample, grid_h * supersample
    canvas = np.ones((sub_h, sub_w), dtype=np.uint8)
    for path in paths:
        if not path:
            continue
        points = np.array(
            [(x / sub - 0.5, sub_h - y / sub - 0.5) for x, y in path],
            dtype=np.float64)
        if len(points) == 1:
            dense = points
        else:
            starts = points[:-1]
            deltas = points[1:] - starts
            lengths = np.hypot(deltas[:, 0], deltas[:, 1])
            counts = np.maximum(1, np.ceil(lengths).astype(int))
            total = int(counts.sum())
            if total == 0:
                dense = points
            else:
                segment_index = np.repeat(np.arange(len(counts)), counts)
                within = (np.arange(total)
                          - np.repeat(np.cumsum(counts) - counts, counts))
                fraction = within / counts[segment_index]
                dense = (starts[segment_index]
                         + deltas[segment_index] * fraction[:, None])
                dense = np.vstack([dense, points[-1]])
        cols = np.rint(dense[:, 0]).astype(int)
        rows = np.rint(dense[:, 1]).astype(int)
        inside = (cols >= 0) & (cols < sub_w) & (rows >= 0) & (rows < sub_h)
        canvas[rows[inside], cols[inside]] = 0
    if not np.any(canvas == 0):
        return np.zeros((grid_h, grid_w), dtype=bool)
    distance = cv2.distanceTransform(canvas, cv2.DIST_L2, 5) * sub
    offset = supersample // 2
    return (distance <= tip_mm / 2.0)[offset::supersample,
                                       offset::supersample][:grid_h, :grid_w]


def _boundary(mask):
    eroded = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8))
    return mask & (eroded == 0)


def _mask_metrics(target, rendered, cell):
    """IoU/recall/precision and boundary deviation for two masks."""
    tp = int(np.count_nonzero(target & rendered))
    fp = int(np.count_nonzero(rendered & ~target))
    fn = int(np.count_nonzero(target & ~rendered))
    iou = tp / (tp + fp + fn) if (tp + fp + fn) else 1.0
    recall = tp / (tp + fn) if (tp + fn) else 1.0
    precision = tp / (tp + fp) if (tp + fp) else 1.0

    target_b = _boundary(target)
    rendered_b = _boundary(rendered)
    if target_b.any() and rendered_b.any():
        dist_to_rendered = cv2.distanceTransform(
            (~rendered_b).astype(np.uint8), cv2.DIST_L2, 5) * cell
        dist_to_target = cv2.distanceTransform(
            (~target_b).astype(np.uint8), cv2.DIST_L2, 5) * cell
        samples = np.concatenate([
            dist_to_rendered[target_b], dist_to_target[rendered_b]])
        mean_dev = float(np.mean(samples))
        max_dev = float(np.max(samples))
    elif not target_b.any() and not rendered_b.any():
        mean_dev = max_dev = 0.0
    else:
        mean_dev = max_dev = float(math.hypot(*target.shape) * cell)
    return {
        'tp': tp, 'fp': fp, 'fn': fn, 'iou': iou, 'recall': recall,
        'precision': precision, 'boundary_mean_mm': mean_dev,
        'boundary_max_mm': max_dev,
    }


def evaluate_fidelity(layers, labels, markers, extent, scale, options=None):
    """Measure *layers* against target *labels* (marker index per pixel).

    Usable for any converter's layers, which is how exact mode is compared
    numerically with the heuristic converter.  Returns (overall metrics
    dict, per-layer LayerFidelity list, cell_mm used).
    """
    options = options or ExactOptions()
    image_h, image_w = labels.shape
    tips = [float(getattr(layer, 'tip_mm', 0.8) or 0.8) for layer in layers]
    min_tip = min(tips) if tips else 0.8
    cell = options.fidelity_cell_mm or min(scale / 2.0, min_tip / 4.0)
    cell = max(cell, 0.005)
    # Cap the grid at ~16M cells; the cell actually used is reported.
    while (extent[0] / cell) * (extent[1] / cell) > 16_000_000:
        cell *= 1.25

    grid_w = max(1, int(math.ceil(extent[0] / cell)))
    grid_h = max(1, int(math.ceil(extent[1] / cell)))
    cols = np.minimum(((np.arange(grid_w) + 0.5) * cell / scale).astype(int),
                      image_w - 1)
    rows_from_bottom = np.minimum(
        ((np.arange(grid_h) + 0.5) * cell / scale).astype(int), image_h - 1)
    # Grid row 0 is the top of the drawing.
    source_rows = image_h - 1 - rows_from_bottom[::-1]
    target_labels = labels[np.ix_(source_rows, cols)]

    totals = {'tp': 0, 'fp': 0, 'fn': 0}
    boundary_weighted = 0.0
    boundary_max = 0.0
    per_layer = []

    def _accumulate(name, color, target, rendered, layer_list):
        nonlocal boundary_weighted, boundary_max
        # Align shapes if rounding produced a one-cell difference.
        h = min(target.shape[0], rendered.shape[0])
        w = min(target.shape[1], rendered.shape[1])
        metrics = _mask_metrics(target[:h, :w], rendered[:h, :w], cell)
        for key in totals:
            totals[key] += metrics[key]
        weight = metrics['tp'] + metrics['fp'] + metrics['fn']
        if weight:
            boundary_weighted += metrics['boundary_mean_mm'] * weight
            boundary_max = max(boundary_max, metrics['boundary_max_mm'])
        per_layer.append(LayerFidelity(
            name=name, color=color,
            iou=metrics['iou'], recall=metrics['recall'],
            precision=metrics['precision'],
            target_area_mm2=float(np.count_nonzero(target) * cell * cell),
            rendered_area_mm2=float(
                np.count_nonzero(rendered) * cell * cell),
            boundary_mean_mm=metrics['boundary_mean_mm'],
            boundary_max_mm=metrics['boundary_max_mm'],
            paths=sum(len(layer.paths) for layer in layer_list),
            points=sum(len(p) for layer in layer_list for p in layer.paths),
        ))

    # Map layers back to marker indices by name+colour, in order.  The
    # accounting is marker-centric, not layer-centric: a marker whose
    # target ink produced NO layer must still contribute its false
    # negatives.  (Previously such a marker was skipped entirely, so a
    # completely missing drawing reported IoU/recall/precision = 1.0.)
    marker_keys = [(m.name, m.hex_color.lower()) for m in markers]
    layers_by_marker = {idx: [] for idx in range(len(markers))}
    unmapped = []
    for layer in layers:
        key = (layer.name, str(layer.color).lower())
        marker_index = None
        for idx, candidate in enumerate(marker_keys):
            if candidate == key and not layers_by_marker[idx]:
                marker_index = idx
                break
        if marker_index is None:
            # Extra layer for an already-mapped marker, or no such
            # marker at all: its ink still counts (as coverage for its
            # marker when identifiable, else as extra ink).
            for idx, candidate in enumerate(marker_keys):
                if candidate == key:
                    marker_index = idx
                    break
        if marker_index is None:
            unmapped.append(layer)
        else:
            layers_by_marker[marker_index].append(layer)

    empty = np.zeros((grid_h, grid_w), dtype=bool)
    for idx, marker in enumerate(markers):
        target = target_labels == idx
        marker_layers = layers_by_marker[idx]
        if not target.any() and not marker_layers:
            continue
        rendered = empty.copy()
        for layer in marker_layers:
            rendered |= _render_mask(
                layer.paths, float(layer.tip_mm), extent, cell)
        _accumulate(marker.name, marker.hex_color, target, rendered,
                    marker_layers)
    for layer in unmapped:
        rendered = _render_mask(
            layer.paths, float(layer.tip_mm), extent, cell)
        _accumulate(layer.name, layer.color, empty, rendered, [layer])

    tp, fp, fn = totals['tp'], totals['fp'], totals['fn']
    overall = {
        'iou': tp / (tp + fp + fn) if (tp + fp + fn) else 1.0,
        'recall': tp / (tp + fn) if (tp + fn) else 1.0,
        'precision': tp / (tp + fp) if (tp + fp) else 1.0,
        'boundary_mean_mm': boundary_weighted / max(1, tp + fp + fn),
        'boundary_max_mm': boundary_max,
    }
    return overall, per_layer, cell


# --------------------------------------------------------------------------
# Main conversion
# --------------------------------------------------------------------------

def convert_exact(source, markers, options=None):
    """Convert an image to exact marker layers plus a fidelity report.

    *markers* are objects with ``name``, ``hex_color``, ``enabled`` and
    ``tip_mm`` attributes (``image_processing.palette.MarkerColor``).
    Layers are returned in marker order, in millimetres with the origin
    at the bottom-left of the drawing, compatible with
    ``motion_planning.plan.plan``.  Each layer carries ``exact=True`` so
    planning/plotting never joins its paths or fits arcs to them.
    """
    options = (options or ExactOptions()).validate()
    active = [m for m in (markers or []) if getattr(m, 'enabled', True)]
    if not active:
        raise ValueError('Enable at least one marker for exact conversion.')
    for marker in active:
        tip = options.tip_mm if options.tip_mm is not None \
            else float(getattr(marker, 'tip_mm', 0.8) or 0.0)
        if not math.isfinite(tip) or tip <= 0:
            raise ValueError(f'Marker {marker.name!r} has an invalid tip width.')

    report = ExactReport(simplify_tolerance_mm=options.simplify_tolerance_mm)
    image = _load_image(source, options, report)
    image_w, image_h = image.size
    scale = options.width_mm / image_w
    height_mm = image_h * scale
    extent = (float(options.width_mm), float(height_mm))
    report.scale_mm_per_px = scale
    report.extent_mm = extent
    if options.bounds_mm is not None:
        bw, bh = options.bounds_mm
        if extent[0] > bw + 1e-9 or extent[1] > bh + 1e-9:
            raise ValueError(
                f'Exact drawing {extent[0]:.2f} x {extent[1]:.2f} mm exceeds '
                f'the declared bounds {bw:.2f} x {bh:.2f} mm; refusing to '
                'clip silently. Reduce the width or enlarge the bounds.'
            )

    rgb = np.asarray(image, dtype=np.uint8)
    labels, mean_de, max_de, over = _classify(
        rgb, active, options, report, all_markers=markers)
    report.color_mean_delta_e = mean_de
    report.color_max_delta_e = max_de
    report.color_pixels_over_delta_e_10 = over
    if mean_de > 10.0:
        report.warnings.append(
            f'Mean colour match error is ΔE00 {mean_de:.1f}: the enabled '
            'markers cannot reproduce these colours closely, however '
            'exact the geometry is.'
        )

    layers = []
    total_paths = 0
    for index, marker in enumerate(active):
        mask = labels == index
        if not mask.any():
            continue
        tip = options.tip_mm if options.tip_mm is not None \
            else float(marker.tip_mm)
        stats = {'filled': 0, 'centerline': 0, 'tiny': 0, 'thin': 0,
                 'fallback': 0}
        paths = _mask_paths(mask, tip, scale, image_h, options, stats)
        report.filled_components += stats['filled']
        report.centerline_components += stats['centerline']
        report.tiny_components += stats['tiny']
        report.thin_components += stats['thin']
        report.fallback_components += stats.get('fallback', 0)
        if not paths:
            report.warnings.append(
                f'Marker {marker.name!r} has target ink but produced no '
                'paths; its ink is missing from the drawing and counted '
                'as uncovered in the fidelity report.'
            )
        total_paths += len(paths)
        if total_paths > options.max_paths:
            raise ValueError(
                f'Exact conversion produced more than {options.max_paths:,} '
                'paths (very detailed image and/or very fine pen). '
                'Increase max_paths, reduce the drawing width, or use a '
                'wider pen; nothing was silently dropped.'
            )
        if paths:
            layer = Layer(
                name=marker.name, color=marker.hex_color,
                paths=paths, tip_mm=tip,
            )
            layer.exact = True
            layer.exact_tolerance_mm = options.simplify_tolerance_mm
            layers.append(layer)

    if report.thin_components:
        report.warnings.append(
            f'{report.thin_components} component(s) are thinner than the '
            'pen tip; they are drawn as centre-lines, so ink will be '
            'wider than the source there (physical pen limit).'
        )
    if report.tiny_components:
        report.warnings.append(
            f'{report.tiny_components} component(s) are smaller than the '
            'pen tip; each is drawn as the closest possible mark rather '
            'than deleted.'
        )
    if report.fallback_components:
        report.warnings.append(
            f'{report.fallback_components} component(s) needed the '
            'centre-line fallback because the primary fill produced no '
            'paths; they are drawn, not dropped, but coverage there may '
            'be below the exact target.'
        )

    overall, per_layer, cell = evaluate_fidelity(
        layers, labels, active, extent, scale, options)
    report.iou = overall['iou']
    report.recall = overall['recall']
    report.precision = overall['precision']
    report.boundary_mean_mm = overall['boundary_mean_mm']
    report.boundary_max_mm = overall['boundary_max_mm']
    report.fidelity_cell_mm = cell
    report.layers = per_layer
    if report.ink_pixels and report.recall < 0.95:
        report.warnings.append(
            f'Fidelity warning: only {report.recall * 100:.1f}% of the '
            'target ink is covered by the generated paths; part of the '
            'image would be missing or faint in the drawing.'
        )
    for layer in layers:
        layer.exact_report_summary = report.summary()
    return ExactResult(image=image, layers=layers, extent=extent,
                       report=report, labels=labels, markers=active)


# --------------------------------------------------------------------------
# Exact G-code generation (G1 only, no arc fitting, no path joining)
# --------------------------------------------------------------------------

def _fmt_mm(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f'Cannot emit non-finite coordinate {value!r}.')
    if abs(number) < 0.0005:
        number = 0.0
    return f'{number:.3f}'


def _fmt_feed(feed):
    number = float(feed)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f'Cannot emit invalid feed rate {feed!r}.')
    return f'{number:g}'


def _comment(text):
    cleaned = ''.join(
        ch if 32 <= ord(ch) < 127 and ch not in '!~?' else '-'
        for ch in str(text))
    return cleaned.strip()[:90] or 'layer'


def _check_line(line):
    if len(line.encode('ascii')) > 127:
        raise ValueError(f'Exact G-code line exceeds the 127-byte firmware '
                         f'limit: {line!r}')
    return line


def build_exact_layer_gcode(layer, layer_index, profile, actions_for_layer,
                            bounds_mm=None):
    """G-code for one exact layer from planned *actions*.

    Every planned DRAW point is emitted as its own G1 (3-decimal mm);
    no arcs are fitted, no points are compressed away, and pen-up gaps
    are never bridged.  Coordinates outside *bounds_mm* (when given)
    are an error, never a silent clip.
    """
    profile = profile or {}
    pen_up, pen_down, _settle = pen_commands(profile)
    max_rate = profile.get('max_rate', 250.0)
    travel_speed = capped_feed(profile.get('travel_feed', max_rate), max_rate)
    draw_speed = capped_feed(profile.get('draw_feed', max_rate), max_rate)
    tolerance = getattr(layer, 'exact_tolerance_mm', None)
    header = (f'; === EXACT LAYER {layer_index + 1}: '
              f'{_comment(layer.name)} ({_comment(layer.color)})')
    if tolerance is not None:
        header += f' simplify<={float(tolerance):g}mm'
    header += ' G1-only ==='
    commands = [_check_line(header)]

    def _point(action):
        x, y = float(action.point[0]), float(action.point[1])
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError(f'Non-finite point {action.point!r} in exact layer.')
        if bounds_mm is not None:
            bw, bh = bounds_mm
            if x < -1e-9 or y < -1e-9 or x > bw + 1e-9 or y > bh + 1e-9:
                raise ValueError(
                    f'Exact point ({x:.3f}, {y:.3f}) is outside bounds '
                    f'{bw:.2f} x {bh:.2f} mm; refusing to clip silently.')
        return x, y

    pen_is_down = False
    last_feed = None
    last_xy = None
    for action in actions_for_layer or []:
        if action.op == 'PEN_UP':
            if pen_is_down:
                commands.append(pen_up)
                pen_is_down = False
        elif action.op == 'PEN_DOWN':
            if not pen_is_down:
                commands.append(pen_down)
                pen_is_down = True
        elif action.op == 'TRAVEL' and action.point is not None:
            x, y = _point(action)
            feed = capped_feed(action.feed or travel_speed, max_rate)
            if last_xy is None or (x, y) != last_xy:
                commands.append(_check_line(
                    f'G0 X{_fmt_mm(x)} Y{_fmt_mm(y)} F{_fmt_feed(feed)}'))
                last_xy = (x, y)
                last_feed = feed
        elif action.op == 'DRAW' and action.point is not None:
            x, y = _point(action)
            feed = capped_feed(action.feed or draw_speed, max_rate)
            line = f'G1 X{_fmt_mm(x)} Y{_fmt_mm(y)}'
            if feed != last_feed:
                line += f' F{_fmt_feed(feed)}'
                last_feed = feed
            commands.append(_check_line(line))
            last_xy = (x, y)
    if pen_is_down:
        commands.append(pen_up)
    return commands


def layers_to_exact_gcode(layers, profile=None, extent=None, report=None,
                          bounds_mm=None):
    """Standalone exact G-code for *layers* in drawing coordinates.

    Header comments record size, tolerance and the measured fidelity.
    Colour changes are marked with ``; PEN SWAP`` comments (the app's
    controller pauses for swaps itself when plotting interactively).
    """
    profile = profile or {}
    pen_up, pen_down, _settle = pen_commands(profile)
    max_rate = profile.get('max_rate', 250.0)
    travel_speed = capped_feed(profile.get('travel_feed', max_rate), max_rate)
    draw_speed = capped_feed(profile.get('draw_feed', max_rate), max_rate)

    lines = ['; ChromaPlot EXACT mode - G1 only, no arc fitting, no path joining']
    if extent is not None:
        lines.append(f'; Drawing {extent[0]:.3f} x {extent[1]:.3f} mm')
    if report is not None:
        lines.append(f'; Simplify tolerance <= {report.simplify_tolerance_mm:g} mm; '
                     f'source {report.used_size[0]}x{report.used_size[1]} px; '
                     f'{report.scale_mm_per_px:.5f} mm/px')
        lines.append(f'; {_comment(report.summary())}')
        lines.append(f'; Boundary deviation mean {report.boundary_mean_mm:.3f} mm '
                     f'max {report.boundary_max_mm:.3f} mm '
                     f'(grid {report.fidelity_cell_mm:.3f} mm)')
    lines.extend(['G21', 'G90', pen_up])

    for index, layer in enumerate(layers):
        if not getattr(layer, 'enabled', True) or not layer.paths:
            continue
        if index:
            lines.append(f'; PEN SWAP -> {_comment(layer.name)}')
        tolerance = getattr(layer, 'exact_tolerance_mm', None)
        header = (f'; === EXACT LAYER {index + 1}: {_comment(layer.name)} '
                  f'({_comment(layer.color)}) tip {float(layer.tip_mm):g}mm')
        if tolerance is not None:
            header += f' simplify<={float(tolerance):g}mm'
        lines.append(_check_line(header + ' ==='))
        last_feed = None
        for path in layer.paths:
            if not path:
                continue
            points = [(float(x), float(y)) for x, y in path]
            for x, y in points:
                if not (math.isfinite(x) and math.isfinite(y)):
                    raise ValueError(f'Non-finite point {(x, y)!r} in exact layer.')
                if bounds_mm is not None and (
                        x < -1e-9 or y < -1e-9
                        or x > bounds_mm[0] + 1e-9 or y > bounds_mm[1] + 1e-9):
                    raise ValueError(
                        f'Exact point ({x:.3f}, {y:.3f}) is outside bounds '
                        f'{bounds_mm[0]:.2f} x {bounds_mm[1]:.2f} mm; '
                        'refusing to clip silently.')
            lines.append(_check_line(
                f'G0 X{_fmt_mm(points[0][0])} Y{_fmt_mm(points[0][1])} '
                f'F{_fmt_feed(travel_speed)}'))
            lines.append(pen_down)
            last_feed = None
            for x, y in points[1:] or points:
                line = f'G1 X{_fmt_mm(x)} Y{_fmt_mm(y)}'
                if draw_speed != last_feed:
                    line += f' F{_fmt_feed(draw_speed)}'
                    last_feed = draw_speed
                lines.append(_check_line(line))
            lines.append(pen_up)
    lines.append(pen_up)
    return lines


def image_to_exact_gcode(source, markers, options=None, profile=None):
    """Convert an image and return ``(ExactResult, gcode_lines)``."""
    result = convert_exact(source, markers, options)
    bounds = options.bounds_mm if options is not None else None
    lines = layers_to_exact_gcode(
        result.layers, profile=profile, extent=result.extent,
        report=result.report, bounds_mm=bounds)
    return result, lines
