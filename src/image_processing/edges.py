"""Black & white (edges + tonal hatching) conversion, one black pen.

This is the second drawing mode next to the colour-layer conversion:
the picture is reduced to its edges plus cross-hatched tone (dark
masses such as hair, beard and clothing get density, light skin
stays clean) and drawn as one layer with one dark pen, so there are
never pen swaps.  Shading can be switched off for edges only.

Algorithm (chosen by measurement against Canny and XDoG on synthetic
shapes / soft shading / noisy images; see tests/test_bw_edges.py):

* One light edge-preserving bilateral pass, then a gradient in CIE
  Lab space.  Using Lab (not just luminance) means a red/green
  boundary of equal brightness is still an edge.  Gradient magnitude
  is in ΔE-per-pixel, non-maximum suppression thins it to ridges, and
  hysteresis thresholding (strong seeds + connected weak pixels)
  keeps contours connected without keeping noise.  (An earlier
  two-scale version squared off soft portrait shading into boxy
  shadow outlines; measured on a real portrait, a single fine scale
  with lower thresholds keeps eyes/brows/nose/mouth far better.)
* Thin dark features (eyes, brows, beard texture, hair strands) are
  recovered with a black-hat transform: regions much darker than
  their surround whose half-thickness stays within ~2 pen tips are
  skeletonised and merged in.  Thick filled shapes are rejected by
  the thickness guard, so a solid rectangle gains no spurious
  interior lines — its outline is the edge.
* Original black line art (text, outlines) is detected as thin dark
  strokes on a light ground and drawn as stroke *centre-lines*
  instead of the two parallel outlines an edge detector would
  otherwise produce around every stroke.
* The edge mask is cleaned (sub-tip fragments removed), thinned to a
  1-pixel skeleton, spur-pruned, traced into polylines, simplified
  within a small declared tolerance, and nearby compatible endpoints
  are joined to reduce pen lifts.

Sensitivity (0..100, default 50) moves the hysteresis thresholds
exponentially and relaxes the smoothing: higher sensitivity keeps
more, weaker detail.  A blank/white image yields an empty result
with an explanatory message, never a crash.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from image_processing.color_metrics import rgb_to_lab
from image_processing.exact_gcode import _simplify, _thin, _trace_skeleton
from image_processing.palette import hex_to_rgb
from image_processing.vectorize_common import _sort_paths, flip_image_y
from image_processing.vectorize_masks import _hatch_paths, _solid_raster_paths
from motion_planning.plan import Layer

MAX_DRAW_HEIGHT_MM = 1000.0


@dataclass
class EdgeOptions:
    """Validated options for black & white edge conversion."""

    width_mm: float = 140.0
    angle_degrees: float = 0.0
    sensitivity: float = 50.0  # 0 (only strong contours) .. 100 (all detail)
    shading: bool = True  # tonal cross-hatching in dark masses
    flip_y: bool = False  # flip source vertically before conversion
    simplify_tolerance_mm: float = 0.05
    max_pixels: int = 25_000_000
    max_dimension: int = 10_000

    def validate(self):
        def _finite(name, value):
            try:
                number = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f'Edge option {name} must be a number.') from exc
            if not math.isfinite(number):
                raise ValueError(f'Edge option {name} must be finite.')
            return number

        self.width_mm = _finite('width_mm', self.width_mm)
        if not 1.0 <= self.width_mm <= 2000.0:
            raise ValueError('Drawing width must be between 1 and 2000 mm.')
        self.angle_degrees = _finite('angle_degrees', self.angle_degrees)
        if not -360.0 <= self.angle_degrees <= 360.0:
            raise ValueError('Rotation angle must be between -360 and 360 degrees.')
        self.sensitivity = _finite('sensitivity', self.sensitivity)
        if not 0.0 <= self.sensitivity <= 100.0:
            raise ValueError('Edge sensitivity must be between 0 and 100.')
        self.shading = bool(self.shading)
        self.flip_y = bool(self.flip_y)
        self.simplify_tolerance_mm = _finite(
            'simplify_tolerance_mm', self.simplify_tolerance_mm)
        if not 0.0 <= self.simplify_tolerance_mm <= 2.0:
            raise ValueError('Simplify tolerance must be between 0 and 2 mm.')
        if int(self.max_pixels) < 10_000:
            raise ValueError('Edge max_pixels safety limit is too small.')
        if int(self.max_dimension) < 128:
            raise ValueError('Edge max_dimension safety limit is too small.')
        return self


@dataclass
class EdgeReport:
    """Structured report for one black & white edge conversion."""

    source_size: tuple = (0, 0)
    used_size: tuple = (0, 0)
    resized: bool = False
    scale_mm_per_px: float = 0.0
    extent_mm: tuple = (0.0, 0.0)
    sensitivity: float = 50.0
    pen_name: str = ''
    pen_color: str = ''
    pen_tip_mm: float = 0.0
    fallback_pen: bool = False
    line_art_detected: bool = False
    shading: bool = True
    hatch_paths: int = 0
    filled_regions: int = 0
    filled_paths: int = 0
    edge_pixels: int = 0
    paths: int = 0
    points: int = 0
    ink_length_mm: float = 0.0
    message: str = ''
    warnings: list = field(default_factory=list)

    def summary(self):
        """One-line human summary suitable for a status bar."""
        if self.message:
            return self.message
        return (
            f'Black & white edges'
            f'{" + shading" if self.shading and self.hatch_paths else ""}: '
            f'{self.paths:,} paths · '
            f'{self.ink_length_mm / 1000.0:.2f} m of ink · '
            f'pen {self.pen_name} · sensitivity {self.sensitivity:g}'
        )


@dataclass
class EdgeResult:
    """Result of :func:`convert_edges` (``layers`` may be empty)."""

    image: object
    layers: list
    extent: tuple
    report: EdgeReport
    edge_mask: object = None


# --------------------------------------------------------------------------
# Pen selection
# --------------------------------------------------------------------------

def _is_black_marker(marker):
    words = {
        w for w in ''.join(
            c.lower() if c.isalpha() else ' ' for c in str(marker.name)
        ).split() if w
    }
    return 'black' in words


def select_edge_pen(markers):
    """Return ``(pen, fallback)``: enabled Black, else darkest enabled.

    ``fallback`` is True when no enabled marker is actually black, so
    the UI/report can warn that another pen will be used.
    """
    enabled = [m for m in (markers or []) if getattr(m, 'enabled', True)]
    if not enabled:
        raise ValueError(
            'Enable at least one marker on the Marker Palette page; '
            'black & white mode needs a dark pen.')
    for marker in enabled:
        if _is_black_marker(marker):
            return marker, False

    def darkness(marker):
        lab = rgb_to_lab(
            np.array([hex_to_rgb(marker.hex_color)], dtype=np.uint8)
            .reshape(1, 1, 3)).reshape(3)
        return float(lab[0])  # CIE L*: lower is darker

    return min(enabled, key=darkness), True


# --------------------------------------------------------------------------
# Image loading (EXIF, transparency, rotation, safety cap)
# --------------------------------------------------------------------------

def _load_image(source, options, report):
    """Load *source* (path / PIL image / RGB ndarray) as an RGB image.

    EXIF orientation is honoured, transparency is composited over
    paper white, and the original resolution is kept unless the
    documented safety limits are exceeded (then the report says so).
    """
    if isinstance(source, np.ndarray):
        arr = np.asarray(source)
        if arr.ndim == 2:
            arr = np.repeat(arr[:, :, None], 3, axis=2)
        if arr.ndim != 3 or arr.shape[2] not in (3, 4):
            raise ValueError('Edge conversion needs an RGB/RGBA image array.')
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        image = Image.fromarray(arr, 'RGBA' if arr.shape[2] == 4 else 'RGB')
    elif isinstance(source, Image.Image):
        image = source.copy()
    else:
        path = Path(source)
        if path.suffix.lower() == '.svg':
            raise ValueError(
                'Black & white mode accepts raster images: '
                'PNG, JPG, BMP, WEBP, TIFF.')
        if not path.is_file():
            raise ValueError(f'Image file not found: {path}')
        try:
            with Image.open(path) as opened:
                image = ImageOps.exif_transpose(opened)
                image.load()
        except Image.DecompressionBombError as exc:
            raise ValueError('Image is too large to load safely.') from exc

    report.source_size = image.size
    if image.mode in ('RGBA', 'LA') or (
            image.mode == 'P' and 'transparency' in image.info):
        rgba = image.convert('RGBA')
        paper = Image.new('RGBA', rgba.size, (255, 255, 255, 255))
        image = Image.alpha_composite(paper, rgba).convert('RGB')
    else:
        image = image.convert('RGB')

    if options.flip_y:
        image = flip_image_y(image)

    if options.angle_degrees % 360:
        # Bicubic rotation: edge positions matter here, not exact
        # source colours, and stair-stepped edges would trace badly.
        image = image.rotate(
            -options.angle_degrees, expand=True, fillcolor=(255, 255, 255),
            resample=Image.Resampling.BICUBIC,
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
            f'{new_size[0]}x{new_size[1]} by the safety limit '
            f'(max {options.max_pixels:,} pixels / '
            f'{options.max_dimension} px).')
    report.used_size = image.size
    return image


# --------------------------------------------------------------------------
# Edge detection
# --------------------------------------------------------------------------

def _thresholds(sensitivity):
    """Hysteresis (low, high) gradient thresholds in ΔE per pixel."""
    # Exponential map: 0 -> 9.8, 50 -> ~2.3, 100 -> 0.55 ΔE/px.
    # Portrait features (eye/brow/mouth against skin) peak near
    # 2-4 ΔE/px after light smoothing; the previous map (50 -> 3.2)
    # lost them at the default sensitivity.
    high = 9.8 * (0.55 / 9.8) ** (sensitivity / 100.0)
    return 0.45 * high, high


def _gradient_ridges(lab, sigma):
    """Gradient magnitude (ΔE/px) after non-maximum suppression."""
    blurred = cv2.GaussianBlur(lab, (0, 0), sigma) if sigma > 0 else lab
    gx = np.zeros(lab.shape[:2], dtype=np.float32)
    gy = np.zeros(lab.shape[:2], dtype=np.float32)
    # Structure tensor over Lab channels gives the dominant gradient
    # direction even for isoluminant colour boundaries.
    sxx = np.zeros(lab.shape[:2], dtype=np.float32)
    syy = np.zeros(lab.shape[:2], dtype=np.float32)
    sxy = np.zeros(lab.shape[:2], dtype=np.float32)
    mag_sq = np.zeros(lab.shape[:2], dtype=np.float32)
    for channel in range(3):
        plane = blurred[:, :, channel]
        dx = cv2.Sobel(plane, cv2.CV_32F, 1, 0, ksize=3, scale=1.0 / 8.0)
        dy = cv2.Sobel(plane, cv2.CV_32F, 0, 1, ksize=3, scale=1.0 / 8.0)
        if channel == 0:
            gx, gy = dx, dy
        sxx += dx * dx
        syy += dy * dy
        sxy += dx * dy
        mag_sq += dx * dx + dy * dy
    magnitude = np.sqrt(mag_sq)
    # Dominant direction from the tensor; fall back to the L gradient
    # where the tensor is isotropic (corners).
    theta = 0.5 * np.arctan2(2.0 * sxy, sxx - syy)
    dir_x = np.cos(theta)
    dir_y = np.sin(theta)
    # Tensor direction is defined modulo pi and can point along the
    # edge when sxx<syy dominates; align it with the L gradient where
    # that gradient is meaningful, else pick the axis of larger spread.
    flip = (dir_x * gx + dir_y * gy) < 0
    dir_x = np.where(flip, -dir_x, dir_x)
    dir_y = np.where(flip, -dir_y, dir_y)

    # Non-maximum suppression along the gradient direction, sampled
    # with bilinear interpolation one pixel either side.
    height, width = magnitude.shape
    cols, rows = np.meshgrid(
        np.arange(width, dtype=np.float32),
        np.arange(height, dtype=np.float32))
    def _sample(xs, ys):
        return cv2.remap(
            magnitude, xs.astype(np.float32), ys.astype(np.float32),
            cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    ahead = _sample(cols + dir_x, rows + dir_y)
    behind = _sample(cols - dir_x, rows - dir_y)
    keep = (magnitude >= ahead) & (magnitude >= behind)
    ridges = np.where(keep, magnitude, 0.0).astype(np.float32)
    ridges[0, :] = ridges[-1, :] = 0.0
    ridges[:, 0] = ridges[:, -1] = 0.0
    return ridges


def _hysteresis(ridges, low, high):
    """Keep weak ridge pixels connected (8-conn.) to a strong pixel."""
    strong = ridges >= high
    if not strong.any():
        return np.zeros(ridges.shape, dtype=bool)
    weak = ridges >= low
    count, labels = cv2.connectedComponents(
        weak.astype(np.uint8), connectivity=8)
    if count <= 1:
        return strong
    keep_labels = np.unique(labels[strong])
    keep_labels = keep_labels[keep_labels > 0]
    return np.isin(labels, keep_labels)


def _noise_factor(rgb):
    """Threshold multiplier for noisy images (1.0 for clean photos).

    Median absolute Laplacian is ~0-4 on clean/flat images and on the
    reference portrait, but ~24 under σ=6 Gaussian noise — where the
    low portrait thresholds would otherwise trace noise everywhere.
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    laplacian = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    mad = float(np.median(np.abs(laplacian - np.median(laplacian))))
    return float(min(2.2, max(1.0, mad / 10.0)))


def _dark_feature_skeleton(lightness, sensitivity, tip_px, noise=1.0):
    """Centre-lines of thin dark features (eyes, brows, beard, hair).

    A black-hat transform finds regions darker than their surround;
    only components whose half-thickness is within ~2.2 pen tips are
    kept, so filled shapes (whose outline the gradient already
    found) contribute no interior skeleton.  Returns a boolean mask.
    """
    kernel_px = int(round(7.0 * tip_px))
    kernel_px = max(11, min(41, kernel_px | 1))  # odd, bounded
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (kernel_px, kernel_px))
    light_u8 = np.clip(lightness * 2.55, 0, 255).astype(np.uint8)
    blackhat = cv2.morphologyEx(light_u8, cv2.MORPH_BLACKHAT, kernel)
    # ΔL threshold: 14 at sensitivity 0, 8 at 50, 2 at 100.
    threshold = max(2.0, 14.0 - 0.12 * sensitivity) * noise * 2.55
    dark = blackhat > threshold
    if not dark.any():
        return dark
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        dark.astype(np.uint8), connectivity=8)
    if count <= 1:
        return np.zeros_like(dark)
    distance = cv2.distanceTransform(
        dark.astype(np.uint8), cv2.DIST_L2, 5)
    max_half_px = max(3.0, 2.2 * tip_px)
    min_area = max(8, int(round((1.2 * tip_px) ** 2)))
    keep = np.zeros(count, dtype=bool)
    for comp in range(1, count):
        if int(stats[comp, cv2.CC_STAT_AREA]) < min_area:
            continue
        if float(distance[labels == comp].max(initial=0.0)) > max_half_px:
            continue  # filled shape, not a thin feature
        keep[comp] = True
    keep[0] = False
    features = keep[labels]
    if not features.any():
        return features
    return _thin(features)


def _edge_mask(rgb, sensitivity, tip_px):
    """Boolean edge mask for an RGB uint8 image.

    One fine gradient scale (sigma tied to the pen tip so detail far
    below the tip is not traced) plus thin dark-feature centre-lines.
    """
    # One light edge-preserving pass: two strong passes (the old
    # recipe) erased eye/mouth detail on real portraits before the
    # gradient ever saw it.
    noise = _noise_factor(rgb)
    sigma_color = (42.0 - 0.34 * sensitivity) * noise  # 42 -> 25 -> 8
    smooth = cv2.bilateralFilter(rgb, 5, sigma_color, 5)
    if noise > 1.5:
        smooth = cv2.bilateralFilter(smooth, 5, sigma_color, 5)
    lab = rgb_to_lab(smooth).astype(np.float32)

    low, high = _thresholds(sensitivity)
    # Stronger smoothing does most of the noise rejection; scaling
    # thresholds by the full factor would also erase soft edges.
    low, high = low * noise ** 0.5, high * noise ** 0.5
    sigma_fine = float(min(1.1, max(0.55, 0.24 * tip_px)))
    fine = _hysteresis(_gradient_ridges(lab, sigma_fine), low, high)
    features = _dark_feature_skeleton(
        lab[:, :, 0], sensitivity, tip_px, noise=noise)
    return fine | features


def _dark_stroke_mask(lab_lightness, tip_px):
    """Detect original thin dark line art; return its mask or None.

    Line art = a light ground with a modest fraction of dark pixels
    whose strokes are thin (distance-transform width within a few pen
    tips).  Large filled black areas are *not* line art: their
    outline is the edge, which the gradient detector already finds.
    """
    paper = float(np.percentile(lab_lightness, 95))
    if paper < 65.0:
        return None  # no light ground to speak of
    threshold = min(45.0, paper - 35.0)
    dark = lab_lightness < threshold
    fraction = float(dark.mean())
    if not 0.0005 <= fraction <= 0.40:
        return None
    light_fraction = float((lab_lightness > paper - 12.0).mean())
    if light_fraction < 0.45:
        return None
    distance = cv2.distanceTransform(
        dark.astype(np.uint8), cv2.DIST_L2, 5)
    widths = 2.0 * distance[dark]
    # 80th-percentile stroke width must stay thin; junctions and
    # serifs widen locally, hence a percentile rather than the max.
    if float(np.percentile(widths, 80)) > max(4.0 * tip_px, 9.0):
        return None
    return dark


# --------------------------------------------------------------------------
# Mask cleanup and path building
# --------------------------------------------------------------------------

def _remove_small_components(mask, min_px):
    """Drop components too small to be a drawable stroke fragment."""
    if min_px <= 1 or not mask.any():
        return mask
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8)
    if count <= 1:
        return mask
    keep = np.ones(count, dtype=bool)
    keep[0] = False  # label 0 is the background, never an edge
    for comp in range(1, count):
        area = int(stats[comp, cv2.CC_STAT_AREA])
        width = int(stats[comp, cv2.CC_STAT_WIDTH])
        height = int(stats[comp, cv2.CC_STAT_HEIGHT])
        if area < min_px and math.hypot(width, height) < min_px:
            keep[comp] = False
    if keep.all():
        return mask
    return keep[labels]


def _prune_spurs(skeleton, max_spur_px):
    """Remove short endpoint branches (thinning artefacts) iteratively."""
    if max_spur_px < 1:
        return skeleton
    skeleton = skeleton.copy()
    kernel = np.ones((3, 3), np.uint8)
    kernel[1, 1] = 0
    for _ in range(4):
        neighbours = cv2.filter2D(
            skeleton.astype(np.uint8), -1, kernel,
            borderType=cv2.BORDER_CONSTANT)
        endpoints = np.argwhere(skeleton & (neighbours == 1))
        if len(endpoints) == 0:
            break
        removed = False
        pixels = {tuple(p) for p in np.argwhere(skeleton)}
        degree = {
            p: sum((p[0] + dr, p[1] + dc) in pixels
                   for dr in (-1, 0, 1) for dc in (-1, 0, 1)
                   if dr or dc)
            for p in pixels
        }
        for start in (tuple(p) for p in endpoints):
            if start not in pixels:
                continue
            branch = [start]
            previous, current = None, start
            while True:
                nxt = [
                    (current[0] + dr, current[1] + dc)
                    for dr in (-1, 0, 1) for dc in (-1, 0, 1)
                    if (dr or dc)
                    and (current[0] + dr, current[1] + dc) in pixels
                    and (current[0] + dr, current[1] + dc) != previous
                ]
                if len(nxt) != 1:
                    break
                previous, current = current, nxt[0]
                if degree[current] != 2:
                    break
                branch.append(current)
                if len(branch) > max_spur_px:
                    break
            # branch ends at a junction (degree != 2 current) and is
            # short: it is a spur, not a real stroke ending.
            if (len(branch) <= max_spur_px
                    and degree.get(current, 0) >= 3):
                for pixel in branch:
                    if pixel in pixels:
                        pixels.discard(pixel)
                        skeleton[pixel] = False
                        removed = True
        if not removed:
            break
    return skeleton


def _path_length(path):
    return sum(math.hypot(b[0] - a[0], b[1] - a[1])
               for a, b in zip(path, path[1:]))


def _join_endpoints(paths, max_gap_mm, relaxed=False):
    """Join open paths whose endpoints nearly meet, direction permitting.

    A grid hash keeps this near-linear for thousands of paths.  Closed
    loops are never joined.  The connector drawn across the gap is at
    most ``max_gap_mm`` (about one pen tip), i.e. inside the ink the
    two stroke ends already lay down.  ``relaxed`` (line art) accepts
    a T-junction where only one stroke heads across the gap and the
    other merely does not head sharply away: skeleton branches stop
    1-2 px short of their junction, and a pen lift there leaves a
    visible ink gap on paper.
    """
    if max_gap_mm <= 0 or len(paths) < 2:
        return paths

    def _closed(path):
        return len(path) >= 4 and math.hypot(
            path[0][0] - path[-1][0], path[0][1] - path[-1][1]) <= 0.01

    def _tangent(path, at_start):
        if at_start:
            a, b = path[0], path[min(3, len(path) - 1)]
            vx, vy = a[0] - b[0], a[1] - b[1]  # pointing out of the path
        else:
            a, b = path[-1], path[max(0, len(path) - 4)]
            vx, vy = a[0] - b[0], a[1] - b[1]
        norm = math.hypot(vx, vy)
        return (vx / norm, vy / norm) if norm > 1e-9 else (0.0, 0.0)

    paths = [list(p) for p in paths]
    changed = True
    rounds = 0
    while changed and rounds < 8:
        changed = False
        rounds += 1
        cell = max_gap_mm
        grid = {}
        for idx, path in enumerate(paths):
            if _closed(path) or len(path) < 2:
                continue
            for at_start, point in ((True, path[0]), (False, path[-1])):
                key = (int(point[0] // cell), int(point[1] // cell))
                grid.setdefault(key, []).append((idx, at_start, point))
        used = set()
        merges = []
        for idx, path in enumerate(paths):
            if idx in used or _closed(path) or len(path) < 2:
                continue
            for at_start, point in ((True, path[0]), (False, path[-1])):
                if idx in used:
                    break
                kx, ky = int(point[0] // cell), int(point[1] // cell)
                best = None
                for gx in (kx - 1, kx, kx + 1):
                    for gy in (ky - 1, ky, ky + 1):
                        for jdx, j_start, other in grid.get((gx, gy), ()):
                            if jdx == idx or jdx in used:
                                continue
                            dist = math.hypot(
                                other[0] - point[0], other[1] - point[1])
                            if dist > max_gap_mm:
                                continue
                            if best is None or dist < best[0]:
                                best = (dist, jdx, j_start, other)
                if best is None:
                    continue
                dist, jdx, j_start, other = best
                # Coincident endpoints are a skeleton junction: joining
                # them draws no connector at all, so the direction
                # check (meant for real gaps) must not veto the merge
                # and force a pen lift exactly on the junction.
                if dist > 0.05:
                    connector = ((other[0] - point[0]) / dist,
                                 (other[1] - point[1]) / dist)
                    t_here = _tangent(path, at_start)
                    t_there = _tangent(paths[jdx], j_start)
                    # Both strokes should be heading toward each other
                    # (or at least not sharply away) across the gap.
                    align_here = (t_here[0] * connector[0]
                                  + t_here[1] * connector[1])
                    align_there = -(t_there[0] * connector[0]
                                    + t_there[1] * connector[1])
                    if relaxed:
                        if (max(align_here, align_there) < 0.5
                                or min(align_here, align_there) < -0.5):
                            continue
                    elif align_here < 0.2 or align_there < 0.2:
                        continue
                merges.append((idx, at_start, jdx, j_start))
                used.add(idx)
                used.add(jdx)
        if not merges:
            break
        merged_into = {}
        consumed = set()
        for idx, at_start, jdx, j_start in merges:
            first = paths[idx][::-1] if at_start else paths[idx]
            second = paths[jdx] if j_start else paths[jdx][::-1]
            merged_into[idx] = first + second
            consumed.add(jdx)
        paths = [
            merged_into.get(idx, path)
            for idx, path in enumerate(paths) if idx not in consumed
        ]
        changed = True
    return paths


def _extend_endpoints_to_paths(paths, max_gap_mm, overlap_mm=0.30,
                               ink_mask=None, scale=None,
                               image_height=None):
    """Extend open endpoints that stop just short of another path.

    ``_join_endpoints`` only merges endpoint-to-endpoint.  Skeleton
    branches also stop 1-3 px short of the *side* of the stroke they
    meet (a T-junction: ear outline meeting the head, nose outline
    meeting the muzzle line), and smoothing can pull an endpoint a
    fraction of a millimetre off that stroke.  With a real ballpoint
    line narrower than the nominal tip, that fraction shows on paper
    as a visible gap at the junction.

    Each open endpoint whose nearest point on another path lies
    within ``max_gap_mm``, roughly in the direction the stroke is
    already heading, is extended to that point plus an overlap so
    the ink actually merges.  Endpoints already touching the other
    stroke are extended along their own tangent by the same overlap
    (v13): on the v12 Mickey paper result the paths met exactly at
    the ear/head junctions (27 junction endpoints within 0.15 mm of
    another stroke, overshoot 0-0.12 mm) yet a visible gap remained,
    because a ballpoint lays little ink in the first fraction of a
    millimetre after pen-down and lifts cleanly at stroke end, so
    two strokes that merely touch at a point do not merge on paper.
    Crossing the junction by ~0.3 mm puts that weak ink on top of
    the other stroke instead.  When the original ink mask is known
    (line art), the extension must run through ink (dilated by half
    a tip) for most of its length, so a genuine termination near
    another line — a smile corner that really ends — is not
    invented into a junction.  Returns ``(paths, extended_count)``.
    """
    if max_gap_mm <= 0 or len(paths) < 2:
        return paths, 0
    paths = [list(path) for path in paths]

    def _closed(path):
        return len(path) >= 4 and math.hypot(
            path[0][0] - path[-1][0], path[0][1] - path[-1][1]) <= 0.01

    # Segment index: sample every segment into a grid so the nearest
    # segment lookup stays cheap on thousands of paths.
    cell = max_gap_mm
    grid = {}
    for idx, path in enumerate(paths):
        for a, b in zip(path, path[1:]):
            length = math.hypot(b[0] - a[0], b[1] - a[1])
            steps = max(1, int(length / cell) + 1)
            for step in range(steps + 1):
                x = a[0] + (b[0] - a[0]) * step / steps
                y = a[1] + (b[1] - a[1]) * step / steps
                key = (int(x // cell), int(y // cell))
                grid.setdefault(key, []).append((idx, a, b))

    ink_near = None
    if ink_mask is not None and scale and image_height:
        radius_px = max(1, int(round(0.3 / scale)))
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * radius_px + 1, 2 * radius_px + 1))
        ink_near = cv2.dilate(
            ink_mask.astype(np.uint8), kernel) > 0

    def _through_ink(start, end):
        if ink_near is None:
            return True
        height, width = ink_near.shape
        samples = 9
        hits = 0
        for i in range(samples):
            x = start[0] + (end[0] - start[0]) * i / (samples - 1)
            y = start[1] + (end[1] - start[1]) * i / (samples - 1)
            col = int(round(x / scale - 0.5))
            row = int(round(image_height - 0.5 - y / scale))
            if 0 <= row < height and 0 <= col < width \
                    and ink_near[row, col]:
                hits += 1
        return hits >= 0.6 * samples

    extended = 0
    for idx, path in enumerate(paths):
        if _closed(path) or len(path) < 2:
            continue
        for at_start in (True, False):
            point = path[0] if at_start else path[-1]
            anchor = (path[min(3, len(path) - 1)] if at_start
                      else path[max(0, len(path) - 4)])
            tx, ty = point[0] - anchor[0], point[1] - anchor[1]
            norm = math.hypot(tx, ty)
            if norm <= 1e-9:
                continue
            tx, ty = tx / norm, ty / norm
            kx, ky = int(point[0] // cell), int(point[1] // cell)
            best = None
            seen = set()
            for gx in (kx - 1, kx, kx + 1):
                for gy in (ky - 1, ky, ky + 1):
                    for jdx, a, b in grid.get((gx, gy), ()):
                        if jdx == idx or (jdx, a, b) in seen:
                            continue
                        seen.add((jdx, a, b))
                        abx, aby = b[0] - a[0], b[1] - a[1]
                        denom = abx * abx + aby * aby
                        t = 0.0 if denom <= 0 else max(0.0, min(1.0, (
                            (point[0] - a[0]) * abx
                            + (point[1] - a[1]) * aby) / denom))
                        qx, qy = a[0] + t * abx, a[1] + t * aby
                        dist = math.hypot(qx - point[0], qy - point[1])
                        if best is None or dist < best[0]:
                            best = (dist, qx, qy)
            if best is None:
                continue
            dist, qx, qy = best
            if dist > max_gap_mm:
                continue
            if dist <= 0.04:
                # Already touching the other stroke: cross it along
                # the stroke's own direction so start/end ink
                # starvation lands on the other stroke (v13).
                end = (point[0] + tx * overlap_mm,
                       point[1] + ty * overlap_mm)
            else:
                vx, vy = (qx - point[0]) / dist, (qy - point[1]) / dist
                # The stroke must already be heading at the other
                # path; a parallel neighbour or a line behind the
                # endpoint is not a junction it was reaching for.
                if tx * vx + ty * vy < 0.35:
                    continue
                end = (qx + vx * overlap_mm, qy + vy * overlap_mm)
            if not _through_ink(point, end):
                continue
            if at_start:
                path.insert(0, end)
            else:
                path.append(end)
            extended += 1
    return paths, extended


def _pool_mask(mask, factor):
    """Max-pool a boolean mask by an integer factor (presence kept)."""
    if factor <= 1:
        return mask
    height, width = mask.shape
    pooled_h = math.ceil(height / factor)
    pooled_w = math.ceil(width / factor)
    padded = np.zeros((pooled_h * factor, pooled_w * factor), dtype=bool)
    padded[:height, :width] = mask
    return padded.reshape(pooled_h, factor, pooled_w, factor).any(axis=(1, 3))


def _resample_path(path, step_mm):
    """Resample a polyline at a uniform arc-length step (mm)."""
    points = [np.array(path[0], dtype=float)]
    carry = 0.0
    for raw_a, raw_b in zip(path, path[1:]):
        a = np.array(raw_a, dtype=float)
        b = np.array(raw_b, dtype=float)
        length = float(np.hypot(*(b - a)))
        if length <= 0:
            continue
        distance = step_mm - carry
        while distance <= length:
            points.append(a + (b - a) * (distance / length))
            distance += step_mm
        carry = (carry + length) % step_mm
    end = np.array(path[-1], dtype=float)
    if float(np.hypot(*(end - points[-1]))) > 1e-9:
        points.append(end)
    return np.array(points)


def _drop_micro_segments(points, min_mm=0.22):
    """Drop interior points that create sub-step segments.

    A segment shorter than the machine's 0.2 mm step cannot be drawn
    as its own move; it only forces a direction change the planner
    must brake for.  Endpoints and genuine corners (turn over
    55 degrees) are always kept, so features survive.
    """
    if len(points) < 3:
        return points
    kept = [points[0]]
    for i in range(1, len(points) - 1):
        here = np.array(points[i], dtype=float)
        prev = np.array(kept[-1], dtype=float)
        nxt = np.array(points[i + 1], dtype=float)
        if float(np.hypot(*(here - prev))) >= min_mm:
            kept.append(points[i])
            continue
        v_in, v_out = here - prev, nxt - here
        if (np.hypot(*v_in) > 0 and np.hypot(*v_out) > 0
                and float(np.dot(v_in, v_out))
                / (np.hypot(*v_in) * np.hypot(*v_out))
                < math.cos(math.radians(55.0))):
            kept.append(points[i])
    kept.append(points[-1])
    return kept


def _smooth_line_art_path(path, tolerance_mm):
    """Smooth a traced line-art centre-line along its arc length.

    Skeleton points sit on the source pixel grid (0.26 mm/px for a
    537 px image drawn 140 mm wide), so traced curves staircase by
    up to half a pixel and the plotter — 0.2 mm steps at 5 steps/mm —
    faithfully reproduces that wobble.  The v10 Chaikin passes cut
    corners of an already-simplified polyline, which left vertices
    every ~0.9 mm with a median 19-degree direction change on the
    Mickey outlines: the preview still showed small undulations in
    the ears and face, and the machine braked at every vertex.

    v11 resamples the traced line uniformly (0.35 mm), then applies
    a Gaussian kernel along arc length (sigma ~0.65 mm at the usual
    tolerance).  Smoothing is split at genuine corners — direction
    change over 55 degrees measured over +-0.7 mm, e.g. a mouth
    corner or hair notch — which stay fixed, as do the endpoints.
    A final simplification (0.05 mm, a quarter of a machine step)
    and micro-segment removal leave long, gently-turning segments.
    Measured on Mickey: outline points 684 -> ~510, median segment
    0.90 -> ~1.5 mm, median turn 19 -> ~10 degrees, while deviation
    from the traced centre-line stays inside the original ink
    (mean ~0.02 mm, coverage of the dark ink unchanged).
    """
    if len(path) < 4:
        return [(float(x), float(y)) for x, y in path]
    closed = math.hypot(
        path[0][0] - path[-1][0], path[0][1] - path[-1][1]) <= 0.35
    step_mm = 0.35
    points = _resample_path(path, step_mm)
    if closed and len(points) > 2:
        points = points[:-1]
    count = len(points)
    if count < 5:
        return [(float(x), float(y)) for x, y in path]

    # Genuine corners: sharp, sustained direction change.
    corner = np.zeros(count, dtype=bool)
    reach = 2  # +-0.7 mm at the resample step
    for i in range(count):
        if not closed and (i < reach or i >= count - reach):
            continue
        a = points[(i - reach) % count] if closed else points[i - reach]
        b = points[i]
        c = points[(i + reach) % count] if closed else points[i + reach]
        v_in, v_out = b - a, c - b
        if np.hypot(*v_in) > 0 and np.hypot(*v_out) > 0:
            cos_turn = float(np.dot(v_in, v_out)) / (
                np.hypot(*v_in) * np.hypot(*v_out))
            if cos_turn < math.cos(math.radians(55.0)):
                corner[i] = True

    sigma_mm = max(0.45, min(0.75, 3.0 * tolerance_mm))
    sigma = sigma_mm / step_mm
    radius = max(1, int(3.0 * sigma))
    offsets = np.arange(-radius, radius + 1)
    kernel = np.exp(-0.5 * (offsets / sigma) ** 2)
    kernel /= kernel.sum()

    # Smooth each run between corners; run ends (corners/endpoints)
    # stay fixed via reflection padding around the fixed end.
    if closed and corner.any():
        start = int(np.argmax(corner))
        order = [(start + i) % count for i in range(count)]
    else:
        order = list(range(count))
    runs = []
    current = [order[0]]
    for index in order[1:]:
        current.append(index)
        if corner[index]:
            runs.append(current)
            current = [index]
    if closed and corner.any():
        if len(current) > 1:
            runs.append(current + [order[0]])
    else:
        runs.append(current)

    smoothed = points.copy()
    for run in runs:
        if len(run) < 4:
            continue
        segment = points[run]
        if len(segment) > radius:
            padded = np.concatenate([
                2.0 * segment[0] - segment[1:radius + 1][::-1],
                segment,
                2.0 * segment[-1] - segment[-radius - 1:-1][::-1],
            ])
        else:
            padded = np.pad(segment, ((radius, radius), (0, 0)),
                            mode='edge')
        result = np.stack([
            np.convolve(padded[:, 0], kernel, mode='valid'),
            np.convolve(padded[:, 1], kernel, mode='valid'),
        ], axis=1)[:len(segment)]
        result[0] = segment[0]
        result[-1] = segment[-1]
        smoothed[run] = result
    smoothed[corner] = points[corner]
    if closed:
        smoothed = np.vstack([smoothed, smoothed[0]])
    else:
        smoothed[0] = points[0]
        smoothed[-1] = points[-1]

    simplified = _simplify(
        [(float(x), float(y)) for x, y in smoothed],
        max(0.04, 0.23 * tolerance_mm), closed=closed)
    return _drop_micro_segments(simplified)


def _filled_line_art_paths(dark, scale, tip_mm):
    """Solid-fill paths for filled black blobs inside line art.

    Pupils and similar filled areas skeletonise to a hollow outline
    (the eye shape) with nothing inside.  A filled blob is found by
    thickness: pixels farther than ~0.85 mm from white form a core
    that ordinary strokes (half-width under that) never produce and
    junctions produce only as specks, which the core-area filter
    drops.  The blob shape is the core dilated back by the same
    radius, clipped to the original dark mask, inset by a third of
    the tip so fill ink does not spill past the outline, then filled
    with concentric inset rings (contour-parallel, 0.40 tip pitch)
    so small blobs fill evenly to their own shape instead of the
    concentrated back-and-forth scribble a fine serpentine raster
    produced on paper (v12).
    Returns ``(paths, region_count)``.
    This is original ink, so it applies whether shading is on or off.
    """
    if dark is None or not dark.any():
        return [], 0
    radius_mm = max(0.85, 1.35 * tip_mm)
    radius_px = radius_mm / scale
    distance = cv2.distanceTransform(
        dark.astype(np.uint8), cv2.DIST_L2, 5)
    core = distance > radius_px
    if not core.any():
        return [], 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        core.astype(np.uint8), connectivity=8)
    min_core_mm2 = max(1.2, (1.8 * tip_mm) ** 2)
    # A filled blob is also genuinely thick at its centre.  Thick
    # text strokes and letter junctions form large but shallow cores
    # (max distance barely past the core radius); a pupil's centre is
    # far from white.  Without this, bold text fills solid.
    min_centre_mm = max(1.35, 2.2 * tip_mm)
    keep = np.zeros(count, dtype=bool)
    for comp in range(1, count):
        area_px = int(stats[comp, cv2.CC_STAT_AREA])
        area_mm2 = area_px * scale * scale
        centre_mm = float(distance[labels == comp].max(initial=0.0)) * scale
        # Compactness: a pupil core fills most of its bounding box
        # (ratio ~0.65); a thick letter stroke's core is a long bent
        # ribbon filling ~0.3 of its box.  Filling ribbons would turn
        # bold text into solid blocks at many times the ink.
        bbox_px = (int(stats[comp, cv2.CC_STAT_WIDTH])
                   * int(stats[comp, cv2.CC_STAT_HEIGHT]))
        fill_ratio = area_px / max(1, bbox_px)
        keep[comp] = (area_mm2 >= min_core_mm2
                      and centre_mm >= min_centre_mm
                      and fill_ratio >= 0.45)
    keep[0] = False
    regions = int(keep.sum())
    if not regions:
        return [], 0
    # v12: contour-parallel fill instead of serpentine raster.
    # The old fill scanned at 0.45 tip pitch (0.27 mm at a 0.6 mm
    # tip) — barely above the machine's 0.2 mm step — so a pupil
    # took ~90 mm of back-and-forth per eye, braking and reversing
    # every few millimetres, and landed on paper as a concentrated
    # scribble.  Concentric inset rings lay the same ink evenly
    # with gentle turns and no reversals, and every ring stays
    # inside the region by construction (distance-field level sets
    # of the region itself), so nothing spills past the outline.
    # The first ring sits a quarter tip inside the region edge so
    # its ink reaches the boundary without crossing it.  v13: pitch
    # 0.55 -> 0.40 tip (0.33 -> 0.24 mm at a 0.6 mm tip) because
    # the v12 paper result showed ring texture inside the pupils —
    # the actual ballpoint line is narrower than the nominal tip,
    # so rings 0.33 mm apart did not merge.  0.24 mm stays above
    # the 0.2 mm machine step and the rings remain gentle curves,
    # so this does not return to the serpentine scribble.
    kernel_px = int(round(2.0 * radius_px)) | 1
    dilate_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (kernel_px, kernel_px))
    inset_px = int(round(0.15 * tip_mm / scale))
    pitch_mm = max(0.22, 0.40 * tip_mm)
    height = dark.shape[0]
    paths = []
    for comp in range(1, count):
        if not keep[comp]:
            continue
        dilated = cv2.dilate(
            (labels == comp).astype(np.uint8), dilate_kernel) > 0
        region = dilated & dark
        if inset_px >= 1:
            inset_kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (2 * inset_px + 1, 2 * inset_px + 1))
            eroded = cv2.erode(
                region.astype(np.uint8), inset_kernel) > 0
            if eroded.any():
                region = eroded
        if not region.any():
            continue
        field = cv2.distanceTransform(
            region.astype(np.uint8), cv2.DIST_L2, 5) * scale
        level = 0.25 * tip_mm
        comp_paths = []
        while True:
            ring_mask = (field > level).astype(np.uint8)
            if not ring_mask.any():
                break
            contours, _ = cv2.findContours(
                ring_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            added = False
            for contour in contours:
                points = [
                    ((float(px) + 0.5) * scale,
                     (height - float(py) - 0.5) * scale)
                    for px, py in contour[:, 0, :]]
                if len(points) < 3:
                    continue
                points.append(points[0])
                if _path_length(points) < 0.8:
                    continue
                smoothed = _smooth_line_art_path(points, 0.12)
                if len(smoothed) >= 3:
                    comp_paths.append(
                        [(float(x), float(y)) for x, y in smoothed])
                    added = True
            if not added:
                # Remaining core is smaller than a ring: one centre
                # dot finishes the fill instead of leaving a hole.
                rows, cols = np.where(field > level - pitch_mm)
                if len(rows):
                    weights = field[rows, cols]
                    cy = float(np.average(rows, weights=weights))
                    cx = float(np.average(cols, weights=weights))
                    centre = ((cx + 0.5) * scale,
                              (height - cy - 0.5) * scale)
                    comp_paths.append([centre, centre])
                break
            level += pitch_mm
        if comp_paths:
            paths.extend(comp_paths)
        else:
            # Never lose a detected blob: fall back to the raster.
            paths.extend(_solid_raster_paths(
                region.astype(np.uint8) * 255, scale, height,
                step_mm=0.45 * tip_mm, angle=0.0, minimum_mm=0.15,
                tip_mm=tip_mm))
    return paths, regions


# --------------------------------------------------------------------------
# Tonal shading (cross-hatching)
# --------------------------------------------------------------------------

# (L* threshold, hatch spacing as a multiple of the pen tip, angle).
# Cumulative: a region darker than several thresholds collects every
# level's lines, so density grows with darkness — one sparse diagonal
# for mid tone, crossed diagonals for dark masses, near-solid for the
# darkest.  Tuned on a real portrait (suit/hair/beard L* 12-35, skin
# 45-75, wall 85+): light skin and paper stay clean, clothing and
# hair gain mass, and total ink stays in single-digit metres.
_TONE_LEVELS = (
    (44.0, 8.0, 45.0),
    (36.0, 6.4, -45.0),
    (28.0, 4.8, 45.0),
    (20.0, 3.6, 0.0),
)


def _clean_tone_mask(mask, scale):
    """Close pinholes, open specks, drop sub-2mm tone scraps."""
    m = mask.astype(np.uint8)
    if not m.any():
        return mask
    close_px = max(3, int(round(1.2 / scale)) | 1)
    open_px = max(3, int(round(0.8 / scale)) | 1)
    m = cv2.morphologyEx(
        m, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_px, close_px)))
    m = cv2.morphologyEx(
        m, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_px, open_px)))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        m, connectivity=8)
    if count <= 1:
        return np.zeros_like(mask)
    min_area = (2.0 / scale) ** 2
    keep = np.zeros(count, dtype=bool)
    for comp in range(1, count):
        keep[comp] = int(stats[comp, cv2.CC_STAT_AREA]) >= min_area
    keep[0] = False
    return keep[labels]


def _tone_hatch_paths(rgb, scale, tip_mm, sensitivity):
    """Cross-hatch strokes for the dark masses of a photo.

    Tone comes from an edge-preserving flattening (OpenCV photo
    ``edgePreservingFilter`` when available — measured better than
    ``pencilSketch``, whose sketch texture traces as noise, and than
    ``stylization``, which posterises faces into the same hard bands
    the colour mode suffers from).  Warm mid-tone skin is spared the
    lightest level so a shadowed cheek does not turn into a grid;
    genuinely dark warm areas (beard, hair) still hatch.
    """
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if hasattr(cv2, 'edgePreservingFilter'):
        flat = cv2.edgePreservingFilter(
            bgr, flags=1, sigma_s=60, sigma_r=0.4)
        flat_rgb = cv2.cvtColor(flat, cv2.COLOR_BGR2RGB)
    else:  # pragma: no cover - very old OpenCV
        flat_rgb = cv2.bilateralFilter(rgb, 9, 45, 9)
    lab = rgb_to_lab(flat_rgb).astype(np.float32)
    lightness = cv2.GaussianBlur(lab[:, :, 0], (0, 0), 2.0)
    chroma = np.hypot(lab[:, :, 1], lab[:, :, 2])
    # Sensitivity also moves how much tone is hatched: ±4 L* over the
    # slider range, so low sensitivity is contours + darkest masses.
    shift = (float(sensitivity) - 50.0) * 0.08
    height = rgb.shape[0]
    paths = []
    for threshold, spacing_factor, angle in _TONE_LEVELS:
        mask = lightness < (threshold + shift)
        # Spare warm mid-tone skin from hatching; dark warm stays.
        mask &= ~((chroma > 16.0) & (lightness > 34.0))
        mask = _clean_tone_mask(mask, scale)
        if not mask.any():
            continue
        spacing_mm = spacing_factor * max(float(tip_mm), 0.5)
        paths.extend(_hatch_paths(
            mask.astype(np.uint8) * 255, scale, height,
            spacing_mm, angle_deg=angle, minimum_mm=1.2))
    return paths


# --------------------------------------------------------------------------
# Main conversion
# --------------------------------------------------------------------------

def convert_edges(source, markers, options=None):
    """Convert *source* to one black & white edge layer.

    Returns an :class:`EdgeResult`; ``layers`` holds exactly one
    layer, or is empty (with ``report.message`` explaining why) when
    the image has no drawable edges at this sensitivity.
    """
    options = (options or EdgeOptions()).validate()
    report = EdgeReport(sensitivity=options.sensitivity)
    pen, fallback = select_edge_pen(markers)
    tip_mm = float(getattr(pen, 'tip_mm', 0.8) or 0.8)
    if not math.isfinite(tip_mm) or tip_mm <= 0:
        tip_mm = 0.8
    report.pen_name = str(pen.name)
    report.pen_color = str(pen.hex_color)
    report.pen_tip_mm = tip_mm
    report.fallback_pen = fallback
    if fallback:
        report.warnings.append(
            f'Black marker is disabled; black & white mode will draw '
            f'with {pen.name} ({pen.hex_color}), the darkest enabled pen.')

    image = _load_image(source, options, report)
    width_px, height_px = image.size
    scale = options.width_mm / max(1, width_px)
    extent = (float(options.width_mm), float(height_px * scale))
    if extent[1] > MAX_DRAW_HEIGHT_MM:
        max_width = MAX_DRAW_HEIGHT_MM * width_px / max(1, height_px)
        raise ValueError(
            f'Image is too tall for a {options.width_mm:.0f} mm wide '
            f'drawing (height would be {extent[1]:.0f} mm, limit '
            f'{MAX_DRAW_HEIGHT_MM:.0f} mm). Reduce the drawing width '
            f'to at most {max_width:.0f} mm, rotate, or crop the image.')
    report.scale_mm_per_px = scale
    report.extent_mm = extent

    rgb = np.asarray(image, dtype=np.uint8)
    tip_px = tip_mm / scale
    mask = _edge_mask(rgb, options.sensitivity, tip_px)

    # Original black line art: centre-lines instead of double outlines.
    lab = rgb_to_lab(rgb)
    dark = _dark_stroke_mask(lab[:, :, 0].astype(np.float32), tip_px)
    if dark is not None:
        report.line_art_detected = True
        centre = _thin(dark)
        suppress_radius = max(1, int(round(0.7 * tip_px)))
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (2 * suppress_radius + 1, 2 * suppress_radius + 1))
        near_dark = cv2.dilate(
            dark.astype(np.uint8), kernel) > 0
        mask = (mask & ~near_dark) | centre

    # Work at pen resolution: pixels far below a third of the tip
    # cannot be drawn distinctly, so pool presence (never drop it)
    # instead of tracing millions of sub-tip skeleton pixels.
    work_scale = scale
    target_px_mm = tip_mm / 3.5
    if scale < target_px_mm:
        factor = int(math.ceil(target_px_mm / scale))
        mask = _pool_mask(mask, factor)
        work_scale = scale * factor
        report.warnings.append(
            f'Edge detail pooled to {work_scale:.3f} mm/px '
            f'(about a third of the {tip_mm:g} mm pen tip); finer '
            'detail cannot be drawn distinctly with this pen.')

    min_fragment_mm = max(0.7, 1.0 * tip_mm)
    min_fragment_px = max(2, int(round(min_fragment_mm / work_scale)))
    mask = _remove_small_components(mask, min_fragment_px)
    report.edge_pixels = int(np.count_nonzero(mask))

    layers = []
    paths = []
    if mask.any():
        skeleton = _thin(mask)
        spur_px = max(1, int(round(0.8 * tip_mm / work_scale)))
        skeleton = _prune_spurs(skeleton, spur_px)
        raw_paths = _trace_skeleton(skeleton, work_scale, mask.shape[0])
        tolerance = max(options.simplify_tolerance_mm, 0.4 * work_scale)
        tolerance = min(tolerance, 0.12)
        for path in raw_paths:
            closed = len(path) >= 4 and math.hypot(
                path[0][0] - path[-1][0],
                path[0][1] - path[-1][1]) <= 1.5 * work_scale
            if report.line_art_detected:
                # Pixel-grid staircase in a traced centre-line is
                # conversion wobble, not drawing detail: smooth it.
                simplified = _smooth_line_art_path(
                    path, min(0.22, 1.8 * tolerance))
            else:
                simplified = _simplify(path, tolerance, closed=closed)
            if len(simplified) < 2:
                continue
            if _path_length(simplified) < min_fragment_mm:
                continue
            paths.append([(float(x), float(y)) for x, y in simplified])
        paths = _join_endpoints(
            paths,
            max_gap_mm=(1.2 if report.line_art_detected else 1.0) * tip_mm,
            relaxed=report.line_art_detected)
        # T-junctions: endpoints stopping just short of the side of
        # another stroke (ear-to-head, nose-to-muzzle) are extended
        # onto that stroke; joining only merges endpoint pairs.
        paths, _extended = _extend_endpoints_to_paths(
            paths,
            max_gap_mm=(1.4 if report.line_art_detected else 1.0) * tip_mm,
            ink_mask=dark if report.line_art_detected else None,
            scale=work_scale, image_height=mask.shape[0])
        paths = [p for p in paths if _path_length(p) >= min_fragment_mm]

    # Filled black blobs in line art (pupils): solid fill, in both
    # shading states — this is original ink, not tonal shading.
    if report.line_art_detected:
        filled, regions = _filled_line_art_paths(dark, scale, tip_mm)
        report.filled_regions = regions
        report.filled_paths = len(filled)
        paths.extend(filled)

    # Tonal shading: cross-hatch the dark masses so hair/beard/
    # clothing read as solid form, not empty outlines.  Original line
    # art is exempt — its strokes are already the drawing.
    report.shading = bool(options.shading)
    if options.shading and not report.line_art_detected:
        hatch = _tone_hatch_paths(rgb, scale, tip_mm, options.sensitivity)
        report.hatch_paths = len(hatch)
        paths.extend(hatch)
    if 1 < len(paths) <= 4000:
        paths = _sort_paths(paths)

    report.paths = len(paths)
    report.points = sum(len(p) for p in paths)
    report.ink_length_mm = sum(_path_length(p) for p in paths)

    if paths:
        layers.append(Layer(
            name=f'Black & White (edges) — {pen.name}',
            color=str(pen.hex_color),
            paths=paths,
            tip_mm=tip_mm,
        ))
    else:
        report.message = (
            'No edges found in this image at sensitivity '
            f'{options.sensitivity:g}. The image looks blank or too '
            'low-contrast — increase Edge sensitivity or choose '
            'another image.')
        report.warnings.append(report.message)

    return EdgeResult(
        image=image, layers=layers, extent=extent,
        report=report, edge_mask=mask)
