"""Image loading and geometry helpers for the student plotter."""

import logging
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

logger = logging.getLogger(__name__)


def artwork(file, detail=1200):
    """Load a normal image and place transparent pixels on white paper.

    Oversized images are reduced *during/before* full decode where the
    format allows it: ``draft()`` lets the JPEG decoder return a 1/2, 1/4
    or 1/8 image directly, and ``thumbnail()`` then shrinks in place before
    any RGB/RGBA conversion copies are made.  Previously an 8000x8000 photo
    was fully decoded, transposed, converted and only then resized, with
    several full-size copies alive at once (>1 GB).  The returned size is
    the same as before (longest side == ``detail`` when downscaling; the
    short side may differ by 1 px from the old resize rounding).
    """
    path = Path(file)
    if path.suffix.lower() == '.svg':
        raise ValueError('Student Edition accepts raster images: PNG, JPG, BMP, WEBP, and TIFF.')
    detail = _clamp_int(detail, 128, 2400, 1200)
    try:
        with Image.open(path) as source:
            if max(source.size) > detail:
                # Ask the decoder itself for a reduced image (JPEG); a
                # no-op for formats without a draft mode.  Square target so
                # EXIF rotation cannot make the long side exceed detail.
                try:
                    source.draft(source.mode, (detail, detail))
                except Exception:
                    logger.debug('draft decode unavailable for %s', path, exc_info=True)
            image = ImageOps.exif_transpose(source)
            if max(image.size) > detail:
                image.thumbnail((detail, detail), Image.Resampling.LANCZOS)
            if image.mode in ('RGBA', 'LA') or (image.mode == 'P' and 'transparency' in image.info):
                rgba = image.convert('RGBA')
                paper = Image.new('RGBA', rgba.size, (255, 255, 255, 255))
                image = Image.alpha_composite(paper, rgba).convert('RGB')
            else:
                image = image.convert('RGB')
    except Image.DecompressionBombError as exc:
        raise ValueError(
            'Image is too large to load safely. Please downscale it first.'
        ) from exc
    return image

def _clamp_int(val, lo, hi, default):
    """Convert a value to an integer and clamp it to a safe range."""
    try:
        f = float(val)
    except (TypeError, ValueError, OverflowError):
        return max(lo, min(hi, default))
    if not math.isfinite(f):
        return max(lo, min(hi, default))
    # Clamp in float space first so huge values (1e308) never become
    # gigantic ints.
    return int(round(max(float(lo), min(float(hi), f))))

def _clamp_float(val, lo, hi, default):
    """Convert a value to a finite float and clamp it to a safe range."""
    try:
        v = float(val)
    except (TypeError, ValueError, OverflowError):
        v = default
    if not math.isfinite(v):
        v = default
    return max(lo, min(hi, v))

def flip_image_y(image):
    """Return the image flipped vertically (top <-> bottom).

    Applied to the freshly loaded source on every conversion, never to
    a previously converted image, so reconverting with the same setting
    is idempotent instead of flipping back and forth.
    """
    return image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)


def rotate_image(image, angle=0.0):
    """Rotate the source image without adding a separate crop workflow."""
    angle = _clamp_float(angle, -360.0, 360.0, 0.0)
    if angle % 360:
        return image.rotate(
            -angle, expand=True, fillcolor=(255, 255, 255),
            resample=Image.Resampling.BICUBIC,
        )
    return image

def _path_length_mm(pts):
    """Calculate the total length of a path in millimetres."""
    if len(pts) < 2:
        return 0.0
    total = 0.0
    x0, y0 = pts[0]
    for x1, y1 in pts[1:]:
        total += math.hypot(x1 - x0, y1 - y0)
        x0, y0 = x1, y1
    return total

def _sort_paths(paths, start=(0.0, 0.0)):
    """Order polylines via nearest-neighbor traversal with endpoint reversal."""
    if len(paths) <= 1:
        return paths
    remaining = list(paths)
    ordered = []
    cx, cy = start
    while remaining:
        best_i = 0
        best_d = float('inf')
        flip = False
        for i, p in enumerate(remaining):
            d0 = (p[0][0] - cx) ** 2 + (p[0][1] - cy) ** 2
            if d0 < best_d:
                best_d = d0
                best_i = i
                flip = False
            d1 = (p[-1][0] - cx) ** 2 + (p[-1][1] - cy) ** 2
            if d1 < best_d:
                best_d = d1
                best_i = i
                flip = True
            if best_d < 0.02:
                break
        nxt = remaining.pop(best_i)
        if flip:
            nxt = nxt[::-1]
        ordered.append(nxt)
        cx, cy = nxt[-1]
    return ordered

def _rdp_open(arr, eps_sq):
    """Iterative RDP on an open polyline array (endpoints kept)."""
    n = len(arr)
    if n <= 2:
        return arr
    keep = np.zeros(n, dtype=bool)
    keep[0] = True
    keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        a, b = stack.pop()
        if b - a <= 1:
            continue
        seg = arr[b] - arr[a]
        seg_len_sq = float(seg[0] * seg[0] + seg[1] * seg[1])
        sub = arr[a + 1:b] - arr[a]
        if seg_len_sq < 1e-8:
            d2 = sub[:, 0] ** 2 + sub[:, 1] ** 2
        else:
            t = np.clip((sub[:, 0] * seg[0] + sub[:, 1] * seg[1]) / seg_len_sq, 0.0, 1.0)
            d2 = (sub[:, 0] - t * seg[0]) ** 2 + (sub[:, 1] - t * seg[1]) ** 2
        idx = int(np.argmax(d2))
        if float(d2[idx]) > eps_sq:
            split = a + 1 + idx
            keep[split] = True
            stack.append((a, split))
            stack.append((split, b))
    return arr[keep]

def _rdp_polyline(pts, eps_px):
    """Closed-loop-safe Douglas-Peucker simplification (never cuts across closed loops)."""
    if eps_px <= 0 or len(pts) <= 3:
        return pts
    arr = np.asarray(pts, dtype=np.float32)
    eps_sq = eps_px * eps_px
    end_dist_sq = float((arr[0, 0] - arr[-1, 0]) ** 2 + (arr[0, 1] - arr[-1, 1]) ** 2)
    # If polyline is a closed or nearly closed loop, split at the farthest point first!
    if end_dist_sq < 16.0 and len(arr) >= 6:
        d_from_start = np.sum((arr - arr[0]) ** 2, axis=1)
        mid = int(np.argmax(d_from_start))
        if 1 <= mid <= len(arr) - 2:
            left = _rdp_open(arr[:mid + 1], eps_sq)
            right = _rdp_open(arr[mid:], eps_sq)
            merged = np.vstack([left[:-1], right])
            return [(float(p[0]), float(p[1])) for p in merged]
    out = _rdp_open(arr, eps_sq)
    return [(float(p[0]), float(p[1])) for p in out]

def _corner_preserving_smooth(pts, closed=False):
    """Smooth only gentle curve segments while keeping sharp UI/text corners (<142 deg) exact."""
    if len(pts) < 5:
        return pts
    n = len(pts)
    out = [] if closed else [pts[0]]
    limit = n if closed else n - 1
    for i in range(limit):
        p0 = pts[i]
        p1 = pts[(i + 1) % n]
        if not closed and i == 0:
            pass
        # Check angle at p0 and p1
        def _is_sharp(idx):
            """Check whether the current corner should be preserved during smoothing."""
            if not closed and (idx == 0 or idx == n - 1):
                return True
            pa = pts[(idx - 1) % n]
            pb = pts[idx]
            pc = pts[(idx + 1) % n]
            v1x, v1y = pb[0] - pa[0], pb[1] - pa[1]
            v2x, v2y = pc[0] - pb[0], pc[1] - pb[1]
            l1 = math.hypot(v1x, v1y)
            l2 = math.hypot(v2x, v2y)
            if l1 < 1e-4 or l2 < 1e-4:
                return True
            cos_a = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (l1 * l2)))
            # Turning angle > ~38 deg (cos < 0.78) is a sharp corner -> preserve!
            return cos_a < 0.78

        if _is_sharp(i) or _is_sharp((i + 1) % n):
            if closed or i > 0:
                out.append(p0)
            if not closed and i == limit - 1:
                out.append(p1)
        else:
            out.append((0.75 * p0[0] + 0.25 * p1[0], 0.75 * p0[1] + 0.25 * p1[1]))
            out.append((0.25 * p0[0] + 0.75 * p1[0], 0.25 * p0[1] + 0.75 * p1[1]))
    if closed and out and out[0] != out[-1]:
        out.append(out[0])
    return out

def _px_to_mm(pts, scale, h):
    """Convert pixel coordinates into plotter millimetres."""
    return [(float(x * scale), float((h - 1 - y) * scale)) for x, y in pts]

def _snap_axis_aligned(pts_px, tol_px=0.65, tol_deg=3.0):
    """Flatten raster stair-steps on horizontal/vertical UI edges.

    Only near-axis segments are snapped; diagonals, curves and glyph counters
    are untouched.  This removes pixelation from boxes and straight lines
    without rounding genuine corners.
    """
    if len(pts_px) < 3:
        return pts_px
    out = [[float(pts_px[0][0]), float(pts_px[0][1])]]
    tan_tol = math.tan(math.radians(tol_deg))
    for raw in pts_px[1:]:
        prev = out[-1]
        cur = [float(raw[0]), float(raw[1])]
        dx = cur[0] - prev[0]
        dy = cur[1] - prev[1]
        length = max(abs(dx), abs(dy))
        if length > 1e-6:
            if abs(dy) <= tol_px and abs(dy) <= tan_tol * abs(dx):
                shared_y = 0.5 * (prev[1] + cur[1])
                prev[1] = shared_y
                cur[1] = shared_y
            elif abs(dx) <= tol_px and abs(dx) <= tan_tol * abs(dy):
                shared_x = 0.5 * (prev[0] + cur[0])
                prev[0] = shared_x
                cur[0] = shared_x
        out.append(cur)
    # A closed loop must end exactly where it started after snapping.
    if len(out) > 2 and math.hypot(out[-1][0] - out[0][0], out[-1][1] - out[0][1]) < 1e-6:
        out[-1] = list(out[0])
    return [(float(p[0]), float(p[1])) for p in out]

