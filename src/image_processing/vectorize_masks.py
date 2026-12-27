"""Small set of image-mask helpers used by multi-color plotting."""

import logging
import math

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Hard cap on skeleton pixels handed to the Python graph tracer.  A thick
# region that thinning could not finish (iteration cap) would otherwise
# become a graph with hundreds of thousands of nodes/edges and hang the
# conversion; above this cap the skeleton is traced at reduced resolution.
_MAX_SKELETON_PX = 50000

from image_processing.palette import normalize_hex
from .vectorize_common import (
    _clamp_float,
    _corner_preserving_smooth,
    _path_length_mm,
    _px_to_mm,
    _rdp_polyline,
    _snap_axis_aligned,
    _sort_paths,
)

def _mask_to_contours(mask, scale, h, minimum_mm=0.2, simplify_mm=0.14, preserve_corners=True):
    """Extract outer + hole contours with tight sub-pixel accuracy and sharp corners."""
    bin_mask = (mask > 0).astype(np.uint8) * 255
    contours, _ = cv2.findContours(bin_mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    raw_eps = simplify_mm / max(scale, 1e-6)
    # Keep epsilon small enough (<= 0.55 px) so small letters and tight shapes never deform!
    eps_px = max(0.15, min(0.55, raw_eps) if preserve_corners else max(0.22, raw_eps))
    paths = []
    for cnt in contours:
        if len(cnt) < 3:
            continue
        approx = cv2.approxPolyDP(cnt, eps_px, True)
        if len(approx) < 3:
            continue
        pts_px = [(float(p[0][0]), float(p[0][1])) for p in approx]
        if not preserve_corners and len(pts_px) >= 6:
            pts_px = _corner_preserving_smooth(pts_px, closed=True)
        else:
            if preserve_corners:
                pts_px = _snap_axis_aligned(pts_px)
            elif pts_px[0] != pts_px[-1]:
                pts_px.append(pts_px[0])
            if pts_px[0] != pts_px[-1]:
                pts_px.append(pts_px[0])
        pts_mm = _px_to_mm(pts_px, scale, h)
        if _path_length_mm(pts_mm) >= minimum_mm:
            paths.append(pts_mm)
    return _sort_paths(paths)

def _thin_binary(binary_u8, _depth=0):
    """Vectorized Zhang-Suen thinning returning a 1-pixel uint8 skeleton mask (0/255).

    Thinning runs at most 36 iterations, so a region thicker than ~72 px
    would be left as a thick blob whose skeleton graph hangs the tracer.
    Such masks are thinned on a downscaled copy (factor chosen so the
    half-thickness fits the iteration budget) and the skeleton is scaled
    back; centreline position is then accurate to about the factor in px,
    which only affects regions that previously hung or traced as a blob.
    """
    img = (binary_u8 > 0).astype(np.uint8)
    if not img.any():
        return img
    half_thickness = float(cv2.distanceTransform(img, cv2.DIST_L2, cv2.DIST_MASK_PRECISE).max())
    if half_thickness > 34.0:
        factor = int(math.ceil(half_thickness / 30.0))
        small_h = max(1, int(math.ceil(img.shape[0] / factor)))
        small_w = max(1, int(math.ceil(img.shape[1] / factor)))
        small = cv2.resize(img * 255, (small_w, small_h), interpolation=cv2.INTER_AREA) > 64
        skeleton_small = _thin_binary(small.astype(np.uint8) * 255)
        if not np.any(skeleton_small):
            # Zhang-Suen can delete a compact blob outright; keep its
            # medial point instead of returning an empty skeleton.
            distance = cv2.distanceTransform(img, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
            point = np.zeros_like(img)
            point[np.unravel_index(int(np.argmax(distance)), distance.shape)] = 255
            return point
        skeleton = cv2.resize(
            skeleton_small, (img.shape[1], img.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )
        skeleton = ((skeleton > 0) & (img > 0)).astype(np.uint8) * 255
        # Upscaling thickens the skeleton by ~factor px; thin it back to a
        # 1 px centreline (bounded recursion for enormous masks).
        if _depth < 3 and skeleton.any():
            return _thin_binary(skeleton, _depth + 1)
        return skeleton
    p = np.pad(img, 1, mode='constant', constant_values=0)
    for _ in range(36):
        changed = False
        for step in (0, 1):
            P2, P3, P4 = p[:-2, 1:-1], p[:-2, 2:], p[1:-1, 2:]
            P5, P6, P7 = p[2:, 2:], p[2:, 1:-1], p[2:, :-2]
            P8, P9 = p[1:-1, :-2], p[:-2, :-2]
            core = p[1:-1, 1:-1]
            nb = P2 + P3 + P4 + P5 + P6 + P7 + P8 + P9
            transitions = (
                ((P2 == 0) & (P3 == 1)).astype(np.uint8)
                + ((P3 == 0) & (P4 == 1)).astype(np.uint8)
                + ((P4 == 0) & (P5 == 1)).astype(np.uint8)
                + ((P5 == 0) & (P6 == 1)).astype(np.uint8)
                + ((P6 == 0) & (P7 == 1)).astype(np.uint8)
                + ((P7 == 0) & (P8 == 1)).astype(np.uint8)
                + ((P8 == 0) & (P9 == 1)).astype(np.uint8)
                + ((P9 == 0) & (P2 == 1)).astype(np.uint8)
            )
            if step == 0:
                cond3 = (P2 * P4 * P6) == 0
                cond4 = (P4 * P6 * P8) == 0
            else:
                cond3 = (P2 * P4 * P8) == 0
                cond4 = (P2 * P6 * P8) == 0
            rem = (core == 1) & (nb >= 2) & (nb <= 6) & (transitions == 1) & cond3 & cond4
            if rem.any():
                core[rem] = 0
                changed = True
        if not changed:
            break
    skeleton = p[1:-1, 1:-1] * 255
    if not skeleton.any():
        # Compact blob deleted outright by thinning: keep the medial point.
        distance = cv2.distanceTransform(img, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        skeleton[np.unravel_index(int(np.argmax(distance)), distance.shape)] = 255
    return skeleton

def _trace_skeleton(skel_u8, scale, h, minimum_mm=0.2, simplify_mm=0.14, preserve_corners=True):
    """Trace 8-connected 1px skeletons into continuous polylines without closed-loop shortcuts.

    If the skeleton exceeds ``_MAX_SKELETON_PX`` pixels (thick region that
    thinning could not finish, or extremely dense line art) it is max-pooled
    down by the smallest factor that fits the cap and traced at that
    resolution with ``scale``/``h`` adjusted, instead of building an
    unbounded Python graph that hangs the conversion.  Coordinates stay in
    the same mm frame, accurate to about one reduced pixel.
    """
    skel = np.asarray(skel_u8) > 0
    count = int(np.count_nonzero(skel))
    if count == 0:
        return []
    scale = _clamp_float(scale, 1e-6, 1e6, 0.2)
    if count > _MAX_SKELETON_PX:
        factor = int(math.ceil(math.sqrt(count / _MAX_SKELETON_PX)))
        rows, cols = skel.shape
        pooled_h = int(math.ceil(rows / factor))
        pooled_w = int(math.ceil(cols / factor))
        padded = np.zeros((pooled_h * factor, pooled_w * factor), dtype=bool)
        padded[:rows, :cols] = skel
        skel = padded.reshape(pooled_h, factor, pooled_w, factor).any(axis=(1, 3))
        logger.warning(
            'skeleton of %d px exceeds cap; tracing at 1/%d resolution',
            count, factor)
        scale = scale * factor
        h = pooled_h
    pts_yx = np.argwhere(skel)
    active = set((int(r), int(c)) for r, c in pts_yx)
    offsets = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]

    def _neighbors(pt):
        r, c = pt
        result = []
        for dr, dc in offsets:
            nxt = (r + dr, c + dc)
            if nxt not in active:
                continue
            # A diagonal with an existing orthogonal route is a redundant
            # triangle edge, not a separate stroke at a raster corner.
            if dr and dc and ((r + dr, c) in active or (r, c + dc) in active):
                continue
            result.append(nxt)
        return result

    # Precompute adjacency once; emit() walks edges and would otherwise
    # recompute neighbour lists for every step.
    adjacency = {pt: _neighbors(pt) for pt in active}

    def neighbors(pt):
        """Return the neighboring pixels used by the skeleton tracer."""
        return adjacency[pt]

    deg = {pt: len(adjacency[pt]) for pt in active}
    seeds = sorted(pt for pt, d in deg.items() if d == 1)
    seeds.extend(sorted(pt for pt, d in deg.items() if d >= 3))

    # Use a physical tolerance, not a subpixel cap at every resolution.
    eps_px = max(0.18, simplify_mm / max(scale, 1e-6))
    polylines_mm = []
    visited_edges = set()

    def ekey(a, b):
        """Create a normalized edge key for the path-tracing graph."""
        return (a, b) if a <= b else (b, a)

    def emit(start, nxt):
        """Convert one traced skeleton path into millimetre coordinates."""
        ek = ekey(start, nxt)
        if ek in visited_edges:
            return
        chain = [start, nxt]
        visited_edges.add(ek)
        prev, cur = start, nxt
        while True:
            cand = [n for n in neighbors(cur) if ekey(cur, n) not in visited_edges]
            if not cand:
                break
            vx, vy = cur[1] - prev[1], cur[0] - prev[0]
            best = max(cand, key=lambda p: (p[1] - cur[1]) * vx + (p[0] - cur[0]) * vy)
            visited_edges.add(ekey(cur, best))
            prev, cur = cur, best
            chain.append(cur)
            if cur == start:
                break

        if len(chain) < 2:
            return
        pts_px = [(float(c), float(r)) for r, c in chain]
        pts_px = _rdp_polyline(pts_px, eps_px)
        if not preserve_corners and len(pts_px) >= 5:
            is_closed = math.hypot(pts_px[0][0] - pts_px[-1][0], pts_px[0][1] - pts_px[-1][1]) < 2.2
            pts_px = _corner_preserving_smooth(pts_px, closed=is_closed)
        elif preserve_corners:
            pts_px = _snap_axis_aligned(pts_px)
        pts_mm = _px_to_mm(pts_px, scale, h)
        if _path_length_mm(pts_mm) >= minimum_mm:
            polylines_mm.append(pts_mm)

    for start in seeds:
        for nxt in neighbors(start):
            emit(start, nxt)

    # Closed loops without endpoints/junctions still need tracing.
    for start in sorted(active):
        for nxt in neighbors(start):
            if ekey(start, nxt) not in visited_edges:
                emit(start, nxt)

    return _sort_paths(polylines_mm)

def _remove_tiny_islands(mask_u8, min_px=4):
    """Remove isolated dust vectorially while preserving small glyph details."""
    num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(
        (mask_u8 > 0).astype(np.uint8), connectivity=8,
    )
    sizes = np.zeros(num_lbl, dtype=np.int32)
    if num_lbl > 1:
        sizes[1:] = stats[1:, cv2.CC_STAT_AREA]
    keep = sizes >= int(min_px)
    keep[0] = False
    return (keep[labels] * 255).astype(np.uint8)

def _clean_mask(mask_u8, min_px=4):
    """Clean quantisation noise without eroding 1px strokes or glyph corners."""
    m = _remove_tiny_islands(mask_u8, min_px=min_px)
    # 2x2 close bridges anti-aliasing pinholes; it never thickens or rounds
    # geometry the way a 3x3 open would.
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8), iterations=1)
    return _remove_tiny_islands(m, min_px=min_px)

def _is_background_mask(mask_u8):
    """Detect a full-page light region accidentally assigned to a marker."""
    m = (mask_u8 > 0).astype(np.uint8)
    if not m.any():
        return False
    h, w = m.shape
    area = int(m.sum())
    touches = (m[0, :].any() and m[-1, :].any() and m[:, 0].any() and m[:, -1].any())
    return bool(touches and area > 0.42 * h * w)

def _remove_border_background_components(mask_u8, min_area_ratio=0.0005):
    """Remove substantial backdrop components attached to top/side edges.

    Portrait backdrops and frame shadows commonly reach these crop edges,
    but so do legitimate cropped objects.  A component is therefore removed
    only when it is backdrop-like in extent, not merely edge-touching:
    it must cover a meaningful share of the frame and either reach two of
    the top/left/right edges, span at least ~45% of the frame along its
    edge, or dominate the frame.  Small/medium objects cropped by one edge
    survive.  Very narrow vertical frame seams are removed only when they
    hug a side edge (within ~12% of the width) and run most of the height,
    so ordinary vertical lines in the scene are kept.  Bottom-only
    components are retained because shirts and ties can meet the lower
    crop.  Enclosed regions of the same marker colour remain untouched.
    """
    binary = (np.asarray(mask_u8) > 0).astype(np.uint8)
    h, w = binary.shape
    if not binary.any() or h < 3 or w < 3:
        return (binary * 255).astype(np.uint8)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if count <= 1:
        return (binary * 255).astype(np.uint8)

    # Include a narrow edge band: anti-aliased frames can leave a 1-3 px gap
    # between the background component and the literal image border.
    band = max(3, int(round(min(h, w) * 0.02)))
    top_labels = set(np.unique(labels[:band, :]))
    left_labels = set(np.unique(labels[:, :band]))
    right_labels = set(np.unique(labels[:, -band:]))
    ratio = _clamp_float(min_area_ratio, 0.0, 1.0, 0.0005)
    min_area = max(12, int(round(h * w * ratio)))
    total = float(h * w)
    remove = np.zeros(count, dtype=bool)
    side_margin = max(4, int(round(w * 0.12)))
    min_line_height = max(20, int(round(h * 0.50)))
    max_line_width = max(2, int(round(w * 0.015)))
    for component in range(1, count):
        area = int(stats[component, cv2.CC_STAT_AREA])
        x = int(stats[component, cv2.CC_STAT_LEFT])
        cw = int(stats[component, cv2.CC_STAT_WIDTH])
        ch = int(stats[component, cv2.CC_STAT_HEIGHT])
        edges = sum((
            component in top_labels,
            component in left_labels,
            component in right_labels,
        ))
        if edges and area >= min_area:
            share = area / total
            spans_edge = (
                (component in top_labels and cw >= 0.45 * w)
                or ((component in left_labels or component in right_labels)
                    and ch >= 0.45 * h)
            )
            if ((edges >= 2 and share >= 0.05)
                    or (spans_edge and share >= 0.025)
                    or share >= 0.15):
                remove[component] = True
                continue

        near_side = x <= side_margin or x + cw >= w - side_margin
        if near_side and ch >= min_line_height and cw <= max_line_width:
            remove[component] = True

    if not remove.any():
        return (binary * 255).astype(np.uint8)
    keep = ~remove[labels]
    keep[labels == 0] = False
    return (keep.astype(np.uint8) * 255)


def _tip_for_layer(markers, hex_color, marker_name, default_tip=0.8):
    """Get the real tip width for the physical marker used by this layer."""
    fallback = _clamp_float(default_tip, 0.2, 5.0, 0.8)
    target = normalize_hex(hex_color)
    for marker in markers or []:
        if normalize_hex(marker.hex_color) == target or marker.name == marker_name:
            return _clamp_float(marker.tip_mm, 0.2, 5.0, fallback)
    return fallback


def _fill_step_mm(tip_mm):
    """Choose the normal overlapping scan-line spacing for a marker tip.

    0.85x tip still overlaps each pass by ~15% of the tip (no paper
    gaps) while cutting fill ink/time by ~47% versus the old 0.45x,
    which was the main reason a portrait took ~137 minutes.
    """
    return max(0.12, min(0.9, _clamp_float(tip_mm, 0.2, 5.0, 0.8) * 0.85))


def _fill_step_for_region(step_mm, tip_mm, region_area_mm2):
    """Use a wider fill pitch only for very large solid regions.

    Large clothing/background blocks can use a slightly wider pitch to avoid
    over-darkening from repeated parallel passes. Small regions retain the
    original denser pitch so facial features and narrow details stay clear.
    The larger pitch is applied only to broad interiors and is sampled at
    fractional raster rows so low-resolution images do not round it back to
    one whole source pixel.
    """
    step = _clamp_float(step_mm, 0.12, 5.0, 0.36)
    tip = _clamp_float(tip_mm, 0.2, 5.0, 0.8)
    if _clamp_float(region_area_mm2, 0.0, 1e12, 0.0) < 900.0:
        return step
    # Cap below the tip width: the old 1.10x pitch left visible
    # uninked stripes between passes in large regions.
    return max(step, min(0.95, tip * 0.95))

def _solid_raster_paths(mask_u8, scale, h, step_mm, angle=0.0,
                        minimum_mm=0.2, tip_mm=0.8):
    """Scanline runs clipped to a solid region, chained serpentine-style.

    Runs on adjacent scanlines whose ends nearly meet are joined by a
    short connector (checked to stay inside the region), so a solid
    block fills as a handful of boustrophedon paths instead of one
    pen lift per scanline — the lift/settle overhead dominated both
    stroke count and plot time on photo fills.
    """
    m = (np.asarray(mask_u8) > 0).astype(np.uint8)
    if not m.any():
        return []
    scale = _clamp_float(scale, 1e-6, 1e6, 0.2)
    minimum_mm = _clamp_float(minimum_mm, 0.0, 100.0, 0.2)

    pitch_mm = max(0.12, min(_clamp_float(step_mm, 0.12, 5.0, 0.36),
                             _clamp_float(tip_mm, 0.2, 5.0, 0.8) * 0.98))
    step_px = max(1.0, pitch_mm / max(scale, 1e-6))

    mh, mw = m.shape
    diag = int(math.ceil(math.hypot(mw, mh))) + 4
    cx, cy = (mw - 1) * 0.5, (mh - 1) * 0.5
    rot_mat = cv2.getRotationMatrix2D((cx, cy), -_clamp_float(angle, -360.0, 360.0, 0.0), 1.0)
    rot_mat[0, 2] += (diag - mw) * 0.5
    rot_mat[1, 2] += (diag - mh) * 0.5
    rotated = cv2.warpAffine(m * 255, rot_mat, (diag, diag),
                             flags=cv2.INTER_NEAREST) > 127
    inv = cv2.invertAffineTransform(rot_mat)

    # Collect runs per scanline in rotated pixel coordinates.
    # Keep fractional scanline spacing. Rounding this to an integer pixel
    # silently erased the large-region optimization on low-resolution photos.
    rows = []
    for y_pos in np.arange(0.0, float(diag), step_px):
        y0 = int(y_pos)
        y1 = min(y0 + 1, diag - 1)
        frac = float(y_pos - y0)
        if frac <= 1e-6:
            row = rotated[y0]
        else:
            row = ((rotated[y0].astype(np.float32) * (1.0 - frac) +
                    rotated[y1].astype(np.float32) * frac) >= 0.5)
        if not row.any():
            continue
        padded = np.empty(diag + 2, dtype=np.uint8)
        padded[0] = 0
        padded[1:-1] = row.astype(np.uint8)
        padded[-1] = 0
        diffs = np.diff(padded.astype(np.int16))
        starts = np.flatnonzero(diffs == 1)
        ends = np.flatnonzero(diffs == -1) - 1
        runs = [(float(x0), float(x1)) for x0, x1 in zip(starts, ends)
                if int(x1) - int(x0) >= 1]
        if runs:
            rows.append((float(y_pos), runs))

    # Chain runs on neighbouring scanlines into serpentine paths.
    tip_px = _clamp_float(tip_mm, 0.2, 5.0, 0.8) / scale
    max_connector_px = max(2.5 * step_px, 0.9 * tip_px)
    chains = []       # list of point lists (rotated px)
    open_chains = []  # (chain index, last y) still extendable
    for y_pos, runs in rows:
        candidates = []
        for chain_idx, last_y in open_chains:
            if y_pos - last_y > 1.6 * step_px:
                continue
            end = chains[chain_idx][-1]
            for run_idx, (x0, x1) in enumerate(runs):
                for start_x, end_x in ((x0, x1), (x1, x0)):
                    dist = math.hypot(start_x - end[0], y_pos - end[1])
                    if dist > max_connector_px:
                        continue
                    mid_x = int(round((start_x + end[0]) / 2.0))
                    mid_y = int(round((y_pos + end[1]) / 2.0))
                    if not (0 <= mid_y < diag and 0 <= mid_x < diag
                            and rotated[mid_y, mid_x]):
                        continue  # connector would leave the region
                    candidates.append(
                        (dist, chain_idx, run_idx, start_x, end_x))
        candidates.sort()
        used_chains, used_runs = set(), set()
        next_open = []
        for _dist, chain_idx, run_idx, start_x, end_x in candidates:
            if chain_idx in used_chains or run_idx in used_runs:
                continue
            used_chains.add(chain_idx)
            used_runs.add(run_idx)
            chains[chain_idx].append((start_x, y_pos))
            chains[chain_idx].append((end_x, y_pos))
            next_open.append((chain_idx, y_pos))
        for run_idx, (x0, x1) in enumerate(runs):
            if run_idx in used_runs:
                continue
            chains.append([(x0, y_pos), (x1, y_pos)])
            next_open.append((len(chains) - 1, y_pos))
        open_chains = next_open

    paths = []
    for chain in chains:
        points = [
            (float(inv[0, 0] * x + inv[0, 1] * y + inv[0, 2]),
             float(inv[1, 0] * x + inv[1, 1] * y + inv[1, 2]))
            for x, y in chain
        ]
        pm = _px_to_mm(points, scale, h)
        if _path_length_mm(pm) >= minimum_mm:
            paths.append(pm)
    return paths

def _hatch_paths(mask_u8, scale, h, spacing_mm, angle_deg=45.0,
                 minimum_mm=1.0):
    """Parallel hatch strokes clipped to a mask, at any spacing.

    Unlike ``_solid_raster_paths`` (solid fill, pitch capped below the
    tip width, serpentine-chained), hatch lines stay separate strokes
    spaced wider than the tip, so tone is built from line density:
    one direction for a light tone, a crossed second direction for a
    darker one.  Runs shorter than ``minimum_mm`` are dropped so the
    pen does not stipple mask-edge scraps.
    """
    m = (np.asarray(mask_u8) > 0).astype(np.uint8)
    if not m.any():
        return []
    scale = _clamp_float(scale, 1e-6, 1e6, 0.2)
    spacing_mm = _clamp_float(spacing_mm, 0.2, 50.0, 2.0)
    minimum_mm = _clamp_float(minimum_mm, 0.0, 100.0, 1.0)
    mh, mw = m.shape
    diag = int(math.ceil(math.hypot(mw, mh))) + 4
    cx, cy = (mw - 1) * 0.5, (mh - 1) * 0.5
    rot = cv2.getRotationMatrix2D(
        (cx, cy), -_clamp_float(angle_deg, -360.0, 360.0, 45.0), 1.0)
    rot[0, 2] += (diag - mw) * 0.5
    rot[1, 2] += (diag - mh) * 0.5
    rotated = cv2.warpAffine(
        m * 255, rot, (diag, diag), flags=cv2.INTER_NEAREST) > 127
    inv = cv2.invertAffineTransform(rot)
    step_px = spacing_mm / scale
    paths = []
    y_pos = step_px * 0.5
    while y_pos < diag - 0.5:
        row = rotated[int(round(y_pos))]
        if row.any():
            padded = np.empty(diag + 2, np.uint8)
            padded[0] = 0
            padded[1:-1] = row.astype(np.uint8)
            padded[-1] = 0
            diffs = np.diff(padded.astype(np.int16))
            starts = np.flatnonzero(diffs == 1)
            ends = np.flatnonzero(diffs == -1) - 1
            for x0, x1 in zip(starts, ends):
                if (x1 - x0) * scale < minimum_mm:
                    continue
                points = [
                    (float(inv[0, 0] * x + inv[0, 1] * y_pos + inv[0, 2]),
                     float(inv[1, 0] * x + inv[1, 1] * y_pos + inv[1, 2]))
                    for x in (float(x0), float(x1))
                ]
                paths.append(_px_to_mm(points, scale, h))
        y_pos += step_px
    return paths


def _shift_mm_paths(paths, dx_mm, dy_mm):
    """Translate already-converted mm polylines by a crop origin."""
    if not paths or (dx_mm == 0.0 and dy_mm == 0.0):
        return paths
    return [[(float(x + dx_mm), float(y + dy_mm)) for x, y in path] for path in paths]

def _mask_component_crop(labels, component, stats, pad=2):
    """Return a tight local mask plus its global crop origin."""
    h, w = labels.shape
    x = int(stats[component, cv2.CC_STAT_LEFT])
    y = int(stats[component, cv2.CC_STAT_TOP])
    cw = int(stats[component, cv2.CC_STAT_WIDTH])
    ch = int(stats[component, cv2.CC_STAT_HEIGHT])
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(w, x + cw + pad), min(h, y + ch + pad)
    local = (labels[y0:y1, x0:x1] == component).astype(np.uint8) * 255
    return local, x0, y0, x1, y1

def _tiny_component_paths(mask_u8, scale, h, minimum_mm):
    """Fast single-stroke path for a tiny component (cheap PCA centreline)."""
    pts = np.argwhere((np.asarray(mask_u8) > 0))
    if len(pts) < 2:
        return []
    xy = pts[:, ::-1].astype(np.float32)
    center = xy.mean(axis=0)
    cov = np.cov((xy - center).T)
    vals, vecs = np.linalg.eigh(cov)
    major = int(np.argmax(vals))
    if float(np.sqrt(max(0.0, float(vals[major])))) < 1.35:
        return []
    axis = vecs[:, major]
    proj = (xy - center) @ axis
    i0, i1 = int(np.argmin(proj)), int(np.argmax(proj))
    path = _px_to_mm([tuple(xy[i0]), tuple(xy[i1])], scale, h)
    return [path] if _path_length_mm(path) >= minimum_mm else []


def _line_intersection(p1, p2, p3, p4):
    """Return the intersection of two infinite lines, or None if parallel."""
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = p3
    x4, y4 = p4
    den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(den) < 1e-9:
        return None
    det1 = x1 * y2 - y1 * x2
    det2 = x3 * y4 - y3 * x4
    return (
        (det1 * (x3 - x4) - (x1 - x2) * det2) / den,
        (det1 * (y3 - y4) - (y1 - y2) * det2) / den,
    )


def _remove_short_corner_chamfers(points, tip_mm):
    """Replace tiny diagonal chamfers between long near-perpendicular edges.

    Rasterized square/rectangular corners can become a short diagonal segment
    between two long horizontal/vertical edges. Replacing the two chamfer
    vertices with the intersection of the long edges removes that wobble while
    retaining the actual corner. Short strokes and genuine small shapes are
    not changed because both neighbouring edges must be long.
    """
    if len(points) < 4:
        return points

    closed = len(points) >= 4 and math.hypot(
        points[0][0] - points[-1][0], points[0][1] - points[-1][1]
    ) <= 0.04
    core = list(points[:-1] if closed else points)
    if len(core) < (4 if closed else 4):
        return points

    short_limit = max(0.30, min(0.75, tip_mm * 1.25))
    long_limit = max(2.0, tip_mm * 3.0)
    intersection_limit = max(0.45, tip_mm * 0.9)

    changed = True
    while changed and len(core) >= 4:
        changed = False
        n = len(core)
        scan_count = n if closed else n - 3
        for i in range(scan_count):
            i0, i1, i2, i3 = i, (i + 1) % n, (i + 2) % n, (i + 3) % n
            a, b, c, d = core[i0], core[i1], core[i2], core[i3]
            prev_len = math.hypot(b[0] - a[0], b[1] - a[1])
            chamfer_len = math.hypot(c[0] - b[0], c[1] - b[1])
            next_len = math.hypot(d[0] - c[0], d[1] - c[1])
            if (chamfer_len <= 1e-6 or chamfer_len > short_limit
                    or prev_len < long_limit or next_len < long_limit):
                continue

            prev_dx, prev_dy = abs(b[0] - a[0]), abs(b[1] - a[1])
            next_dx, next_dy = abs(d[0] - c[0]), abs(d[1] - c[1])
            axis_tol = 0.15
            axis_aligned_pair = (
                (prev_dx <= axis_tol * prev_len and next_dy <= axis_tol * next_len)
                or (prev_dy <= axis_tol * prev_len and next_dx <= axis_tol * next_len)
            )
            if not axis_aligned_pair:
                continue

            dot = (b[0] - a[0]) * (d[0] - c[0]) + (b[1] - a[1]) * (d[1] - c[1])
            cosine = abs(dot / (prev_len * next_len))
            # The two long edges must form a clear corner (roughly 70-110 deg).
            if cosine > math.cos(math.radians(70.0)):
                continue

            corner = _line_intersection(a, b, c, d)
            if corner is None:
                continue
            if (math.hypot(corner[0] - b[0], corner[1] - b[1]) > intersection_limit
                    or math.hypot(corner[0] - c[0], corner[1] - c[1]) > intersection_limit):
                continue

            core[i1] = (float(corner[0]), float(corner[1]))
            del core[i2]
            changed = True
            break

    if closed and core:
        core.append(core[0])
    return core


def _closed_polygon_area(points):
    """Return the absolute shoelace area of a closed polyline in mm²."""
    if len(points) < 4:
        return 0.0
    vertices = points[:-1] if points[0] == points[-1] else points
    if len(vertices) < 3:
        return 0.0
    twice_area = 0.0
    for i, (x1, y1) in enumerate(vertices):
        x2, y2 = vertices[(i + 1) % len(vertices)]
        twice_area += x1 * y2 - x2 * y1
    return abs(twice_area) * 0.5


def _simplify_and_filter_paths(paths, tip_mm=0.8):
    """Simplify paths, remove sub-tip specks, and preserve meaningful strokes.

    Closed contours are filtered using BOTH enclosed area and perimeter. Open
    strokes are filtered using BOTH their bounding-box diagonal and path length.
    Thus a short isolated diagonal speck is removed, while an elongated fine
    stroke or a small closed dot with a drawable perimeter is retained.
    """
    tip = _clamp_float(tip_mm, 0.2, 5.0, 0.8)
    simplify_mm = max(0.035, min(0.10, tip * 0.10))
    duplicate_tol = max(0.01, min(0.04, tip * 0.025))
    min_extent_mm = max(0.30, tip * 1.10)
    min_length_mm = max(0.70, tip * 2.0)
    min_area_mm2 = max(0.04, tip * tip * 0.65)

    cleaned = []
    seen_edges = set()
    for raw_path in paths or []:
        pts = []
        for raw in raw_path:
            point = (float(raw[0]), float(raw[1]))
            if not pts or math.hypot(point[0] - pts[-1][0], point[1] - pts[-1][1]) > duplicate_tol:
                pts.append(point)
        if len(pts) < 2:
            continue

        closed = len(pts) >= 4 and math.hypot(
            pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]
        ) <= duplicate_tol
        curve = np.asarray(pts, dtype=np.float32).reshape((-1, 1, 2))
        approx = cv2.approxPolyDP(curve, simplify_mm, closed)
        simplified = [(float(p[0][0]), float(p[0][1])) for p in approx]
        if closed and len(simplified) >= 3:
            if math.hypot(
                simplified[0][0] - simplified[-1][0],
                simplified[0][1] - simplified[-1][1],
            ) > duplicate_tol:
                simplified.append(simplified[0])
            else:
                simplified[-1] = simplified[0]
        if len(simplified) < 2:
            continue

        simplified = _remove_short_corner_chamfers(simplified, tip)
        if len(simplified) < 2:
            continue

        length = _path_length_mm(simplified)
        xs = [point[0] for point in simplified]
        ys = [point[1] for point in simplified]
        extent = math.hypot(max(xs) - min(xs), max(ys) - min(ys))

        if closed:
            area = _closed_polygon_area(simplified)
            # A closed speck is noise only when BOTH its filled footprint and
            # its perimeter are below what this marker can reliably render.
            if area < min_area_mm2 and length < min_length_mm:
                continue
        else:
            # Keep long, narrow strokes; discard only compact short fragments.
            if extent < min_extent_mm and length < min_length_mm:
                continue
        # Ignore exact repeated geometry even when a closed path starts
        # at a different vertex or is traversed in reverse.
        rounded = [(round(x, 3), round(y, 3)) for x, y in simplified]
        key = frozenset(tuple(sorted((a, b))) for a, b in zip(rounded, rounded[1:]) if a != b)
        if not key or key in seen_edges:
            continue
        seen_edges.add(key)
        cleaned.append(simplified)

    return _sort_paths(cleaned)

def _wide_region_mask(mask_u8, scale, tip_mm):
    """Identify substantial solid interiors at physical drawing scale.

    An opening rejects ordinary line art even at high image resolution.
    Black and colored strokes are treated alike. Only a substantial broad
    core triggers filling; a small thick junction is not sufficient.
    """
    m = (mask_u8 > 0).astype(np.uint8)
    scale = _clamp_float(scale, 1e-6, 1e6, 0.2)
    radius_mm = max(2.0, 2.5 * _clamp_float(tip_mm, 0.2, 5.0, 0.8))
    radius_px = max(2, int(math.ceil(radius_mm / max(scale, 1e-6))))
    # Avoid constructing a huge kernel for a tiny component.
    if min(m.shape) < 2 * radius_px + 1:
        return np.zeros_like(m)
    distance = cv2.distanceTransform(np.pad(m, 1), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]
    core = (distance >= radius_px).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(core, connectivity=8)
    min_core_px = max(4, int(math.ceil(3.0 / max(scale * scale, 1e-12))))
    keep = stats[:, cv2.CC_STAT_AREA] >= min_core_px
    keep[0] = False
    if not np.any(keep):
        return np.zeros_like(m)
    core = keep[labels].astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius_px + 1, 2 * radius_px + 1))
    wide = cv2.dilate(core, kernel) & m
    # Reclaim the ordinary boundary of broad regions but not long thin arms.
    edge_px = max(1, int(math.ceil(_clamp_float(tip_mm, 0.2, 5.0, 0.8) / (2 * max(scale, 1e-6)))))
    edge_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * edge_px + 1, 2 * edge_px + 1))
    wide = cv2.dilate(wide, edge_kernel) & m
    # A long thin attachment can have little area compared with a large
    # filled body. Preserve it; only reclaim small boundary/corner scraps.
    residual = m & (1 - wide)
    if residual.any():
        distance_from_wide = cv2.distanceTransform(1 - wide, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        _, labels, _, _ = cv2.connectedComponentsWithStats(residual, connectivity=8)
        long_arms = np.unique(labels[(residual > 0) & (distance_from_wide > radius_px)])
        long_arms = long_arms[long_arms != 0]
        wide = m & (~np.isin(labels, long_arms)).astype(np.uint8)
    return wide


def _is_solid_blob(mask_u8, scale, tip_mm):
    """True for a medium solid shape too small for the wide-region test.

    A filled disc/square up to ~6 mm across has no core large enough for
    ``_wide_region_mask`` (which needs a >=2 mm radius core of >=3 mm²), so
    it used to fall through to skeleton tracing and vanish or collapse to a
    single centreline.  Such shapes are recognised by physical size plus
    solidity: compact, mostly convex, and thick compared with the pen tip.
    Rings, arcs and ordinary strokes have low solidity or bbox fill and are
    not affected; very large shapes keep the existing wide/narrow logic.
    """
    m = (np.asarray(mask_u8) > 0).astype(np.uint8)
    area_px = int(np.count_nonzero(m))
    if area_px < 8:
        return False
    scale = _clamp_float(scale, 1e-6, 1e6, 0.2)
    tip = _clamp_float(tip_mm, 0.2, 5.0, 0.8)
    rows = np.flatnonzero(m.any(axis=1))
    cols = np.flatnonzero(m.any(axis=0))
    bbox_h_mm = (int(rows[-1]) - int(rows[0]) + 1) * scale
    bbox_w_mm = (int(cols[-1]) - int(cols[0]) + 1) * scale
    if min(bbox_h_mm, bbox_w_mm) < max(1.1 * tip, 0.8):
        return False
    if max(bbox_h_mm, bbox_w_mm) > max(12.0, 15.0 * tip):
        return False
    if area_px * scale * scale < 0.35:
        return False
    if area_px / float((rows[-1] - rows[0] + 1) * (cols[-1] - cols[0] + 1)) < 0.38:
        return False
    half_thickness_mm = float(
        cv2.distanceTransform(m, cv2.DIST_L2, cv2.DIST_MASK_PRECISE).max()
    ) * scale
    if half_thickness_mm < max(0.55 * tip, 0.4):
        return False
    contours, _ = cv2.findContours(m * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return False
    largest = max(contours, key=cv2.contourArea)
    hull_area = cv2.contourArea(cv2.convexHull(largest))
    if hull_area <= 0:
        return False
    return (area_px / hull_area) >= 0.68


def _semantic_region_paths(mask_u8, scale, image_height, minimum_mm,
                           simplify_mm, fill_regions, step_mm, tip_mm):
    """Trace line art once; fill substantial and medium solid interiors."""
    mask = (np.asarray(mask_u8) > 0).astype(np.uint8)
    if not mask.any():
        return []
    scale = _clamp_float(scale, 1e-6, 1e6, 0.2)
    tip_mm = _clamp_float(tip_mm, 0.2, 5.0, 0.8)
    step_mm = _clamp_float(step_mm, 0.12, 5.0, 0.36)
    minimum_mm = _clamp_float(minimum_mm, 0.0, 100.0, 0.25)
    simplify_mm = _clamp_float(simplify_mm, 0.0, 100.0, 0.18)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    paths = []
    for component in range(1, count):
        area = int(stats[component, cv2.CC_STAT_AREA])
        if area < 8:
            continue

        local_mask, x0, y0, x1, y1 = _mask_component_crop(labels, component, stats)
        local_height = y1 - y0
        wide = _wide_region_mask(local_mask, scale, tip_mm)
        # Medium solid shapes (disc/square up to ~6 mm) miss the wide test
        # and would vanish as a skeleton point; outline + fill them instead.
        solid_blob = not wide.any() and _is_solid_blob(local_mask, scale, tip_mm)
        if solid_blob:
            wide = (local_mask > 0).astype(np.uint8)
        narrow = (local_mask > 0) & (wide == 0)
        local_paths = []
        if wide.any():
            local_paths.extend(_mask_to_contours(
                wide, scale, local_height,
                minimum_mm=minimum_mm, simplify_mm=simplify_mm,
                preserve_corners=True,
            ))
            if fill_regions:
                wide_area_mm2 = cv2.countNonZero(wide) * scale * scale
                region_step_mm = _fill_step_for_region(
                    step_mm, tip_mm, wide_area_mm2,
                )
                local_paths.extend(_solid_fill_paths(
                    wide, scale, local_height, region_step_mm, tip_mm,
                    minimum_mm, simplify_mm,
                ))
        if narrow.any():
            narrow_mask = narrow.astype(np.uint8) * 255
            # When a stroke joins a filled region, retain its connection to
            # the region boundary by allowing a small overlap at the seam.
            if wide.any():
                narrow_mask = ((cv2.dilate(narrow.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
                               & (local_mask > 0)).astype(np.uint8) * 255
            if not wide.any() and area < 16:
                local_paths.extend(_tiny_component_paths(narrow_mask, scale, local_height, minimum_mm))
            else:
                skeleton = _thin_binary(narrow_mask)
                local_paths.extend(_trace_skeleton(
                    skeleton, scale, local_height,
                    minimum_mm=minimum_mm, simplify_mm=simplify_mm,
                    preserve_corners=True,
                ))

        paths.extend(_shift_mm_paths(
            local_paths, x0 * scale, (image_height - local_height - y0) * scale,
        ))

    return paths


def _solid_fill_paths(mask_u8, scale, image_height, step_mm, tip_mm,
                      minimum_mm, simplify_mm):
    """Fill inside a broad region; its boundary was already emitted once."""
    return _solid_raster_paths(
        mask_u8, scale, image_height, step_mm,
        minimum_mm=minimum_mm, tip_mm=tip_mm,
    )
