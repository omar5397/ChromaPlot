"""Toolpath data structures, paper layout validation, path sorting, and metrics.

Clipping is real segment clipping (Liang-Barsky) against the drawable
paper/machine box: the part of a stroke outside the box is removed and the
pen is lifted across the gap, instead of clamping coordinates onto the
margin edge and drawing an ink line along it.  A stroke that lies entirely
outside the box produces no actions at all, and a layer with no drawable
geometry left after clipping does not force a pen-swap pause.
"""

from dataclasses import dataclass, field
import math


@dataclass
class Layer:
    """Single-color marker layer containing 2D polylines in mm."""

    name: str
    color: str
    paths: list = field(default_factory=list)
    enabled: bool = True
    marker_id: str = ''
    tip_mm: float = 0.8
    # Exact-mode layers: planning must not join/snap their paths, must
    # refuse (not clip) geometry outside the drawable box, and plotting
    # must use the G1-only exact G-code builder.
    exact: bool = False
    exact_tolerance_mm: float | None = None
    exact_report_summary: str = ''


@dataclass
class Action:
    """Atomic motion/pen action in plotter toolpath."""

    op: str  # 'TRAVEL', 'DRAW', 'PEN_UP', 'PEN_DOWN', 'SWAP'
    point: tuple | None = None
    layer: int = 0
    feed: float = 0.0
    note: str = ''


def capped_feed(requested, max_rate):
    """Return a feed rate that never exceeds the configured maximum.

    There is deliberately no lower floor such as F60: a profile whose
    ``max_rate`` is 30 mm/min must produce F30 moves, not F60.  Invalid or
    non-positive inputs fall back to the (validated) maximum rate itself.
    """
    try:
        cap = float(max_rate)
    except (TypeError, ValueError):
        cap = 250.0
    if not math.isfinite(cap) or cap <= 0:
        cap = 250.0
    try:
        feed = float(requested)
    except (TypeError, ValueError):
        feed = cap
    if not math.isfinite(feed) or feed <= 0:
        feed = cap
    return min(cap, feed)


def _finite_pair(value, name):
    """Coerce a 2-sequence to a finite (x, y) float pair or raise."""
    try:
        x, y = float(value[0]), float(value[1])
    except (TypeError, ValueError, IndexError) as exc:
        raise ValueError(f'Invalid {name}: {value!r}') from exc
    if not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError(f'{name} must be finite, got {value!r}.')
    return x, y


def paper_box(origin, paper_size, margin, profile=None):
    """Compute drawable bounding box (xmin, ymin, xmax, ymax) inside paper & machine bounds."""
    ox, oy = _finite_pair(origin, 'paper origin')
    pw, ph = _finite_pair(paper_size, 'paper size')
    if pw <= 0 or ph <= 0:
        raise ValueError('Paper dimensions must be positive.')
    mg = float(margin)
    if not math.isfinite(mg):
        raise ValueError('Paper margin must be finite.')
    mg = max(0.0, mg)
    xmin = max(0.0, ox + mg)
    ymin = max(0.0, oy + mg)
    xmax = ox + pw - mg
    ymax = oy + ph - mg
    if xmax <= xmin or ymax <= ymin:
        raise ValueError('Paper margins exceed paper dimensions.')
    if profile:
        mw = float(profile.get('width', 1000.0))
        mh = float(profile.get('height', 1000.0))
        if not (math.isfinite(mw) and math.isfinite(mh)) or mw <= 0 or mh <= 0:
            raise ValueError('Machine travel width/height must be positive finite values.')
        xmax = min(xmax, mw)
        ymax = min(ymax, mh)
        if xmax <= xmin or ymax <= ymin:
            raise ValueError('Drawable area lies outside configured machine travel.')
    return xmin, ymin, xmax, ymax


def paper_start_point(origin, paper_size, margin, profile=None):
    """Return the bottom-center point of the safe drawable paper area."""
    xmin, ymin, xmax, _ymax = paper_box(origin, paper_size, margin, profile)
    return ((xmin + xmax) * 0.5, ymin)


def optimize_layer_paths(paths, start=(0.0, 0.0), join_tol_mm=0.25, join_paths=True):
    """Order paths and join only open strokes whose endpoints nearly touch.

    Closed contours remain separate. Open strokes within the join tolerance
    are snapped together at the shared endpoint, avoiding a tiny extra travel
    move without drawing an unintended bridge.
    """
    if not paths:
        return []
    remaining = [list(p) for p in paths if len(p) >= 2]
    if not remaining:
        return []

    ordered = []
    cx, cy = float(start[0]), float(start[1])
    join_sq = join_tol_mm * join_tol_mm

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

        if join_paths and ordered and best_d <= join_sq:
            previous = ordered[-1]
            previous_closed = len(previous) >= 4 and math.hypot(
                previous[0][0] - previous[-1][0],
                previous[0][1] - previous[-1][1],
            ) <= 0.01
            next_closed = len(nxt) >= 4 and math.hypot(
                nxt[0][0] - nxt[-1][0], nxt[0][1] - nxt[-1][1]
            ) <= 0.01
            if not previous_closed and not next_closed and len(nxt) >= 2:
                # The gap is smaller than the marker's practical resolution;
                # snap the next start to the previous endpoint rather than
                # creating a separate G0 or an unintended short bridge.
                nxt[0] = previous[-1]
                previous.extend(nxt[1:])
            else:
                ordered.append(nxt)
        else:
            ordered.append(nxt)
        cx, cy = ordered[-1][-1]

    return ordered


def _clip_segment(a, b, box):
    """Clip segment a-b to *box* (Liang-Barsky); return (p, q) or None."""
    xmin, ymin, xmax, ymax = box
    x0, y0 = a
    dx, dy = b[0] - x0, b[1] - y0
    t_lo, t_hi = 0.0, 1.0
    for p, q in ((-dx, x0 - xmin), (dx, xmax - x0),
                 (-dy, y0 - ymin), (dy, ymax - y0)):
        if p == 0.0:
            if q < 0.0:
                return None  # parallel and outside this edge
            continue
        t = q / p
        if p < 0.0:
            if t > t_hi:
                return None
            t_lo = max(t_lo, t)
        else:
            if t < t_lo:
                return None
            t_hi = min(t_hi, t)
    if t_lo > t_hi:
        return None
    start = (x0 + dx * t_lo, y0 + dy * t_lo)
    end = (x0 + dx * t_hi, y0 + dy * t_hi)
    # Clamp away floating-point dust so endpoints are never a hair outside.
    start = (min(max(start[0], xmin), xmax), min(max(start[1], ymin), ymax))
    end = (min(max(end[0], xmin), xmax), min(max(end[1], ymin), ymax))
    return start, end


def _clip_path(points, box):
    """Split a polyline into the sub-polylines that lie inside *box*.

    Gaps where the stroke leaves the box become separate subpaths, so the
    planner lifts the pen instead of drawing along the margin edge.  A
    degenerate dot inside the box is preserved as a two-point subpath.
    """
    if len(points) < 2:
        return []
    if all(p == points[0] for p in points):
        x, y = points[0]
        if box[0] <= x <= box[2] and box[1] <= y <= box[3]:
            return [[points[0], points[0]]]
        return []
    subpaths = []
    current = []
    for a, b in zip(points, points[1:]):
        clipped = _clip_segment(a, b, box)
        if clipped is None:
            if len(current) >= 2:
                subpaths.append(current)
            current = []
            continue
        start, end = clipped
        if current and math.hypot(start[0] - current[-1][0],
                                  start[1] - current[-1][1]) <= 1e-9:
            if math.hypot(end[0] - current[-1][0], end[1] - current[-1][1]) > 1e-9:
                current.append(end)
        else:
            if len(current) >= 2:
                subpaths.append(current)
            current = [start] if start == end else [start, end]
    if len(current) >= 2:
        subpaths.append(current)
    # Drop zero-length remainders (a stroke merely touching a corner);
    # genuine dots were handled above.
    return [
        sub for sub in subpaths
        if any(math.hypot(p[0] - sub[0][0], p[1] - sub[0][1]) > 1e-9 for p in sub[1:])
    ]


def plan(layers, origin, paper_size, margin, profile, offset=(0.0, 0.0), clip_to_box=True):
    """Convert active layers into ordered actions, starting at bottom-center of the safe area.

    Strokes are segment-clipped to the drawable box (see module docstring);
    layers left with no drawable geometry produce no actions and no
    pen-swap pause.
    """
    ox, oy = _finite_pair(origin, 'paper origin')
    mg = float(margin)
    if not math.isfinite(mg):
        raise ValueError('Paper margin must be finite.')
    mg = max(0.0, mg)
    off_x, off_y = _finite_pair(offset, 'drawing offset')
    base_x = ox + mg + off_x
    base_y = oy + mg + off_y

    profile = profile or {}
    mw = float(profile.get('width', 1000.0))
    mh = float(profile.get('height', 1000.0))
    if not (math.isfinite(mw) and math.isfinite(mh)) or mw <= 0 or mh <= 0:
        raise ValueError('Machine travel width/height must be positive finite values.')
    if paper_size is None:
        clip_bounds = (0.0, 0.0, mw, mh)
        start_point = (ox, oy)
    else:
        clip_bounds = paper_box(origin, paper_size, margin, profile)
        start_point = paper_start_point(origin, paper_size, margin, profile)

    max_rate = profile.get('max_rate', 250.0)
    travel_feed = capped_feed(profile.get('travel_feed', max_rate), max_rate)
    draw_feed = capped_feed(profile.get('draw_feed', max_rate), max_rate)
    park_on_swap = bool(profile.get('park_on_swap', True))

    # First pass: world-space, clipped subpaths per layer.  Only layers
    # with real drawable geometry take part, so a degenerate/fully clipped
    # layer never forces a pen swap.
    drawable_layers = []
    for layer_idx, lyr in enumerate(layers):
        if not getattr(lyr, 'enabled', True) or not lyr.paths:
            continue
        subpaths = []
        for path in lyr.paths:
            world_pts = []
            for point in path:
                px, py = _finite_pair(point, f'path point in layer {lyr.name!r}')
                world_pts.append((base_x + px, base_y + py))
            if len(world_pts) < 2:
                continue
            if clip_to_box and getattr(lyr, 'exact', False):
                xmin, ymin, xmax, ymax = clip_bounds
                outside = [(x, y) for x, y in world_pts
                           if x < xmin - 1e-9 or y < ymin - 1e-9
                           or x > xmax + 1e-9 or y > ymax + 1e-9]
                if outside:
                    raise ValueError(
                        f'Exact layer {lyr.name!r} extends outside the '
                        f'drawable paper area ({len(outside)} point(s), '
                        f'first at {outside[0][0]:.2f}, {outside[0][1]:.2f} mm; '
                        f'area {xmin:.2f}..{xmax:.2f} x {ymin:.2f}..{ymax:.2f} mm). '
                        'Exact mode refuses to clip silently: reduce the '
                        'drawing width, margin or offset.'
                    )
                subpaths.append(world_pts)
            elif clip_to_box:
                subpaths.extend(_clip_path(world_pts, clip_bounds))
            else:
                subpaths.append(world_pts)
        if subpaths:
            drawable_layers.append((layer_idx, lyr, subpaths))

    actions = []
    cur_pt = start_point
    if drawable_layers and paper_size is not None:
        # Move pen-up from the work origin to the shared start/pen-swap point.
        actions.append(Action('TRAVEL', start_point, layer=drawable_layers[0][0],
                              feed=travel_feed,
                              note='Initial move to bottom-center start point'))

    for order_pos, (layer_idx, lyr, subpaths) in enumerate(drawable_layers):
        if order_pos > 0:
            actions.append(Action('SWAP', None, layer=layer_idx,
                                  note=f'{lyr.name} ({lyr.color})'))
            # The controller parks here after each completed color when enabled.
            if park_on_swap:
                cur_pt = start_point

        exact_layer = bool(getattr(lyr, 'exact', False))
        for world_pts in optimize_layer_paths(
                subpaths, start=cur_pt, join_paths=not exact_layer):
            if len(world_pts) < 2:
                continue
            actions.append(Action('PEN_UP', None, layer=layer_idx))
            travel_threshold = 1e-9 if exact_layer else 0.01
            if math.hypot(world_pts[0][0] - cur_pt[0],
                          world_pts[0][1] - cur_pt[1]) > travel_threshold:
                actions.append(Action('TRAVEL', world_pts[0], layer=layer_idx,
                                      feed=travel_feed))
            actions.append(Action('PEN_DOWN', None, layer=layer_idx))
            for pt in world_pts[1:]:
                actions.append(Action('DRAW', pt, layer=layer_idx, feed=draw_feed))
            cur_pt = world_pts[-1]

    if actions and drawable_layers:
        actions.append(Action('PEN_UP', None, layer=drawable_layers[-1][0]))
    return actions


def bounds(actions):
    """Return (xmin, ymin, xmax, ymax) across all motion actions."""
    pts = [a.point for a in actions if a.point is not None]
    if not pts:
        return (0.0, 0.0, 0.0, 0.0)
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return (min(xs), min(ys), max(xs), max(ys))


def metrics(actions, start=(0.0, 0.0), settle_ms=500.0, travel_feed=250.0, draw_feed=250.0):
    """Compute (travel_mm, draw_mm, estimated_seconds) for a planned action list.

    The estimate counts servo settle time only for real pen transitions
    (the plan contains redundant PEN_UP actions that the G-code builder
    deduplicates, so counting every one would double-count), and uses the
    actual action feeds without an artificial speed floor.  It remains an
    estimate: acceleration ramps and pen-swap pauses are not included.
    """
    cx, cy = _finite_pair(start, 'metrics start')
    travel_mm = 0.0
    draw_mm = 0.0
    sec = 0.0
    settle = float(settle_ms)
    settle_s = max(0.0, settle / 1000.0) if math.isfinite(settle) else 0.0
    default_travel = capped_feed(travel_feed, travel_feed)
    default_draw = capped_feed(draw_feed, draw_feed)
    pen_is_down = False

    for a in actions:
        if a.op == 'TRAVEL' and a.point is not None:
            d = math.hypot(a.point[0] - cx, a.point[1] - cy)
            travel_mm += d
            feed = a.feed if a.feed and math.isfinite(a.feed) and a.feed > 0 else default_travel
            sec += d / (feed / 60.0)
            cx, cy = a.point
        elif a.op == 'DRAW' and a.point is not None:
            d = math.hypot(a.point[0] - cx, a.point[1] - cy)
            draw_mm += d
            feed = a.feed if a.feed and math.isfinite(a.feed) and a.feed > 0 else default_draw
            sec += d / (feed / 60.0)
            cx, cy = a.point
        elif a.op == 'PEN_DOWN' and not pen_is_down:
            pen_is_down = True
            sec += settle_s
        elif a.op == 'PEN_UP' and pen_is_down:
            pen_is_down = False
            sec += settle_s
    return travel_mm, draw_mm, sec
