"""Create G-code for the ChromaPlot plotter, including fitted XY arcs."""

import math

from calibration.profile import pen_commands
from motion_planning.plan import capped_feed


_ARC_LOOKAHEAD_POINTS = 64
_ARC_MIN_POINTS = 5
_ARC_MIN_SAGITTA_MM = 0.25
_ARC_MAX_RADIUS_MM = 2000.0
# A fitted arc whose radius dwarfs its chord is a nearly-straight run
# dressed up as a huge circle (I/J offsets of tens of mm for a few mm
# of travel).  Firmware arc interpolation of such arcs amplifies any
# step quantisation, and the geometry is indistinguishable from the
# straight segments it replaces, so reject radius > 8x chord and let
# the run fall back to lines/arcs that stay within tolerance.
_ARC_MAX_RADIUS_TO_CHORD = 8.0


def _format_mm(value):
    """Format coordinates without emitting visually confusing negative zero."""
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f'Cannot emit non-finite coordinate {value!r} as G-code.')
    if abs(number) < 0.0005:
        number = 0.0
    return f"{number:.3f}"


def _format_feed(feed):
    """Format a feed rate without rounding a slow feed down to F0."""
    number = float(feed)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f'Cannot emit invalid feed rate {feed!r} as G-code.')
    return f'{number:g}'


def _comment_text(value):
    """Make layer metadata safe to embed in a G-code comment line.

    A layer name coming from a hand-edited JSON file could contain a
    newline followed by arbitrary G-code; strip everything that is not
    printable ASCII so the comment can never become a second command.
    """
    # Never emit '?'/'!'/'~': they are GRBL real-time characters and
    # the host validator rejects them anywhere in an outbound line.
    # (The B&W layer name contains an em dash; mapping it to '?'
    # made every Black & White job fail before its first move.)
    text = ''.join(
        ch if 32 <= ord(ch) < 127 and ch not in '!~?' else '-'
        for ch in str(value)
    )
    return text.strip()[:80] or 'layer'


def _circle_from_three(a, b, c):
    """Return (cx, cy, radius) for a circle through three non-collinear points."""
    ax, ay = a
    bx, by = b
    cx, cy = c
    d = 2.0 * (
        ax * (by - cy) +
        bx * (cy - ay) +
        cx * (ay - by)
    )
    if abs(d) < 1e-9:
        return None

    aa = ax * ax + ay * ay
    bb = bx * bx + by * by
    cc = cx * cx + cy * cy
    ox = (
        aa * (by - cy) +
        bb * (cy - ay) +
        cc * (ay - by)
    ) / d
    oy = (
        aa * (cx - bx) +
        bb * (ax - cx) +
        cc * (bx - ax)
    ) / d
    radius = math.hypot(ax - ox, ay - oy)
    if not math.isfinite(radius) or radius <= 1e-6:
        return None
    return ox, oy, radius


def _arc_direction_and_sweep(points, center):
    """Return (clockwise, sweep_radians), rejecting non-monotonic point runs."""
    cx, cy = center
    vectors = [(p[0] - cx, p[1] - cy) for p in points]
    turn_sum = 0.0
    for a, b in zip(vectors, vectors[1:]):
        turn_sum += a[0] * b[1] - a[1] * b[0]
    if abs(turn_sum) < 1e-8:
        return None

    clockwise = turn_sum < 0.0
    angles = [math.atan2(v[1], v[0]) for v in vectors]
    sweep = 0.0
    for a0, a1 in zip(angles, angles[1:]):
        delta = ((a0 - a1) if clockwise else (a1 - a0)) % (2.0 * math.pi)
        # A large angular jump usually means this run crosses a corner or
        # contains unrelated geometry rather than one continuous circular arc.
        if delta > math.radians(100.0):
            return None
        sweep += delta

    if sweep <= 1e-4 or sweep > (2.0 * math.pi + 0.08):
        return None
    return clockwise, min(sweep, 2.0 * math.pi)


def _fit_arc(points, start, end, tolerance):
    """Fit one circular arc to points[start:end+1]; return center/direction or None."""
    run = points[start:end + 1]
    if len(run) < _ARC_MIN_POINTS:
        return None

    first, last = run[0], run[-1]
    closed = math.hypot(last[0] - first[0], last[1] - first[1]) <= 1e-4

    if closed:
        if len(run) < 8:
            return None
        circle = _circle_from_three(run[0], run[len(run) // 4], run[len(run) // 2])
    else:
        circle = _circle_from_three(run[0], run[len(run) // 2], run[-1])

    if circle is None:
        return None

    cx, cy, radius = circle
    if radius < 0.30 or radius > _ARC_MAX_RADIUS_MM:
        return None

    radial_errors = [
        abs(math.hypot(p[0] - cx, p[1] - cy) - radius)
        for p in run
    ]
    if max(radial_errors, default=float('inf')) > tolerance:
        return None

    if not closed:
        dx, dy = last[0] - first[0], last[1] - first[1]
        chord = math.hypot(dx, dy)
        if chord <= 1e-6:
            return None
        mid = run[len(run) // 2]
        sagitta = abs(
            dx * (mid[1] - first[1]) -
            dy * (mid[0] - first[0])
        ) / chord
        if sagitta < max(_ARC_MIN_SAGITTA_MM, tolerance * 1.5):
            return None
        if radius > _ARC_MAX_RADIUS_TO_CHORD * chord:
            return None

    direction = _arc_direction_and_sweep(run, (cx, cy))
    if direction is None:
        return None

    clockwise, sweep = direction
    if closed:
        # A closed contour is a complete circle, not a zero-length arc.
        sweep = 2.0 * math.pi
    elif sweep >= (2.0 * math.pi - 0.02):
        return None

    return {
        "end": end,
        "center": (cx, cy),
        "clockwise": clockwise,
        "sweep": sweep,
    }


def _line_fits(points, start, end, tolerance):
    """Check whether a point run is adequately represented by one straight line."""
    a = points[start]
    b = points[end]
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = math.hypot(dx, dy)
    if length <= 1e-8:
        return False

    for p in points[start + 1:end]:
        distance = abs(dx * (p[1] - a[1]) - dy * (p[0] - a[0])) / length
        if distance > tolerance:
            return False
        projection = ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (length * length)
        if projection < -0.01 or projection > 1.01:
            return False
    return True


def _compress_polyline(points, tolerance):
    """Convert a dense polyline into straight moves and circular arcs."""
    clean = []
    for raw in points:
        point = (float(raw[0]), float(raw[1]))
        if not clean or math.hypot(point[0] - clean[-1][0], point[1] - clean[-1][1]) > 0.001:
            clean.append(point)
    if len(clean) < 2:
        return []

    segments = []
    start = 0
    last = len(clean) - 1

    while start < last:
        max_end = min(last, start + _ARC_LOOKAHEAD_POINTS - 1)

        arc = None
        for end in range(max_end, start + _ARC_MIN_POINTS - 2, -1):
            arc = _fit_arc(clean, start, end, tolerance)
            if arc is not None:
                break

        line_end = None
        for end in range(max_end, start + 1, -1):
            if _line_fits(clean, start, end, tolerance):
                line_end = end
                break

        if arc is not None and (line_end is None or arc["end"] > line_end):
            arc["start"] = clean[start]
            arc["end_point"] = clean[arc["end"]]
            segments.append(("ARC", arc))
            start = arc["end"]
        elif line_end is not None:
            segments.append(("LINE", clean[line_end]))
            start = line_end
        else:
            segments.append(("LINE", clean[start + 1]))
            start += 1

    return segments


def build_layer_gcode(layer, layer_index, profile, actions_for_layer):
    """Generate the commands for one color layer, fitting G2/G3 arcs where safe."""
    profile = profile or {}
    pen_up, pen_down, _settle_seconds = pen_commands(profile)
    # No F60 floor: feeds are capped by max_rate but never raised above it.
    max_rate = profile.get('max_rate', 250.0)
    travel_speed = capped_feed(profile.get('travel_feed', max_rate), max_rate)
    draw_speed = capped_feed(profile.get('draw_feed', max_rate), max_rate)

    # The controller sends the initial pen-up once before the first layer and
    # keeps the pen raised during colour swaps. Do not repeat M5/G4 here.
    commands = [f'; === LAYER {layer_index + 1}: {_comment_text(layer.name)} '
                f'({_comment_text(layer.color)}) ===']

    pen_is_down = False
    last_feed = None
    last_xy = None
    actions = list(actions_for_layer or [])
    index = 0

    # Arc/line fitting may deviate from the smoothed path by at most
    # this much.  v10 allowed 0.12 mm for a 0.6 mm tip — over half a
    # machine step (0.2 mm) of extra, invisible-in-preview error on
    # top of the path itself.  v11 halves it to 0.06 mm; the cost is
    # a few more G1/G2/G3 commands, which the planner queue absorbs.
    try:
        tip_mm = float(getattr(layer, "tip_mm", 0.8) or 0.8)
    except (TypeError, ValueError):
        tip_mm = 0.8
    if not math.isfinite(tip_mm):
        tip_mm = 0.8
    tip_mm = max(0.2, min(5.0, tip_mm))
    arc_tolerance = min(0.08, max(0.04, tip_mm * 0.10))

    while index < len(actions):
        action = actions[index]

        if action.op == 'PEN_UP':
            if pen_is_down:
                commands.append(pen_up)
                pen_is_down = False
            index += 1
            continue

        if action.op == 'PEN_DOWN':
            if not pen_is_down:
                commands.append(pen_down)
                pen_is_down = True
            index += 1
            continue

        if action.op == 'TRAVEL' and action.point is not None:
            requested_feed = action.feed if action.feed > 0 else travel_speed
            feed = capped_feed(requested_feed, max_rate)
            point = (float(action.point[0]), float(action.point[1]))
            if not (math.isfinite(point[0]) and math.isfinite(point[1])):
                raise ValueError(f'Non-finite travel point {action.point!r} in layer G-code.')
            if last_xy is None or math.hypot(point[0] - last_xy[0], point[1] - last_xy[1]) > 0.001:
                commands.append(f'G0 X{_format_mm(point[0])} Y{_format_mm(point[1])} F{_format_feed(feed)}')
                last_xy = point
                last_feed = feed
            index += 1
            continue

        if action.op == 'DRAW' and action.point is not None:
            requested_feed = action.feed if action.feed > 0 else draw_speed
            feed = capped_feed(requested_feed, max_rate)

            # Gather a complete uninterrupted pen-down stroke so its points can
            # be fitted as arcs/lines rather than emitted as pixel-sized G1 moves.
            run = [last_xy] if last_xy is not None else []
            while index < len(actions):
                current = actions[index]
                if current.op != 'DRAW' or current.point is None:
                    break
                point = (float(current.point[0]), float(current.point[1]))
                if not (math.isfinite(point[0]) and math.isfinite(point[1])):
                    raise ValueError(f'Non-finite draw point {current.point!r} in layer G-code.')
                if not run or math.hypot(point[0] - run[-1][0], point[1] - run[-1][1]) > 0.001:
                    run.append(point)
                index += 1

            if len(run) >= 2:
                for kind, geometry in _compress_polyline(run, arc_tolerance):
                    if kind == "LINE":
                        point = geometry
                        if last_feed != feed:
                            commands.append(f'G1 X{_format_mm(point[0])} Y{_format_mm(point[1])} F{_format_feed(feed)}')
                            last_feed = feed
                        else:
                            commands.append(f'G1 X{_format_mm(point[0])} Y{_format_mm(point[1])}')
                        last_xy = point
                    else:
                        start_point = geometry["start"]
                        end_point = geometry["end_point"]
                        center_x, center_y = geometry["center"]
                        i_offset = center_x - start_point[0]
                        j_offset = center_y - start_point[1]
                        command = "G2" if geometry["clockwise"] else "G3"
                        feed_word = f' F{_format_feed(feed)}' if last_feed != feed else ''
                        commands.append(
                            f'{command} X{_format_mm(end_point[0])} Y{_format_mm(end_point[1])} '
                            f'I{_format_mm(i_offset)} J{_format_mm(j_offset)}{feed_word}'
                        )
                        last_xy = end_point
                        last_feed = feed
            elif run:
                point = run[-1]
                if last_feed != feed:
                    commands.append(f'G1 X{_format_mm(point[0])} Y{_format_mm(point[1])} F{_format_feed(feed)}')
                    last_feed = feed
                else:
                    commands.append(f'G1 X{_format_mm(point[0])} Y{_format_mm(point[1])}')
                last_xy = point
            continue

        index += 1

    if pen_is_down:
        commands.append(pen_up)
    return commands
