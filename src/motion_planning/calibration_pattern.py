"""Mechanical calibration pattern: 100 mm square, 80 mm circle, diagonals.

The pattern is an ordinary single-colour layer planned through the
normal ``plan()`` path, so it streams with the same timeouts, park
moves and pen-up safety as a drawing job.  Measure the result with a
ruler: square sides should be 100.0 mm, the circle 80.0 mm across in
both axes, and both diagonals 141.4 mm and equal.
"""

import math

from motion_planning.plan import Layer, paper_box, plan

SQUARE_MM = 100.0
CIRCLE_DIAMETER_MM = 80.0


def calibration_paths():
    """Pattern polylines in local mm, origin at the square's corner."""
    s = SQUARE_MM
    c = s / 2.0
    r = CIRCLE_DIAMETER_MM / 2.0
    circle = [
        (c + r * math.cos(2.0 * math.pi * i / 160.0),
         c + r * math.sin(2.0 * math.pi * i / 160.0))
        for i in range(161)
    ]
    return [
        # Square (closed), drawn first so its sides are easy to measure.
        [(0.0, 0.0), (s, 0.0), (s, s), (0.0, s), (0.0, 0.0)],
        # Circle, centred in the square.
        circle,
        # Both diagonals: equal length means the axes are square.
        [(0.0, 0.0), (s, s)],
        [(0.0, s), (s, 0.0)],
        # Centre cross.
        [(c - 6.0, c), (c + 6.0, c)],
        [(c, c - 6.0), (c, c + 6.0)],
        # Direction arrows inside the square: +Y (up) and +X (right),
        # so the measured sheet can be oriented unambiguously.
        [(c, s - 14.0), (c, s - 4.0)],
        [(c - 3.0, s - 8.0), (c, s - 4.0), (c + 3.0, s - 8.0)],
        [(s - 14.0, c), (s - 4.0, c)],
        [(s - 8.0, c - 3.0), (s - 4.0, c), (s - 8.0, c + 3.0)],
    ]


def build_calibration_layer(tip_mm=0.6):
    """Return the pattern as a single black layer."""
    return Layer('Mechanical calibration', '#18181b',
                 calibration_paths(), tip_mm=tip_mm)


def calibration_actions(profile, paper_size, margin):
    """Plan the pattern centred in the drawable paper area.

    Returns ``(layer, actions)`` ready for ``controller.start_job``.
    Raises ValueError if the drawable area cannot hold the 100 mm
    square, rather than silently clipping the measurement geometry.
    """
    xmin, ymin, xmax, ymax = paper_box(
        (0.0, 0.0), paper_size, margin, profile)
    if xmax - xmin < SQUARE_MM or ymax - ymin < SQUARE_MM:
        raise ValueError(
            f'Calibration pattern needs a drawable area of at least '
            f'{SQUARE_MM:g} x {SQUARE_MM:g} mm; the current paper/margin '
            f'leaves {xmax - xmin:.1f} x {ymax - ymin:.1f} mm. '
            'Use a larger sheet or a smaller margin.')
    # plan() places local (0,0) at margin + offset; centre the square.
    offset = ((xmin + xmax) / 2.0 - SQUARE_MM / 2.0 - float(margin),
              (ymin + ymax) / 2.0 - SQUARE_MM / 2.0 - float(margin))
    layer = build_calibration_layer()
    actions = plan([layer], (0.0, 0.0), paper_size, margin, profile,
                   offset=offset)
    if not actions:
        raise ValueError('Calibration pattern produced no drawable paths.')
    return layer, actions
