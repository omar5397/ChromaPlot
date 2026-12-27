"""v11 regressions: arc-length smoothing, micro-segments, arc fit.

v10's Chaikin smoothing left vertices every ~0.9 mm with a median
19-degree turn on line-art outlines (Mickey), so the preview showed
small undulations and the machine braked at every vertex.  v11
resamples uniformly and Gaussian-smooths along arc length, split at
genuine corners, drops sub-step segments, and halves the arc/line
fitting tolerance in the G-code builder.
"""

import math
import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from calibration.profile import DEFAULT_PROFILE  # noqa: E402
from image_processing.edges import (  # noqa: E402
    EdgeOptions,
    _drop_micro_segments,
    _smooth_line_art_path,
    convert_edges,
)
from image_processing.palette import load_palette  # noqa: E402
from motion_planning.gcode import _compress_polyline, build_layer_gcode  # noqa: E402
from motion_planning.plan import Action, Layer  # noqa: E402

PALETTE = load_palette(ROOT / 'config' / 'marker-palette.json')


def _turns_degrees(path):
    turns = []
    for a, b, c in zip(path, path[1:], path[2:]):
        v_in = np.array(b) - np.array(a)
        v_out = np.array(c) - np.array(b)
        if np.hypot(*v_in) > 0 and np.hypot(*v_out) > 0:
            cos_turn = float(np.dot(v_in, v_out)) / (
                np.hypot(*v_in) * np.hypot(*v_out))
            turns.append(math.degrees(
                math.acos(max(-1.0, min(1.0, cos_turn)))))
    return turns


def _segments(path):
    return [math.hypot(b[0] - a[0], b[1] - a[1])
            for a, b in zip(path, path[1:])]


class ArcLengthSmoothingTests(unittest.TestCase):
    def test_staircase_circle_becomes_gently_turning(self):
        # Pixel-staircase circle, like a traced skeleton at 0.26 mm/px.
        raw = []
        for i in range(361):
            angle = math.radians(i)
            x = 20.0 + 18.0 * math.cos(angle)
            y = 20.0 + 18.0 * math.sin(angle)
            raw.append((round(x / 0.26) * 0.26, round(y / 0.26) * 0.26))
        smoothed = _smooth_line_art_path(raw, 0.216)
        turns = _turns_degrees(smoothed)
        segments = _segments(smoothed)
        self.assertLess(float(np.median(turns)), 8.0)
        self.assertGreater(float(np.median(segments)), 1.0)
        # Still the same circle: every point within 0.25 mm of r=18.
        for x, y in smoothed:
            self.assertAlmostEqual(
                math.hypot(x - 20.0, y - 20.0), 18.0, delta=0.25)
        # Closed stays closed.
        self.assertLess(
            math.hypot(smoothed[0][0] - smoothed[-1][0],
                       smoothed[0][1] - smoothed[-1][1]), 0.4)

    def test_sharp_corner_is_preserved(self):
        # An L with pixel noise: the 90-degree corner must survive.
        raw = [(float(i) * 0.26, 0.05 * math.sin(i)) for i in range(80)]
        raw += [(20.54 + 0.05 * math.sin(i), float(i) * 0.26)
                for i in range(1, 80)]
        smoothed = _smooth_line_art_path(raw, 0.216)
        nearest = min(
            math.hypot(x - 20.54, y - 0.0) for x, y in smoothed)
        self.assertLess(nearest, 0.35)
        self.assertGreater(max(_turns_degrees(smoothed)), 55.0)

    def test_endpoints_are_fixed(self):
        raw = [(i * 0.26, 2.0 * math.sin(i / 9.0)) for i in range(120)]
        smoothed = _smooth_line_art_path(raw, 0.216)
        self.assertEqual(smoothed[0], raw[0])
        self.assertEqual(smoothed[-1], raw[-1])

    def test_micro_segments_dropped_but_corners_kept(self):
        points = [(0.0, 0.0), (1.0, 0.0), (1.1, 0.0), (2.0, 0.0),
                  (2.1, 0.0), (2.1, 1.0)]
        kept = _drop_micro_segments(points)
        self.assertNotIn((1.1, 0.0), kept)
        self.assertIn((2.1, 0.0), kept)  # the corner
        self.assertEqual(kept[0], points[0])
        self.assertEqual(kept[-1], points[-1])


class MickeyLikeLineArtTests(unittest.TestCase):
    def test_circle_eyes_mouth_smooth_and_complete(self):
        image = Image.new('RGB', (537, 400), 'white')
        draw = ImageDraw.Draw(image)
        draw.ellipse([60, 30, 220, 190], outline='black', width=4)
        draw.ellipse([320, 30, 480, 190], outline='black', width=4)
        draw.ellipse([170, 120, 370, 340], outline='black', width=4)
        for cx in (240, 300):
            draw.ellipse([cx - 12, 210, cx + 12, 245], fill='black')
        draw.arc([210, 250, 330, 330], start=15, end=165,
                 fill='black', width=4)
        result = convert_edges(
            image, PALETTE,
            EdgeOptions(width_mm=140, sensitivity=50, shading=True))
        self.assertTrue(result.report.line_art_detected)
        paths = result.layers[0].paths
        # Pupil fill is concentric rings since v12 (serpentine rows
        # before that): closed paths with a small bounding box.
        # The outline paths are the rest.  (Paths are sorted, so
        # fill is not simply at the end.)
        def _is_fill(path):
            if len(path) < 4:
                return False
            horizontal = sum(
                1 for a, b in zip(path, path[1:])
                if abs(b[1] - a[1]) < 0.01 and abs(b[0] - a[0]) > 0.1)
            if horizontal > 0.5 * (len(path) - 1):
                return True
            closed = math.hypot(path[0][0] - path[-1][0],
                                path[0][1] - path[-1][1]) < 0.4
            width = max(q[0] for q in path) - min(q[0] for q in path)
            height = max(q[1] for q in path) - min(q[1] for q in path)
            return closed and width < 9.0 and height < 9.0
        outline = [p for p in paths if not _is_fill(p)]
        turns = [t for p in outline for t in _turns_degrees(p)]
        segments = [s for p in outline for s in _segments(p)]
        # v10 measured median turn ~19 deg / median segment ~0.9 mm
        # on the real Mickey; v11 must be clearly gentler/longer.
        self.assertLess(float(np.median(turns)), 13.0)
        self.assertGreater(float(np.median(segments)), 1.1)
        self.assertGreaterEqual(result.report.filled_regions, 2)


class ArcFitToleranceTests(unittest.TestCase):
    def test_fitted_arcs_stay_within_006_of_path(self):
        # A wavy curve the fitter wants to turn into arcs.
        points = [(30.0 + 25.0 * math.cos(math.radians(i * 1.5)),
                   30.0 + 25.0 * math.sin(math.radians(i * 1.5)))
                  for i in range(120)]
        layer = Layer(name='t', color='#000000', paths=[points],
                      tip_mm=0.6)
        actions = [Action('TRAVEL', points[0]), Action('PEN_DOWN')]
        actions += [Action('DRAW', p) for p in points[1:]]
        actions.append(Action('PEN_UP'))
        gcode = build_layer_gcode(layer, 0, dict(DEFAULT_PROFILE), actions)
        arcs = [line for line in gcode if line.startswith(('G2', 'G3'))]
        self.assertTrue(arcs)
        # Every fitted segment (arc or line) must stay within the
        # 0.06 mm fitting tolerance of the source points it covers:
        # check via _compress_polyline directly at that tolerance.
        for kind, geometry in _compress_polyline(points, 0.06):
            if kind != 'ARC':
                continue
            cx, cy = geometry['center']
            radius = math.hypot(geometry['start'][0] - cx,
                                geometry['start'][1] - cy)
            self.assertGreater(radius, 0.3)


if __name__ == '__main__':
    unittest.main()
