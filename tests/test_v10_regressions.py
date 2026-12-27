"""v10 regressions: calibration pattern, arc radius cap, blob fill."""

import math
import re
import sys
import time
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from calibration.profile import DEFAULT_PROFILE  # noqa: E402
from communication.controller import GrblController  # noqa: E402
from image_processing.edges import EdgeOptions, convert_edges  # noqa: E402
from image_processing.palette import load_palette  # noqa: E402
from motion_planning.calibration_pattern import (  # noqa: E402
    calibration_actions,
    calibration_paths,
)
from motion_planning.gcode import build_layer_gcode  # noqa: E402
from motion_planning.plan import Action, Layer  # noqa: E402

PALETTE = load_palette(ROOT / 'config' / 'marker-palette.json')
PROFILE = dict(DEFAULT_PROFILE)


class CalibrationPatternTests(unittest.TestCase):
    def test_geometry_is_exactly_100_square_80_circle(self):
        paths = calibration_paths()
        square = paths[0]
        xs = [p[0] for p in square]
        ys = [p[1] for p in square]
        self.assertEqual(max(xs) - min(xs), 100.0)
        self.assertEqual(max(ys) - min(ys), 100.0)
        circle = paths[1]
        cxs = [p[0] for p in circle]
        cys = [p[1] for p in circle]
        self.assertAlmostEqual(max(cxs) - min(cxs), 80.0, places=6)
        self.assertAlmostEqual(max(cys) - min(cys), 80.0, places=6)
        for diagonal in paths[2:4]:
            length = math.hypot(diagonal[1][0] - diagonal[0][0],
                                diagonal[1][1] - diagonal[0][1])
            self.assertAlmostEqual(length, 141.421356, places=5)

    def test_actions_centred_and_inside_paper(self):
        _layer, actions = calibration_actions(
            PROFILE, (297.0, 210.0), 15.0)
        pts = [a.point for a in actions
               if a.point is not None and a.op == 'DRAW']
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        # Square spans exactly 100 mm, centred on the sheet.
        self.assertAlmostEqual(max(xs) - min(xs), 100.0, places=6)
        self.assertAlmostEqual((max(xs) + min(xs)) / 2.0, 148.5, places=6)
        self.assertAlmostEqual((max(ys) + min(ys)) / 2.0, 105.0, places=6)
        self.assertTrue(all(15.0 <= x <= 282.0 for x in xs))
        self.assertTrue(all(15.0 <= y <= 195.0 for y in ys))

    def test_too_small_paper_is_refused_not_clipped(self):
        with self.assertRaises(ValueError):
            calibration_actions(PROFILE, (120.0, 120.0), 15.0)

    def test_calibration_job_completes_on_simulator(self):
        layer, actions = calibration_actions(PROFILE, (297.0, 210.0), 15.0)
        controller = GrblController(PROFILE)
        controller.connect('Simulation')
        try:
            controller.start_job([layer], actions)
            deadline = time.monotonic() + 60.0
            while controller.job_running and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertFalse(controller.job_running)
            self.assertTrue(controller.job_finished,
                            f'state={controller.state} '
                            f'error={controller.last_error}')
            self.assertEqual(controller.last_error, '')
        finally:
            controller.disconnect()


def _stroke_gcode(points, tip_mm=0.6):
    layer = Layer('test', '#18181b', [points], tip_mm=tip_mm)
    actions = [Action('TRAVEL', points[0], feed=250.0),
               Action('PEN_DOWN')]
    actions += [Action('DRAW', p, feed=250.0) for p in points]
    actions.append(Action('PEN_UP'))
    return build_layer_gcode(layer, 0, PROFILE, actions)


_ARC_RE = re.compile(
    r'^(G[23]) X(-?[\d.]+) Y(-?[\d.]+) I(-?[\d.]+) J(-?[\d.]+)')


def _parse_moves(lines, start):
    """Yield (kind, end, center_or_None) for G1/G2/G3 moves."""
    pos = start
    for line in lines:
        m = _ARC_RE.match(line)
        if m:
            end = (float(m.group(2)), float(m.group(3)))
            center = (pos[0] + float(m.group(4)),
                      pos[1] + float(m.group(5)))
            yield m.group(1), pos, end, center
            pos = end
        elif line.startswith('G1 '):
            xy = dict(re.findall(r'([XY])(-?[\d.]+)', line))
            end = (float(xy['X']), float(xy['Y']))
            yield 'G1', pos, end, None
            pos = end


class ArcRadiusCapTests(unittest.TestCase):
    def test_no_arc_radius_over_8x_chord_and_deviation_kept(self):
        # Shallow wavy runs like the Mickey log's huge-radius arcs,
        # plus a real tight curve that should still fit arcs.
        points = []
        for i in range(241):
            x = i * 0.25
            points.append((x, 6.0 * math.sin(x / 18.0)
                           + 2.0 * math.sin(x / 5.0)))
        for i in range(1, 121):  # r=12 mm arc continuing the stroke
            a = -math.pi / 2 + i * (math.pi / 120.0)
            points.append((60.0 + 12.0 + 12.0 * math.sin(a),
                           points[240][1] + 12.0 + 12.0 * math.cos(a)
                           - 12.0))
        lines = _stroke_gcode(points)
        arcs = 0
        sampled = []
        for kind, start, end, center in _parse_moves(lines, points[0]):
            chord = math.hypot(end[0] - start[0], end[1] - start[1])
            if center is not None:
                arcs += 1
                radius = math.hypot(start[0] - center[0],
                                    start[1] - center[1])
                if chord > 1e-6:
                    self.assertLessEqual(
                        radius, 8.0 * chord + 0.01,
                        f'{kind} radius {radius:.1f} vs chord {chord:.2f}')
                for t in np.linspace(0, 1, 201):
                    a0 = math.atan2(start[1] - center[1],
                                    start[0] - center[0])
                    a1 = math.atan2(end[1] - center[1],
                                    end[0] - center[0])
                    sweep = ((a0 - a1) if kind == 'G2'
                             else (a1 - a0)) % (2 * math.pi)
                    ang = a0 + (-sweep if kind == 'G2' else sweep) * t
                    sampled.append((center[0] + radius * math.cos(ang),
                                    center[1] + radius * math.sin(ang)))
            else:
                for t in np.linspace(0, 1, 201):
                    sampled.append((start[0] + (end[0] - start[0]) * t,
                                    start[1] + (end[1] - start[1]) * t))
        self.assertGreater(arcs, 0)  # tight curve still uses arcs
        # Every original point stays within arc tolerance of the output.
        arr = np.array(sampled)
        worst = 0.0
        for p in points:
            worst = max(worst, float(np.min(
                np.hypot(arr[:, 0] - p[0], arr[:, 1] - p[1]))))
        self.assertLessEqual(worst, 0.25)


class BlobFillTests(unittest.TestCase):
    def _mickey_like(self):
        img = np.full((400, 537, 3), 255, np.uint8)
        cv2.circle(img, (268, 200), 150, (0, 0, 0), 4)
        for cx in (220, 316):
            cv2.ellipse(img, (cx, 180), (22, 45), 0, 0, 360, (0, 0, 0), 4)
            cv2.ellipse(img, (cx, 208), (11, 17), 0, 0, 360, (0, 0, 0), -1)
        return img

    def test_pupil_fill_is_dense_and_covers_blob_shape(self):
        result = convert_edges(
            Image.fromarray(self._mickey_like()), PALETTE,
            EdgeOptions(width_mm=140.0, sensitivity=50, shading=True))
        self.assertGreaterEqual(result.report.filled_regions, 2)
        scale = result.report.scale_mm_per_px
        rendered = np.zeros((400, 537), np.uint8)
        for path in result.layers[0].paths:
            pts = np.array([[x / scale, 400 - y / scale] for x, y in path],
                           dtype=np.int32)
            if len(pts) >= 2:
                cv2.polylines(rendered, [pts], False, 255, 2)
        for cx in (220, 316):
            # Whole pupil ellipse interior, not just its centre.
            ys, xs = np.mgrid[0:400, 0:537]
            inside = (((xs - cx) / 9.0) ** 2
                      + ((ys - 208) / 15.0) ** 2) <= 1.0
            coverage = float((rendered[inside] > 0).mean())
            self.assertGreater(coverage, 0.92,
                               f'pupil at {cx} coverage {coverage:.2f}')

    def test_bold_text_still_not_filled(self):
        img = np.full((300, 600, 3), 255, np.uint8)
        cv2.putText(img, 'HELLO', (40, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 2.2, (0, 0, 0), 4)
        result = convert_edges(
            Image.fromarray(img), PALETTE,
            EdgeOptions(sensitivity=50, shading=True))
        self.assertEqual(result.report.filled_regions, 0)
        self.assertLess(result.report.ink_length_mm, 600.0)


class SmoothingAndMotionTests(unittest.TestCase):
    def test_line_art_paths_are_smooth_and_faithful(self):
        # Wavy traced circle (pixel staircase) must smooth to few
        # points staying close to the original ink.
        img = np.full((400, 400, 3), 255, np.uint8)
        cv2.circle(img, (200, 200), 150, (0, 0, 0), 4)
        result = convert_edges(
            Image.fromarray(img), PALETTE,
            EdgeOptions(width_mm=140.0, sensitivity=50, shading=True))
        longest = max(result.layers[0].paths, key=len)
        # A 471 mm circle needs far fewer than one point per pixel.
        self.assertLess(len(longest), 220)
        scale = result.report.scale_mm_per_px
        for x, y in longest:
            r = math.hypot(x - 70.0, y - 70.0)
            self.assertLess(abs(r - 150 * scale), 0.45)

    def test_junction_deviation_default_and_applied(self):
        self.assertEqual(DEFAULT_PROFILE['junction_deviation'], 0.05)
        controller = GrblController(PROFILE)
        sent = []
        controller._send_setting = lambda n, v: sent.append((n, v))
        controller._require_settings_apply = lambda: True
        controller.apply_motion_settings()
        self.assertIn(('$11', 0.05), sent)
        self.assertEqual(controller.applied_motion_settings,
                         (250.0, 5.0, 0.05))


if __name__ == '__main__':
    unittest.main()
