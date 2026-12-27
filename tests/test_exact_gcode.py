"""Tests for the maximum-fidelity exact image -> G-code library."""

import math
import re
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from image_processing.exact_gcode import (  # noqa: E402
    ExactOptions,
    build_exact_layer_gcode,
    convert_exact,
    evaluate_fidelity,
    image_to_exact_gcode,
    layers_to_exact_gcode,
)
from image_processing.palette import MarkerColor  # noqa: E402
from motion_planning.plan import plan  # noqa: E402

BLACK = [MarkerColor('Black', '#000000', True, 0.8)]


def _canvas(draw_fn, size=400):
    image = Image.new('RGB', (size, size), 'white')
    draw_fn(ImageDraw.Draw(image))
    return image


def _convert(image, markers=None, **kwargs):
    kwargs.setdefault('width_mm', 100.0)
    return convert_exact(image, markers or BLACK, ExactOptions(**kwargs))


class ExactGeometryTests(unittest.TestCase):
    def test_filled_square_is_nearly_exact(self):
        result = _convert(_canvas(
            lambda d: d.rectangle([100, 100, 299, 299], fill='black')))
        self.assertEqual(result.extent, (100.0, 100.0))
        self.assertGreater(result.report.iou, 0.99)
        self.assertGreater(result.report.recall, 0.99)
        self.assertGreater(result.report.precision, 0.99)
        self.assertLess(result.report.boundary_max_mm, 0.5)
        self.assertEqual(result.report.filled_components, 1)
        # Geometry stays inside the 25..75 mm square (pixel-edge exact).
        for path in result.layers[0].paths:
            for x, y in path:
                self.assertTrue(24.5 <= x <= 75.5, (x, y))
                self.assertTrue(24.5 <= y <= 75.5, (x, y))

    def test_circle_and_hole(self):
        circle = _convert(_canvas(
            lambda d: d.ellipse([80, 80, 319, 319], fill='black')))
        self.assertGreater(circle.report.iou, 0.99)

        def ring(draw):
            draw.rectangle([80, 80, 319, 319], fill='black')
            draw.ellipse([150, 150, 249, 249], fill='white')

        holed = _convert(_canvas(ring))
        self.assertGreater(holed.report.iou, 0.99)
        # No ink path may cross the hole centre.
        for path in holed.layers[0].paths:
            for x, y in path:
                self.assertGreater(math.hypot(x - 50.0, y - 50.0), 10.0)

    def test_diagonal_line_is_continuous_and_covered(self):
        result = _convert(_canvas(
            lambda d: d.line([40, 360, 360, 40], fill='black', width=3)))
        self.assertLessEqual(len(result.layers[0].paths), 4)
        self.assertGreater(result.report.recall, 0.85)
        self.assertGreater(result.report.iou, 0.85)

    def test_two_adjacent_colours_stay_separate(self):
        def two(draw):
            draw.rectangle([60, 100, 199, 299], fill=(255, 0, 0))
            draw.rectangle([200, 100, 339, 299], fill=(0, 0, 255))

        markers = [MarkerColor('Red', '#ff0000', True, 0.8),
                   MarkerColor('Blue', '#0000ff', True, 0.8)]
        result = _convert(_canvas(two), markers)
        self.assertEqual([layer.name for layer in result.layers],
                         ['Red', 'Blue'])
        self.assertGreater(result.report.iou, 0.99)
        self.assertAlmostEqual(result.report.color_mean_delta_e, 0.0, places=6)
        red_xs = [x for path in result.layers[0].paths for x, _ in path]
        blue_xs = [x for path in result.layers[1].paths for x, _ in path]
        self.assertLess(max(red_xs), 50.5)
        self.assertGreater(min(blue_xs), 49.5)

    def test_tiny_details_are_never_deleted(self):
        def details(draw):
            draw.rectangle([80, 80, 200, 200], fill='black')
            draw.rectangle([320, 320, 321, 321], fill='black')   # 2x2 px
            draw.rectangle([340, 80, 343, 83], fill='black')     # 4x4 px

        result = _convert(_canvas(details))
        points = [point for path in result.layers[0].paths for point in path]
        # A mark exists at each tiny detail's location (mm, origin bottom-left).
        self.assertTrue(any(abs(x - 80.25) < 1.0 and abs(y - 19.75) < 1.0
                            for x, y in points))
        self.assertTrue(any(abs(x - 85.5) < 1.5 and abs(y - 79.5) < 1.5
                            for x, y in points))
        self.assertGreaterEqual(result.report.tiny_components, 1)
        self.assertGreater(result.report.iou, 0.99)

    def test_close_lines_are_kept_apart(self):
        def grid(draw):
            for i in range(8):
                draw.line([60, 60 + i * 40, 340, 60 + i * 40],
                          fill='black', width=2)
            for i in range(5):
                draw.line([60 + i * 70, 40, 60 + i * 70, 360],
                          fill='black', width=2)

        result = _convert(_canvas(grid))
        # Lines are 0.5 mm wide, pen is 0.8 mm: coverage must be ~full
        # even though extra ink is a physical pen limit.
        self.assertGreater(result.report.recall, 0.98)
        self.assertTrue(result.report.warnings)

    def test_paper_white_exclusion_is_optional(self):
        image = _canvas(
            lambda d: d.rectangle([150, 150, 249, 249], fill='black'))
        markers = [MarkerColor('Black', '#000000', True, 0.8),
                   MarkerColor('White', '#ffffff', True, 0.8)]
        ignored = _convert(image, markers, ignore_paper_white=True)
        self.assertEqual([layer.name for layer in ignored.layers], ['Black'])
        kept = _convert(image, markers, ignore_paper_white=False)
        self.assertEqual([layer.name for layer in kept.layers],
                         ['Black', 'White'])

    def test_simplify_tolerance_is_respected_and_effective(self):
        image = _canvas(lambda d: d.ellipse([80, 80, 319, 319], fill='black'))
        fine = _convert(image, simplify_tolerance_mm=0.0)
        coarse = _convert(image, simplify_tolerance_mm=0.5)
        fine_points = sum(len(p) for p in fine.layers[0].paths)
        coarse_points = sum(len(p) for p in coarse.layers[0].paths)
        self.assertLess(coarse_points, fine_points)
        self.assertGreater(coarse.report.iou, 0.98)

    def test_no_downscale_by_default_and_resize_is_reported(self):
        image = _canvas(lambda d: d.rectangle([10, 10, 90, 90], fill='black'),
                        size=200)
        result = _convert(image)
        self.assertFalse(result.report.resized)
        self.assertEqual(result.report.used_size, (200, 200))
        capped = _convert(image, max_pixels=10_000)
        self.assertTrue(capped.report.resized)
        self.assertTrue(any('downscaled' in w for w in capped.report.warnings))

    def test_bounds_refuse_silent_clipping(self):
        image = _canvas(lambda d: d.rectangle([10, 10, 90, 90], fill='black'),
                        size=200)
        with self.assertRaises(ValueError):
            _convert(image, bounds_mm=(50.0, 50.0))


class ExactMediumBandRegressionTests(unittest.TestCase):
    """Bands a little wider than the pen tip must not vanish or gap.

    Regression: offset skeleton passes were rejected point-by-point
    where the staircase skeleton's distance field dipped (a 6 px
    diagonal at 0.175 mm/px with a 0.8 mm tip lost the whole component
    or half its width), horizontal hatch phase missed medium bands,
    and the fidelity report omitted markers with no layer, reporting
    a missing drawing as IoU/recall/precision = 1.0.
    """

    # 400x300 at 70 mm wide = 0.175 mm/px, tip 0.8 mm (~4.6 px).
    def _convert_cv(self, image):
        return convert_exact(image, BLACK, ExactOptions(width_mm=70.0))

    def test_diagonal_and_horizontal_width_sweep(self):
        for width in (1, 2, 3, 4, 6, 8, 10, 14, 20):
            for label, start, end in (
                    ('diagonal', (40, 260), (360, 235)),
                    ('horizontal', (40, 150), (360, 150))):
                with self.subTest(width=width, orientation=label):
                    image = np.full((300, 400, 3), 255, np.uint8)
                    cv2.line(image, start, end, (0, 0, 0), width)
                    result = self._convert_cv(image)
                    self.assertEqual(len(result.layers), 1)
                    self.assertTrue(result.layers[0].paths)
                    self.assertGreaterEqual(result.report.recall, 0.95)
                    if width >= 3:
                        self.assertGreaterEqual(
                            result.report.precision, 0.95)
                    # The report must never claim perfection for ink
                    # that is not fully covered.
                    if result.report.recall < 1.0:
                        self.assertLess(result.report.iou, 1.0)

    def test_thin_ring_width_sweep(self):
        for width in (3, 6, 8, 10, 14):
            with self.subTest(width=width):
                image = np.full((300, 400, 3), 255, np.uint8)
                cv2.circle(image, (200, 150), 90, (0, 0, 0), width)
                result = self._convert_cv(image)
                self.assertEqual(len(result.layers), 1)
                self.assertTrue(result.layers[0].paths)
                self.assertGreaterEqual(result.report.recall, 0.95)
                self.assertGreaterEqual(result.report.precision, 0.95)

    def test_composite_ring_rectangle_and_medium_diagonal(self):
        image = np.full((300, 400, 3), 255, np.uint8)
        cv2.circle(image, (110, 110), 70, (0, 0, 0), 8)
        cv2.rectangle(image, (250, 40), (360, 150), (0, 0, 0), -1)
        cv2.line(image, (40, 260), (360, 235), (0, 0, 0), 6)
        result = self._convert_cv(image)
        self.assertEqual(len(result.layers), 1)
        self.assertTrue(result.layers[0].paths)
        self.assertGreaterEqual(result.report.recall, 0.95)
        self.assertLess(result.report.boundary_max_mm, 2.0)

    def test_missing_layer_is_counted_as_uncovered_not_perfect(self):
        labels = np.full((300, 400), -1, np.int32)
        labels[50:150, 50:200] = 0
        overall, per_layer, _cell = evaluate_fidelity(
            [], labels, BLACK, (70.0, 52.5), 70.0 / 400,
            ExactOptions(width_mm=70.0))
        self.assertEqual(overall['iou'], 0.0)
        self.assertEqual(overall['recall'], 0.0)
        self.assertEqual(len(per_layer), 1)
        self.assertEqual(per_layer[0].paths, 0)
        self.assertGreater(per_layer[0].target_area_mm2, 0.0)
        self.assertEqual(per_layer[0].rendered_area_mm2, 0.0)


class ExactGcodeTests(unittest.TestCase):
    def _result_and_lines(self):
        image = _canvas(lambda d: d.ellipse([80, 80, 319, 319], fill='black'))
        return image_to_exact_gcode(
            image, BLACK, ExactOptions(width_mm=100.0),
            profile={'max_rate': 250, 'travel_feed': 250, 'draw_feed': 250})

    def test_gcode_is_g1_only_with_three_decimals(self):
        _result, lines = self._result_and_lines()
        self.assertIn('G21', lines)
        self.assertIn('G90', lines)
        self.assertIn('M3', lines)
        self.assertIn('M5', lines)
        for line in lines:
            self.assertLessEqual(len(line.encode('ascii')), 127)
            self.assertIsNone(re.match(r'G[23]\b', line), line)
            for coord in re.findall(r'[XY](-?\d+\.\d+)', line):
                self.assertEqual(len(coord.split('.')[1]), 3, line)
        self.assertTrue(any(line.startswith('; ChromaPlot EXACT')
                            for line in lines))
        self.assertTrue(any('IoU' in line for line in lines))

    def test_layer_gcode_from_actions_has_no_arcs(self):
        result, _lines = self._result_and_lines()
        profile = {'width': 297, 'height': 210, 'max_rate': 250,
                   'travel_feed': 250, 'draw_feed': 250,
                   'park_on_swap': True}
        actions = plan(result.layers, (0, 0), (297, 210), 15, profile)
        lines = build_exact_layer_gcode(result.layers[0], 0, profile, actions)
        self.assertFalse(any(re.match(r'G[23]\b', line) for line in lines))
        self.assertTrue(any(line.startswith('G1 ') for line in lines))

    def test_exact_plan_refuses_to_clip(self):
        result, _lines = self._result_and_lines()
        profile = {'width': 297, 'height': 210}
        with self.assertRaises(ValueError):
            # 100 mm drawing cannot fit a 60 mm paper with 15 mm margins.
            plan(result.layers, (0, 0), (60, 60), 15, profile)

    def test_exact_plan_never_joins_paths(self):
        from motion_planning.plan import Layer
        # Two strokes 0.1 mm apart: the heuristic planner joins these,
        # exact planning must keep the pen-up gap.
        layer = Layer(name='Black', color='#000000', tip_mm=0.8, exact=True,
                      paths=[[(10.0, 10.0), (20.0, 10.0)],
                             [(20.1, 10.0), (30.0, 10.0)]])
        profile = {'width': 297, 'height': 210, 'park_on_swap': False}
        actions = plan([layer], (0, 0), (297, 210), 15, profile)
        pen_downs = [a for a in actions if a.op == 'PEN_DOWN']
        self.assertEqual(len(pen_downs), 2)

    def test_standalone_gcode_bounds_error(self):
        result, _lines = self._result_and_lines()
        with self.assertRaises(ValueError):
            layers_to_exact_gcode(result.layers, bounds_mm=(10.0, 10.0))


if __name__ == '__main__':
    unittest.main()
