"""Tests for CIEDE2000 colour recognition, gamut, preview, calibration."""

import sys
import time
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from image_processing.calibration import (  # noqa: E402
    analyze_calibration_photo,
    apply_calibration,
    build_calibration_sheet,
    calibration_sheet_gcode,
    render_calibration_sheet_image,
)
from image_processing.color_metrics import (  # noqa: E402
    classify_rgb_by_delta_e_2000,
    delta_e_2000,
    rgb_to_lab,
)
from image_processing.exact_gcode import ExactOptions, convert_exact  # noqa: E402
from image_processing.palette import (  # noqa: E402
    MarkerColor,
    hex_to_rgb,
    load_palette,
    map_image_to_palette,
)
from image_processing.vectorize import render_preview_image  # noqa: E402
from motion_planning.plan import Layer  # noqa: E402

PALETTE = load_palette(ROOT / 'config' / 'marker-palette.json')


def _lab_of_hex(hex_color):
    return rgb_to_lab(
        np.array([hex_to_rgb(hex_color)], dtype=np.uint8)
        .reshape(1, 1, 3)).reshape(3)


class DeltaE2000Tests(unittest.TestCase):
    def test_sharma_reference_pairs(self):
        # Reference pairs from Sharma, Wu & Dalal (2005), the standard
        # CIEDE2000 test data.
        pairs = [
            ((50, 2.6772, -79.7751), (50, 0, -82.7485), 2.0425),
            ((50, 3.1571, -77.2803), (50, 0, -82.7485), 2.8615),
            ((50, 2.8361, -74.0200), (50, 0, -82.7485), 3.4412),
            ((50, -1.3802, -84.2814), (50, 0, -82.7485), 1.0000),
            ((50, -1.1848, -84.8006), (50, 0, -82.7485), 1.0000),
            ((50, 0, 0), (50, -1, 2), 2.3669),
            ((50, -1, 2), (50, 0, 0), 2.3669),
            ((50, 2.49, -0.001), (50, -2.49, 0.0009), 7.1792),
        ]
        for lab_a, lab_b, expected in pairs:
            with self.subTest(lab_a=lab_a, lab_b=lab_b):
                self.assertAlmostEqual(
                    float(delta_e_2000(lab_a, lab_b)), expected, places=3)

    def test_identity_and_symmetry(self):
        lab = np.array([[50, 20, -30], [80, -10, 40]], dtype=np.float32)
        self.assertTrue(np.allclose(delta_e_2000(lab, lab), 0.0))
        self.assertAlmostEqual(
            float(delta_e_2000(lab[0], lab[1])),
            float(delta_e_2000(lab[1], lab[0])), places=5)

    def test_large_image_classification_is_practical(self):
        rng = np.random.default_rng(3)
        height, width = 900, 1200
        x = np.arange(width, dtype=np.float32)[None, :]
        y = np.arange(height, dtype=np.float32)[:, None]
        image = np.stack([
            120 + 90 * np.sin(x / width * 3.1) + 0 * y,
            90 + 80 * np.cos(y / height * 2.3 + x / width),
            150 - 70 * (x / width) + 0 * y,
        ], axis=2)
        image = np.clip(image + rng.normal(0, 4, image.shape),
                        0, 255).astype(np.uint8)
        active = [m for m in PALETTE if m.enabled]
        started = time.monotonic()
        result = classify_rgb_by_delta_e_2000(
            image, [hex_to_rgb(m.hex_color) for m in active])
        elapsed = time.monotonic() - started
        self.assertEqual(result['labels'].shape, (height, width))
        # Measured ~2 s on the dev machine; generous bound for CI.
        self.assertLess(elapsed, 15.0)

    def test_normal_converter_uses_delta_e_2000_nearest(self):
        # A saturated blue that weighted-Euclidean Lab sent to Blue but
        # CIEDE2000 (correctly, perceptually) sends to Charcoal among
        # this palette: the converter must follow ΔE00.
        markers = [m for m in PALETTE if m.enabled]
        rgb = np.full((60, 60, 3), (0, 0, 119), dtype=np.uint8)
        labels, active, _order = map_image_to_palette(
            cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), markers,
            skip_white=False)
        centre = labels[30, 30]
        self.assertGreaterEqual(centre, 0)
        # Whatever heuristic guards apply, the result must be the
        # ΔE00-nearest marker or a neutral guard choice, never Blue.
        self.assertNotEqual(active[centre].name, 'Blue')


class ExactEdgeCleanupTests(unittest.TestCase):
    MARKERS = [MarkerColor('Blue', '#2563eb', True, 0.8),
               MarkerColor('Purple', '#7c3aed', True, 0.8),
               MarkerColor('Red', '#dc2626', True, 0.8)]

    def _speckle_image(self):
        # Purple field with isolated ambiguous blue/purple blend pixels
        # (ΔE00 7.5 to Blue, 8.0 to Purple: margin < 2).
        image = np.full((200, 200, 3), hex_to_rgb('#7c3aed'), np.uint8)
        for row, col in [(40, 40), (40, 160), (160, 40), (160, 160),
                         (100, 100)]:
            image[row, col] = (76, 80, 235)
        return image

    def test_isolated_ambiguous_speckle_is_cleaned(self):
        result = convert_exact(
            self._speckle_image(), self.MARKERS,
            ExactOptions(width_mm=50.0))
        self.assertEqual(result.report.edge_cleanup_pixels, 5)
        self.assertEqual([layer.name for layer in result.layers],
                         ['Purple'])

    def test_full_bleed_image_does_not_exhaust_memory(self):
        # Regression: a mask covering the whole image has no
        # background pixel; the signed-distance field must still be
        # bounded by the image edge.
        image = np.full((200, 200, 3), hex_to_rgb('#7c3aed'), np.uint8)
        result = convert_exact(
            image, self.MARKERS, ExactOptions(width_mm=50.0))
        self.assertEqual([layer.name for layer in result.layers],
                         ['Purple'])
        self.assertGreater(result.report.iou, 0.98)

    def test_cleanup_can_be_disabled(self):
        result = convert_exact(
            self._speckle_image(), self.MARKERS,
            ExactOptions(width_mm=50.0, edge_cleanup=False))
        self.assertEqual(result.report.edge_cleanup_pixels, 0)
        self.assertIn('Blue', [layer.name for layer in result.layers])

    def test_thin_distinct_line_survives_cleanup(self):
        image = np.full((200, 200, 3), hex_to_rgb('#2563eb'), np.uint8)
        image[98:100, 20:180] = hex_to_rgb('#dc2626')  # 2 px red line
        result = convert_exact(
            image, self.MARKERS, ExactOptions(width_mm=50.0))
        self.assertIn('Red', [layer.name for layer in result.layers])
        red = [layer for layer in result.layers
               if layer.name == 'Red'][0]
        self.assertTrue(red.paths)
        self.assertGreater(result.report.recall, 0.95)

    def test_flat_shapes_unchanged_by_cleanup(self):
        image = Image.new('RGB', (400, 400), 'white')
        draw = ImageDraw.Draw(image)
        draw.rectangle([60, 100, 199, 299], fill=(37, 99, 235))
        draw.rectangle([200, 100, 339, 299], fill=(124, 58, 237))
        with_cleanup = convert_exact(
            image, self.MARKERS, ExactOptions(width_mm=100.0))
        without = convert_exact(
            image, self.MARKERS,
            ExactOptions(width_mm=100.0, edge_cleanup=False))
        self.assertEqual(with_cleanup.report.edge_cleanup_pixels, 0)
        self.assertAlmostEqual(
            with_cleanup.report.iou, without.report.iou, places=9)
        self.assertGreater(with_cleanup.report.iou, 0.99)


class GamutReportTests(unittest.TestCase):
    def test_disabled_yellow_is_suggested(self):
        image = Image.new('RGB', (400, 400), 'white')
        draw = ImageDraw.Draw(image)
        draw.rectangle([50, 50, 200, 350], fill=hex_to_rgb('#eab308'))
        draw.rectangle([200, 50, 350, 350], fill=hex_to_rgb('#2563eb'))
        result = convert_exact(
            image, PALETTE, ExactOptions(width_mm=100.0))
        report = result.report
        self.assertGreater(report.color_pixels_over_delta_e_10, 0.4)
        self.assertTrue(report.gamut_clusters)
        self.assertEqual(report.gamut_clusters[0].hex_color, '#eab308')
        self.assertIn('Enable Yellow', report.gamut_suggestion)
        self.assertIn('ΔE00', report.summary())

    def test_well_covered_image_has_no_suggestion(self):
        image = Image.new('RGB', (200, 200), 'white')
        ImageDraw.Draw(image).rectangle(
            [40, 40, 160, 160], fill=hex_to_rgb('#2563eb'))
        result = convert_exact(
            image, PALETTE, ExactOptions(width_mm=50.0))
        self.assertEqual(result.report.gamut_suggestion, '')
        self.assertLess(
            result.report.color_pixels_over_delta_e_10, 0.02)


class PreviewFidelityTests(unittest.TestCase):
    def test_dot_path_is_rendered(self):
        layer = Layer(name='Red', color='#dc2626', tip_mm=0.8,
                      paths=[[(50.0, 50.0)]])
        image = render_preview_image([layer], (100.0, 100.0), max_px=400)
        arr = np.asarray(image)
        non_white = np.any(arr < 200, axis=2)
        self.assertGreater(int(non_white.sum()), 0)

    def test_filled_area_centre_is_exact_pen_colour(self):
        paths = [[(20.0, y), (80.0, y)] for y in np.arange(20, 80.1, 0.5)]
        layer = Layer(name='Blue', color='#2563eb', tip_mm=0.8,
                      paths=paths)
        image = render_preview_image([layer], (100.0, 100.0), max_px=400)
        centre = image.getpixel((image.width // 2, image.height // 2))
        self.assertEqual(centre, hex_to_rgb('#2563eb'))

    def test_tip_width_changes_rendered_coverage(self):
        def coverage(tip):
            layer = Layer(name='Black', color='#000000', tip_mm=tip,
                          paths=[[(10.0, 50.0), (90.0, 50.0)]])
            arr = np.asarray(
                render_preview_image([layer], (100.0, 100.0), max_px=400))
            return int(np.any(arr < 200, axis=2).sum())

        self.assertGreater(coverage(2.0), coverage(0.4) * 2)


class CalibrationTests(unittest.TestCase):
    MARKERS = [
        MarkerColor('Red', '#dc2626', True, 0.8),
        MarkerColor('Green', '#16a34a', True, 0.8),
        MarkerColor('Blue', '#2563eb', True, 0.8),
        MarkerColor('Skin Light', '#f2c9a0', True, 0.8),
        MarkerColor('Cool Gray', '#64748b', True, 0.7),
        MarkerColor('Black', '#18181b', True, 0.6),
        MarkerColor('Yellow', '#eab308', False, 0.8),
    ]

    def test_sheet_geometry_and_gcode(self):
        sheet, lines = calibration_sheet_gcode(self.MARKERS)
        self.assertEqual(len(sheet.markers), 6)  # Yellow disabled
        self.assertEqual(sheet.cells[0].name, 'Paper')
        self.assertTrue(any('PEN SWAP' in line for line in lines))
        self.assertTrue(all(len(line) <= 127 for line in lines))

    def test_photo_recovers_measured_ink_under_gradient_and_tilt(self):
        sheet = build_calibration_sheet(self.MARKERS)
        # Simulate ink that is measurably not the nominal colour.
        true = {
            m.name: '#%02x%02x%02x' % tuple(
                max(0, min(255, int(c * 0.82 + 18)))
                for c in hex_to_rgb(m.hex_color))
            for m in sheet.markers
        }
        image = np.asarray(
            render_calibration_sheet_image(sheet, true, px_per_mm=8)
        ).astype(float)
        height, width = image.shape[:2]
        yy, xx = np.mgrid[0:height, 0:width]
        for channel, (lo, hi) in enumerate(
                [(0.78, 0.95), (0.82, 0.92), (0.88, 0.90)]):
            image[..., channel] *= (
                lo + (hi - lo) * (xx / width) * 0.7
                + (hi - lo) * (yy / height) * 0.3)
        image = np.clip(image, 0, 255).astype(np.uint8)
        canvas = np.full((height + 160, width + 200, 3), 255, np.uint8)
        canvas[70:70 + height, 90:90 + width] = image
        matrix = cv2.getRotationMatrix2D(
            (canvas.shape[1] / 2, canvas.shape[0] / 2), 2.5, 0.96)
        photo = cv2.warpAffine(
            canvas, matrix, (canvas.shape[1], canvas.shape[0]),
            borderValue=(255, 255, 255))

        result = analyze_calibration_photo(photo, self.MARKERS, sheet=sheet)
        self.assertEqual(len(result.entries), 6)
        for entry in result.entries:
            error = float(delta_e_2000(
                _lab_of_hex(true[entry.name]),
                _lab_of_hex(entry.measured_hex)))
            self.assertLess(error, 2.5, entry)
            # And it must move toward the true ink, away from nominal.
            self.assertGreater(entry.delta_e_2000, 1.0, entry)

        updated = apply_calibration(self.MARKERS, result)
        by_name = {m.name: m for m in updated}
        self.assertEqual(by_name['Yellow'].hex_color, '#eab308')
        self.assertNotEqual(by_name['Red'].hex_color, '#dc2626')


if __name__ == '__main__':
    unittest.main()
