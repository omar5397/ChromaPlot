"""Regression tests for single-stroke line art and automatic solid fill."""
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from image_processing.palette import MarkerColor
from image_processing.vectorize import convert
from image_processing.vectorize_masks import (
    _remove_border_background_components, _semantic_region_paths,
    _simplify_and_filter_paths, _wide_region_mask,
    _fill_step_for_region, _solid_raster_paths,
)


class HybridPathTests(unittest.TestCase):
    def paths(self, mask, scale=0.189, fill=True):
        paths = _semantic_region_paths(mask, scale, mask.shape[0], 0.25, 0.18,
                                       fill, 0.27, 0.6)
        return _simplify_and_filter_paths(paths, 0.6)

    def test_thick_raster_ring_is_one_centerline_even_with_fill_enabled(self):
        mask = np.zeros((500, 500), np.uint8)
        cv2.circle(mask, (250, 250), 190, 255, 10)
        filled = self.paths(mask)
        self.assertEqual(filled, self.paths(mask, fill=False))
        self.assertEqual(len(filled), 1)
        self.assertEqual(filled[0][0], filled[0][-1])
        self.assertLess(len(filled[0]), 150)

    def test_same_physical_line_at_different_raster_resolution(self):
        for size, scale, thickness in [(250, 0.378, 5), (500, 0.189, 10), (1000, 0.0945, 20)]:
            mask = np.zeros((size, size), np.uint8)
            cv2.circle(mask, (size//2, size//2), int(size*.38), 255, thickness)
            self.assertFalse(_wide_region_mask(mask, scale, 0.6).any())
            self.assertEqual(len(self.paths(mask, scale)), 1)

    def test_solid_ring_fills_material_but_not_hole(self):
        mask = np.zeros((160, 160), np.uint8)
        cv2.circle(mask, (80, 80), 65, 255, -1)
        cv2.circle(mask, (80, 80), 25, 0, -1)
        outline = self.paths(mask, fill=False)
        filled = self.paths(mask)
        self.assertGreater(len(filled), len(outline) + 20)
        # Sample along each polyline to ensure the white hole remains white.
        for path in filled:
            for a,b in zip(path,path[1:]):
                for t in np.linspace(0, 1, 10):
                    x,y = np.array(a)*(1-t)+np.array(b)*t
                    self.assertGreater(np.hypot(x/0.189-80, 159-y/0.189-80), 23)

    def test_thin_arm_connected_to_solid_body_is_retained(self):
        mask = np.zeros((500, 500), np.uint8)
        cv2.circle(mask, (200,250), 100, 255, -1)
        cv2.line(mask, (295,250), (465,250), 255, 8)
        wide = _wide_region_mask(mask, .189, .6)
        self.assertTrue(wide[250,200])
        self.assertFalse(wide[250,450])
        paths = self.paths(mask, fill=False)
        self.assertTrue(any(max(x for x,_ in p) > 85 for p in paths))

    def test_reversed_and_rotated_duplicate_contours_removed(self):
        p = [(0,0), (10,0), (10,10), (0,10), (0,0)]
        q = p[2:-1] + p[:3]
        self.assertEqual(len(_simplify_and_filter_paths([p, p[::-1], q], .6)), 1)

    def test_color_layer_fills_but_black_line_is_not_rasterized(self):
        img = Image.new('RGB', (500,500), 'white')
        draw = ImageDraw.Draw(img)
        draw.ellipse((50,50,450,450), outline='#18181b', width=9)
        draw.ellipse((160,160,340,340), fill='#dc2626')
        markers = [MarkerColor('Black','#18181b',True,.6), MarkerColor('Red','#dc2626',True,.8)]
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp)/'test.png'
            img.save(file)
            _, layers, _ = convert(file, markers, width=100, fill_regions=True)
            _, outlines, _ = convert(file, markers, width=100, fill_regions=False)
        a = {x.name:x.paths for x in layers}
        b = {x.name:x.paths for x in outlines}
        self.assertEqual(a['Black'], b['Black'])
        self.assertEqual(len(a['Black']), 1)
        # Serpentine fill: few paths, but far more ink than the outline.
        def ink(paths):
            return sum(np.hypot(q[0]-p[0], q[1]-p[1])
                       for path in paths for p, q in zip(path, path[1:]))
        self.assertGreater(ink(a['Red']), ink(b['Red']) * 3)

    def test_large_multi_edge_background_is_removed_but_enclosed_color_is_kept(self):
        mask = np.zeros((120, 160), np.uint8)
        # Large backdrop touches the top and left edges.
        cv2.rectangle(mask, (0, 0), (55, 75), 255, -1)
        # A same-colour foreground island is enclosed and must survive.
        cv2.rectangle(mask, (85, 35), (105, 55), 255, -1)
        cleaned = _remove_border_background_components(mask)
        self.assertEqual(int(cleaned[10, 10]), 0)
        self.assertEqual(int(cleaned[45, 95]), 255)

    def test_side_background_is_removed_but_bottom_only_foreground_is_kept(self):
        mask = np.zeros((100, 120), np.uint8)
        cv2.rectangle(mask, (90, 10), (119, 65), 255, -1)
        cv2.rectangle(mask, (25, 70), (75, 99), 255, -1)
        cleaned = _remove_border_background_components(mask)
        self.assertEqual(int(cleaned[35, 105]), 0)
        self.assertEqual(int(cleaned[90, 50]), 255)


    def test_near_edge_background_with_small_gap_is_removed(self):
        mask = np.zeros((100, 120), np.uint8)
        # A 2 px white border separates the large background from the right edge.
        cv2.rectangle(mask, (75, 8), (117, 65), 255, -1)
        cleaned = _remove_border_background_components(mask)
        self.assertEqual(int(cleaned[35, 95]), 0)

    def test_long_vertical_frame_seam_near_side_is_removed_not_center_line(self):
        mask = np.zeros((120, 160), np.uint8)
        cv2.line(mask, (145, 20), (145, 105), 255, 1)
        cv2.line(mask, (80, 20), (80, 105), 255, 1)
        cleaned = _remove_border_background_components(mask)
        self.assertEqual(int(cleaned[60, 145]), 0)
        self.assertEqual(int(cleaned[60, 80]), 255)

    def test_large_solid_regions_get_wider_fill_pitch_but_small_details_do_not(self):
        normal = _fill_step_for_region(0.36, 0.8, 500.0)
        broad = _fill_step_for_region(0.36, 0.8, 1200.0)
        self.assertAlmostEqual(normal, 0.36)
        self.assertAlmostEqual(broad, 0.76)
        self.assertGreater(broad, normal)

    def test_solid_fill_is_serpentine_not_one_lift_per_scanline(self):
        mask = np.zeros((400, 400), np.uint8)
        mask[50:350, 50:350] = 255
        paths = _solid_raster_paths(mask, 0.179, 400, 0.51, 0.0, 0.25, 0.6)
        # ~105 scanlines chained into a handful of paths, ink preserved.
        self.assertLessEqual(len(paths), 3)
        ink = sum(
            np.hypot(b[0] - a[0], b[1] - a[1])
            for path in paths for a, b in zip(path, path[1:]))
        self.assertGreater(ink, 5000.0)

    def test_large_fill_pitch_reduces_scanlines_at_low_source_resolution(self):
        mask = np.zeros((120, 120), np.uint8)
        mask[10:110, 10:110] = 255
        # At this source resolution one pixel is about 0.7 mm. The rasterizer
        # must preserve a fractional >1px pitch instead of rounding it to 1.
        dense = _solid_raster_paths(mask, 0.2, 120, 0.315, 0.0, 0.2, 0.7)
        broad = _solid_raster_paths(mask, 0.2, 120, 0.77, 0.0, 0.2, 0.7)
        # Serpentine chaining makes path count meaningless here; the
        # wider pitch must lay down materially less ink.
        def ink(paths):
            return sum(np.hypot(q[0]-p[0], q[1]-p[1])
                       for path in paths for p, q in zip(path, path[1:]))
        self.assertLess(ink(broad), ink(dense) * 0.8)


if __name__ == '__main__':
    unittest.main()
