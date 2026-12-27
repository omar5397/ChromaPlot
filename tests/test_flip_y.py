"""Flip Y (upside-down fix): one vertical flip, every drawing mode.

Optional vertical flip of the source image before conversion
(default off).  Path Y grows
upwards in drawing coordinates, so a mark at the top of the source
normally lands in the upper half; with Flip Y it must land in the
lower half in Colors, Black & White and Exact alike, and reconverting
with the same setting must not flip it back.
"""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from calibration.profile import (  # noqa: E402
    DEFAULT_PROFILE,
    load_profile,
    save_profile,
    validate_profile,
)
from image_processing.edges import EdgeOptions, convert_edges  # noqa: E402
from image_processing.exact_gcode import ExactOptions, convert_exact  # noqa: E402
from image_processing.palette import MarkerColor  # noqa: E402
from image_processing.vectorize import convert  # noqa: E402

BLACK = [MarkerColor('Black', '#000000', True, 0.8)]


def _top_mark_image():
    """White square with one black block near the top edge."""
    image = Image.new('RGB', (400, 400), 'white')
    ImageDraw.Draw(image).rectangle([170, 20, 230, 80], fill='black')
    return image


def _centroid_y(layers):
    ys = [y for layer in layers for path in layer.paths for _x, y in path]
    assert ys, 'no paths produced'
    return sum(ys) / len(ys)


def _all_points(layers):
    return sorted(
        (round(x, 3), round(y, 3))
        for layer in layers for path in layer.paths for x, y in path)


class FlipYConversionTests(unittest.TestCase):
    def test_colors_top_mark_moves_to_lower_half(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'top.png'
            _top_mark_image().save(path)
            _img, layers, extent = convert(
                file=str(path), markers=BLACK, width=100.0)
            self.assertGreater(_centroid_y(layers), extent[1] / 2)
            image, layers, extent = convert(
                file=str(path), markers=BLACK, width=100.0, flip_y=True)
            self.assertLess(_centroid_y(layers), extent[1] / 2)
            # Returned (preview) image is flipped too: mark at bottom.
            arr = np.asarray(image)
            self.assertGreater((arr[-50:] < 128).mean(), 0.0)  # sanity
            self.assertLess((arr[:50] < 128).mean(),
                            (arr[-50:] < 128).mean())

    def test_bw_edges_top_mark_moves_to_lower_half(self):
        plain = convert_edges(
            _top_mark_image(), BLACK,
            EdgeOptions(width_mm=100.0, shading=False))
        self.assertGreater(
            _centroid_y(plain.layers), plain.extent[1] / 2)
        flipped = convert_edges(
            _top_mark_image(), BLACK,
            EdgeOptions(width_mm=100.0, shading=False, flip_y=True))
        self.assertLess(
            _centroid_y(flipped.layers), flipped.extent[1] / 2)
        arr = np.asarray(flipped.image)
        self.assertLess((arr[:50] < 128).mean(),
                        (arr[-50:] < 128).mean())

    def test_exact_top_mark_moves_to_lower_half(self):
        plain = convert_exact(
            _top_mark_image(), BLACK, ExactOptions(width_mm=100.0))
        self.assertGreater(
            _centroid_y(plain.layers), plain.extent[1] / 2)
        flipped = convert_exact(
            _top_mark_image(), BLACK,
            ExactOptions(width_mm=100.0, flip_y=True))
        self.assertLess(
            _centroid_y(flipped.layers), flipped.extent[1] / 2)
        arr = np.asarray(flipped.image)
        self.assertLess((arr[:50] < 128).mean(),
                        (arr[-50:] < 128).mean())

    def test_reconverting_with_flip_y_is_idempotent(self):
        # Same source + same setting twice: identical geometry, never
        # flipped back.  (Each conversion reloads the untouched source.)
        first = convert_exact(
            _top_mark_image(), BLACK,
            ExactOptions(width_mm=100.0, flip_y=True))
        second = convert_exact(
            _top_mark_image(), BLACK,
            ExactOptions(width_mm=100.0, flip_y=True))
        self.assertEqual(_all_points(first.layers),
                         _all_points(second.layers))
        self.assertTrue(np.array_equal(
            np.asarray(first.image), np.asarray(second.image)))
        bw_first = convert_edges(
            _top_mark_image(), BLACK,
            EdgeOptions(width_mm=100.0, shading=False, flip_y=True))
        bw_second = convert_edges(
            _top_mark_image(), BLACK,
            EdgeOptions(width_mm=100.0, shading=False, flip_y=True))
        self.assertEqual(_all_points(bw_first.layers),
                         _all_points(bw_second.layers))


class FlipYProfileTests(unittest.TestCase):
    def test_default_is_false(self):
        self.assertIs(DEFAULT_PROFILE['flip_y'], False)
        profile, _problems = validate_profile({})
        self.assertIs(profile['flip_y'], False)

    def test_profile_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'profile.json'
            save_profile(path, dict(DEFAULT_PROFILE, flip_y=True))
            self.assertIs(load_profile(path)['flip_y'], True)
            save_profile(path, dict(DEFAULT_PROFILE, flip_y=False))
            self.assertIs(load_profile(path)['flip_y'], False)

    def test_invalid_value_falls_back_to_false(self):
        profile, problems = validate_profile(
            dict(DEFAULT_PROFILE, flip_y='yes'))
        self.assertIs(profile['flip_y'], False)
        self.assertTrue(any('flip_y' in p for p in problems))


if __name__ == '__main__':
    unittest.main()
