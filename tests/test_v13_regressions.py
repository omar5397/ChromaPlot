"""v13 regressions: junction overshoot, denser pupil rings.

On the v12 Mickey paper result small gaps still showed at the
ear/head junctions even though the paths met exactly there: 27
junction endpoints sat within 0.15 mm of another stroke with
0-0.12 mm overshoot, and a ballpoint lays little ink in the first
fraction of a millimetre after pen-down, so strokes that merely
touch at a point do not merge on paper.  v13 crosses junctions by
~0.3 mm (touching endpoints included).  The pupils also showed
ring texture at 0.55 tip pitch (0.33 mm) because the actual line
is narrower than the nominal tip; v13 rings pitch at 0.40 tip
(0.24 mm), still gentle concentric curves, not a serpentine.
"""

import math
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from image_processing.edges import (  # noqa: E402
    EdgeOptions,
    _extend_endpoints_to_paths,
    _filled_line_art_paths,
    convert_edges,
)
from image_processing.palette import load_palette  # noqa: E402

PALETTE = load_palette(ROOT / 'config' / 'marker-palette.json')


def _length(path):
    return sum(math.hypot(b[0] - a[0], b[1] - a[1])
               for a, b in zip(path, path[1:]))


class JunctionOvershootTests(unittest.TestCase):
    def test_touching_endpoint_crosses_the_other_stroke(self):
        head = [(0.0, 10.0), (20.0, 10.0)]
        ear = [(10.0, 0.0), (10.0, 5.0), (10.0, 10.0)]  # exactly on it
        paths, extended = _extend_endpoints_to_paths(
            [head, ear], max_gap_mm=0.84)
        self.assertEqual(extended, 1)
        # Crosses by the overlap, so weak start/end ink lands on the
        # other stroke instead of leaving a point-touch gap.
        self.assertGreaterEqual(paths[1][-1][1], 10.25)
        self.assertLess(paths[1][-1][1], 10.45)

    def test_short_endpoint_overshoots_by_overlap(self):
        head = [(0.0, 10.0), (20.0, 10.0)]
        ear = [(10.0, 0.0), (10.0, 5.0), (10.0, 9.4)]  # stops 0.6 short
        paths, extended = _extend_endpoints_to_paths(
            [head, ear], max_gap_mm=0.84)
        self.assertEqual(extended, 1)
        self.assertGreaterEqual(paths[1][-1][1], 10.25)
        self.assertLess(paths[1][-1][1], 10.45)

    def test_genuine_termination_is_not_invented(self):
        # Smile corner ending near, but not heading at, another line.
        cheek = [(0.0, 10.0), (20.0, 10.0)]
        smile = [(2.0, 4.0), (6.0, 6.0), (10.0, 6.2)]
        paths, extended = _extend_endpoints_to_paths(
            [cheek, smile], max_gap_mm=0.84)
        self.assertEqual(extended, 0)
        self.assertEqual(paths[1], smile)

    def test_ink_guard_still_blocks_invented_junction(self):
        scale = 0.25
        ink = np.zeros((80, 80), dtype=bool)
        ink[40, :] = True
        ink[60:80, 40] = True
        head = [(0.0, 10.0), (20.0, 10.0)]
        stem = [(10.0, 0.0), (10.0, 5.0), (10.0, 9.0)]
        _paths, extended = _extend_endpoints_to_paths(
            [head, stem], max_gap_mm=1.4, ink_mask=ink, scale=scale,
            image_height=80)
        self.assertEqual(extended, 0)


class DenserRingFillTests(unittest.TestCase):
    def _disc_dark(self):
        dark = np.zeros((200, 200), dtype=bool)
        cv2.circle(dark.view(np.uint8), (100, 100), 18, 1, -1)
        return dark

    def test_rings_are_denser_and_cover_within_a_narrow_line(self):
        dark = self._disc_dark()
        scale, tip = 0.26, 0.6
        paths, regions = _filled_line_art_paths(dark, scale, tip)
        self.assertEqual(regions, 1)
        # 0.24 mm pitch over a ~4.4 mm radius blob: many more rings
        # than the 0.33 mm v12 pitch produced, all closed curves.
        self.assertGreaterEqual(len(paths), 14)
        closed_ink = sum(
            _length(p) for p in paths
            if len(p) > 3 and math.hypot(p[0][0] - p[-1][0],
                                         p[0][1] - p[-1][1]) < 0.4)
        self.assertGreater(closed_ink, 0.8 * sum(_length(p) for p in paths))
        # Supersample x4: at native resolution one pixel is
        # 0.26 mm, coarser than the 0.2 mm coverage being measured.
        ss = 4
        canvas = np.zeros((dark.shape[0] * ss, dark.shape[1] * ss),
                          np.uint8)
        for path in paths:
            pts = [(round((x / scale - 0.5) * ss),
                    round((199.5 - y / scale) * ss)) for x, y in path]
            for a, b in zip(pts, pts[1:]):
                cv2.line(canvas, a, b, 1, 1)
        dt = cv2.distanceTransform(
            (canvas == 0).astype(np.uint8), cv2.DIST_L2, 5) * scale / ss
        dt = dt.reshape(dark.shape[0], ss, dark.shape[1], ss).min(axis=(1, 3))
        # A real ballpoint line is ~0.3 mm wide (radius 0.15): the
        # fill must cover the blob interior at that radius, not
        # just at half the nominal tip, or ring texture shows on
        # paper.  (The outermost dark ring is deliberately inset
        # from the fill so ink does not spill past the outline.)
        field = cv2.distanceTransform(
            dark.astype(np.uint8), cv2.DIST_L2, 5) * scale
        interior = dark & (field > 0.3)
        self.assertGreater(float((dt[interior] <= 0.2).mean()), 0.95)
        self.assertGreater(float((dt[dark] <= 0.3).mean()), 0.97)
        # No spill past the blob.
        for path in paths:
            for x, y in path:
                col = int(round(x / scale))
                row = int(round(199 - y / scale))
                self.assertTrue(
                    dark[max(0, row - 1):row + 2,
                         max(0, col - 1):col + 2].any(),
                    f'fill point {(x, y)} outside the blob')

    def test_bold_text_still_not_filled(self):
        img = np.full((300, 600, 3), 255, np.uint8)
        cv2.putText(img, 'HELLO', (40, 180),
                    cv2.FONT_HERSHEY_SIMPLEX, 3.0, (0, 0, 0), 10)
        result = convert_edges(
            Image.fromarray(img), PALETTE,
            EdgeOptions(width_mm=140, sensitivity=50))
        self.assertEqual(result.report.filled_regions, 0)

    def test_mickey_like_junctions_cross_not_just_touch(self):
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
        self.assertGreaterEqual(result.report.filled_regions, 2)
        # No open endpoint stops in the visible-gap band short of
        # another stroke it is heading at.
        paths = result.layers[0].paths
        offenders = []
        for i, path in enumerate(paths):
            if len(path) >= 4 and math.hypot(
                    path[0][0] - path[-1][0],
                    path[0][1] - path[-1][1]) <= 0.01:
                continue
            for at_start, point in ((True, path[0]), (False, path[-1])):
                anchor = (path[min(3, len(path) - 1)] if at_start
                          else path[max(0, len(path) - 4)])
                tangent = np.array(point) - np.array(anchor)
                tangent = tangent / (np.hypot(*tangent) or 1.0)
                best = (9e9, None)
                for j, other in enumerate(paths):
                    if j == i:
                        continue
                    for a, b in zip(other, other[1:]):
                        a, b = np.array(a), np.array(b)
                        ab = b - a
                        denom = float(np.dot(ab, ab))
                        t = 0.0 if denom == 0 else float(np.clip(
                            np.dot(np.array(point) - a, ab) / denom,
                            0, 1))
                        q = a + t * ab
                        dist = float(np.hypot(*(np.array(point) - q)))
                        if dist < best[0]:
                            best = (dist, q)
                dist, q = best
                if 0.2 < dist <= 0.84:
                    direction = (q - np.array(point)) / dist
                    if float(np.dot(tangent, direction)) > 0.35:
                        offenders.append((round(dist, 2), point))
        self.assertEqual(offenders, [])


if __name__ == '__main__':
    unittest.main()
