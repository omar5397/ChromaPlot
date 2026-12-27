"""v12 regressions: contour-parallel pupil fill, T-junction gaps.

On the v11 Mickey paper result the pupils landed as a concentrated
back-and-forth scribble (serpentine raster at 0.27 mm pitch, barely
above the machine's 0.2 mm step) and small ink gaps showed where
stroke endpoints stopped just short of the side of another stroke
(ear-to-head, nose-to-muzzle): endpoint joining only merges
endpoint pairs, never an endpoint onto a segment.  v12 fills solid
blobs with concentric inset rings and extends such endpoints onto
the stroke they meet, guarded by the original ink so genuine
terminations are not invented into junctions.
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


class EndpointExtensionTests(unittest.TestCase):
    def test_t_junction_endpoint_reaches_the_other_stroke(self):
        head = [(0.0, 10.0), (20.0, 10.0)]
        ear = [(10.0, 0.0), (10.0, 5.0), (10.0, 9.4)]  # stops 0.6 short
        paths, extended = _extend_endpoints_to_paths(
            [head, ear], max_gap_mm=0.84)
        self.assertEqual(extended, 1)
        end = paths[1][-1]
        # Past the head stroke by the junction overlap (0.12 mm in
        # v12, raised to 0.30 mm in v13 so start/end ink starvation
        # lands on the other stroke), not short of it.
        self.assertGreaterEqual(end[1], 10.0)
        self.assertLess(end[1], 10.45)

    def test_parallel_neighbour_is_not_a_junction(self):
        a = [(0.0, 0.0), (20.0, 0.0)]
        b = [(0.0, 0.5), (20.0, 0.5)]  # parallel, 0.5 mm away
        _paths, extended = _extend_endpoints_to_paths(
            [a, b], max_gap_mm=0.84)
        self.assertEqual(extended, 0)

    def test_ink_guard_blocks_invented_junction(self):
        # Endpoint heads at another stroke, but the original ink has
        # a genuine gap there: with the ink mask known, no extension.
        scale = 0.25
        ink = np.zeros((80, 80), dtype=bool)
        ink[40, :] = True          # horizontal stroke at y ~ 10 mm
        ink[60:80, 40] = True      # vertical stroke stopping short
        head = [(0.0, 10.0), (20.0, 10.0)]
        stem = [(10.0, 0.0), (10.0, 5.0), (10.0, 9.0)]
        _paths, extended = _extend_endpoints_to_paths(
            [head, stem], max_gap_mm=1.4, ink_mask=ink, scale=scale,
            image_height=80)
        self.assertEqual(extended, 0)
        # Same geometry with ink through the gap: extends.
        ink[40:80, 40] = True
        _paths, extended = _extend_endpoints_to_paths(
            [head, stem], max_gap_mm=1.4, ink_mask=ink, scale=scale,
            image_height=80)
        self.assertEqual(extended, 1)

    def test_closed_loops_are_never_extended(self):
        loop = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0),
                (0.0, 0.0)]
        near = [(5.0, 10.4), (15.0, 10.4)]
        paths, extended = _extend_endpoints_to_paths(
            [loop, near], max_gap_mm=0.84)
        self.assertEqual(paths[0], loop)


class ContourFillTests(unittest.TestCase):
    def _disc_dark(self):
        dark = np.zeros((200, 200), dtype=bool)
        cv2.circle(dark.view(np.uint8), (100, 100), 18, 1, -1)
        return dark

    def test_fill_is_rings_covering_the_blob_without_spill(self):
        dark = self._disc_dark()
        scale, tip = 0.26, 0.6
        paths, regions = _filled_line_art_paths(dark, scale, tip)
        self.assertEqual(regions, 1)
        self.assertGreaterEqual(len(paths), 3)
        # Rings are closed (or a centre dot), not serpentine rows:
        # most fill ink belongs to closed paths.
        closed_ink = sum(
            _length(p) for p in paths
            if len(p) > 3 and math.hypot(p[0][0] - p[-1][0],
                                         p[0][1] - p[-1][1]) < 0.4)
        total_ink = sum(_length(p) for p in paths)
        self.assertGreater(closed_ink, 0.8 * total_ink)
        # Coverage: nearly all of the blob within half a tip of ink.
        canvas = np.zeros(dark.shape, np.uint8)
        for path in paths:
            pts = [(round(x / scale), round(199 - y / scale))
                   for x, y in path]
            for a, b in zip(pts, pts[1:]):
                cv2.line(canvas, a, b, 1, 1)
        dt = cv2.distanceTransform(
            (canvas == 0).astype(np.uint8), cv2.DIST_L2, 5) * scale
        self.assertGreater(float((dt[dark] <= 0.3).mean()), 0.97)
        # No spill: every fill point inside the blob (half-tip slack
        # for the ring centre sitting inside the edge).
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

    def test_mickey_like_pupils_fill_and_junctions_close(self):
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
        self.assertGreater(result.report.filled_paths, 0)
        # No open endpoint heading at another stroke stops in the
        # visible-gap band (0.05..0.84 mm, alignment over 0.35),
        # except fill-ring starts.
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
