"""Tests for Black & White (edges) drawing mode."""

import sys
import tempfile
import unittest
from pathlib import Path

import cv2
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
from image_processing.edges import (  # noqa: E402
    EdgeOptions,
    _remove_small_components,
    convert_edges,
    select_edge_pen,
)
from image_processing.palette import MarkerColor, load_palette  # noqa: E402
from motion_planning.gcode import build_layer_gcode  # noqa: E402
from motion_planning.plan import plan  # noqa: E402

PALETTE = load_palette(ROOT / 'config' / 'marker-palette.json')


def _recall_precision(mask, ground_truth, tolerance_px=2.0):
    """Fraction of GT edge pixels near the mask and vice versa."""
    dt_gt = cv2.distanceTransform(
        (ground_truth == 0).astype(np.uint8), cv2.DIST_L2, 5)
    dt_mask = cv2.distanceTransform(
        (~mask).astype(np.uint8), cv2.DIST_L2, 5)
    recall = float((dt_mask[ground_truth > 0] <= tolerance_px).mean())
    precision = (
        float((dt_gt[mask] <= tolerance_px).mean()) if mask.any() else 0.0)
    return recall, precision


def _shapes_image():
    """Shapes + soft shading + isoluminant boundary, with GT edges."""
    img = np.full((400, 600, 3), 230, np.uint8)
    gt = np.zeros((400, 600), np.uint8)
    cv2.rectangle(img, (60, 60), (220, 220), (90, 90, 90), -1)
    cv2.rectangle(gt, (60, 60), (220, 220), 255, 1)
    cv2.circle(img, (400, 140), 80, (150, 150, 150), -1)
    cv2.circle(gt, (400, 140), 80, 255, 1)
    y, x = np.mgrid[0:400, 0:600]
    dist = np.sqrt((x - 450) ** 2 + (y - 300) ** 2)
    disc = dist < 70
    shade = (200 - 80 * (1 - dist / 70)).astype(np.uint8)
    for channel in range(3):
        img[:, :, channel] = np.where(disc, shade, img[:, :, channel])
    cv2.circle(gt, (450, 300), 70, 255, 1)
    for cx in (425, 475):
        cv2.circle(img, (cx, 280), 8, (60, 60, 60), -1)
        cv2.circle(gt, (cx, 280), 8, 255, 1)
    # Red/green boundary of similar luminance: gray-only detectors
    # miss the inner edge, Lab gradient must not.
    img[300:380, 40:140] = (200, 30, 30)
    img[300:380, 140:240] = (30, 150, 30)
    gt[300:380, 140] = 255
    cv2.rectangle(gt, (40, 300), (240, 380), 255, 1)
    return img, gt


class EdgeConversionTests(unittest.TestCase):
    def test_shapes_recall_and_precision(self):
        img, gt = _shapes_image()
        result = convert_edges(
            Image.fromarray(img), PALETTE, EdgeOptions())
        self.assertEqual(len(result.layers), 1)
        recall, precision = _recall_precision(result.edge_mask, gt)
        self.assertGreaterEqual(recall, 0.95)
        self.assertGreaterEqual(precision, 0.90)
        self.assertGreater(result.report.ink_length_mm, 300.0)

    def test_noisy_image_still_recovers_shapes(self):
        img, gt = _shapes_image()
        rng = np.random.default_rng(1)
        noisy = np.clip(
            img.astype(float) + rng.normal(0, 6, img.shape),
            0, 255).astype(np.uint8)
        result = convert_edges(
            Image.fromarray(noisy), PALETTE, EdgeOptions())
        recall, precision = _recall_precision(result.edge_mask, gt)
        self.assertGreaterEqual(recall, 0.90)
        self.assertGreaterEqual(precision, 0.85)

    def test_single_black_layer_no_pen_swap(self):
        img, _gt = _shapes_image()
        result = convert_edges(
            Image.fromarray(img), PALETTE, EdgeOptions())
        self.assertEqual(len(result.layers), 1)
        layer = result.layers[0]
        self.assertIn('Black & White (edges)', layer.name)
        self.assertEqual(layer.color, '#18181b')  # enabled Black pen
        actions = plan(
            result.layers, (0.0, 0.0), (297.0, 210.0), 15.0,
            DEFAULT_PROFILE)
        self.assertTrue(actions)
        self.assertNotIn('SWAP', [a.op for a in actions])
        gcode = build_layer_gcode(layer, 0, DEFAULT_PROFILE, actions)
        self.assertEqual(
            sum(1 for line in gcode if line.startswith('; === LAYER')), 1)

    def test_black_line_art_becomes_centrelines_not_double_outlines(self):
        img = np.full((300, 600, 3), 255, np.uint8)
        cv2.putText(img, 'HELLO 123', (40, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 2.2, (0, 0, 0), 4)
        cv2.line(img, (40, 220), (560, 220), (0, 0, 0), 3)
        result = convert_edges(
            Image.fromarray(img), PALETTE, EdgeOptions())
        self.assertTrue(result.report.line_art_detected)
        self.assertEqual(len(result.layers), 1)
        # Centre-lines: ink length close to the stroke skeleton, far
        # below the ~2x a double outline would draw.
        self.assertLess(result.report.ink_length_mm, 420.0)
        self.assertGreater(result.report.ink_length_mm, 150.0)
        # The drawn paths cover the original dark strokes.
        scale = result.report.scale_mm_per_px
        rendered = np.zeros((300, 600), np.uint8)
        for path in result.layers[0].paths:
            points = np.array(
                [[x / scale, 300 - y / scale] for x, y in path],
                dtype=np.int32)
            if len(points) >= 2:
                cv2.polylines(rendered, [points], False, 255, 3)
        dark = img[:, :, 0] < 80
        # Centre-line within ~a pen radius of every dark pixel (the
        # 4 px strokes are wider than the 0.6 mm tip, so exact ink
        # coverage cannot reach 100% by construction).
        distance = cv2.distanceTransform(
            (rendered == 0).astype(np.uint8), cv2.DIST_L2, 5)
        coverage = float((distance[dark] <= 2.5).mean())
        self.assertGreater(coverage, 0.90)

    def test_sensitivity_controls_detail_amount(self):
        # Stepped shading bands of decreasing contrast plus soft sine
        # shading: higher sensitivity must keep strictly more ink.
        # Vertical bands of decreasing contrast (strong to faint)
        # over soft sine shading.
        yy, xx = np.mgrid[0:300, 0:600]
        shade = 150 + 25 * np.sin(xx / 35.0) + 18 * np.cos(yy / 28.0)
        for index, level in enumerate(
                (60, 120, 165, 190, 205, 215, 222, 227)):
            shade[:, index * 75:(index + 1) * 75] = (
                level + 12 * np.sin(yy[:, :75] / 30.0))
        img = np.stack([np.clip(shade, 0, 255).astype(np.uint8)] * 3,
                       axis=2)
        inks = []
        for sensitivity in (10, 50, 90):
            result = convert_edges(
                Image.fromarray(img), PALETTE,
                EdgeOptions(sensitivity=sensitivity))
            inks.append(result.report.ink_length_mm)
        self.assertLess(inks[0], inks[1])
        self.assertLess(inks[1], inks[2])
        self.assertGreater(inks[2], 100.0)

    def test_blank_image_is_empty_with_message_not_crash(self):
        result = convert_edges(
            Image.fromarray(np.full((200, 300, 3), 255, np.uint8)),
            PALETTE, EdgeOptions())
        self.assertEqual(result.layers, [])
        self.assertIn('No edges found', result.report.message)
        self.assertIn('sensitivity', result.report.message)

    def test_face_like_image_keeps_features(self):
        img = Image.new('RGB', (500, 500), (235, 235, 235))
        draw = ImageDraw.Draw(img)
        draw.ellipse([120, 60, 380, 440], fill=(242, 201, 160))  # face
        draw.pieslice([110, 30, 390, 260], 180, 360, fill=(60, 40, 30))
        draw.ellipse([185, 210, 215, 230], fill=(30, 30, 30))  # eyes
        draw.ellipse([285, 210, 315, 230], fill=(30, 30, 30))
        draw.line([250, 240, 240, 300], fill=(180, 130, 100), width=4)
        draw.arc([205, 300, 295, 370], 15, 165, fill=(170, 60, 60), width=5)
        result = convert_edges(img, PALETTE, EdgeOptions())
        self.assertEqual(len(result.layers), 1)
        self.assertGreaterEqual(result.report.paths, 5)
        # Ink exists in the eye band and the mouth band (mm coords,
        # origin bottom-left, 140 mm wide -> scale 0.28 mm/px).
        scale = result.report.scale_mm_per_px

        def ink_in(y0_px, y1_px):
            total = 0.0
            for path in result.layers[0].paths:
                for x, y in path:
                    row = 500 - y / scale
                    if y0_px <= row <= y1_px:
                        total += 1
            return total

        self.assertGreater(ink_in(195, 245), 10)
        self.assertGreater(ink_in(300, 375), 10)

    def test_transparency_and_rotation(self):
        rgba = np.zeros((200, 400, 4), np.uint8)
        rgba[50:150, 100:300] = (20, 20, 20, 255)  # opaque block
        result = convert_edges(
            Image.fromarray(rgba, 'RGBA'), PALETTE,
            EdgeOptions(angle_degrees=90))
        self.assertEqual(len(result.layers), 1)
        # Rotated: extent is taller than wide.
        self.assertGreater(result.extent[1], result.extent[0])

    def test_fallback_pen_when_black_disabled(self):
        markers = [
            MarkerColor('Black', '#18181b', enabled=False, tip_mm=0.6),
            MarkerColor('Charcoal', '#374151', enabled=True, tip_mm=0.7),
            MarkerColor('Red', '#dc2626', enabled=True, tip_mm=0.8),
        ]
        pen, fallback = select_edge_pen(markers)
        self.assertTrue(fallback)
        self.assertEqual(pen.name, 'Charcoal')
        img, _gt = _shapes_image()
        result = convert_edges(Image.fromarray(img), markers, EdgeOptions())
        self.assertTrue(result.report.fallback_pen)
        self.assertTrue(any(
            'Black marker is disabled' in w
            for w in result.report.warnings))
        self.assertIn('Charcoal', result.layers[0].name)

    def test_no_enabled_marker_raises_clearly(self):
        markers = [MarkerColor('Black', '#18181b', enabled=False)]
        with self.assertRaises(ValueError):
            convert_edges(
                Image.fromarray(np.full((50, 50, 3), 255, np.uint8)),
                markers, EdgeOptions())

    def test_small_component_cleanup_never_turns_background_into_edges(self):
        # Regression: keep[labels] with keep[0]=True once returned the
        # whole background as "edges" whenever any small component was
        # removed (859k of 859k pixels on a real portrait).
        mask = np.zeros((120, 160), dtype=bool)
        mask[20:100, 30] = True          # one real contour
        mask[10, 10] = True              # tiny specks to remove
        mask[110, 150] = True
        cleaned = _remove_small_components(mask, min_px=8)
        self.assertLess(int(cleaned.sum()), 200)
        self.assertTrue(cleaned[50, 30])
        self.assertFalse(cleaned[0, 0])
        self.assertFalse(cleaned[60, 80])

    def test_photo_like_image_mask_is_not_filled(self):
        # Smooth gradients + noise + soft blobs, like a portrait photo:
        # the edge mask must stay a sparse set of contours.
        yy, xx = np.mgrid[0:500, 0:400]
        base = 200 - 60 * (yy / 500) + 25 * np.sin(xx / 60.0)
        face = ((xx - 200) ** 2 / 90 ** 2 + (yy - 200) ** 2 / 130 ** 2) < 1
        img = np.repeat(base[:, :, None], 3, axis=2)
        img[face] = (215, 175, 140)
        for cx in (165, 235):  # dark eyes
            eye = ((xx - cx) ** 2 / 16 ** 2 + (yy - 185) ** 2 / 9 ** 2) < 1
            img[eye] = (45, 35, 30)
        img[yy > 380] = (55, 55, 65)  # dark clothing block
        rng = np.random.default_rng(7)
        img = np.clip(img + rng.normal(0, 4, img.shape), 0, 255)
        result = convert_edges(
            Image.fromarray(img.astype(np.uint8)), PALETTE, EdgeOptions())
        self.assertEqual(len(result.layers), 1)
        self.assertLess(float(result.edge_mask.mean()), 0.20)
        self.assertGreaterEqual(result.report.paths, 5)

    def test_shading_hatches_dark_masses_and_can_be_switched_off(self):
        # Portrait-like: light ground, mid skin oval, dark hair/suit
        # masses.  Shading must add hatch ink inside the dark masses;
        # switching it off returns to edges only.
        img = np.full((500, 400, 3), (232, 222, 205), np.uint8)
        cv2.ellipse(img, (200, 190), (85, 125), 0, 0, 360,
                    (205, 160, 125), -1)               # face
        cv2.ellipse(img, (200, 95), (88, 55), 0, 180, 360,
                    (45, 35, 30), -1)                  # hair
        cv2.rectangle(img, (40, 340), (360, 500), (40, 40, 48), -1)
        for cx in (165, 235):
            cv2.ellipse(img, (cx, 185), (16, 9), 0, 0, 360,
                        (35, 28, 25), -1)              # eyes
        rng = np.random.default_rng(3)
        img = np.clip(
            img.astype(float) + rng.normal(0, 3, img.shape),
            0, 255).astype(np.uint8)
        shaded = convert_edges(
            Image.fromarray(img), PALETTE,
            EdgeOptions(sensitivity=50, shading=True))
        plain = convert_edges(
            Image.fromarray(img), PALETTE,
            EdgeOptions(sensitivity=50, shading=False))
        self.assertGreater(shaded.report.hatch_paths, 20)
        self.assertEqual(plain.report.hatch_paths, 0)
        self.assertGreater(
            shaded.report.ink_length_mm,
            plain.report.ink_length_mm * 1.5)
        self.assertEqual(len(shaded.layers), 1)
        # Hatch ink exists inside the suit mass (lower band), not
        # only on its outline.
        scale = shaded.report.scale_mm_per_px
        suit_ink = sum(
            1 for path in shaded.layers[0].paths for _x, y in path
            if 500 - y / scale > 400)
        self.assertGreater(suit_ink, 20)

    def test_line_art_gets_no_shading_hatch(self):
        img = np.full((300, 600, 3), 255, np.uint8)
        cv2.putText(img, 'HELLO', (40, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 2.2, (0, 0, 0), 4)
        result = convert_edges(
            Image.fromarray(img), PALETTE,
            EdgeOptions(sensitivity=50, shading=True))
        self.assertTrue(result.report.line_art_detected)
        self.assertEqual(result.report.hatch_paths, 0)

    def test_line_art_filled_pupil_and_smooth_centrelines(self):
        # Mickey-like line art: big outline circle, an eye oval with a
        # solid pupil touching its outline, and a smile arc.  The
        # pupil must be filled (not a hollow outline), the circle a
        # single smooth centre-line (not a double outline or a pixel
        # staircase), in both shading states.
        img = np.full((400, 537, 3), 255, np.uint8)
        cv2.circle(img, (268, 200), 150, (0, 0, 0), 4)
        cv2.ellipse(img, (220, 180), (22, 45), 0, 0, 360, (0, 0, 0), 4)
        cv2.ellipse(img, (316, 180), (22, 45), 0, 0, 360, (0, 0, 0), 4)
        for cx in (220, 316):  # solid pupils at the eye bottoms
            cv2.ellipse(img, (cx, 208), (11, 17), 0, 0, 360, (0, 0, 0), -1)
        cv2.ellipse(img, (268, 240), (80, 55), 0, 20, 160, (0, 0, 0), 4)
        for shading in (True, False):
            result = convert_edges(
                Image.fromarray(img), PALETTE,
                EdgeOptions(width_mm=140.0, sensitivity=50,
                            shading=shading))
            self.assertTrue(result.report.line_art_detected)
            self.assertEqual(result.report.hatch_paths, 0)
            self.assertGreaterEqual(result.report.filled_regions, 2)
            self.assertGreater(result.report.filled_paths, 0)
            scale = result.report.scale_mm_per_px
            rendered = np.zeros((400, 537), np.uint8)
            for path in result.layers[0].paths:
                points = np.array(
                    [[x / scale, 400 - y / scale] for x, y in path],
                    dtype=np.int32)
                if len(points) >= 2:
                    cv2.polylines(rendered, [points], False, 255, 2)
            for cx in (220, 316):  # pupil centres are inked solid
                patch = rendered[200:217, cx - 6:cx + 7]
                self.assertGreater(float((patch > 0).mean()), 0.85)
            # Single centre-lines: total ink near the skeleton length
            # (circle 245 mm + eyes/smile ~150 mm + dense pupil fill
            # ~400 mm at 0.45-tip pitch since v10), far below double
            # outlines plus solid fill.
            self.assertLess(result.report.ink_length_mm, 950.0)
            self.assertGreater(result.report.ink_length_mm, 380.0)
            # Smoothness of the longest centre-line (the circle):
            # direction change over a 1 mm baseline stays gentle.
            # (Per-segment angles are meaningless at sub-step segment
            # lengths, and serpentine fill turns 90 degrees by design.)
            def _length(path):
                return sum(
                    float(np.hypot(*(np.array(b) - np.array(a))))
                    for a, b in zip(path, path[1:]))
            longest = max(result.layers[0].paths, key=_length)
            pts = np.array(longest, dtype=float)
            cum = np.concatenate(
                ([0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))))
            turns = []
            for dist in np.arange(1.0, cum[-1] - 1.0, 1.0):
                a = [np.interp(dist - 1, cum, pts[:, k]) for k in (0, 1)]
                b = [np.interp(dist, cum, pts[:, k]) for k in (0, 1)]
                c = [np.interp(dist + 1, cum, pts[:, k]) for k in (0, 1)]
                v1 = np.array(b) - np.array(a)
                v2 = np.array(c) - np.array(b)
                cosang = float(np.dot(v1, v2)
                               / (np.hypot(*v1) * np.hypot(*v2)))
                turns.append(np.degrees(np.arccos(
                    np.clip(cosang, -1, 1))))
            self.assertLess(float(np.percentile(turns, 95)), 25.0)

    def test_invalid_sensitivity_rejected(self):
        with self.assertRaises(ValueError):
            convert_edges(
                Image.fromarray(np.full((50, 50, 3), 255, np.uint8)),
                PALETTE, EdgeOptions(sensitivity=140))


class DrawModeProfileTests(unittest.TestCase):
    def test_defaults_are_colors(self):
        self.assertEqual(DEFAULT_PROFILE['draw_mode'], 'colors')
        self.assertEqual(DEFAULT_PROFILE['edge_sensitivity'], 50.0)
        self.assertTrue(DEFAULT_PROFILE['bw_shading'])

    def test_mode_and_sensitivity_round_trip(self):
        profile = dict(DEFAULT_PROFILE, draw_mode='bw_edges',
                       edge_sensitivity=72.0, bw_shading=False)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'profile.json'
            save_profile(path, profile)
            loaded = load_profile(path)
        self.assertEqual(loaded['draw_mode'], 'bw_edges')
        self.assertEqual(loaded['edge_sensitivity'], 72.0)
        self.assertFalse(loaded['bw_shading'])

    def test_invalid_mode_falls_back_to_colors_with_warning(self):
        profile, problems = validate_profile(
            dict(DEFAULT_PROFILE, draw_mode='sepia'))
        self.assertEqual(profile['draw_mode'], 'colors')
        self.assertTrue(any('draw_mode' in p for p in problems))

    def test_out_of_range_sensitivity_rejected(self):
        profile, problems = validate_profile(
            dict(DEFAULT_PROFILE, edge_sensitivity=250.0))
        self.assertEqual(profile['edge_sensitivity'], 50.0)
        self.assertTrue(any('edge_sensitivity' in p for p in problems))


if __name__ == '__main__':
    unittest.main()
