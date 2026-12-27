"""Regression: warm photo colors should be represented when matching pens exist."""
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from image_processing.palette import (
    PALETTE_PRESETS,
    hex_to_rgb,
    load_palette,
    map_image_to_palette,
)


class PortraitPaletteTests(unittest.TestCase):
    def test_warm_swatches_keep_their_marker_layers(self):
        markers = PALETTE_PRESETS['Portrait 10']
        colors = ['Cream', 'Beige', 'Light Warm Brown', 'Brown', 'Deep Red', 'Black']
        lookup = {m.name: m for m in markers}
        rgb = np.concatenate([np.full((40, 40, 3), hex_to_rgb(lookup[name].hex_color),
                                      dtype=np.uint8) for name in colors], axis=1)
        labels, active, _ = map_image_to_palette(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), markers)
        for i, expected in enumerate(colors):
            label = labels[20, i * 40 + 20]
            self.assertGreaterEqual(label, 0)
            self.assertEqual(active[label].name, expected)

    def test_photo_portrait_background_shirt_and_tie(self):
        # Synthetic portrait photo: beige wall, skin face, dark suit,
        # warm-white shirt, dark red tie, with gradient + noise so it
        # takes the photo path.  The wall must not become skin, the
        # shirt must not become Skin Light, and the tie must be Red
        # (raw ΔE00 prefers Brown for dark red).
        h, w = 600, 450
        yy, xx = np.mgrid[0:h, 0:w]
        img = np.zeros((h, w, 3), np.float32)
        img[:] = (226, 214, 196)                       # beige wall
        img += (yy[:, :, None] / h * 14 - 7)          # lighting gradient
        face = ((xx - 225) ** 2 / 85 ** 2
                + (yy - 210) ** 2 / 125 ** 2) < 1
        img[face] = (198, 150, 115)                   # skin
        img[face & (xx > 225)] *= 0.82                # shadowed cheek
        hair = ((xx - 225) ** 2 / 90 ** 2
                + (yy - 105) ** 2 / 60 ** 2) < 1
        img[hair] = (52, 40, 34)
        img[yy > 400] = (48, 48, 58)                  # suit
        img[400:, 195:255] = (219, 205, 194)          # warm white shirt
        img[430:, 215:240] = (147, 78, 60)            # dark red tie
        rng = np.random.default_rng(5)
        img = np.clip(img + rng.normal(0, 4, img.shape),
                      0, 255).astype(np.uint8)
        markers = load_palette(
            Path(__file__).resolve().parents[1]
            / 'config' / 'marker-palette.json')
        labels, active, _ = map_image_to_palette(
            cv2.cvtColor(img, cv2.COLOR_RGB2BGR), markers,
            skip_white=True, scale_mm_per_px=140.0 / w, tip_mm=0.7)

        def name_at(y, x):
            label = labels[y, x]
            return None if label < 0 else active[label].name

        self.assertIsNone(name_at(30, 30))            # wall removed
        self.assertIsNone(name_at(30, w - 30))
        self.assertNotEqual(name_at(460, 205), 'Skin Light')  # shirt
        self.assertEqual(name_at(520, 227), 'Red')    # tie
        self.assertIn(name_at(230, 190),
                      ('Skin Light', 'Skin Medium', 'Skin Dark'))

    def test_paper_white_is_not_drawn_with_portrait_palette(self):
        white = np.full((40, 40, 3), 255, dtype=np.uint8)
        labels, _, _ = map_image_to_palette(white, PALETTE_PRESETS['Portrait 10'])
        self.assertTrue(np.all(labels == -1))
