"""Perceptual colour metrics: CIE Lab conversion and CIEDE2000 distance.

CIEDE2000 (ΔE00) is the standard perceptual colour-difference formula.
Unlike the plain Euclidean CIE76 distance in Lab space it corrects for
the well-known non-uniformities of Lab (it down-weights chroma
differences for saturated colours, handles the blue region's hue
rotation, and scales lightness differences by where they sit), so the
"nearest marker" it picks is the one a human would judge closest.

All functions are vectorised with NumPy and chunked so a full photo can
be classified against the whole palette in seconds without
materialising a (pixels x markers x channels) array.
"""

from __future__ import annotations

import cv2
import numpy as np

# Pairs per chunk in nearest-colour searches.  60k pixels x ~20 markers
# keeps every intermediate array at a few MB while staying fast.
_CHUNK_PIXELS = 60_000


def rgb_to_lab(rgb_uint8):
    """Convert an RGB uint8 array (..., 3) to true CIE Lab float32.

    L* is 0..100 and a*/b* are centred on 0 (OpenCV's 8-bit Lab scales
    L* to 0..255 and offsets a*/b* by 128; that is undone here).
    """
    arr = np.ascontiguousarray(rgb_uint8, dtype=np.uint8)
    if arr.ndim == 1:
        arr = arr.reshape(1, 1, 3)
        lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB).astype(np.float32)
        lab[..., 0] *= 100.0 / 255.0
        lab[..., 1] -= 128.0
        lab[..., 2] -= 128.0
        return lab.reshape(3)
    lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[..., 0] *= 100.0 / 255.0
    lab[..., 1] -= 128.0
    lab[..., 2] -= 128.0
    return lab


def lab_to_rgb(lab):
    """Convert one CIE Lab triple (or (N, 3) array) back to RGB uint8."""
    arr = np.asarray(lab, dtype=np.float32)
    single = arr.ndim == 1
    flat = arr.reshape(1, -1, 3).copy()
    flat[..., 0] *= 255.0 / 100.0
    flat[..., 1] += 128.0
    flat[..., 2] += 128.0
    rgb = cv2.cvtColor(np.clip(flat, 0, 255).astype(np.uint8),
                       cv2.COLOR_LAB2RGB).reshape(-1, 3)
    return rgb[0] if single else rgb


def rgb_to_hex(rgb):
    """Format an RGB triple as ``#rrggbb``."""
    r, g, b = (int(round(float(c))) for c in np.asarray(rgb).reshape(3))
    return '#{:02x}{:02x}{:02x}'.format(
        max(0, min(255, r)), max(0, min(255, g)), max(0, min(255, b)))


def delta_e_2000(lab_a, lab_b):
    """CIEDE2000 colour difference between Lab colours, broadcastable.

    ``lab_a`` / ``lab_b`` are arrays whose last axis is (L*, a*, b*);
    NumPy broadcasting applies, so (N, 1, 3) against (1, M, 3) yields
    the (N, M) pairwise matrix.  Returns float32 ΔE00 values.
    """
    a = np.asarray(lab_a, dtype=np.float32)
    b = np.asarray(lab_b, dtype=np.float32)
    l1, a1, b1 = a[..., 0], a[..., 1], a[..., 2]
    l2, a2, b2 = b[..., 0], b[..., 1], b[..., 2]

    c1 = np.hypot(a1, b1)
    c2 = np.hypot(a2, b2)
    c_mean = 0.5 * (c1 + c2)
    c_mean7 = c_mean ** 7
    g = 0.5 * (1.0 - np.sqrt(c_mean7 / (c_mean7 + 25.0 ** 7)))
    a1p = a1 * (1.0 + g)
    a2p = a2 * (1.0 + g)
    c1p = np.hypot(a1p, b1)
    c2p = np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360.0
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360.0
    # Achromatic colours have no hue; CIEDE2000 defines h' = 0 there.
    h1p = np.where(c1p == 0, 0.0, h1p)
    h2p = np.where(c2p == 0, 0.0, h2p)

    d_lp = l2 - l1
    d_cp = c2p - c1p
    hue_diff = h2p - h1p
    hue_diff = np.where(hue_diff > 180.0, hue_diff - 360.0, hue_diff)
    hue_diff = np.where(hue_diff < -180.0, hue_diff + 360.0, hue_diff)
    hue_diff = np.where((c1p == 0) | (c2p == 0), 0.0, hue_diff)
    d_hp = 2.0 * np.sqrt(c1p * c2p) * np.sin(np.radians(hue_diff) / 2.0)

    l_mean = 0.5 * (l1 + l2)
    cp_mean = 0.5 * (c1p + c2p)
    hue_sum = h1p + h2p
    hue_abs_diff = np.abs(h1p - h2p)
    h_mean = np.where(
        (c1p == 0) | (c2p == 0), hue_sum,
        np.where(hue_abs_diff <= 180.0, 0.5 * hue_sum,
                 np.where(hue_sum < 360.0,
                          0.5 * (hue_sum + 360.0),
                          0.5 * (hue_sum - 360.0))))
    t = (1.0
         - 0.17 * np.cos(np.radians(h_mean - 30.0))
         + 0.24 * np.cos(np.radians(2.0 * h_mean))
         + 0.32 * np.cos(np.radians(3.0 * h_mean + 6.0))
         - 0.20 * np.cos(np.radians(4.0 * h_mean - 63.0)))
    d_theta = 30.0 * np.exp(-(((h_mean - 275.0) / 25.0) ** 2))
    cp_mean7 = cp_mean ** 7
    r_c = 2.0 * np.sqrt(cp_mean7 / (cp_mean7 + 25.0 ** 7))
    s_l = 1.0 + (0.015 * (l_mean - 50.0) ** 2) / np.sqrt(
        20.0 + (l_mean - 50.0) ** 2)
    s_c = 1.0 + 0.045 * cp_mean
    s_h = 1.0 + 0.015 * cp_mean * t
    r_t = -np.sin(np.radians(2.0 * d_theta)) * r_c

    term_l = d_lp / s_l
    term_c = d_cp / s_c
    term_h = d_hp / s_h
    return np.sqrt(np.maximum(
        term_l ** 2 + term_c ** 2 + term_h ** 2
        + r_t * term_c * term_h, 0.0)).astype(np.float32)


def delta_e_76(lab_a, lab_b):
    """Plain Euclidean CIE76 distance (kept for before/after reporting)."""
    diff = (np.asarray(lab_a, dtype=np.float32)
            - np.asarray(lab_b, dtype=np.float32))
    return np.sqrt(np.sum(diff * diff, axis=-1)).astype(np.float32)


def nearest_by_delta_e_2000(lab_pixels, lab_targets, chunk=_CHUNK_PIXELS):
    """Nearest target for every pixel by CIEDE2000, chunked.

    ``lab_pixels`` is (N, 3), ``lab_targets`` is (M, 3).  Returns
    ``(best_index, best_delta_e, second_index, second_delta_e)``;
    the second-best pair supports ambiguity/edge handling.  With a
    single target the second distance is ``inf`` and its index -1.
    """
    pixels = np.asarray(lab_pixels, dtype=np.float32).reshape(-1, 3)
    targets = np.asarray(lab_targets, dtype=np.float32).reshape(-1, 3)
    if targets.shape[0] == 0:
        raise ValueError('nearest_by_delta_e_2000 needs at least one target.')
    n = pixels.shape[0]
    best_index = np.empty(n, dtype=np.int32)
    best_dist = np.empty(n, dtype=np.float32)
    second_index = np.full(n, -1, dtype=np.int32)
    second_dist = np.full(n, np.inf, dtype=np.float32)
    for start in range(0, n, chunk):
        block = pixels[start:start + chunk]
        dists = delta_e_2000(block[:, None, :], targets[None, :, :])
        rows = np.arange(len(block))
        best = np.argmin(dists, axis=1)
        best_index[start:start + len(block)] = best
        best_dist[start:start + len(block)] = dists[rows, best]
        if targets.shape[0] > 1:
            dists[rows, best] = np.inf
            second = np.argmin(dists, axis=1)
            second_index[start:start + len(block)] = second
            second_dist[start:start + len(block)] = dists[rows, second]
    return best_index, best_dist, second_index, second_dist


def classify_rgb_by_delta_e_2000(rgb, target_rgb):
    """Classify an RGB image (H, W, 3) against target RGB colours.

    Identical colours are classified once via ``np.unique`` — flat
    artwork collapses to a handful of colours, and even photos usually
    have far fewer unique colours than pixels.  Returns a dict with
    per-pixel ``labels`` / ``best`` / ``second_index`` / ``second``
    maps plus the unique-colour table (``unique_rgb``, ``counts``,
    ``unique_best`` ...) for weighted statistics such as gamut
    analysis, so callers never redo the expensive part.
    """
    arr = np.asarray(rgb, dtype=np.uint8)
    height, width = arr.shape[:2]
    flat = arr.reshape(-1, 3)
    # Pack RGB into one int32 key: 1-D np.unique is ~20x faster than
    # axis=0 unique on a multi-megapixel photo.
    keys = ((flat[:, 0].astype(np.int32) << 16)
            | (flat[:, 1].astype(np.int32) << 8)
            | flat[:, 2].astype(np.int32))
    unique_keys, inverse, counts = np.unique(
        keys, return_inverse=True, return_counts=True)
    inverse = np.asarray(inverse).reshape(-1).astype(np.int32)
    unique_rgb = np.stack([
        (unique_keys >> 16) & 255,
        (unique_keys >> 8) & 255,
        unique_keys & 255,
    ], axis=1).astype(np.uint8)
    unique_lab = rgb_to_lab(unique_rgb.reshape(1, -1, 3)).reshape(-1, 3)
    targets = np.asarray(target_rgb, dtype=np.uint8).reshape(-1, 3)
    target_lab = rgb_to_lab(targets.reshape(1, -1, 3)).reshape(-1, 3)
    u_best, u_dist, u_second, u_second_dist = nearest_by_delta_e_2000(
        unique_lab, target_lab)
    return {
        'labels': u_best[inverse].reshape(height, width).astype(np.int32),
        'best': u_dist[inverse].reshape(height, width),
        'second_index': u_second[inverse].reshape(height, width),
        'second': u_second_dist[inverse].reshape(height, width),
        'unique_rgb': unique_rgb,
        'unique_lab': unique_lab,
        'counts': counts.astype(np.int64),
        'inverse': inverse,
        'unique_best': u_best,
        'unique_best_dist': u_dist,
        'unique_second': u_second,
        'unique_second_dist': u_second_dist,
        'target_lab': target_lab,
    }
