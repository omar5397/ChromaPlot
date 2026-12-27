"""User-defined felt-tip marker palette management and perceptual CIE LAB matching."""

from dataclasses import asdict, dataclass
import json
import logging
import math
import os
import re
import tempfile
from pathlib import Path

import cv2
import numpy as np

from .color_metrics import nearest_by_delta_e_2000

logger = logging.getLogger(__name__)

@dataclass
class MarkerColor:
    """Represents a physical felt-tip marker pen available to the user."""

    name: str
    hex_color: str
    enabled: bool = True
    tip_mm: float = 0.8

PALETTE_PRESETS = {
    'Studio 10 Markers': [
        MarkerColor('Yellow', '#eab308', True, 0.8),
        MarkerColor('Orange', '#ea580c', True, 0.8),
        MarkerColor('Red', '#dc2626', True, 0.8),
        MarkerColor('Pink', '#db2777', True, 0.8),
        MarkerColor('Green', '#16a34a', True, 0.8),
        MarkerColor('Teal', '#0d9488', True, 0.8),
        MarkerColor('Blue', '#2563eb', True, 0.8),
        MarkerColor('Purple', '#7c3aed', True, 0.8),
        MarkerColor('Cool Gray', '#64748b', True, 0.7),
        MarkerColor('Black', '#18181b', True, 0.6),
    ],
    # Optional portrait palette. Use only pens whose actual ink matches
    # these swatches; the preset does not change the saved default palette.
    'Portrait 10': [
        MarkerColor('Cream', '#eadbc0', True, 0.8),
        MarkerColor('Beige', '#ceb393', True, 0.8),
        MarkerColor('Light Warm Brown', '#ad8b6c', True, 0.8),
        MarkerColor('Warm Brown', '#8c6c50', True, 0.8),
        MarkerColor('Brown', '#664c37', True, 0.8),
        MarkerColor('Dark Brown', '#49382b', True, 0.8),
        MarkerColor('Warm Gray', '#6e6864', True, 0.7),
        MarkerColor('Dark Gray', '#3b3835', True, 0.7),
        MarkerColor('Deep Red', '#9e332d', True, 0.8),
        MarkerColor('Black', '#18181b', True, 0.6),
    ],
    'Skin Tone Studio (18)': [
        MarkerColor('Yellow', '#eab308', False, 0.8),
        MarkerColor('Orange', '#ea580c', True, 0.8),
        MarkerColor('Skin Light', '#f2c9a0', True, 0.8),
        MarkerColor('Skin Medium', '#c68863', True, 0.8),
        MarkerColor('Skin Dark', '#7a4a2b', True, 0.8),
        MarkerColor('Brown', '#8b5a2b', True, 0.7),
        MarkerColor('Red', '#dc2626', True, 0.8),
        MarkerColor('Pink', '#db2777', True, 0.8),
        MarkerColor('Magenta', '#d946ef', True, 0.8),
        MarkerColor('Purple', '#7c3aed', True, 0.8),
        MarkerColor('Blue', '#2563eb', True, 0.8),
        MarkerColor('Cyan', '#06b6d4', True, 0.8),
        MarkerColor('Teal', '#0d9488', True, 0.8),
        MarkerColor('Green', '#16a34a', True, 0.8),
        MarkerColor('Light Gray', '#cbd5e1', True, 0.7),
        MarkerColor('Cool Gray', '#64748b', True, 0.7),
        MarkerColor('Charcoal', '#374151', True, 0.7),
        MarkerColor('Black', '#18181b', True, 0.6),
    ],
    'Classic 8 Markers': [
        MarkerColor('Yellow', '#eab308', True, 0.8),
        MarkerColor('Orange', '#ea580c', True, 0.8),
        MarkerColor('Red', '#dc2626', True, 0.8),
        MarkerColor('Pink', '#db2777', True, 0.8),
        MarkerColor('Green', '#16a34a', True, 0.8),
        MarkerColor('Blue', '#2563eb', True, 0.8),
        MarkerColor('Purple', '#7c3aed', True, 0.8),
        MarkerColor('Black', '#18181b', True, 0.6),
    ],
    '4-Pen Primary (R/G/B/K)': [
        MarkerColor('Red', '#dc2626', True, 0.8),
        MarkerColor('Green', '#16a34a', True, 0.8),
        MarkerColor('Blue', '#2563eb', True, 0.8),
        MarkerColor('Black', '#18181b', True, 0.6),
    ],
    'CMYK + Black': [
        MarkerColor('Yellow', '#facc15', True, 0.8),
        MarkerColor('Cyan', '#0284c7', True, 0.8),
        MarkerColor('Magenta', '#db2777', True, 0.8),
        MarkerColor('Black', '#18181b', True, 0.6),
    ],
}

def _clone_preset(name):
    """Return a deep copy of a named palette preset."""
    return [MarkerColor(m.name, m.hex_color, m.enabled, m.tip_mm)
            for m in PALETTE_PRESETS[name]]

def _looks_like_legacy_three_marker_palette(items):
    """Detect a palette whose enabled pens are only Gray/Red/Black.

    Earlier builds often ended up with just these three enabled colours, which
    makes portrait photos collapse into a cold scheme.  This is now used only
    to log a hint: a user may deliberately own exactly these three pens, so
    the saved palette is never silently replaced or overwritten.
    """
    if not isinstance(items, list) or not items:
        return False
    enabled = {
        str(item.get('name', '')).strip().lower()
        for item in items
        if isinstance(item, dict) and bool(item.get('enabled', True))
    }
    return enabled == {'cool gray', 'red', 'black'}

# Color conversion helpers.
def normalize_hex(hex_str, fallback='#18181b'):
    """Normalize a hex color string to #rrggbb."""
    s = str(hex_str or '').strip()
    if not s.startswith('#'):
        s = '#' + s
    if len(s) == 4 and all(c in '0123456789abcdefABCDEF' for c in s[1:]):
        s = '#' + ''.join(c * 2 for c in s[1:])
    if len(s) == 7 and all(c in '0123456789abcdefABCDEF' for c in s[1:]):
        return s.lower()
    return fallback

def hex_to_rgb(hex_str):
    """Convert #rrggbb to (r, g, b) uint8 tuple."""
    h = normalize_hex(hex_str)
    return (int(h[1:3], 16), int(h[3:5], 16), int(h[5:7], 16))

def rgb_luma(rgb):
    """Calculate the perceived brightness of an RGB color."""
    return 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]

def rgb_to_lab_array(rgb_list):
    """Convert an iterable of (r, g, b) tuples to OpenCV float32 CIE LAB shape (N, 3)."""
    arr = np.array(rgb_list, dtype=np.uint8).reshape(1, -1, 3)
    lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB).astype(np.float32)
    return lab.reshape(-1, 3)

# Historical weighted-Euclidean Lab weights.  Nearest-marker matching now
# uses CIEDE2000 (see color_metrics), which models perceptual lightness /
# chroma / hue weighting properly; the constant is kept only so older
# imports do not break.
MATCH_WEIGHTS = np.array([0.65, 1.20, 1.20], dtype=np.float32)


def _opencv_lab_to_standard(lab):
    """OpenCV 8-bit-scaled Lab (L 0..255, a/b +128) -> true CIE Lab."""
    out = np.asarray(lab, dtype=np.float32).copy()
    out[..., 0] *= 100.0 / 255.0
    out[..., 1] -= 128.0
    out[..., 2] -= 128.0
    return out

def lab_chroma(lab):
    """Chroma magnitude from an OpenCV LAB array (a/b centred on 128)."""
    arr = np.asarray(lab, dtype=np.float32)
    return np.hypot(arr[..., 1] - 128.0, arr[..., 2] - 128.0)

# Marker selection rules for neutral and skin-tone regions.
def _marker_name(marker):
    """Return a normalized marker name for palette matching."""
    return str(getattr(marker, 'name', '')).lower()

def _marker_words(marker):
    """Lower-case words in a marker name.

    Matching full words prevents "Pink" from being mistaken for an "ink"
    marker just because the substring appears in its name.
    """
    return set(filter(None, re.split(r'[^a-z]+', _marker_name(marker))))

def _neutral_marker_indices(active):
    """Indexes of black/gray/ink markers, falling back to the darkest marker."""
    tokens = frozenset(('black', 'ink', 'gray', 'grey', 'charcoal'))
    idx = [i for i, m in enumerate(active) if _marker_words(m) & tokens]
    if not idx:
        chroma = lab_chroma(rgb_to_lab_array([hex_to_rgb(m.hex_color) for m in active]))
        idx = [i for i, c in enumerate(chroma) if c < 18.0]
    if not idx:
        idx = [min(range(len(active)),
                   key=lambda i: rgb_luma(hex_to_rgb(active[i].hex_color)))]
    return idx

def _skin_marker_indices(active, neutral_idx=None):
    """Indices of warm markers suitable for skin (possibly empty).

    Dedicated skin-tone markers are preferred when present. Otherwise, warm
    beige/brown/orange markers are used while vivid pink/purple/blue hues are
    excluded.  When the palette has no warm pen at all (e.g. CMYK + Black)
    this returns ``[]`` so callers skip skin stabilisation entirely instead
    of forcing skin onto a neutral/black pen.  ``neutral_idx`` is accepted
    only for call-site compatibility and is deliberately not used as a
    fallback.
    """
    del neutral_idx  # never substitute neutral pens for skin
    warm_tokens = ('skin', 'peach', 'tan', 'warm', 'ochre', 'terracotta', 'brown', 'beige', 'cream')
    blocked = ('pink', 'purple', 'magenta', 'blue', 'violet', 'cyan', 'teal', 'green')
    pal_rgb = [hex_to_rgb(m.hex_color) for m in active]
    pal_lab = rgb_to_lab_array(pal_rgb)
    chroma = lab_chroma(pal_lab)
    named_skin = [
        i for i, m in enumerate(active)
        if 'skin' in _marker_name(m) and not any(t in _marker_name(m) for t in blocked)
    ]
    if named_skin:
        return named_skin
    idx = []
    for i, m in enumerate(active):
        name = _marker_name(m)
        if any(t in name for t in blocked):
            continue
        if any(t in name for t in warm_tokens):
            idx.append(i)
    if not idx:
        for i in range(len(active)):
            if any(t in _marker_name(active[i]) for t in blocked):
                continue
            a, b = float(pal_lab[i, 1]), float(pal_lab[i, 2])
            if chroma[i] >= 18.0 and a >= 130.0 and abs(b - a) <= 42.0:
                idx.append(i)
    return idx

def _is_skin_rgb(rgb):
    """Conservative vectorized skin test in YCbCr."""
    arr = np.asarray(rgb, dtype=np.float32)
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b
    chroma = np.max(arr, axis=-1) - np.min(arr, axis=-1)
    warm = (r >= g) & (g >= b)
    return (
        (cb >= 77.0) & (cb <= 128.0)
        & (cr >= 133.0) & (cr <= 175.0)
        & (chroma >= 8.0) & (chroma <= 115.0)
        & ((cr - cb) >= 18.0)
        & warm
    )

def _restricted_anchor_labels(lab_flat, pixel_idx, allowed, anchors, weights, out):
    """Assign only selected pixels to their CIEDE2000-nearest allowed anchor.

    ``lab_flat`` / ``anchors`` are OpenCV-scaled Lab (the heuristics'
    native units); conversion to true CIE Lab happens here.  ``weights``
    is accepted for call-site compatibility and ignored: CIEDE2000
    replaces the old weighted-Euclidean distance.
    """
    del weights
    if pixel_idx.size == 0 or np.size(allowed) == 0:
        return
    allowed = np.asarray(allowed, dtype=np.int64)
    pixels = _opencv_lab_to_standard(lab_flat[pixel_idx])
    targets = _opencv_lab_to_standard(np.asarray(anchors)[allowed])
    best, _dist, _second, _second_dist = nearest_by_delta_e_2000(
        pixels, targets)
    out[pixel_idx] = allowed[best]

def _absorb_small_components(labels, label_id, min_area):
    """Absorb tiny components of one label into their dominant neighbours."""
    mask = (labels == label_id).astype(np.uint8)
    if not mask.any():
        return
    n, comps, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return
    kernel = np.ones((5, 5), np.uint8)
    height, width = labels.shape
    for comp in range(1, n):
        if int(stats[comp, cv2.CC_STAT_AREA]) >= min_area:
            continue
        # Dilate only a tight crop around this component (plus the 2 px the
        # 5x5 kernel can reach) instead of the whole image per component:
        # with many tiny components the full-image version is O(components
        # x image) in both time and allocations.
        x = int(stats[comp, cv2.CC_STAT_LEFT])
        y = int(stats[comp, cv2.CC_STAT_TOP])
        cw = int(stats[comp, cv2.CC_STAT_WIDTH])
        ch = int(stats[comp, cv2.CC_STAT_HEIGHT])
        x0, y0 = max(0, x - 2), max(0, y - 2)
        x1, y1 = min(width, x + cw + 2), min(height, y + ch + 2)
        local_comps = comps[y0:y1, x0:x1]
        local_labels = labels[y0:y1, x0:x1]
        cm = local_comps == comp
        ring = cv2.dilate(cm.astype(np.uint8), kernel, iterations=1) > 0
        neighbours = local_labels[ring & (local_labels != label_id) & (local_labels >= 0)]
        if neighbours.size:
            local_labels[cm] = int(np.bincount(neighbours).argmax())
        else:
            local_labels[cm] = -1



def _paper_mask(rgb_arr, white_thresh=230):
    """Return only true paper/background pixels connected to an edge.

    A bright component that touches *only* the bottom edge is kept: that is
    the classic white-shirt/tie foreground cropped by the lower frame edge,
    mirroring ``_remove_border_background_components``.  Paper/backdrop
    virtually always also reaches the top or a side edge.
    """
    try:
        thresh = float(white_thresh)
    except (TypeError, ValueError, OverflowError):
        thresh = 230.0
    if not math.isfinite(thresh):
        thresh = 230.0
    thresh = max(0.0, min(255.0, thresh))
    rgb = np.asarray(rgb_arr, dtype=np.float32)
    lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    chroma = np.max(rgb, axis=-1) - np.min(rgb, axis=-1)
    candidate = (lum >= thresh) & (chroma <= 18.0)
    if not candidate.any():
        return np.zeros(candidate.shape, dtype=bool)
    _count, comps = cv2.connectedComponents(candidate.astype(np.uint8), connectivity=8)
    # Top and side edges only; bottom-only components are foreground.
    border = np.concatenate((comps[0, :], comps[:, 0], comps[:, -1]))
    border_ids = np.unique(border)
    border_ids = border_ids[border_ids != 0]
    if border_ids.size == 0:
        return np.zeros(candidate.shape, dtype=bool)
    return np.isin(comps, border_ids) & candidate


def _bottom_only_bright_mask(rgb_arr, white_thresh=230):
    """Large bright components touching only the bottom edge (white shirt).

    These are foreground cropped by the lower frame, not paper, so the
    caller assigns them the lightest pen instead of dropping them as
    paper white.  Small bottom specks are ignored.
    """
    try:
        thresh = float(white_thresh)
    except (TypeError, ValueError, OverflowError):
        thresh = 230.0
    if not math.isfinite(thresh):
        thresh = 230.0
    rgb = np.asarray(rgb_arr, dtype=np.float32)
    lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    chroma = np.max(rgb, axis=-1) - np.min(rgb, axis=-1)
    candidate = (lum >= max(0.0, min(255.0, thresh))) & (chroma <= 18.0)
    if not candidate.any():
        return np.zeros(candidate.shape, dtype=bool)
    count, comps, stats, _ = cv2.connectedComponentsWithStats(
        candidate.astype(np.uint8), connectivity=8)
    if count <= 1:
        return np.zeros(candidate.shape, dtype=bool)
    bottom_ids = set(np.unique(comps[-1, :]))
    other_ids = set(np.unique(np.concatenate((comps[0, :], comps[:, 0], comps[:, -1]))))
    min_area = max(64, int(round(0.01 * candidate.size)))
    keep = [
        comp for comp in bottom_ids - other_ids
        if comp != 0 and int(stats[comp, cv2.CC_STAT_AREA]) >= min_area
    ]
    if not keep:
        return np.zeros(candidate.shape, dtype=bool)
    return np.isin(comps, keep) & candidate


def _apply_color_analysis(label_map, analysis, rgb_arr, pal_lab, skin_idx, gradient, paper_mask):
    """Conservatively stabilise skin/background regions using color_ai.

    This is intentionally narrower than the user-provided experimental branch:
    it only applies cluster guidance to low-gradient, non-paper pixels that are
    already plausible skin or belong to AI clusters classified as skin.
    """
    if analysis is None or analysis.labels.shape != label_map.shape or not np.size(skin_idx):
        return label_map
    out = label_map.copy()
    flat_out = out.reshape(-1)
    skin_region = (
        ((analysis.labels >= 0) & np.isin(analysis.labels, np.flatnonzero(np.asarray(analysis.kinds, dtype=object) == 'skin')))
        | _is_skin_rgb(rgb_arr)
    )
    candidate = skin_region & (~paper_mask) & (gradient < 16.0) & (out >= 0)
    pixels = np.flatnonzero(candidate.reshape(-1))
    if pixels.size:
        # Convert only the candidate pixels to LAB instead of materialising
        # a full-resolution float LAB copy of the whole image.
        cand_rgb = rgb_arr.reshape(-1, 3)[pixels].reshape(1, -1, 3)
        cand_lab = cv2.cvtColor(cand_rgb, cv2.COLOR_RGB2LAB).astype(np.float32).reshape(-1, 3)
        assigned = np.empty(pixels.size, dtype=np.int32)
        _restricted_anchor_labels(
            cand_lab, np.arange(pixels.size), skin_idx, pal_lab,
            MATCH_WEIGHTS, assigned)
        flat_out[pixels] = assigned
    return out

# Perceptual marker-color matching.

def _looks_like_photo(bgr_arr):
    """True for continuous-tone photos, False for flat graphics/logos.

    Photos have a huge number of distinct colours; flat artwork with
    anti-aliasing stays comparatively small.  Sampled at <=256 px so
    the check is cheap at any input size.
    """
    h, w = bgr_arr.shape[:2]
    factor = max(1, int(math.ceil(max(h, w) / 256)))
    sample = bgr_arr[::factor, ::factor].reshape(-1, 3)
    if sample.shape[0] < 64:
        return False
    packed = (
        (sample[:, 0].astype(np.int32) << 16)
        | (sample[:, 1].astype(np.int32) << 8)
        | sample[:, 2].astype(np.int32)
    )
    unique_ratio = np.unique(packed).size / sample.shape[0]
    return unique_ratio > 0.10


def _absorb_small_components_by_colour(labels, label_id, min_area,
                                       rgb_arr, pal_lab_std):
    """Absorb tiny components into the colour-closest neighbour label.

    Dominant-neighbour absorption can repaint a small skin highlight
    with whatever surrounds it most (often a dark shadow); choosing
    the neighbouring marker closest in ΔE00 to the component's mean
    colour keeps the local tone.
    """
    from .color_metrics import delta_e_2000, rgb_to_lab

    mask = (labels == label_id).astype(np.uint8)
    if not mask.any():
        return
    n, comps, stats, _ = cv2.connectedComponentsWithStats(
        mask, connectivity=8)
    if n <= 1:
        return
    kernel = np.ones((5, 5), np.uint8)
    height, width = labels.shape
    for comp in range(1, n):
        if int(stats[comp, cv2.CC_STAT_AREA]) >= min_area:
            continue
        x = int(stats[comp, cv2.CC_STAT_LEFT])
        y = int(stats[comp, cv2.CC_STAT_TOP])
        cw = int(stats[comp, cv2.CC_STAT_WIDTH])
        ch = int(stats[comp, cv2.CC_STAT_HEIGHT])
        x0, y0 = max(0, x - 2), max(0, y - 2)
        x1, y1 = min(width, x + cw + 2), min(height, y + ch + 2)
        local_comps = comps[y0:y1, x0:x1]
        local_labels = labels[y0:y1, x0:x1]
        cm = local_comps == comp
        ring = cv2.dilate(cm.astype(np.uint8), kernel, iterations=1) > 0
        neighbours = local_labels[
            ring & (local_labels != label_id) & (local_labels >= 0)]
        if not neighbours.size:
            local_labels[cm] = -1
            continue
        candidates = np.unique(neighbours)
        mean_rgb = rgb_arr[y0:y1, x0:x1][cm].mean(axis=0)
        mean_lab = rgb_to_lab(
            np.clip(mean_rgb, 0, 255).astype(np.uint8)
            .reshape(1, 1, 3)).reshape(3)
        distances = delta_e_2000(
            np.repeat(mean_lab[None, :], len(candidates), axis=0),
            pal_lab_std[candidates])
        local_labels[cm] = int(candidates[int(np.argmin(distances))])


def _shadow_lift_bgr(bgr_arr, gamma=0.82):
    """Lift photo shadows in Lab L* so faces do not split in two.

    A portrait lit from one side has one cheek near Skin Medium and
    the other near Skin Dark, with a hard classification boundary
    down the nose and shadowed eye sockets classified as solid dark
    blobs.  A mild gamma on L* (0.82: L* 44 -> 51, 57 -> 63, wall
    88 -> 90) compresses that split before classification while
    leaving hue/chroma — and therefore marker identity — intact.
    """
    lab = cv2.cvtColor(bgr_arr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[:, :, 0] = ((lab[:, :, 0] / 255.0) ** gamma) * 255.0
    return cv2.cvtColor(
        np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def _grabcut_foreground(bgr_arr, scale_mm_per_px=None):
    """Foreground mask for a photo subject, or None when unsure.

    Seeded grabCut: sure background along the top/side borders, sure
    foreground in the centre column, probable foreground in the lower
    centre (shoulders/body).  On the reference portrait this removes
    the beige wall — which otherwise classifies as Skin Light and
    leaves floating skin-coloured bands around the subject — while
    keeping hair, ears and shoulders.  Guards reject implausible
    results (foreground covering almost everything or almost
    nothing) so landscapes/objects keep the old behaviour.
    """
    h, w = bgr_arr.shape[:2]
    if h < 80 or w < 80:
        return None
    # GrabCut is O(pixels); run it at <=640 px and scale the mask back.
    factor = max(1.0, max(h, w) / 640.0)
    small = cv2.resize(
        bgr_arr, (max(1, int(w / factor)), max(1, int(h / factor))),
        interpolation=cv2.INTER_AREA) if factor > 1 else bgr_arr
    sh, sw = small.shape[:2]
    mask = np.full((sh, sw), cv2.GC_PR_BGD, np.uint8)
    mask[:max(1, int(sh * 0.03)), :] = cv2.GC_BGD
    mask[:, :max(1, int(sw * 0.03))] = cv2.GC_BGD
    mask[:, int(sw * 0.97):] = cv2.GC_BGD
    mask[int(sh * 0.15):int(sh * 0.85),
         int(sw * 0.35):int(sw * 0.65)] = cv2.GC_FGD
    # Shirt/tie column reaches the bottom edge; without a sure-FG
    # seed there grabCut eats light clothing as background.
    mask[int(sh * 0.55):, int(sw * 0.42):int(sw * 0.58)] = cv2.GC_FGD
    mask[int(sh * 0.55):, int(sw * 0.2):int(sw * 0.8)] = np.where(
        mask[int(sh * 0.55):, int(sw * 0.2):int(sw * 0.8)] == cv2.GC_FGD,
        cv2.GC_FGD, cv2.GC_PR_FGD)
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(small, mask, None, bgd, fgd, 5,
                    cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        logger.warning('grabCut background separation failed',
                       exc_info=True)
        return None
    fg = np.where((mask == cv2.GC_BGD) | (mask == cv2.GC_PR_BGD),
                  0, 1).astype(np.uint8)
    fraction = float(fg.mean())
    if not 0.12 <= fraction <= 0.82:
        return None
    # Keep the largest component (the subject) plus any sizeable
    # companion; drop background islands grabCut kept by mistake.
    count, comps, stats, _ = cv2.connectedComponentsWithStats(
        fg, connectivity=8)
    if count <= 1:
        return None
    areas = stats[1:, cv2.CC_STAT_AREA]
    largest = 1 + int(np.argmax(areas))
    keep = np.zeros(count, dtype=bool)
    for comp in range(1, count):
        keep[comp] = (
            comp == largest
            or int(stats[comp, cv2.CC_STAT_AREA]) >= 0.02 * fg.size)
    keep[0] = False
    fg = keep[comps].astype(np.uint8)
    if factor > 1:
        fg = cv2.resize(fg, (w, h), interpolation=cv2.INTER_NEAREST)
    # Dilate ~0.6 mm so hair/shoulder edges are not eaten.
    try:
        scale = float(scale_mm_per_px) if scale_mm_per_px else 0.0
    except (TypeError, ValueError):
        scale = 0.0
    radius = int(round(0.6 / scale)) if scale > 0 else 3
    radius = max(1, min(9, radius))
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    fg = cv2.dilate(fg, kernel)
    return fg > 0


def map_image_to_palette(bgr_arr, markers, skip_white=True, white_thresh=230,
                         scale_mm_per_px=None, tip_mm=0.8):
    """Map every pixel directly to the closest real marker by CIEDE2000.

    This deliberately avoids k-means.  Cluster-based approaches can collapse
    several clusters onto a single anchor when an image is dominated by one
    hue, which silently produces a one-colour plot and wrong tints.  Direct
    nearest-anchor assignment guarantees that each visible image colour goes
    to its true closest physical marker and that every marker actually present
    receives its own layer.

    Returns (label_map, active_markers, order_indices).  label_map == -1 marks
    paper white (no pen), otherwise it indexes active_markers.
    """
    active = [m for m in markers if getattr(m, 'enabled', True)]
    if not active:
        active = [MarkerColor('Black', '#18181b', True, 0.6)]
    try:
        white_thresh = float(white_thresh)
    except (TypeError, ValueError, OverflowError):
        white_thresh = 230.0
    if not math.isfinite(white_thresh):
        white_thresh = 230.0
    white_thresh = max(0.0, min(255.0, white_thresh))

    h, w = bgr_arr.shape[:2]
    rgb_arr = cv2.cvtColor(bgr_arr, cv2.COLOR_BGR2RGB)

    # Continuous-tone photos posterise into hundreds of fragmented
    # skin/shadow components under direct per-pixel classification.
    # Mean-shift segmentation first flattens each region to its local
    # tone while keeping feature boundaries, which is what makes a
    # portrait read as a face instead of confetti.  Flat graphics and
    # logos skip this entirely so their edges stay exact.
    is_photo = _looks_like_photo(bgr_arr)
    if is_photo:
        # Lift shadows first: one-sided portrait lighting otherwise
        # splits the face into two skin markers with a hard boundary.
        bgr_arr = _shadow_lift_bgr(bgr_arr)
        try:
            scale = float(scale_mm_per_px) if scale_mm_per_px else 0.0
        except (TypeError, ValueError):
            scale = 0.0
        tip_px = (float(tip_mm) / scale) if scale > 0 else 4.0
        spatial = int(max(8, min(18, round(2.5 * tip_px))))
        smoothed_bgr = cv2.pyrMeanShiftFiltering(
            bgr_arr, spatial, 30, maxLevel=1)
        rgb_arr = cv2.cvtColor(smoothed_bgr, cv2.COLOR_BGR2RGB)

    # Edge-preserving smoothing makes flat areas single-colour while keeping
    # glyph and box edges exactly where they are in the source image.
    lab_u8 = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2LAB)
    lab_smooth = cv2.bilateralFilter(lab_u8, d=7, sigmaColor=18, sigmaSpace=5).astype(np.float32)

    pal_rgb = [hex_to_rgb(m.hex_color) for m in active]
    pal_lab = rgb_to_lab_array(pal_rgb)
    white_lab = rgb_to_lab_array([(255, 255, 255)])[0]
    anchors = np.vstack([pal_lab, white_lab[None, :]]).astype(np.float32)
    white_idx = len(active)

    # Per-pixel nearest anchor by CIEDE2000 (ΔE00), the perceptual
    # colour-difference standard.  This replaces the old weighted
    # Euclidean Lab distance, which systematically misjudged saturated
    # colours (blue/purple especially) and pale tints.
    flat_lab = lab_smooth.reshape(-1, 3)
    best, d2_all, _second_idx, d2_second = nearest_by_delta_e_2000(
        _opencv_lab_to_standard(flat_lab),
        _opencv_lab_to_standard(anchors))
    labels = best.reshape(h, w).astype(np.int32)

    label_map = labels

    # Background detection: remove only true paper / backdrop. Edge-connected
    # light regions are paper; optional color_ai segmentation can add non-white
    # studio/backdrop regions without erasing bright enclosed details.
    analysis = None
    try:
        from .color_ai import analyze_colors
        cluster_count = max(12, min(28, 2 * len(active) + 6))
        analysis = analyze_colors(rgb_arr, n_clusters=cluster_count)
    except Exception:
        logger.warning('colour analysis failed; continuing without it', exc_info=True)
        analysis = None

    paper_mask = _paper_mask(rgb_arr, white_thresh)
    if analysis is not None:
        rgb_f = rgb_arr.astype(np.float32)
        lum_bg = 0.299 * rgb_f[:, :, 0] + 0.587 * rgb_f[:, :, 1] + 0.114 * rgb_f[:, :, 2]
        chroma_bg = np.max(rgb_f, axis=2) - np.min(rgb_f, axis=2)
        backdrop_like = (lum_bg >= max(180.0, float(white_thresh) - 35.0)) & (chroma_bg <= 24.0)
        paper_mask = paper_mask | (analysis.background_mask() & backdrop_like)

    # Lightest pen (max luma) stands in for paper white when it must be drawn.
    lightest = max(range(len(active)), key=lambda i: rgb_luma(pal_rgb[i]))
    shirt_mask = np.zeros((h, w), dtype=bool)
    if skip_white:
        label_map[paper_mask] = -1
        # A large white region cropped by the bottom edge only is a shirt,
        # not paper: give it the lightest pen instead of dropping it.
        shirt_mask = _bottom_only_bright_mask(rgb_arr, white_thresh)
        label_map[shirt_mask & (label_map == white_idx)] = lightest
        label_map[label_map == white_idx] = -1
    else:
        label_map[(label_map == white_idx) | paper_mask] = lightest

    # Photo background separation: a beige wall classifies as Skin
    # Light and survives border-component cleanup as floating bands
    # around the subject.  First drop large light/medium components
    # that touch the top/side borders (wall, ledge) at label level —
    # doing it after grabCut would leave the severed strip beside
    # the head behind — then grabCut keeps the subject silhouette.
    if is_photo and skip_white:
        h_lab, w_lab = label_map.shape
        for idx, marker in enumerate(active):
            if rgb_luma(hex_to_rgb(marker.hex_color)) < 60.0:
                continue
            # Neutral clothing (charcoal suit) touches both sides too;
            # only warm backdrop colours are removed here.
            if _marker_words(marker) & {
                    'black', 'ink', 'gray', 'grey', 'charcoal'}:
                continue
            comp_mask = (label_map == idx).astype(np.uint8)
            if not comp_mask.any():
                continue
            count, comps, stats, _ = cv2.connectedComponentsWithStats(
                comp_mask, connectivity=8)
            band = max(3, int(round(min(h_lab, w_lab) * 0.02)))
            border = set(np.unique(np.concatenate([
                comps[:band].ravel(), comps[:, :band].ravel(),
                comps[:, -band:].ravel()]))) - {0}
            for comp in border:
                area = int(stats[comp, cv2.CC_STAT_AREA])
                cw = int(stats[comp, cv2.CC_STAT_WIDTH])
                ch = int(stats[comp, cv2.CC_STAT_HEIGHT])
                share = area / float(h_lab * w_lab)
                if share >= 0.10 or (
                        share >= 0.008
                        and (cw >= 0.30 * w_lab or ch >= 0.45 * h_lab)):
                    label_map[comps == comp] = -1
        foreground = _grabcut_foreground(bgr_arr, scale_mm_per_px)
        if foreground is not None and foreground.shape == label_map.shape:
            label_map[~foreground] = -1

    # Neutral guard only: keep truly neutral dark shadows/text on neutral
    # markers, but do not steal light warm photo areas (skin, beige walls, etc.)
    # into Cool Gray just because they have modest chroma.
    neutral_idx = _neutral_marker_indices(active)
    skin_idx = _skin_marker_indices(active, neutral_idx)
    flat_labels = label_map.reshape(-1)
    flat_lab = lab_smooth.reshape(-1, 3)
    chroma_map = lab_chroma(lab_smooth)
    valid_flat = flat_labels >= 0
    lightness = lab_smooth[:, :, 0]
    warm_tint = (lab_smooth[:, :, 1] > 130.0) & (lab_smooth[:, :, 2] > 132.0)
    neutral_mask = (chroma_map < 12.0) & ((lightness < 150.0) | ~warm_tint)
    # Bottom-edge white-shirt pixels keep the lightest pen; the neutral
    # guard would otherwise repaint them gray/black.
    neutral_px = np.flatnonzero(
        valid_flat.ravel() & neutral_mask.ravel() & ~shirt_mask.ravel())
    _restricted_anchor_labels(flat_lab, neutral_px, neutral_idx,
                              pal_lab, MATCH_WEIGHTS, flat_labels)

    if is_photo:
        lab_std = _opencv_lab_to_standard(lab_smooth)
        lightness_std = lab_std[:, :, 0]
        a_star = lab_std[:, :, 1]
        chroma_std = np.hypot(lab_std[:, :, 1], lab_std[:, :, 2])
        # Warm white clothing (shirt L*~83, chroma ~8) classifies as
        # Skin Light and paints skin patches on the shirt.  Bright,
        # near-neutral pixels belong to paper / the lightest neutral.
        bright_neutral = (
            (lightness_std > 80.0) & (chroma_std < 13.0)
            & (label_map >= 0) & ~shirt_mask)
        if bright_neutral.any():
            if skip_white:
                label_map[bright_neutral & (lightness_std > 86.0)] = -1
            rest = bright_neutral & (label_map >= 0)
            if rest.any() and neutral_idx:
                _restricted_anchor_labels(
                    flat_lab, np.flatnonzero(rest.ravel()), neutral_idx,
                    pal_lab, MATCH_WEIGHTS, flat_labels)
    # If the active palette provides dedicated skin/warm markers, use the
    # colour-analysis model only to stabilise those skin regions. The rest of
    # the image keeps the proven direct per-pixel mapping.
    gray = cv2.cvtColor(bgr_arr, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gradient = cv2.magnitude(gx, gy)
    label_map = _apply_color_analysis(label_map, analysis, rgb_arr, pal_lab,
                                      skin_idx, gradient, paper_mask)

    if is_photo:
        flat_labels = label_map.reshape(-1)
        # Saturated warm colours (a red tie a*~27) lose to Brown/Skin
        # Dark on raw ΔE00 because the palette red is brighter.  Skin
        # itself sits at a*~11, so strongly red pixels go to the
        # nearest saturated warm marker when it is reasonably close.
        saturated_idx = [
            i for i, m in enumerate(active)
            if _marker_words(m) & {'red', 'orange', 'pink', 'magenta'}]
        # With a red pen present, orange only steals lips/tie edges.
        red_idx = [i for i in saturated_idx
                   if 'red' in _marker_words(active[i])]
        if red_idx:
            saturated_idx = red_idx
        if saturated_idx:
            from .color_metrics import delta_e_2000
            cand = (
                (a_star > 16.0) & (chroma_std > 24.0)
                & (lightness_std > 18.0) & (lightness_std < 62.0)
                & (label_map >= 0)
                & ~np.isin(label_map, saturated_idx))
            # Lips are saturated red too, but they are a small patch;
            # a tie is a large saturated component.  Keep only
            # sizeable components so the mouth stays skin-toned.
            if cand.any():
                count, comps, stats, _ = cv2.connectedComponentsWithStats(
                    cand.astype(np.uint8), connectivity=8)
                min_area = max(200, int(0.0008 * cand.size))
                keep = np.zeros(count, dtype=bool)
                for comp in range(1, count):
                    keep[comp] = (
                        int(stats[comp, cv2.CC_STAT_AREA]) >= min_area)
                keep[0] = False
                cand = keep[comps]
            pixels = np.flatnonzero(cand.ravel())
            if pixels.size:
                pal_std = _opencv_lab_to_standard(pal_lab)
                cand_lab = lab_std.reshape(-1, 3)[pixels]
                sat_dist = delta_e_2000(
                    cand_lab[:, None, :],
                    pal_std[saturated_idx][None, :, :])
                best_sat = np.argmin(sat_dist, axis=1)
                best_sat_dist = sat_dist[
                    np.arange(pixels.size), best_sat]
                current = flat_labels[pixels]
                current_dist = delta_e_2000(
                    cand_lab, pal_std[np.clip(current, 0, len(active) - 1)])
                take = best_sat_dist <= current_dist + 14.0
                flat_labels[pixels[take]] = np.asarray(
                    saturated_idx, dtype=np.int32)[best_sat[take]]


    # Resolve only near-ties in genuinely flat regions to the local majority.
    # High-gradient pixels (text, glyph edges, box corners) are never touched.
    # Near-tie = the runner-up marker is within 1 ΔE00 (about one
    # just-noticeable difference) of the winner.
    ambig = (d2_second.reshape(h, w) - d2_all.reshape(h, w)) <= 1.0
    gray = cv2.cvtColor(bgr_arr, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    flat = cv2.magnitude(gx, gy) < 12.0
    ambig &= flat & (label_map >= 0)
    if ambig.any():
        # Shift by +1 so paper (-1) is its own category (0) instead of being
        # clipped onto pen 0, which used to inflate pen 0's vote and turn
        # ambiguous paper-edge pixels into pen-0 strokes.
        shifted = np.clip(label_map + 1, 0, len(active)).astype(np.uint8)
        med = cv2.medianBlur(shifted, 3).astype(np.int32) - 1
        label_map[ambig] = med[ambig]

    # Dominance cleanup: keep 1px text strokes but absorb tiny saturated
    # fringes into their surrounding dominant colour instead of emitting a
    # separate messy marker layer.
    total = max(1, h * w)
    saturated_min = max(12, min(48, int(0.00005 * total)))
    # Photos: components below ~9 mm² at drawing scale are smaller
    # than a few pen-tip widths and read as noise strokes; absorb
    # them into the colour-closest neighbour.  Graphics keep the
    # tiny threshold so text dots and logo details survive.
    photo_min = None
    if is_photo:
        try:
            scale = float(scale_mm_per_px) if scale_mm_per_px else 0.0
        except (TypeError, ValueError):
            scale = 0.0
        if scale > 0:
            photo_min = int(max(48, min(2500, round(9.0 / (scale * scale)))))
        else:
            photo_min = max(48, int(0.0002 * total))
    pal_lab_std = _opencv_lab_to_standard(pal_lab)
    counts = [(int((label_map == i).sum()), i) for i in range(len(active))]
    for _area, idx in sorted(counts, reverse=True):
        if not np.any(label_map == idx):
            continue
        if photo_min is not None:
            _absorb_small_components_by_colour(
                label_map, idx, photo_min, rgb_arr, pal_lab_std)
        else:
            min_area = 4 if idx in neutral_idx else saturated_min
            _absorb_small_components(label_map, idx, min_area)

    order = sorted(range(len(active)), key=lambda i: rgb_luma(pal_rgb[i]), reverse=True)
    return label_map, active, order

# Palette file loading and saving.
def _coerce_enabled(value):
    """Interpret a JSON ``enabled`` value, including string spellings."""
    if isinstance(value, str):
        return value.strip().lower() not in ('', '0', 'false', 'no', 'off')
    return bool(value)


def _coerce_tip_mm(value):
    """Return a finite tip width clamped to the physical range."""
    try:
        tip = float(value)
    except (TypeError, ValueError, OverflowError):
        return 0.8
    if not math.isfinite(tip):
        return 0.8
    return max(0.2, min(5.0, tip))


def load_palette(path):
    """Load user-defined marker palette JSON or return a sensible default.

    Malformed entries (e.g. ``["red"]`` or a non-numeric ``tip_mm``) are
    skipped/repaired with a logged warning instead of crashing.  A saved
    palette is never replaced or overwritten here: a deliberate 3-pen
    palette (Cool Gray/Red/Black) is returned exactly as saved.
    """
    p = Path(path)
    try:
        if not p.exists():
            return _clone_preset('Portrait 10')
        data = json.loads(p.read_text(encoding='utf-8'))
    except (OSError, ValueError, TypeError):
        logger.warning('could not read palette %s; using default preset', p, exc_info=True)
        return _clone_preset('Portrait 10')
    if _looks_like_legacy_three_marker_palette(data):
        logger.info(
            'palette %s enables only Cool Gray/Red/Black; keeping it as saved '
            '(choose a richer preset on the Marker Palette page if unwanted)', p)
    if not isinstance(data, list) or not data:
        logger.warning('palette %s is not a non-empty list; using default preset', p)
        return _clone_preset('Portrait 10')
    out = []
    for item in data:
        if not isinstance(item, dict):
            logger.warning('skipping malformed palette entry %r in %s', item, p)
            continue
        out.append(
            MarkerColor(
                name=str(item.get('name', 'Marker')).strip() or 'Marker',
                hex_color=normalize_hex(item.get('hex_color', '#18181b')),
                enabled=_coerce_enabled(item.get('enabled', True)),
                tip_mm=_coerce_tip_mm(item.get('tip_mm', 0.8)),
            )
        )
    if not out:
        logger.warning('palette %s has no valid entries; using default preset', p)
        return _clone_preset('Portrait 10')
    return out

def save_palette(path, markers):
    """Save user-defined marker palette to JSON (atomically)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps([asdict(m) for m in markers], indent=2)
    # Write to a sibling temp file and rename, so an interruption cannot
    # leave a truncated palette that the next load would discard.
    fd, tmp_name = tempfile.mkstemp(dir=str(p.parent), prefix=p.name + '.', suffix='.tmp')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as handle:
            handle.write(payload)
        os.replace(tmp_name, p)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
