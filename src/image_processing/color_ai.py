"""Lightweight, offline AI-assisted colour analysis for the plotter.

The student edition must work on a plain Python install, so this module picks the
best available *local* backend and always has a deterministic fallback:

1. ``onnx``      - ONNX Runtime plus an optional local model file
   (``CHROMAPLOT_COLOR_AI_MODEL`` or ``config/color-ai.onnx``).  When a vision
   model is present its embedding is clustered; otherwise this backend is
   skipped.
2. ``sklearn``   - ``sklearn.cluster.MiniBatchKMeans`` when scikit-learn is
   installed.
3. ``numpy``     - a small, dependency-free k-means implementation (the default
   on this machine).

The result is a *colour segmentation*, not a nearest-colour lookup: the image is
split into perceptual colour regions before palette matching.  Importance
weighting gives pixels on edges, small features and saturated details more
influence, so eyes, lips, hair strands and fabric folds still receive their own
clusters instead of disappearing into one broad block.

Nothing here touches machine geometry, paper orientation or motion code.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
import os
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)

_LAB_L_SCALE = 100.0 / 255.0

# Downscale used only for clustering.  Palette assignment still happens at the
# full image resolution, so colour boundaries stay sharp.
_CLUSTER_MAX_SIDE = 200
_SAMPLE_LIMIT = 28000

_NEAR_WHITE_L = 88.0
_NEAR_WHITE_C = 12.0

# Semantic tone bands exposed to callers and tests.
TONE_ORDER = ('skin', 'dark', 'mid', 'light', 'chromatic')
TONE_INDEX = {name: index for index, name in enumerate(TONE_ORDER)}


def rgb_to_lab_standard(rgb_arr):
    """Convert an RGB uint8 array to standard CIELAB units (L* 0..100)."""
    arr = np.asarray(rgb_arr, dtype=np.uint8)
    lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB).astype(np.float32)
    return np.stack(
        (lab[..., 0] * _LAB_L_SCALE, lab[..., 1] - 128.0, lab[..., 2] - 128.0),
        axis=-1,
    )


def _lab_to_rgb(lab_std):
    """Convert one standard-CIELAB triple back to an RGB uint8 triple."""
    arr = np.asarray(lab_std, dtype=np.float32).reshape(3)
    opencv = np.array(
        [arr[0] / _LAB_L_SCALE, arr[1] + 128.0, arr[2] + 128.0],
        dtype=np.float32,
    )
    rgb = cv2.cvtColor(
        np.clip(opencv, 0.0, 255.0).astype(np.uint8).reshape(1, 1, 3),
        cv2.COLOR_LAB2RGB,
    )
    return rgb.reshape(3).astype(np.float32)


def _delta_e76(lab_a, lab_b):
    """Perceptual CIE76 distance between two standard-CIELAB colours."""
    diff = np.asarray(lab_a, dtype=np.float32) - np.asarray(lab_b, dtype=np.float32)
    return float(np.sqrt(np.sum(diff * diff)))


def _lab_chroma(lab_std):
    """Chroma magnitude of a standard-CIELAB colour."""
    arr = np.asarray(lab_std, dtype=np.float32)
    return float(np.hypot(arr[..., 1], arr[..., 2]))


def _is_skin_lab(lab_std):
    """Broad but bounded skin gamut in standard CIELAB.

    Skin lies in a warm red/yellow wedge.  Vivid orange/yellow clothing has far
    more chroma, and neutral greys sit on the a/b origin, so both are rejected.
    """
    lab = np.asarray(lab_std, dtype=np.float32)
    lightness = float(lab[..., 0])
    a = float(lab[..., 1])
    b = float(lab[..., 2])
    chroma = float(np.hypot(a, b))
    return (
        16.0 <= lightness <= 94.0
        and 5.0 <= a <= 38.0
        and 8.0 <= b <= 52.0
        and 9.0 <= chroma <= 58.0
        and b >= a - 12.0
    )


@dataclass
class ColorAnalysis:
    """Perceptual colour segmentation of an image."""

    labels: np.ndarray          # (H, W) int32 cluster id per pixel
    centroids_lab: np.ndarray   # (K, 3) standard CIELAB
    centroids_rgb: np.ndarray   # (K, 3) float RGB
    weights: np.ndarray         # (K,) pixel share of each cluster
    kinds: np.ndarray           # (K,) 'skin' | 'dark' | 'mid' | 'light' | 'chromatic'
    background: np.ndarray      # (K,) bool, cluster is backdrop
    _background_mask: np.ndarray  # (H, W) bool, border-connected backdrop
    backend: str

    @property
    def n_clusters(self):
        """Number of colour clusters found."""
        return int(self.centroids_lab.shape[0])

    def background_mask(self):
        """Boolean mask of pixels judged to be the photo backdrop."""
        return self._background_mask

    def tone_labels(self):
        """Return an (H, W) map of semantic tone-band indices.

        Values index :data:`TONE_ORDER` (skin, dark, mid, light, chromatic).
        """
        lookup = np.array(
            [TONE_INDEX.get(str(kind), TONE_INDEX['mid']) for kind in self.kinds],
            dtype=np.int32,
        )
        return lookup[self.labels]


def available_backends():
    """Return the local colour-analysis backends importable right now."""
    backends = ['numpy']
    try:  # pragma: no cover - depends on optional install
        import sklearn  # noqa: F401
        backends.append('sklearn')
    except Exception:
        logger.debug('sklearn backend unavailable', exc_info=True)
    try:  # pragma: no cover - depends on optional install
        import onnxruntime  # noqa: F401
        if _onnx_model_path() is not None:
            backends.append('onnx')
    except Exception:
        logger.debug('onnx backend unavailable', exc_info=True)
    return backends


def _onnx_model_path():
    """Locate an optional local ONNX colour/vision model."""
    env = os.environ.get('CHROMAPLOT_COLOR_AI_MODEL', '').strip()
    candidates = []
    if env:
        candidates.append(Path(env))
    candidates.append(Path(__file__).resolve().parents[2] / 'config' / 'color-ai.onnx')
    for path in candidates:
        try:
            if path.is_file() and path.stat().st_size > 0:
                return path
        except OSError:
            logger.warning('could not stat ONNX model candidate %s', path, exc_info=True)
            continue
    return None


def _pairwise_sq(a, b):
    """Return the squared Euclidean distance matrix between two point sets."""
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    a2 = np.einsum('ij,ij->i', a, a)
    b2 = np.einsum('ij,ij->i', b, b)
    out = a2[:, None] + b2[None, :] - 2.0 * (a @ b.T)
    np.maximum(out, 0.0, out=out)
    return out


def _kmeans_plus_plus(samples, weights, k, rng):
    """Weighted k-means++ seeding that favours detailed pixels."""
    count = len(samples)
    first = int(np.argmax(weights)) if weights.size else int(rng.integers(count))
    centers = [samples[first]]
    closest = np.sum((samples - samples[first]) ** 2, axis=1)
    for _ in range(1, k):
        probability = weights * closest
        total = float(probability.sum())
        if not np.isfinite(total) or total <= 0.0:
            index = int(rng.integers(count))
        else:
            index = int(rng.choice(count, p=probability / total))
        centers.append(samples[index])
        closest = np.minimum(
            closest, np.sum((samples - samples[index]) ** 2, axis=1),
        )
    return np.stack(centers).astype(np.float32)


def _kmeans(samples, weights, k, seed=0, iterations=26, tol=1e-4):
    """Small deterministic weighted k-means (Lloyd) on a colour sample."""
    samples = np.asarray(samples, dtype=np.float32)
    weights = np.asarray(weights, dtype=np.float32)
    count = len(samples)
    k = max(1, min(int(k), count))
    rng = np.random.default_rng(seed)
    centers = _kmeans_plus_plus(samples, weights, k, rng)
    for _ in range(iterations):
        distances = _pairwise_sq(samples, centers)
        assignment = np.argmin(distances, axis=1)
        updated = centers.copy()
        for cluster in range(k):
            member = assignment == cluster
            if not member.any():
                # Re-seed an empty cluster on the worst-represented pixel.
                far = int(np.argmax(np.min(distances, axis=1)))
                updated[cluster] = samples[far]
                continue
            member_weights = weights[member]
            if member_weights.sum() > 0.0:
                updated[cluster] = np.average(
                    samples[member], axis=0, weights=member_weights,
                )
            else:
                updated[cluster] = samples[member].mean(axis=0)
        shift = float(np.sum((updated - centers) ** 2))
        centers = updated
        if shift <= tol * k:
            break
    distances = _pairwise_sq(samples, centers)
    assignment = np.argmin(distances, axis=1)
    return centers, assignment


def _kmeans_sklearn(samples, weights, k, seed):  # pragma: no cover - optional
    """Use scikit-learn's MiniBatchKMeans when it is installed."""
    from sklearn.cluster import MiniBatchKMeans

    model = MiniBatchKMeans(
        n_clusters=int(k), random_state=int(seed), n_init=4, batch_size=2048,
        max_iter=120, reassignment_ratio=0.02,
    )
    model.fit(samples, sample_weight=weights)
    return (
        np.asarray(model.cluster_centers_, dtype=np.float32),
        np.asarray(model.labels_, dtype=np.int32),
    )


def _onnx_embedding(rgb_arr):  # pragma: no cover - optional local model
    """Return a per-pixel embedding from an optional ONNX vision model.

    The model is expected to accept a single NCHW float32 RGB tensor and emit an
    ``(N, C)`` or ``(N, C, H, W)`` feature map.  Any mismatch raises and the
    caller falls back to color-space clustering, so a missing or incompatible
    model can never break conversion.  Callers pass the already-downscaled
    clustering image, so the embedding is never computed at full resolution
    only to be shrunk afterwards.
    """
    import onnxruntime as ort

    path = _onnx_model_path()
    if path is None:
        raise RuntimeError('no ONNX model')
    session = ort.InferenceSession(str(path), providers=['CPUExecutionProvider'])
    input_meta = session.get_inputs()[0]
    height, width = rgb_arr.shape[:2]
    tensor = np.asarray(rgb_arr, dtype=np.float32) / 255.0
    tensor = np.transpose(tensor, (2, 0, 1))[None, ...]
    output = session.run(None, {input_meta.name: tensor})[0]
    feature = np.asarray(output, dtype=np.float32)
    if feature.ndim == 4:
        # (1, C, Hf, Wf) -> (Hf, Wf, C), resized to the input size.
        feature = np.transpose(feature[0], (1, 2, 0))
    elif feature.ndim == 3:
        # (C, Hf, Wf) feature map without a batch axis.
        feature = np.transpose(feature, (1, 2, 0))
    elif feature.ndim == 2:
        if feature.shape[0] != height * width:
            raise ValueError(
                f'ONNX embedding has {feature.shape[0]} rows, '
                f'expected {height * width}')
        return feature
    else:
        raise ValueError(f'unsupported ONNX embedding shape {feature.shape}')
    if feature.shape[:2] != (height, width):
        feature = cv2.resize(
            feature, (width, height), interpolation=cv2.INTER_LINEAR,
        )
        if feature.ndim == 2:  # single-channel resize drops the axis
            feature = feature[:, :, None]
    return feature.reshape(height * width, -1)


def _detail_weights(small_rgb):
    """Importance weights that emphasise edges, chroma and small features."""
    gray = cv2.cvtColor(small_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gradient = cv2.magnitude(gx, gy)
    lab = rgb_to_lab_standard(small_rgb)
    chroma = np.hypot(lab[..., 1], lab[..., 2])
    weights = (
        1.0
        + 4.0 * gradient / (float(gradient.max()) + 1e-6)
        + 0.6 * chroma / (float(chroma.max()) + 1e-6)
    )
    return weights.astype(np.float32), gradient


def _cluster_kind(centroid_lab):
    """Classify a cluster centroid into a perceptual tone band."""
    lightness = float(centroid_lab[0])
    chroma = _lab_chroma(centroid_lab)
    if _is_skin_lab(centroid_lab):
        return 'skin'
    if lightness < 40.0:
        return 'dark'
    if lightness > 80.0 and chroma < 22.0:
        return 'light'
    if chroma >= 24.0:
        return 'chromatic'
    return 'mid'


def _detect_background(small_labels, centroid_lab, centroid_rgb, gradient, kinds):
    """Find border-connected, light/neutral backdrop clusters.

    Real portrait photos rarely have a pure-white backdrop: studio walls, paper
    and sky are usually light grey or tinted.  We therefore treat light,
    low-chroma border regions near the dominant *lightest* border tone as
    background.  Dark hair, dark clothing and deep shadows are deliberately
    never removed, because those are exactly the features the portrait needs.
    Only border-connected pixels are removed, so a subject that merely touches
    an edge is kept.
    """
    h, w = small_labels.shape
    cluster_count = len(centroid_lab)
    ring = max(1, min(h, w) // 64)
    border = np.concatenate([
        small_labels[:ring].ravel(), small_labels[-ring:].ravel(),
        small_labels[:, :ring].ravel(), small_labels[:, -ring:].ravel(),
    ])
    values, counts = np.unique(border, return_counts=True)
    is_background = np.zeros(cluster_count, dtype=bool)
    if values.size == 0:
        return is_background, np.zeros((h, w), dtype=bool)

    border_total = max(1, border.size)
    major = [
        int(value) for value, count in zip(values, counts)
        if count >= 0.03 * border_total
    ]
    if not major:
        major = [int(values[int(np.argmax(counts))])]
    # The lightest major border tone anchors the backdrop model.  Using the
    # lightest (rather than the most frequent) keeps detection stable when a
    # dark foreground/ground strip also touches the frame.
    ref_index = max(
        major,
        key=lambda v: float(centroid_lab[v, 0]) - 0.4 * _lab_chroma(centroid_lab[v]),
    )

    for value, count in zip(values, counts):
        value = int(value)
        if kinds[value] == 'skin':
            continue
        share = count / border_total
        lightness = float(centroid_lab[value, 0])
        chroma = _lab_chroma(centroid_lab[value])
        near_white = lightness >= _NEAR_WHITE_L and chroma <= _NEAR_WHITE_C
        if near_white:
            is_background[value] = True
            continue
        distance = _delta_e76(centroid_lab[value], centroid_lab[ref_index])
        if (
            share >= 0.05
            and lightness >= 50.0
            and chroma <= 30.0
            and distance <= 26.0
        ):
            is_background[value] = True

    if not is_background.any():
        return is_background, np.zeros((h, w), dtype=bool)

    candidate = is_background[small_labels].astype(np.uint8)
    total, components, stats, _ = cv2.connectedComponentsWithStats(
        candidate, connectivity=8,
    )
    # Top/side edges only: a light component touching only the bottom edge
    # is foreground (white shirt cropped by the frame), not backdrop.
    border_components = set()
    for edge in (
        components[:ring].ravel(),
        components[:, :ring].ravel(), components[:, -ring:].ravel(),
    ):
        border_components.update(int(v) for v in np.unique(edge) if v != 0)
    mask = np.zeros((h, w), dtype=bool)
    for component in border_components:
        if int(stats[component, cv2.CC_STAT_AREA]) < 0.01 * h * w:
            continue
        area = components == component
        # Reject textured regions: real backdrops are usually smooth or blurred.
        if float(gradient[area].mean()) > 60.0:
            continue
        mask |= area
    return is_background, mask


def _assign_full_resolution(full_lab, centroids, chunk=120000):
    """Assign every full-resolution pixel to its nearest cluster centroid."""
    flat = np.asarray(full_lab, dtype=np.float32).reshape(-1, 3)
    labels = np.empty(len(flat), dtype=np.int32)
    centroid_sq = np.einsum('ij,ij->i', centroids, centroids)
    for start in range(0, len(flat), chunk):
        block = flat[start:start + chunk]
        block_sq = np.einsum('ij,ij->i', block, block)[:, None]
        distances = block_sq + centroid_sq[None, :] - 2.0 * (block @ centroids.T)
        labels[start:start + len(block)] = np.argmin(distances, axis=1)
    return labels.reshape(np.asarray(full_lab).shape[:2])


def _assign_rgb_full_resolution(rgb, centroids, chunk_rows=256):
    """Assign full-resolution RGB pixels to centroids, converting per chunk.

    Avoids materialising a full-resolution float32 LAB copy of the image.
    """
    height, width = rgb.shape[:2]
    labels = np.empty((height, width), dtype=np.int32)
    for y0 in range(0, height, chunk_rows):
        block_lab = rgb_to_lab_standard(rgb[y0:y0 + chunk_rows])
        labels[y0:y0 + chunk_rows] = _assign_full_resolution(block_lab, centroids)
    return labels


def analyze_colors(rgb_arr, n_clusters=28, seed=0):
    """Segment an RGB image into perceptual colour clusters.

    Uses the best available local backend (ONNX embedding, scikit-learn
    MiniBatchKMeans, or the built-in NumPy k-means) and returns a
    :class:`ColorAnalysis`.  This function never raises for missing optional
    packages; it simply selects the next backend.
    """
    rgb = np.ascontiguousarray(np.asarray(rgb_arr, dtype=np.uint8))
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError('analyze_colors expects an H x W x 3 RGB image')
    height, width = rgb.shape[:2]
    if height < 2 or width < 2:
        raise ValueError('image is too small for colour analysis')

    scale = min(1.0, _CLUSTER_MAX_SIDE / float(max(height, width)))
    if scale < 1.0:
        small = cv2.resize(
            rgb, (max(2, int(round(width * scale))), max(2, int(round(height * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        small = rgb

    small_lab = rgb_to_lab_standard(small).reshape(-1, 3)
    weights_small, gradient_small = _detail_weights(small)
    weights_flat = weights_small.reshape(-1)

    # Weighted subsample: keep the sample small enough for fast CPU inference
    # while guaranteeing high-detail pixels are represented.
    if len(small_lab) > _SAMPLE_LIMIT:
        rng = np.random.default_rng(seed)
        probability = weights_flat / float(weights_flat.sum())
        chosen = rng.choice(len(small_lab), size=_SAMPLE_LIMIT, replace=False, p=probability)
        sample = small_lab[chosen]
        sample_weights = weights_flat[chosen]
    else:
        sample = small_lab
        sample_weights = weights_flat

    try:
        n_clusters = float(n_clusters)
    except (TypeError, ValueError, OverflowError):
        n_clusters = 28.0
    if not math.isfinite(n_clusters):
        n_clusters = 28.0
    # Cap before int(): a huge finite value must not become thousands of
    # clusters (quadratic pairwise distances / effective hang).
    n_clusters = max(2.0, min(64.0, n_clusters))
    k = max(2, min(int(n_clusters), len(sample)))
    backend = 'numpy'
    centroids = None
    small_assignment = None

    # Optional ONNX vision model: cluster the learned embedding when present.
    if _onnx_model_path() is not None:  # pragma: no cover - optional weights
        try:
            # Embed only the downscaled clustering image; computing the
            # embedding at full resolution and shrinking it afterwards
            # wasted the dominant cost/memory of this backend.
            small_embedding = _onnx_embedding(small)
            sample_index = (
                chosen if len(small_lab) > _SAMPLE_LIMIT
                else np.arange(len(small_lab))
            )
            centers, _ = _kmeans(
                small_embedding[sample_index], sample_weights, k, seed,
            )
            distances = _pairwise_sq(small_embedding, centers)
            small_assignment = np.argmin(distances, axis=1)
            centroids = centers
            backend = 'onnx'
        except Exception:
            logger.warning('ONNX colour backend failed; falling back to clustering',
                           exc_info=True)
            centroids = None

    if centroids is None:
        try:  # pragma: no cover - optional install
            import sklearn  # noqa: F401
            centers, assignment = _kmeans_sklearn(sample, sample_weights, k, seed)
            distances = _pairwise_sq(small_lab, centers)
            small_assignment = np.argmin(distances, axis=1)
            centroids = centers
            backend = 'sklearn'
        except ImportError:
            logger.debug('sklearn unavailable; using numpy k-means', exc_info=True)
            centroids, _ = _kmeans(sample, sample_weights, k, seed)
            distances = _pairwise_sq(small_lab, centroids)
            small_assignment = np.argmin(distances, axis=1)
            backend = 'numpy'
        except Exception:
            logger.warning('sklearn colour backend failed; using numpy k-means',
                           exc_info=True)
            centroids, _ = _kmeans(sample, sample_weights, k, seed)
            distances = _pairwise_sq(small_lab, centroids)
            small_assignment = np.argmin(distances, axis=1)
            backend = 'numpy'

    # Re-derive centroids in CIELAB colour space when the backend clustered an
    # embedding, so palette matching still has meaningful colours.
    if backend == 'onnx':  # pragma: no cover - optional weights
        colours = np.zeros((k, 3), dtype=np.float32)
        for cluster in range(k):
            member = small_assignment == cluster
            if member.any():
                colours[cluster] = np.average(
                    small_lab[member], axis=0, weights=weights_flat[member],
                )
        centroids_lab = colours
    else:
        centroids_lab = np.asarray(centroids, dtype=np.float32)

    counts = np.bincount(small_assignment, minlength=k).astype(np.float32)
    shares = counts / max(1.0, counts.sum())
    # Order clusters by descending pixel share so palette mapping and tests can
    # reason about dominant regions first.
    order = np.argsort(-shares, kind='stable')
    remap = np.empty(k, dtype=np.int32)
    remap[order] = np.arange(k, dtype=np.int32)
    centroids_lab = centroids_lab[order]
    shares = shares[order]
    small_assignment = remap[small_assignment]

    centroids_rgb = np.stack([_lab_to_rgb(c) for c in centroids_lab])
    kinds = np.array([_cluster_kind(c) for c in centroids_lab], dtype=object)

    is_background, small_background_mask = _detect_background(
        small_assignment.reshape(small.shape[:2]),
        centroids_lab, centroids_rgb, gradient_small.reshape(small.shape[:2]), kinds,
    )
    background_mask = cv2.resize(
        small_background_mask.astype(np.uint8), (width, height),
        interpolation=cv2.INTER_NEAREST,
    ).astype(bool)

    labels = _assign_rgb_full_resolution(rgb, centroids_lab)

    return ColorAnalysis(
        labels=labels,
        centroids_lab=centroids_lab,
        centroids_rgb=centroids_rgb,
        weights=shares.astype(np.float32),
        kinds=kinds,
        background=is_background,
        _background_mask=background_mask,
        backend=backend,
    )
