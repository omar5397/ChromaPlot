"""Convert a raster image into color layers for the student plotter."""

import logging

import cv2
import numpy as np
from PIL import Image, ImageDraw

from image_processing.palette import (
    _looks_like_photo,
    hex_to_rgb,
    map_image_to_palette,
    rgb_luma,
)
from motion_planning.plan import Layer
from .vectorize_common import (
    _clamp_float,
    _clamp_int,
    flip_image_y,
    rotate_image,
    artwork,
)
from .vectorize_masks import (
    _clean_mask,
    _fill_step_mm,
    _hatch_paths,
    _is_background_mask,
    _mask_to_contours,
    _remove_border_background_components,
    _semantic_region_paths,
    _simplify_and_filter_paths,
    _solid_raster_paths,
    _sort_paths,
    _tip_for_layer,
)

logger = logging.getLogger(__name__)

# Drawing height cap, matching the 1000 mm width cap in convert().  A very
# tall/narrow image at the requested width would otherwise produce an
# extent thousands of mm tall that no paper/plan can honour.
MAX_DRAW_HEIGHT_MM = 1000.0

_face_warning_shown = False


def _marker_words(name):
    return {w for w in ''.join(c.lower() if c.isalpha() else ' ' for c in str(name)).split() if w}


def _is_skin_marker(marker):
    words = _marker_words(marker.name)
    return bool(words & {'skin', 'beige', 'cream', 'brown', 'peach', 'warm', 'tan'})


def _is_dark_detail_marker(marker):
    words = _marker_words(marker.name)
    return bool(words & {'black', 'charcoal'})


def _detect_face_rect(gray):
    global _face_warning_shown
    try:
        cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        if cascade.empty():
            if not _face_warning_shown:
                logger.warning('Haar face cascade failed to load; skipping face detection')
                _face_warning_shown = True
            return None
        faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
    except Exception as exc:
        if not _face_warning_shown:
            logger.warning('face detection failed; continuing without it: %s', exc)
            _face_warning_shown = True
        faces = ()
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda r: r[2] * r[3])
    pad_x = int(round(w * 0.18))
    pad_y = int(round(h * 0.20))
    x0 = max(0, x - pad_x)
    y0 = max(0, y - pad_y)
    x1 = min(gray.shape[1], x + w + pad_x)
    y1 = min(gray.shape[0], y + h + pad_y)
    return x0, y0, x1, y1


def _face_feature_mask(gray, face_rect):
    if face_rect is None:
        return np.zeros_like(gray, dtype=np.uint8)
    x0, y0, x1, y1 = face_rect
    roi = gray[y0:y1, x0:x1]
    if roi.size == 0:
        return np.zeros_like(gray, dtype=np.uint8)
    # Gentle thresholds and no dilation: the old recipe (Canny 28/85
    # dilated 2x2, injected into the black layer with skin carved
    # out around it) turned shadowed eyes into solid black boxes.
    smooth = cv2.bilateralFilter(roi, 5, 25, 25)
    edges = cv2.Canny(smooth, 45, 120)
    count, labels, stats, _ = cv2.connectedComponentsWithStats((edges > 0).astype(np.uint8), connectivity=8)
    keep = np.zeros_like(edges, dtype=np.uint8)
    roi_area = max(1, roi.shape[0] * roi.shape[1])
    for comp in range(1, count):
        area = int(stats[comp, cv2.CC_STAT_AREA])
        if 8 <= area <= max(160, roi_area // 64):
            keep[labels == comp] = 255
    mask = np.zeros_like(gray, dtype=np.uint8)
    mask[y0:y1, x0:x1] = keep
    return mask


def convert(
    file,
    markers,
    width=140.0,
    angle=0.0,
    background=True,
    fill_regions=True,
    detail=1200,
    flip_y=False,
):
    """Create one drawing layer for each enabled physical marker color."""
    width = _clamp_float(width, 10.0, 1000.0, 140.0)
    detail = _clamp_int(detail, 128, 2400, 1200)
    angle = _clamp_float(angle, -360.0, 360.0, 0.0)
    active_markers = [marker for marker in (markers or []) if marker.enabled]
    if not active_markers:
        raise ValueError('Enable at least one marker on the Marker Palette page.')

    source = artwork(file, detail=detail)
    if flip_y:
        source = flip_image_y(source)
    image = rotate_image(source, angle)
    image_width, image_height = image.size
    scale = width / max(1, image_width)
    height_mm = float(image_height * scale)
    if height_mm > MAX_DRAW_HEIGHT_MM:
        max_width = MAX_DRAW_HEIGHT_MM * max(1, image_width) / max(1, image_height)
        raise ValueError(
            f'Image is too tall for a {width:.0f} mm wide drawing '
            f'(height would be {height_mm:.0f} mm, limit {MAX_DRAW_HEIGHT_MM:.0f} mm). '
            f'Reduce the drawing width to at most {max_width:.0f} mm, rotate, or crop the image.'
        )
    extent = (float(width), height_mm)

    rgb = np.asarray(image, dtype=np.uint8)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    tip_values = sorted(
        float(m.tip_mm) for m in active_markers
        if getattr(m, 'tip_mm', None))
    median_tip = tip_values[len(tip_values) // 2] if tip_values else 0.8
    labels, active_markers, draw_order = map_image_to_palette(
        bgr, active_markers, skip_white=bool(background),
        scale_mm_per_px=scale, tip_mm=median_tip,
    )

    # Photo portraits: solid-filling every skin tone turns shadowed
    # eye sockets and beard into hard dark blobs and splits the face
    # at the Light/Medium boundary.  Instead the lightest skin tone
    # present fills the whole skin union as a base, and darker skin
    # tones hatch over it with density by darkness — a gradient the
    # eye reads as shading.  Feature lines come from the edge library
    # (below), not from carving skin out around a Canny mask, which
    # is what left the strange white outlines around features.
    is_photo = _looks_like_photo(bgr)
    skin_present = [
        i for i in draw_order
        if _is_skin_marker(active_markers[i])
        and int(np.count_nonzero(labels == i)) >= 6
    ]
    skin_present.sort(
        key=lambda i: rgb_luma(hex_to_rgb(active_markers[i].hex_color)),
        reverse=True)
    hatch_skin = {}
    if is_photo and fill_regions and len(skin_present) >= 2:
        # rank 1 (second-lightest): sparse diagonal; darker: crossed.
        styles = [(3.2, (45.0,)), (2.6, (45.0, -45.0)),
                  (2.4, (45.0, -45.0)), (2.2, (45.0, -45.0, 0.0))]
        for rank, idx in enumerate(skin_present[1:]):
            hatch_skin[idx] = styles[min(rank, len(styles) - 1)]
    skin_base_index = skin_present[0] if hatch_skin else None
    # Neutral clothing stays solid: charcoal hatch over a black base
    # is invisible (dark on dark) and only wastes ink/strokes.
    hatch_neutral = {}
    neutral_base_index = None

    layers = []
    for marker_index in draw_order:
        marker = active_markers[marker_index]
        raw_mask = (labels == marker_index).astype(np.uint8) * 255
        if marker_index == skin_base_index:
            # Base tone under every darker skin hatch.
            for idx in hatch_skin:
                raw_mask[labels == idx] = 255
        if marker_index == neutral_base_index:
            for idx in hatch_neutral:
                raw_mask[labels == idx] = 255
        mask = _clean_mask(raw_mask, min_px=4)
        # With background removal enabled, suppress substantial light/medium
        # backdrop components attached to the top or side crop edges.
        # Dark clothing and bottom-only foreground (shirt/tie) stay drawable.
        marker_luma = rgb_luma(hex_to_rgb(marker.hex_color))
        if background and marker_luma >= 60.0:
            mask = _remove_border_background_components(mask)
        # The full-page background heuristic must respect the user's
        # background toggle: with removal off, a colour layer covering most
        # of the frame (e.g. blue sky touching every edge) is drawn.
        if int(np.count_nonzero(mask)) < 6 or (background and _is_background_mask(mask)):
            continue

        tip_width = _tip_for_layer(
            active_markers, marker.hex_color, marker.name, marker.tip_mm,
        )
        fill_spacing = _fill_step_mm(tip_width)
        direct_fill = marker_index in (skin_base_index, neutral_base_index) or (
            is_photo and fill_regions
            and marker_index not in hatch_skin
            and int(np.count_nonzero(mask)) > 0.03 * mask.size)
        if direct_fill:
            # Fill the exact label mask: the semantic wide-region
            # dilation rectangularised the skin base into slabs
            # behind the head/shoulders, and its per-component
            # contours fragment large photo regions into hundreds
            # of strokes.  The serpentine fill defines the edge.
            paths = []
            if fill_regions:
                paths.extend(_solid_raster_paths(
                    mask, scale, image_height,
                    max(fill_spacing, 0.95 * tip_width),
                    minimum_mm=0.25, tip_mm=tip_width))
            else:
                paths = _mask_to_contours(
                    mask, scale, image_height,
                    minimum_mm=0.25, simplify_mm=0.18,
                    preserve_corners=True)
            hatch_style = None
        else:
            hatch_style = hatch_skin.get(marker_index) or hatch_neutral.get(
                marker_index)
        if direct_fill:
            pass  # paths already built above
        elif hatch_style:
            spacing_mm, angles = hatch_style
            spacing_mm = max(spacing_mm, 2.2 * tip_width)
            # No contour outline: the hatch itself defines the tone
            # region, and outlines around every fragment were most of
            # the stroke count and the harsh posterised look.  Clean
            # the mask first so hatch runs are long, not stipple.
            hatch_mask = cv2.morphologyEx(
                (mask > 0).astype(np.uint8), cv2.MORPH_CLOSE,
                np.ones((5, 5), np.uint8))
            hatch_mask = cv2.morphologyEx(
                hatch_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            paths = []
            for angle in angles:
                paths.extend(_hatch_paths(
                    hatch_mask * 255, scale, image_height, spacing_mm,
                    angle_deg=angle, minimum_mm=2.2))
        else:
            paths = _semantic_region_paths(
                mask,
                scale,
                image_height,
                minimum_mm=0.25,
                simplify_mm=0.18,
                fill_regions=bool(fill_regions),
                step_mm=fill_spacing,
                tip_mm=tip_width,
            )
        # Remove sub-tip raster fragments and simplify near-collinear points
        # before motion planning, while preserving visible fine details.
        paths = _simplify_and_filter_paths(paths, tip_mm=tip_width)
        if paths:
            layers.append(Layer(
                name=marker.name,
                color=marker.hex_color,
                paths=_sort_paths(paths),
                tip_mm=tip_width,
            ))

    # Thin black feature lines over photo colours (eyes, brows, nose,
    # mouth, beard line, collar/tie edges) from the edge library at
    # conservative sensitivity, restricted to the drawn subject so
    # backdrop contours do not come back.
    if is_photo and layers:
        try:
            from image_processing.edges import EdgeOptions, convert_edges
            edge_result = convert_edges(
                image, active_markers,
                EdgeOptions(width_mm=float(width), sensitivity=36.0,
                            shading=False))
            # Features live on skin / shirt / tie, not inside the
            # already-dark suit or on the backdrop.
            feature_zone_labels = [
                i for i, m in enumerate(active_markers)
                if _is_skin_marker(m)
                or _marker_words(m) & {'red', 'orange', 'gray', 'grey'}]
            subject = cv2.dilate(
                np.isin(labels, feature_zone_labels).astype(np.uint8),
                np.ones((9, 9), np.uint8)) > 0
            feature_paths = []
            for layer in edge_result.layers:
                for path in layer.paths:
                    if len(path) < 2:
                        continue
                    inside = 0
                    for x_mm, y_mm in path:
                        px = int(round(x_mm / scale))
                        py = int(round(image_height - 1 - y_mm / scale))
                        if (0 <= py < image_height
                                and 0 <= px < image_width
                                and subject[py, px]):
                            inside += 1
                    if inside >= 0.5 * len(path):
                        feature_paths.append(path)
            if feature_paths:
                dark_layers = [
                    layer for layer in layers
                    if _is_dark_detail_marker(
                        next(m for m in active_markers
                             if m.name == layer.name))]
                if dark_layers:
                    target = dark_layers[0]
                    target.paths = _sort_paths(
                        list(target.paths) + feature_paths)
                else:
                    pen = min(
                        active_markers,
                        key=lambda m: rgb_luma(hex_to_rgb(m.hex_color)))
                    layers.append(Layer(
                        name=pen.name, color=pen.hex_color,
                        paths=_sort_paths(feature_paths),
                        tip_mm=float(pen.tip_mm or 0.6)))
        except Exception:
            logger.warning(
                'photo feature-line overlay failed; continuing without it',
                exc_info=True)

    if not layers:
        raise ValueError('No drawable color areas were found. Try another image or enable more markers.')
    return image, layers, extent


def render_preview_image(layers, extent, max_px=720, bg='#ffffff'):
    """Render marker layers faithfully: true pen colours, true tip width.

    Every path is drawn at ``tip_mm`` scaled to pixels (no arbitrary
    width cap), with round caps like a real felt tip, and single-point
    dot paths are drawn as dots instead of being skipped.  Rendering
    is supersampled 3x so thin strokes keep their colour instead of
    being washed out by the downscale.
    """
    width_mm = _clamp_float(extent[0], 1.0, 10000.0, 140.0)
    height_mm = _clamp_float(extent[1], 1.0, 10000.0, 140.0)
    max_px = _clamp_int(max_px, 80, 4000, 720)
    ratio = height_mm / width_mm
    if width_mm >= height_mm:
        out_width = max(80, int(max_px))
        out_height = max(80, int(round(out_width * ratio)))
    else:
        out_height = max(80, int(max_px))
        out_width = max(80, int(round(out_height / ratio)))

    scale_factor = 3
    canvas_width = out_width * scale_factor
    canvas_height = out_height * scale_factor
    padding = 24
    draw_width = max(10, canvas_width - 2 * padding)
    draw_height = max(10, canvas_height - 2 * padding)
    scale = min(draw_width / width_mm, draw_height / height_mm)
    offset_x = (canvas_width - width_mm * scale) * 0.5
    offset_y = (canvas_height - height_mm * scale) * 0.5

    canvas = Image.new('RGB', (canvas_width, canvas_height), bg)
    draw = ImageDraw.Draw(canvas)
    for layer in layers:
        if not layer.enabled:
            continue
        pen_width = max(1, int(round(float(layer.tip_mm or 0.8) * scale)))
        radius = pen_width / 2.0
        for path in layer.paths:
            if not path:
                continue
            points = [
                (offset_x + x * scale, offset_y + (height_mm - y) * scale)
                for x, y in path
            ]
            if len(points) == 1 or all(pt == points[0] for pt in points):
                cx, cy = points[0]
                draw.ellipse(
                    [cx - radius, cy - radius, cx + radius, cy + radius],
                    fill=layer.color)
                continue
            draw.line(points, fill=layer.color, width=pen_width, joint='curve')
            # Round caps: a felt tip leaves a round end, PIL lines do not.
            for cx, cy in (points[0], points[-1]):
                draw.ellipse(
                    [cx - radius, cy - radius, cx + radius, cy + radius],
                    fill=layer.color)

    return canvas.resize((out_width, out_height), Image.Resampling.LANCZOS)
