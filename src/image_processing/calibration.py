"""Measured ink calibration: plot a swatch sheet, photograph it, read it back.

The palette hex values shipped with the app are nominal screen colours.
The biggest real-world colour error is usually that the actual ink on
the actual paper is not that colour.  This module closes the loop:

1. :func:`save_calibration_sheet` writes G-code that draws a grid of
   filled squares (one per enabled marker, plus a blank paper cell)
   with four dark fiducial squares in the corners.
2. The user plots it, then photographs the sheet flat, evenly lit,
   without shadow or glare, filling most of the frame on a plain
   light background.
3. :func:`analyze_calibration_photo` locates the fiducials (tolerating
   modest shift/tilt/perspective), samples the centre of every square,
   corrects illumination using the blank paper areas (a per-channel
   plane fitted over margins/gaps/paper cell, so a lighting gradient
   across the sheet is largely removed), and reports the measured hex
   per marker with its CIEDE2000 distance from the nominal value.

Limits, honestly: this is a camera measurement, not a spectro-
photometer.  Auto white-balance/exposure in the phone, glossy paper,
shadows, and strongly coloured lighting all bias the result; the
paper-plane correction removes smooth gradients but cannot undo
clipped (255) channels.  Expect a large improvement over nominal
values, not laboratory accuracy.  Re-shoot under the same light you
will judge drawings by, and keep the backup the UI makes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from image_processing.color_metrics import delta_e_2000, rgb_to_hex, rgb_to_lab
from image_processing.palette import MarkerColor, hex_to_rgb, normalize_hex
from motion_planning.plan import Layer


@dataclass
class CalibrationCell:
    """One square on the calibration sheet (mm, origin bottom-left)."""

    name: str
    nominal_hex: str
    col: int
    row: int  # 0 = top row
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def center(self):
        return ((self.x0 + self.x1) / 2.0, (self.y0 + self.y1) / 2.0)


@dataclass
class CalibrationSheet:
    """Geometry of a calibration sheet for a specific marker list."""

    markers: list  # enabled MarkerColor snapshot, in cell order
    cells: list  # CalibrationCell, paper cell first
    width_mm: float
    height_mm: float
    square_mm: float = 14.0
    gap_mm: float = 5.0
    margin_mm: float = 12.0
    cols: int = 5
    rows: int = 4
    fiducial_mm: float = 4.0

    @property
    def fiducial_centers(self):
        """Fiducial centres in sheet mm, order TL, TR, BL, BR (y up)."""
        m = self.margin_mm / 2.0
        return [
            (m, self.height_mm - m),
            (self.width_mm - m, self.height_mm - m),
            (m, m),
            (self.width_mm - m, m),
        ]

    def to_dict(self):
        return {
            'width_mm': self.width_mm,
            'height_mm': self.height_mm,
            'square_mm': self.square_mm,
            'gap_mm': self.gap_mm,
            'margin_mm': self.margin_mm,
            'cols': self.cols,
            'rows': self.rows,
            'markers': [
                {'name': m.name, 'hex_color': m.hex_color,
                 'tip_mm': m.tip_mm}
                for m in self.markers
            ],
            'cells': [
                {'name': c.name, 'nominal_hex': c.nominal_hex,
                 'col': c.col, 'row': c.row,
                 'center_mm': list(c.center),
                 'bounds_mm': [c.x0, c.y0, c.x1, c.y1]}
                for c in self.cells
            ],
        }


@dataclass
class CalibrationEntry:
    name: str
    nominal_hex: str
    measured_hex: str
    delta_e_2000: float
    sample_rgb: tuple = ()
    paper_rgb: tuple = ()


@dataclass
class CalibrationResult:
    entries: list = field(default_factory=list)
    sheet: object = None
    paper_rgb: tuple = ()
    warnings: list = field(default_factory=list)

    def summary_lines(self):
        return [
            f'{e.name}: {e.nominal_hex} -> {e.measured_hex} '
            f'(ΔE00 {e.delta_e_2000:.1f})'
            for e in self.entries
        ]


def build_calibration_sheet(markers, square_mm=14.0, gap_mm=5.0,
                            margin_mm=12.0, cols=None):
    """Sheet geometry for the enabled markers (paper cell first)."""
    active = [m for m in (markers or []) if getattr(m, 'enabled', True)]
    if not active:
        raise ValueError('Enable at least one marker for calibration.')
    square_mm = float(square_mm)
    gap_mm = float(gap_mm)
    margin_mm = float(margin_mm)
    if not (6.0 <= square_mm <= 40.0 and 2.0 <= gap_mm <= 20.0
            and 8.0 <= margin_mm <= 40.0):
        raise ValueError('Calibration sheet dimensions out of range.')
    total_cells = len(active) + 1  # + blank paper reference
    if cols is None:
        cols = max(1, int(math.ceil(math.sqrt(total_cells))))
    cols = max(1, min(int(cols), total_cells))
    rows = int(math.ceil(total_cells / cols))
    width = 2 * margin_mm + cols * square_mm + (cols - 1) * gap_mm
    height = 2 * margin_mm + rows * square_mm + (rows - 1) * gap_mm

    cells = []
    entries = [('Paper', '#ffffff')] + [
        (m.name, normalize_hex(m.hex_color)) for m in active]
    for index, (name, hex_color) in enumerate(entries):
        col = index % cols
        row = index // cols
        x0 = margin_mm + col * (square_mm + gap_mm)
        y1 = height - margin_mm - row * (square_mm + gap_mm)
        cells.append(CalibrationCell(
            name=name, nominal_hex=hex_color, col=col, row=row,
            x0=x0, y0=y1 - square_mm, x1=x0 + square_mm, y1=y1))
    return CalibrationSheet(
        markers=list(active), cells=cells, width_mm=width,
        height_mm=height, square_mm=square_mm, gap_mm=gap_mm,
        margin_mm=margin_mm, cols=cols, rows=rows)


def _filled_square_paths(x0, y0, x1, y1, tip_mm):
    """Contour + hatch paths filling a square at pen-tip spacing."""
    tip = max(0.2, float(tip_mm or 0.8))
    inset = tip / 2.0
    paths = [[
        (x0 + inset, y0 + inset), (x1 - inset, y0 + inset),
        (x1 - inset, y1 - inset), (x0 + inset, y1 - inset),
        (x0 + inset, y0 + inset),
    ]]
    spacing = tip * 0.65
    y = y0 + inset
    while y <= y1 - inset + 1e-9:
        paths.append([(x0 + inset, y), (x1 - inset, y)])
        y += spacing
    return paths


def _outline_paths(x0, y0, x1, y1, tip_mm):
    inset = max(0.2, float(tip_mm or 0.8)) / 2.0
    return [[
        (x0 + inset, y0 + inset), (x1 - inset, y0 + inset),
        (x1 - inset, y1 - inset), (x0 + inset, y1 - inset),
        (x0 + inset, y0 + inset),
    ]]


def calibration_layers(sheet):
    """One layer per marker; darkest also draws fiducials/paper outline."""
    darkest = min(
        sheet.markers,
        key=lambda m: sum(hex_to_rgb(m.hex_color)))
    layers = []
    cell_by_name = {c.name: c for c in sheet.cells}
    for marker in sheet.markers:
        cell = cell_by_name[marker.name]
        paths = _filled_square_paths(
            cell.x0, cell.y0, cell.x1, cell.y1, marker.tip_mm)
        if marker is darkest:
            paper = sheet.cells[0]
            paths += _outline_paths(
                paper.x0, paper.y0, paper.x1, paper.y1, marker.tip_mm)
            half = sheet.fiducial_mm / 2.0
            for cx, cy in sheet.fiducial_centers:
                paths += _filled_square_paths(
                    cx - half, cy - half, cx + half, cy + half,
                    marker.tip_mm)
        layer = Layer(name=marker.name, color=marker.hex_color,
                      paths=paths, tip_mm=float(marker.tip_mm or 0.8))
        layer.exact = True
        layers.append(layer)
    return layers


def calibration_sheet_gcode(markers, profile=None, **sheet_kwargs):
    """Return (sheet, gcode_lines) ready to plot, pen swaps marked."""
    from image_processing.exact_gcode import layers_to_exact_gcode

    sheet = build_calibration_sheet(markers, **sheet_kwargs)
    layers = calibration_layers(sheet)
    lines = layers_to_exact_gcode(
        layers, profile=profile,
        extent=(sheet.width_mm, sheet.height_mm))
    header = [
        '; ChromaPlot ink calibration sheet',
        f'; Sheet {sheet.width_mm:.1f} x {sheet.height_mm:.1f} mm, '
        f'{sheet.square_mm:g} mm squares, paper cell first (top-left)',
        '; Plot it, then photograph flat, evenly lit, no shadow/glare,',
        '; sheet filling most of the frame on a plain light background.',
    ]
    for cell in sheet.cells:
        cx, cy = cell.center
        header.append(
            f'; Cell {cell.name} ({cell.nominal_hex}) '
            f'centre X{cx:.1f} Y{cy:.1f} mm')
    return sheet, header + lines


def save_calibration_sheet(path, markers, profile=None, **sheet_kwargs):
    """Write calibration G-code plus a JSON sidecar describing the grid."""
    sheet, lines = calibration_sheet_gcode(markers, profile, **sheet_kwargs)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text('\n'.join(lines) + '\n', encoding='ascii',
                      errors='replace')
    sidecar = target.with_suffix(target.suffix + '.json')
    sidecar.write_text(json.dumps(sheet.to_dict(), indent=2),
                       encoding='utf-8')
    return sheet, target, sidecar


def render_calibration_sheet_image(sheet, colors=None, px_per_mm=6.0):
    """Render the sheet as it should look plotted (preview / tests).

    ``colors`` optionally maps marker name -> hex actually drawn, to
    simulate ink that differs from the nominal palette.
    """
    colors = colors or {}
    scale = float(px_per_mm)
    image = Image.new(
        'RGB',
        (int(round(sheet.width_mm * scale)),
         int(round(sheet.height_mm * scale))),
        'white')
    draw = ImageDraw.Draw(image)

    def rect(x0, y0, x1, y1, fill, outline=None, width=1):
        draw.rectangle(
            [x0 * scale, (sheet.height_mm - y1) * scale,
             x1 * scale, (sheet.height_mm - y0) * scale],
            fill=fill, outline=outline, width=width)

    darkest = min(sheet.markers,
                  key=lambda m: sum(hex_to_rgb(m.hex_color)))
    dark_hex = colors.get(darkest.name, darkest.hex_color)
    for cell in sheet.cells:
        if cell.name == 'Paper':
            rect(cell.x0, cell.y0, cell.x1, cell.y1, 'white',
                 outline=dark_hex, width=max(1, int(scale * 0.4)))
        else:
            rect(cell.x0, cell.y0, cell.x1, cell.y1,
                 colors.get(cell.name, cell.nominal_hex))
    half = sheet.fiducial_mm / 2.0
    for cx, cy in sheet.fiducial_centers:
        rect(cx - half, cy - half, cx + half, cy + half, dark_hex)
    return image


def _load_rgb(source):
    if isinstance(source, np.ndarray):
        arr = np.asarray(source)
        if arr.ndim == 2:
            arr = np.repeat(arr[:, :, None], 3, axis=2)
        return np.clip(arr[:, :, :3], 0, 255).astype(np.uint8)
    if isinstance(source, Image.Image):
        return np.asarray(source.convert('RGB'), dtype=np.uint8)
    path = Path(source)
    if not path.is_file():
        raise ValueError(f'Calibration photo not found: {path}')
    with Image.open(path) as opened:
        image = ImageOps.exif_transpose(opened).convert('RGB')
        image.load()
    return np.asarray(image, dtype=np.uint8)


def _detect_fiducials(rgb):
    """Image points of the four corner fiducials, order TL, TR, BL, BR."""
    height, width = rgb.shape[:2]
    luma = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1]
            + 0.114 * rgb[:, :, 2])
    dark = (luma < 90).astype(np.uint8)
    count, _labels, stats, centroids = cv2.connectedComponentsWithStats(
        dark, connectivity=8)
    candidates = []
    for comp in range(1, count):
        area = int(stats[comp, cv2.CC_STAT_AREA])
        if 0.0002 * width * height <= area <= 0.03 * width * height:
            candidates.append(centroids[comp])
    corners = [(0, 0), (width, 0), (0, height), (width, height)]
    chosen = []
    used = set()
    for corner in corners:
        best = None
        for idx, point in enumerate(candidates):
            if idx in used:
                continue
            dist = math.hypot(point[0] - corner[0], point[1] - corner[1])
            if best is None or dist < best[0]:
                best = (dist, idx, point)
        if best is None or best[0] > 0.45 * math.hypot(width, height):
            raise ValueError(
                'Could not find the four dark corner fiducials. '
                'Photograph the whole sheet flat on a plain light '
                'background, filling most of the frame, evenly lit '
                'with no shadow or glare.')
        used.add(best[1])
        chosen.append(best[2])
    return np.array(chosen, dtype=np.float32)


def analyze_calibration_photo(source, markers, sheet=None):
    """Measure marker colours from a photo of the plotted sheet.

    ``markers`` must be the same enabled set/order used to generate
    the sheet (or pass the ``sheet`` returned then).  Returns a
    :class:`CalibrationResult` with measured hex per marker.
    """
    sheet = sheet or build_calibration_sheet(markers)
    rgb = _load_rgb(source)
    image_points = _detect_fiducials(rgb)
    # Sheet coordinates with y measured from the top for the transform.
    sheet_points = np.array(
        [(x, sheet.height_mm - y) for x, y in sheet.fiducial_centers],
        dtype=np.float32)
    transform = cv2.getPerspectiveTransform(sheet_points, image_points)

    def map_points(points_mm):
        """Sheet mm (y up) -> image pixels."""
        pts = np.array(
            [(x, sheet.height_mm - y) for x, y in points_mm],
            dtype=np.float32).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, transform).reshape(-1, 2)

    def sample_median(points_mm):
        pixels = map_points(points_mm)
        height, width = rgb.shape[:2]
        xs = np.clip(np.round(pixels[:, 0]).astype(int), 0, width - 1)
        ys = np.clip(np.round(pixels[:, 1]).astype(int), 0, height - 1)
        return np.median(rgb[ys, xs].astype(np.float64), axis=0)

    # Illumination plane from blank paper: margins, gaps, paper cell.
    paper_points = [sheet.cells[0].center]
    for cell in sheet.cells:
        cx, cy = cell.center
        paper_points.append((cx, cy + sheet.square_mm / 2 + sheet.gap_mm / 2))
        paper_points.append((cx + sheet.square_mm / 2 + sheet.gap_mm / 2, cy))
    for frac in (0.15, 0.5, 0.85):
        paper_points.append((sheet.width_mm * frac, sheet.margin_mm / 2))
        paper_points.append(
            (sheet.width_mm * frac, sheet.height_mm - sheet.margin_mm / 2))
    paper_points = [
        (x, y) for x, y in paper_points
        if 1.0 < x < sheet.width_mm - 1.0
        and 1.0 < y < sheet.height_mm - 1.0]
    paper_rgb = np.array([sample_median([pt]) for pt in paper_points])
    design = np.array([
        [x / sheet.width_mm, y / sheet.height_mm, 1.0]
        for x, y in paper_points])
    keep = np.all(paper_rgb > 140, axis=1)
    plane = None
    if keep.sum() >= 6:
        for _ in range(2):
            plane, *_ = np.linalg.lstsq(
                design[keep], paper_rgb[keep], rcond=None)
            residual = np.abs(design @ plane - paper_rgb).max(axis=1)
            keep = keep & (residual < 18)
            if keep.sum() < 6:
                plane = None
                break
    paper_centre = sample_median([sheet.cells[0].center])
    warnings = []
    if plane is None:
        warnings.append(
            'Illumination plane fit failed; using the paper cell only. '
            'Re-shoot with even lighting for better accuracy.')

    def local_paper(x, y):
        if plane is None:
            return paper_centre
        value = np.array([x / sheet.width_mm, y / sheet.height_mm, 1.0]) @ plane
        if np.any(value < 110) or np.any(value > 262):
            return paper_centre
        return value

    entries = []
    for marker, cell in zip(sheet.markers, sheet.cells[1:]):
        cx, cy = cell.center
        reach = sheet.square_mm * 0.25
        offsets = np.linspace(-reach, reach, 9)
        points = [(cx + dx, cy + dy) for dx in offsets for dy in offsets]
        sample = sample_median(points)
        paper = local_paper(cx, cy)
        corrected = np.clip(sample / np.maximum(paper, 1.0) * 255.0, 0, 255)
        measured_hex = rgb_to_hex(corrected)
        nominal_lab = rgb_to_lab(
            np.array([hex_to_rgb(marker.hex_color)], dtype=np.uint8)
            .reshape(1, 1, 3)).reshape(3)
        measured_lab = rgb_to_lab(
            np.array([hex_to_rgb(measured_hex)], dtype=np.uint8)
            .reshape(1, 1, 3)).reshape(3)
        entries.append(CalibrationEntry(
            name=marker.name,
            nominal_hex=normalize_hex(marker.hex_color),
            measured_hex=measured_hex,
            delta_e_2000=float(delta_e_2000(nominal_lab, measured_lab)),
            sample_rgb=tuple(int(round(v)) for v in sample),
            paper_rgb=tuple(int(round(v)) for v in paper),
        ))
    return CalibrationResult(
        entries=entries, sheet=sheet,
        paper_rgb=tuple(int(round(v)) for v in paper_centre),
        warnings=warnings)


def apply_calibration(markers, result):
    """Return a copy of *markers* with measured hex values applied."""
    measured = {e.name: e.measured_hex for e in result.entries}
    return [
        MarkerColor(
            name=m.name,
            hex_color=measured.get(m.name, m.hex_color),
            enabled=m.enabled,
            tip_mm=m.tip_mm,
        )
        for m in markers
    ]
