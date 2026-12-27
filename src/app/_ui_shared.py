"""Shared imports, file paths, theme tokens, and reusable UI widgets."""

import os
from pathlib import Path
import queue
import threading
import time
import tkinter as tk
from tkinter import colorchooser, filedialog, messagebox, ttk

from PIL import Image, ImageTk

from calibration.profile import (
    MAX_ACCELERATION_MM_S2,
    MAX_FEED_MM_MIN,
    MAX_JOG_FEED_MM_MIN,
    MAX_JOG_STEP_MM,
    PAPER_PRESETS,
    load_profile,
    parse_number,
    parse_positive,
    save_profile,
)
from communication.controller import GrblController
from communication.transports import list_serial_ports, validate_serial_port
from image_processing.palette import (
    PALETTE_PRESETS,
    MarkerColor,
    load_palette,
    normalize_hex,
    save_palette,
)
from image_processing.calibration import (
    analyze_calibration_photo,
    apply_calibration,
    calibration_layers,
    render_calibration_sheet_image,
    save_calibration_sheet,
)
from image_processing.vectorize import convert, render_preview_image
from motion_planning.plan import Layer, metrics, paper_start_point, plan
from motion_planning.calibration_pattern import calibration_actions

# Exact (maximum-fidelity) conversion is optional at import time: if the
# module is missing or broken, the normal conversion path must keep
# working and Exact mode reports a clear error instead of crashing the app.
try:
    from image_processing.exact_gcode import ExactOptions, convert_exact
    EXACT_IMPORT_ERROR = ''
except Exception as _exact_exc:  # ImportError or a bug inside the module
    ExactOptions = None
    convert_exact = None
    EXACT_IMPORT_ERROR = str(_exact_exc)

# Black & white (edges) conversion, likewise optional at import time.
try:
    from image_processing.edges import EdgeOptions, EdgeReport, convert_edges
    EDGES_IMPORT_ERROR = ''
except Exception as _edges_exc:
    EdgeOptions = None
    EdgeReport = None
    convert_edges = None
    EDGES_IMPORT_ERROR = str(_edges_exc)


if getattr(os.sys, 'frozen', False):
    ROOT = Path(os.sys.executable).resolve().parent
else:
    _here = Path(__file__).resolve()
    ROOT = _here.parents[2]

CONFIG_DIR = ROOT / 'config'
PROFILE_PATH = CONFIG_DIR / 'grbl-profile.json'
PALETTE_PATH = CONFIG_DIR / 'marker-palette.json'

# Studio Dark Theme Tokens
BG_APP = '#0b0f17'
BG_SIDEBAR = '#101622'
BG_HEADER = '#101622'
BG_CARD = '#151d2b'
BG_SUBCARD = '#1b2638'
BG_INPUT = '#0c121c'
BORDER = '#253349'
BORDER_SOFT = '#1a2436'

ACCENT = '#14b8a6'
ACCENT_HOV = '#0d9488'
BLUE = '#3b82f6'
BLUE_HOV = '#2563eb'
SUCCESS = '#10b981'
SUCCESS_HOV = '#059669'
WARN = '#f59e0b'
DANGER = '#e11d48'
DANGER_HOV = '#be123c'
BTN_NEU = '#212e42'
BTN_NEU_HOV = '#2c3d57'

TEXT_MAIN = '#f1f5f9'
TEXT_MUTED = '#94a3b8'
TEXT_DIM = '#64748b'
CANVAS_MAT = '#080c12'
CANVAS_PAPER = '#f8fafc'

FONT_H1 = ('Segoe UI', 16, 'bold')
FONT_H2 = ('Segoe UI', 12, 'bold')
FONT_BODY = ('Segoe UI', 10)
FONT_BOLD = ('Segoe UI', 10, 'bold')
FONT_SMALL = ('Segoe UI', 9)
FONT_MONO = ('Consolas', 9)

NAV_ITEMS = (
    ('Vectorize', '1  Load Image'),
    ('Palette', '2  Choose Markers'),
    ('Preview', '3  Preview Drawing'),
    ('Plotter', '4  Draw & Swap Pens'),
    ('Settings', 'Settings'),
)


class FlatButton(tk.Button):
    """A flat Tkinter button with simple hover feedback."""

    STYLES = {
        'primary': (ACCENT, ACCENT_HOV, '#042622'),
        'blue': (BLUE, BLUE_HOV, '#ffffff'),
        'success': (SUCCESS, SUCCESS_HOV, '#04261a'),
        'danger': (DANGER, DANGER_HOV, '#ffffff'),
        'neutral': (BTN_NEU, BTN_NEU_HOV, TEXT_MAIN),
        'ghost': (BG_SIDEBAR, '#1a2436', TEXT_MUTED),
    }

    def __init__(self, parent, text, command=None, style='neutral', padx=12, pady=6, **kw):
        """Create a button using one of the shared application styles."""
        bg, hover, foreground = self.STYLES.get(style, self.STYLES['neutral'])
        self._bg_normal = bg
        self._bg_hover = hover
        defaults = {
            'text': text,
            'command': command,
            'bg': bg,
            'fg': foreground,
            'activebackground': hover,
            'activeforeground': foreground,
            'disabledforeground': TEXT_DIM,
            'relief': 'flat',
            'bd': 0,
            'highlightthickness': 0,
            'font': FONT_BOLD,
            'cursor': 'hand2',
            'padx': padx,
            'pady': pady,
        }
        defaults.update(kw)
        super().__init__(parent, **defaults)
        self.bind('<Enter>', self._on_enter)
        self.bind('<Leave>', self._on_leave)

    def _on_enter(self, _event):
        """Show the hover color unless the button is disabled."""
        if str(self.cget('state')) != 'disabled':
            self.configure(bg=self._bg_hover)

    def _on_leave(self, _event):
        """Restore the button's normal background color."""
        self.configure(bg=self._bg_normal)


# Export shared UI dependencies, widgets, and theme values to the page mixins.
__all__ = [name for name in globals() if not name.startswith('_')]
