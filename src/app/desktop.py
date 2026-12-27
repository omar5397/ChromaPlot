"""Application entry point for the ChromaPlot desktop interface."""

import ctypes
import tkinter as tk

from ._ui_shared import *
from .core_mixin import CoreMixin
from .vectorize_page import VectorizePageMixin
from .palette_page import PalettePageMixin
from .preview_page import PreviewPageMixin
from .plotter_page import PlotterPageMixin
from .settings_page import SettingsPageMixin


def _enable_hidpi():
    """Enable Windows high-DPI scaling when the platform supports it."""
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass



class ChromaPlotStudio(
    CoreMixin,
    VectorizePageMixin,
    PalettePageMixin,
    PreviewPageMixin,
    PlotterPageMixin,
    SettingsPageMixin,
    tk.Tk,
):
    """Main application window; page behavior lives in separate mixins."""

    def __init__(self):
        """Initialize the main application window and its shared state."""
        _enable_hidpi()
        super().__init__()
        self.title('ChromaPlot Student Edition — Multi-Color Plotter')
        self.geometry('1400x880')
        self.minsize(1160, 740)
        self.configure(bg=BG_APP)

        self._setup_ttk_theme()

        # Core State.  Profile fallbacks (corrupt/missing file, invalid
        # values) are never silent: they are shown to the user below.
        self.profile = load_profile(PROFILE_PATH)
        self._profile_warnings = list(self.profile.pop('_load_warnings', []))
        self._palette_load_error = ''
        try:
            self.markers = load_palette(PALETTE_PATH)
        except Exception as exc:
            # Do not overwrite an unreadable palette file; run with a
            # single in-memory marker and tell the user what happened.
            self._palette_load_error = str(exc)
            self.markers = [MarkerColor(name='Black', hex_color='#18181b',
                                        enabled=True, tip_mm=0.8)]
        self.controller = GrblController(self.profile)

        self.page_id = 'Vectorize'
        self.nav_buttons = {}
        self.source_path = None
        self.original_img = None
        self.vector_preview_img = None
        self.layers = []
        self.exact_report = None
        self.edge_report = None
        self.actions = []
        self.extent = (120.0, 120.0)

        self._proc_gen = 0
        self._proc_busy = False
        self._conversion_thread = None
        self._conversion_mode = None
        self._pending_reconvert = False
        self._sens_after_id = None
        self._layers_stale = False
        self._queue_signature = None
        self._was_connected = False
        self._disconnect_shown = ''
        self._tick_error = ''
        self._paint_error = ''
        self._replan_after_id = None
        self._ui_queue = queue.Queue()
        self._orig_photo = None
        self._vec_photo = None

        # Canvas viewport state
        self.canvas = None
        self.zoom = 2.0
        self.pan = [40.0, 40.0]
        self._drag_anchor = None
        self._plot_stroke_ids = []
        self._swap_modal = None

        # Reactive Tk variables
        self.vars = {}
        self._init_vars()

        self._build_layout()
        self.protocol('WM_DELETE_WINDOW', self._on_close)
        self.show_page('Vectorize')
        self._tick()
        if self._profile_warnings:
            details = '\n'.join(f'• {w}' for w in self._profile_warnings[:8])
            self.var('footer_note').set(
                'Profile warning: safe defaults are in use for some settings.'
            )
            messagebox.showwarning(
                'Machine Profile Warning',
                'Some profile settings could not be used and safe defaults '
                'were substituted. Verify the machine calibration before '
                f'plotting.\n\n{details}',
            )
        if self._palette_load_error:
            messagebox.showwarning(
                'Marker Palette Warning',
                'The saved marker palette could not be read '
                f'({self._palette_load_error}). A single black marker is '
                'loaded in memory; the palette file was not overwritten.',
            )
