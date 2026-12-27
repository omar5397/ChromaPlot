"""Marker palette screen and color-layer editing."""

from ._ui_shared import *  # Shared Tkinter widgets, project services, and theme values.


class PalettePageMixin:
    """Reusable methods for the marker palette screen and color-layer editing."""

    def _build_palette_page(self):
        """Build the palette page interface."""
        root = tk.Frame(self.body, bg=BG_APP)
        root.pack(fill='both', expand=True, padx=14, pady=12)
        root.grid_columnconfigure(0, weight=1)
        root.grid_columnconfigure(1, weight=0)
        root.grid_rowconfigure(0, weight=1)

        left_card = self._card(root, 'Your Physical Felt-Tip Marker Palette', 'Each image color is matched to the closest enabled physical marker')
        left_card.grid(row=0, column=0, sticky='nsew', padx=(0, 10))

        bar = tk.Frame(left_card, bg=BG_CARD)
        bar.pack(fill='x', padx=14, pady=(4, 8))
        tk.Label(bar, text='Load Preset:', font=FONT_BODY, bg=BG_CARD, fg=TEXT_MUTED).pack(side='left', padx=(0, 6))
        for pname in PALETTE_PRESETS:
            FlatButton(bar, pname, command=lambda n=pname: self._guard(lambda: self._load_palette_preset(n)), style='neutral', padx=9, pady=4, font=FONT_SMALL).pack(side='left', padx=3)

        if self.source_path:
            FlatButton(bar, 'Apply to Current Image →', command=lambda: self._guard(lambda: (self._save_palette(), self.show_page('Vectorize'), self._process_image(self.source_path))), style='primary', padx=10, pady=4).pack(side='right')

        sw_wrap, sw_inner = self._scrollable(left_card, bg=BG_CARD)
        sw_wrap.pack(fill='both', expand=True, padx=12, pady=(0, 12))
        self.palette_list_frame = sw_inner
        self._render_palette_rows()

        # Right: Add Marker Card
        right = tk.Frame(root, width=320, bg=BG_APP)
        right.grid(row=0, column=1, sticky='ns')
        right.grid_propagate(False)

        add_card = self._card(right, 'Add New Felt-Tip Marker')
        add_card.pack(fill='x', pady=(0, 10))
        ai = tk.Frame(add_card, bg=BG_CARD)
        ai.pack(fill='x', padx=12, pady=(4, 12))
        self._entry_row(ai, 'Marker name', 'new_m_name', width=18, bg=BG_CARD)
        self._entry_row(ai, 'Hex color (#RRGGBB)', 'new_m_hex', width=12, bg=BG_CARD)
        self._entry_row(ai, 'Tip width (mm)', 'new_m_tip', width=8, bg=BG_CARD)

        brow = tk.Frame(ai, bg=BG_CARD)
        brow.pack(fill='x', pady=(10, 0))
        FlatButton(brow, 'Pick Color…', command=lambda: self._guard(self._pick_new_marker_color), style='neutral').pack(side='left', padx=(0, 8))
        FlatButton(brow, '+ Add Marker', command=lambda: self._guard(self._add_marker), style='primary').pack(side='left')

        calib_card = self._card(
            right, 'Ink Calibration',
            'Measure your real ink colours instead of nominal hex values')
        calib_card.pack(fill='x', pady=(0, 10))
        ci = tk.Frame(calib_card, bg=BG_CARD)
        ci.pack(fill='x', padx=12, pady=(4, 12))
        tk.Label(
            ci,
            text='1. Generate and plot the calibration sheet.\n'
                 '2. Photograph it flat, evenly lit, no shadow/glare, '
                 'filling most of the frame.\n'
                 '3. Import the photo to update marker colours '
                 '(a palette backup is saved first).',
            font=FONT_SMALL, bg=BG_CARD, fg=TEXT_MUTED,
            justify='left', wraplength=280,
        ).pack(anchor='w', pady=(0, 8))
        FlatButton(
            ci, 'Generate Calibration Sheet…',
            command=lambda: self._guard(self._generate_calibration_sheet),
            style='neutral',
        ).pack(anchor='w', pady=(0, 6))
        FlatButton(
            ci, 'Import Calibration Photo…',
            command=lambda: self._guard(self._import_calibration_photo),
            style='primary',
        ).pack(anchor='w')

        tip_card = self._card(right, 'Layer Draw Order Tip')
        tip_card.pack(fill='x')
        tk.Label(
            tip_card,
            text='• Enable only the markers you have installed in the pen holder.\n• Each image color is matched to the closest enabled marker.\n• The app creates one drawing layer for each marker color.\n• The plotter raises the pen and pauses between colors so you can change markers.',
            font=FONT_SMALL, bg=BG_CARD, fg=TEXT_MUTED, justify='left', wraplength=280,
        ).pack(padx=12, pady=(4, 12))

    def _render_palette_rows(self):
        """Render the palette rows."""
        if not hasattr(self, 'palette_list_frame') or not self.palette_list_frame.winfo_exists():
            return
        for w in self.palette_list_frame.winfo_children():
            w.destroy()
        for idx, m in enumerate(self.markers):
            row = tk.Frame(self.palette_list_frame, bg=BG_SUBCARD, highlightbackground=BORDER_SOFT, highlightthickness=1)
            row.pack(fill='x', pady=3, padx=2)

            en_v = tk.BooleanVar(value=m.enabled)

            def _on_chk(i=idx, v=en_v):
                """Update the marker enabled state when its checkbox changes."""
                self.markers[i].enabled = bool(v.get())
                self._invalidate_layers(
                    'Marker palette changed — create the drawing paths again '
                    'before plotting.'
                )
                self._save_palette()

            tk.Checkbutton(
                row, variable=en_v, command=_on_chk,
                bg=BG_SUBCARD, selectcolor=BG_INPUT, activebackground=BG_SUBCARD,
                highlightthickness=0, bd=0, cursor='hand2',
            ).pack(side='left', padx=(8, 4))

            swatch = tk.Button(
                row, bg=m.hex_color, activebackground=m.hex_color, width=3, height=1,
                relief='flat', bd=1, cursor='hand2',
                command=lambda i=idx: self._guard(lambda: self._edit_marker_color(i)),
            )
            swatch.pack(side='left', padx=(0, 8), pady=6)

            tk.Label(row, text=m.name, font=FONT_BOLD, bg=BG_SUBCARD, fg=TEXT_MAIN, width=20, anchor='w').pack(side='left')
            tk.Label(row, text=m.hex_color, font=FONT_MONO, bg=BG_SUBCARD, fg=TEXT_MUTED, width=9).pack(side='left')
            tip_v = tk.StringVar(value=f'{m.tip_mm:.1f}')
            tip_e = tk.Entry(row, textvariable=tip_v, width=5, font=FONT_SMALL,
                             bg=BG_INPUT, fg=TEXT_MAIN, relief='flat', justify='right')
            tip_e.pack(side='left', padx=6)
            tip_e.bind('<FocusOut>', lambda _e, i=idx, v=tip_v: self._guard(lambda: self._commit_marker_tip(i, v)))
            tip_e.bind('<Return>', lambda _e, i=idx, v=tip_v: self._guard(lambda: self._commit_marker_tip(i, v)))
            tk.Label(row, text='mm tip', font=FONT_SMALL, bg=BG_SUBCARD, fg=TEXT_DIM).pack(side='left')

            FlatButton(row, '✕', command=lambda i=idx: self._guard(lambda: self._delete_marker(i)), style='danger', padx=8, pady=2, font=FONT_SMALL).pack(side='right', padx=(2, 6))

    def _load_palette_preset(self, name):
        """Load the palette preset, invalidating converted layers."""
        self.markers = [MarkerColor(m.name, m.hex_color, m.enabled, m.tip_mm)
                        for m in PALETTE_PRESETS[name]]
        self._invalidate_layers(
            'Marker palette changed — create the drawing paths again before plotting.'
        )
        self._save_palette()
        self._render_palette_rows()
        self.var('footer_note').set(f'Loaded marker palette preset: {name}')

    def _pick_new_marker_color(self):
        """Open the picker for new marker color."""
        _, hex_col = colorchooser.askcolor(color=self.val('new_m_hex', '#0d9488'), title='Pick Marker Color')
        if hex_col:
            self.var('new_m_hex').set(normalize_hex(hex_col))

    def _edit_marker_color(self, idx):
        """Edit the marker color, invalidating converted layers."""
        _, hex_col = colorchooser.askcolor(
            color=self.markers[idx].hex_color,
            title=f'Pick Color for {self.markers[idx].name}',
        )
        if hex_col:
            self.markers[idx].hex_color = normalize_hex(hex_col)
            self._invalidate_layers(
                'Marker palette changed — create the drawing paths again '
                'before plotting.'
            )
            self._save_palette()
            self._render_palette_rows()

    def _commit_marker_tip(self, idx, var):
        """Apply the marker tip changes, reporting invalid input visibly."""
        try:
            tip = parse_positive(var.get(), 'tip width')
            if not 0.2 <= tip <= 5.0:
                raise ValueError('Tip width must be between 0.2 and 5.0 mm.')
        except ValueError as exc:
            var.set(f'{self.markers[idx].tip_mm:.1f}')
            self.var('footer_note').set(f'Invalid tip width: {exc}')
            messagebox.showerror('Marker Palette', str(exc))
            return
        if tip == self.markers[idx].tip_mm:
            var.set(f'{tip:.1f}')
            return
        self.markers[idx].tip_mm = tip
        var.set(f'{tip:.1f}')
        self._invalidate_layers(
            'Marker tip changed — recreating the drawing paths.'
        )
        self._save_palette()
        if self.source_path:
            self._process_image(self.source_path)

    def _add_marker(self):
        """Add the marker after validating name, color, and tip."""
        name = self.val('new_m_name').strip()
        if not name:
            raise ValueError('Enter a marker name.')
        if len(name) > 60 or any(ord(ch) < 32 for ch in name):
            raise ValueError('Marker name must be at most 60 printable characters.')
        if any(m.name.lower() == name.lower() for m in self.markers):
            raise ValueError(f'A marker named "{name}" already exists.')
        hx = normalize_hex(self.val('new_m_hex'))
        tip = parse_positive(self.val('new_m_tip', '0.8'), 'tip width')
        if not 0.2 <= tip <= 5.0:
            raise ValueError('Tip width must be between 0.2 and 5.0 mm.')
        self.markers.append(MarkerColor(name=name, hex_color=hx, enabled=True, tip_mm=tip))
        self._invalidate_layers(
            'Marker palette changed — create the drawing paths again before plotting.'
        )
        self._save_palette()
        self._render_palette_rows()
        self.var('footer_note').set(f'Added marker "{name}" ({hx}).')

    def _delete_marker(self, idx):
        """Delete the marker, invalidating converted layers."""
        if len(self.markers) <= 1:
            messagebox.showwarning('Palette', 'Keep at least one marker in the palette.')
            return
        self.markers.pop(idx)
        self._invalidate_layers(
            'Marker palette changed — create the drawing paths again before plotting.'
        )
        self._save_palette()
        self._render_palette_rows()

    def _generate_calibration_sheet(self):
        """Save calibration-sheet G-code (+ JSON grid description)."""
        path = filedialog.asksaveasfilename(
            title='Save calibration sheet G-code',
            initialfile='calibration-sheet.gcode',
            defaultextension='.gcode',
            filetypes=[('G-code', '*.gcode *.nc'), ('All files', '*.*')],
        )
        if not path:
            return
        sheet, target, _sidecar = save_calibration_sheet(
            path, self.markers, profile=self.profile)
        # Also load the sheet as the current drawing so it can be
        # plotted from Preview/Plotter with normal pen-swap pauses
        # (the app has no external G-code loader).
        self.layers = calibration_layers(sheet)
        self.extent = (sheet.width_mm, sheet.height_mm)
        self.original_img = render_calibration_sheet_image(sheet)
        self.vector_preview_img = render_preview_image(
            self.layers, self.extent, max_px=560)
        self.exact_report = None
        self.edge_report = None
        self._layers_stale = False
        self._queue_signature = None
        self._replan_actions()
        self.var('footer_note').set(
            f'Calibration sheet saved: {target.name} '
            f'({sheet.width_mm:.0f} x {sheet.height_mm:.0f} mm). '
            'Plot it, photograph it flat and evenly lit, then import '
            'the photo here.')
        messagebox.showinfo(
            'Ink Calibration',
            f'Saved {target}\n\n'
            f'Sheet size {sheet.width_mm:.0f} x {sheet.height_mm:.0f} mm '
            f'with {len(sheet.markers)} marker squares plus a blank '
            'paper square.\n\n'
            'The sheet is now loaded as the current drawing: plot it '
            'from Preview / Plotter (pen swaps pause as usual), then '
            'photograph the sheet flat, evenly lit, without shadow '
            'or glare, filling most of the frame on a plain light '
            'background. Then use "Import Calibration Photo…".')

    def _import_calibration_photo(self):
        """Measure ink colours from a sheet photo and update the palette."""
        path = filedialog.askopenfilename(
            title='Choose calibration sheet photo',
            filetypes=[
                ('Image files', '*.png *.jpg *.jpeg *.bmp *.webp *.tif *.tiff'),
            ],
        )
        if not path:
            return
        result = analyze_calibration_photo(path, self.markers)
        lines = result.summary_lines()
        warnings = '\n'.join(f'⚠ {w}' for w in result.warnings)
        if not messagebox.askyesno(
                'Apply measured ink colours?',
                'Measured colours (nominal -> measured):\n\n'
                + '\n'.join(lines)
                + (f'\n\n{warnings}' if warnings else '')
                + '\n\nApply these to the palette? A backup of the '
                  'current palette file is saved first.'):
            self.var('footer_note').set(
                'Calibration import cancelled; palette unchanged.')
            return
        if PALETTE_PATH.exists():
            import shutil
            from datetime import datetime
            stamp = datetime.now().strftime('%Y%m%d-%H%M%S')
            backup = PALETTE_PATH.with_name(
                f'marker-palette-backup-{stamp}.json')
            shutil.copy2(PALETTE_PATH, backup)
        else:
            backup = None
        self.markers = apply_calibration(self.markers, result)
        self._invalidate_layers(
            'Marker colours calibrated — create the drawing paths '
            'again before plotting.')
        self._save_palette()
        self._render_palette_rows()
        self.var('footer_note').set(
            'Ink calibration applied to '
            f'{len(result.entries)} markers'
            + (f'; backup: {backup.name}' if backup else '')
            + '. Re-convert the image to use the measured colours.')

    def _save_palette(self):
        """Save the palette, surfacing failures instead of swallowing them."""
        try:
            save_palette(PALETTE_PATH, self.markers)
            return True
        except Exception as exc:
            self.var('footer_note').set(f'Could not save marker palette: {exc}')
            try:
                messagebox.showerror(
                    'Marker Palette',
                    f'Could not save the marker palette:\n{exc}',
                )
            except Exception:
                pass
            return False

    def _replan_actions(self):
        """Rebuild the planned actions after layer or paper settings change."""
        if not self.layers:
            self.actions = []
            return
        pw = parse_positive(self.val('paper_w', '297'), 'paper width')
        ph = parse_positive(self.val('paper_h', '210'), 'paper height')
        mg = parse_number(self.val('margin', '15'), 'margin')
        if mg < 0 or mg * 2 >= min(pw, ph):
            raise ValueError(
                'Safe margin must be at least 0 and leave a drawable area '
                'on the paper.'
            )
        if self.bvar('center_art').get():
            off = (
                max(0.0, (pw - 2 * mg - self.extent[0]) * 0.5),
                max(0.0, (ph - 2 * mg - self.extent[1]) * 0.5),
            )
        else:
            off = (
                parse_number(self.val('off_x', '0'), 'offset X'),
                parse_number(self.val('off_y', '0'), 'offset Y'),
            )
        self.actions = plan(
            self.layers, (0.0, 0.0), (pw, ph), mg, self.profile, offset=off
        )

