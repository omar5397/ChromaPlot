"""Student workflow: load a picture and create physical marker layers."""

from ._ui_shared import *


class VectorizePageMixin:
    """Build and manage the simple multi-color image conversion page."""

    def _build_vectorize_page(self):
        """Build the image loading and vector preview screen."""
        root = tk.Frame(self.body, bg=BG_APP)
        root.pack(fill='both', expand=True, padx=14, pady=12)
        root.grid_rowconfigure(1, weight=1)
        root.grid_columnconfigure(0, weight=0)
        root.grid_columnconfigure(1, weight=1)

        # Main actions stay visible at the top of the page.
        top = self._card(root)
        top.grid(row=0, column=0, columnspan=2, sticky='ew', pady=(0, 10))
        toolbar = tk.Frame(top, bg=BG_CARD)
        toolbar.pack(fill='x', padx=12, pady=8)

        FlatButton(
            toolbar, 'Load Image', command=lambda: self._guard(self._choose_image),
            style='primary',
        ).pack(side='left', padx=(0, 8))
        self.src_name_lbl = tk.Label(
            toolbar,
            text=Path(self.source_path).name if self.source_path else 'No image loaded',
            font=FONT_BOLD, bg=BG_CARD, fg=TEXT_MAIN,
        )
        self.src_name_lbl.pack(side='left', padx=(0, 14))

        FlatButton(
            toolbar, '2 · Markers →', command=lambda: self.show_page('Palette'),
            style='neutral',
        ).pack(side='right', padx=(0, 8))
        FlatButton(
            toolbar, '3 · Preview →', command=lambda: self._guard(self._goto_preview),
            style='blue',
        ).pack(side='right', padx=(0, 8))
        FlatButton(
            toolbar, 'Create Drawing Paths',
            command=lambda: self._guard(lambda: self._process_image(self.source_path)),
            style='success',
        ).pack(side='right', padx=(0, 8))

        # Only the settings a student normally needs are shown.
        left_wrap, left = self._scrollable(root, bg=BG_APP)
        left_wrap.configure(width=300)
        left_wrap.grid(row=1, column=0, sticky='nsw', padx=(0, 10))
        left_wrap.grid_propagate(False)

        image_card = self._card(left, 'Image Settings', 'The app uses your enabled physical markers.')
        image_card.pack(fill='x', pady=(0, 8))
        image_options = tk.Frame(image_card, bg=BG_CARD)
        image_options.pack(fill='x', padx=12, pady=(2, 10))

        # Drawing mode: colour layers, or black & white edges only.
        self._color_only_widgets = []
        self._bw_only_widgets = []
        tk.Label(
            image_options, text='Drawing mode',
            font=FONT_BOLD, bg=BG_CARD, fg=TEXT_MAIN,
        ).pack(anchor='w', pady=(2, 4))
        mode_row = tk.Frame(image_options, bg=BG_CARD)
        mode_row.pack(fill='x', pady=(0, 6))
        for value, label in (('colors', 'Colors'),
                             ('bw_edges', 'Black & White (edges)')):
            tk.Radiobutton(
                mode_row, text=label, value=value,
                variable=self.var('draw_mode'),
                command=lambda: self._guard(self._on_draw_mode_changed),
                indicatoron=0, font=FONT_BOLD, cursor='hand2',
                bg=BTN_NEU, fg=TEXT_MAIN, selectcolor=ACCENT,
                activebackground=BTN_NEU_HOV, activeforeground=TEXT_MAIN,
                relief='flat', bd=0, highlightthickness=1,
                highlightbackground=BORDER, padx=10, pady=6,
            ).pack(side='left', expand=True, fill='x', padx=(0, 4))

        self._entry_row(image_options, 'Drawing width (mm)', 'plot_width')
        self._entry_row(image_options, 'Rotate image (degrees)', 'angle')
        self._check_row(
            image_options, 'Flip Y (upside-down fix)', 'flip_y',
            command=self._on_flip_y_changed)
        self._color_only_widgets.append(self._check_row(
            image_options, 'Ignore white paper background', 'skip_white'))
        self._color_only_widgets.append(self._check_row(
            image_options, 'Fill solid color areas (auto)', 'fill_regions'))
        self._color_only_widgets.append(self._check_row(
            image_options, 'Exact mode (maximum fidelity)', 'exact_mode'))
        self._color_only_widgets.append(self._check_row(
            image_options,
            'Exact: clean ambiguous edge pixels (ΔE00)',
            'exact_edge_cleanup'))
        self._color_only_widgets.append(self._entry_row(
            image_options, 'Exact simplify tolerance (mm)', 'exact_tolerance',
            width=8,
        ))

        # Black & white edge sensitivity (only used in that mode).
        sens_label = tk.Label(
            image_options, text='Edge sensitivity (detail)',
            font=FONT_BODY, bg=BG_CARD, fg=TEXT_MUTED,
        )
        sens_label.pack(anchor='w', pady=(6, 0))
        sens_scale = tk.Scale(
            image_options, from_=0, to=100, orient='horizontal',
            variable=self.vars['edge_sensitivity'], resolution=1,
            showvalue=True, font=FONT_SMALL, bg=BG_CARD, fg=TEXT_MAIN,
            troughcolor=BG_INPUT, highlightthickness=0, bd=0,
            activebackground=ACCENT, sliderrelief='flat',
            command=lambda _value: self._schedule_sensitivity_reconvert(),
        )
        sens_scale.pack(fill='x')
        shading_check = self._check_row(
            image_options, 'Shading (hatching)', 'bw_shading',
            command=self._on_shading_changed)
        self._bw_only_widgets.extend([sens_label, sens_scale, shading_check])

        self.mode_note_lbl = tk.Label(
            image_options, text='',
            font=FONT_SMALL, bg=BG_CARD, fg=TEXT_MUTED,
            justify='left', wraplength=260,
        )
        self.mode_note_lbl.pack(anchor='w', pady=(4, 2))

        help_card = self._card(left, 'How Drawing Modes Work')
        help_card.pack(fill='x')
        self.mode_help_lbl = tk.Label(
            help_card, text='',
            font=FONT_SMALL, bg=BG_CARD, fg=TEXT_MUTED,
            justify='left', wraplength=260,
        )
        self.mode_help_lbl.pack(anchor='w', padx=12, pady=(4, 12))

        # Compare the source picture with the paths the plotter will draw.
        right = tk.Frame(root, bg=BG_APP)
        right.grid(row=1, column=1, sticky='nsew')
        right.grid_rowconfigure(0, weight=1)
        right.grid_rowconfigure(1, weight=0)
        right.grid_columnconfigure(0, weight=1)

        compare_card = self._card(
            right, 'Image and Drawing Preview',
            'The right preview shows the paths generated for your markers.',
        )
        compare_card.grid(row=0, column=0, sticky='nsew', pady=(0, 8))
        self.vec_stats_lbl = tk.Label(
            compare_card, text='Load an image to begin.',
            font=FONT_SMALL, bg=BG_CARD, fg=ACCENT,
            justify='left', wraplength=760,
        )
        self.vec_stats_lbl.pack(anchor='w', padx=14, pady=(0, 6))

        panes = tk.Frame(compare_card, bg=BG_CARD)
        panes.pack(fill='both', expand=True, padx=12, pady=(0, 12))
        panes.grid_columnconfigure(0, weight=1)
        panes.grid_columnconfigure(1, weight=1)
        panes.grid_rowconfigure(0, weight=1)

        source_panel = tk.Frame(
            panes, bg=BG_SUBCARD,
            highlightbackground=BORDER_SOFT, highlightthickness=1,
        )
        source_panel.grid(row=0, column=0, sticky='nsew', padx=(0, 6))
        tk.Label(
            source_panel, text='ORIGINAL IMAGE', font=('Segoe UI', 8, 'bold'),
            bg=BG_SUBCARD, fg=TEXT_MUTED,
        ).pack(pady=(6, 2))
        self.orig_lbl = tk.Label(
            source_panel, text='No image loaded', bg=BG_SUBCARD,
            fg=TEXT_DIM, font=FONT_BODY,
        )
        self.orig_lbl.pack(fill='both', expand=True, padx=6, pady=(0, 6))

        preview_panel = tk.Frame(
            panes, bg=CANVAS_PAPER,
            highlightbackground=BORDER, highlightthickness=1,
        )
        preview_panel.grid(row=0, column=1, sticky='nsew', padx=(6, 0))
        tk.Label(
            preview_panel, text='PLOTTER PATHS', font=('Segoe UI', 8, 'bold'),
            bg=CANVAS_PAPER, fg='#334155',
        ).pack(pady=(6, 2))
        self.vec_lbl = tk.Label(
            preview_panel, text='Drawing preview appears here',
            bg=CANVAS_PAPER, fg='#64748b', font=FONT_BODY,
        )
        self.vec_lbl.pack(fill='both', expand=True, padx=6, pady=(0, 6))

        layer_card = self._card(right, 'Drawing Layers', 'Uncheck a layer if you do not want to draw it.')
        layer_card.grid(row=1, column=0, sticky='ew')
        self.layer_strip = tk.Frame(layer_card, bg=BG_CARD)
        self.layer_strip.pack(fill='x', padx=12, pady=(2, 10))

        self._refresh_draw_mode_controls()
        self._refresh_vectorize_visuals()

    def _refresh_draw_mode_controls(self):
        """Enable only the settings that apply to the chosen draw mode."""
        bw = self.val('draw_mode', 'colors') == 'bw_edges'
        for widget in getattr(self, '_color_only_widgets', []):
            try:
                if widget.winfo_exists():
                    # Entry rows are frames; disable their children too.
                    targets = [widget] + list(widget.winfo_children())
                    for target in targets:
                        try:
                            target.configure(
                                state='disabled' if bw else 'normal')
                        except tk.TclError:
                            pass
            except tk.TclError:
                pass
        for widget in getattr(self, '_bw_only_widgets', []):
            try:
                if widget.winfo_exists():
                    widget.configure(state='normal' if bw else 'disabled')
            except tk.TclError:
                pass
        if hasattr(self, 'mode_note_lbl') and self.mode_note_lbl.winfo_exists():
            self.mode_note_lbl.configure(text=(
                'Black & White mode draws the image edges plus tonal '
                'hatching in dark areas with one black pen — no colour '
                'layers and no pen swaps. Colour and Exact settings '
                'above are not used in this mode. Raise Edge '
                'sensitivity for more detail, lower it for cleaner '
                'main contours only. Untick Shading for edges only.'
                if bw else
                'Colors mode matches the image to your enabled markers, '
                'one layer per colour. Exact mode keeps every region '
                'as-is: no guessed background removal or cleanup.'
            ))
        if hasattr(self, 'mode_help_lbl') and self.mode_help_lbl.winfo_exists():
            self.mode_help_lbl.configure(text=(
                '1. Load an image.\n'
                '2. Its edges and dark tones become one black layer.\n'
                '3. Adjust Edge sensitivity and Shading.\n'
                '4. Draw with a single pen, no swaps.'
                if bw else
                '1. Choose the markers you physically own.\n'
                '2. The image is matched to those marker colors.\n'
                '3. Each marker becomes a separate drawing layer.\n'
                '4. The machine pauses so you can change the marker.'
            ))

    def _on_draw_mode_changed(self):
        """Switching Colors <-> Black & White reconverts immediately.

        The preview must never keep showing the other mode's result:
        with an image loaded, changing mode starts a fresh conversion
        (queued if one is already running) and the busy state hides
        the stale preview until the new result lands.
        """
        self._refresh_draw_mode_controls()
        self._request_reconvert()

    def _on_flip_y_changed(self):
        """Toggling Flip Y reconverts immediately in every mode."""
        self._request_reconvert()

    def _on_shading_changed(self):
        """Toggling B&W shading reconverts immediately in that mode."""
        if self.val('draw_mode', 'colors') == 'bw_edges':
            self._request_reconvert()

    def _schedule_sensitivity_reconvert(self):
        """Debounce edge-sensitivity changes into one reconversion."""
        if self.val('draw_mode', 'colors') != 'bw_edges':
            return
        if getattr(self, '_sens_after_id', None) is not None:
            try:
                self.after_cancel(self._sens_after_id)
            except Exception:
                pass
        self._sens_after_id = self.after(
            600, lambda: self._guard(self._sensitivity_reconvert))

    def _sensitivity_reconvert(self):
        self._sens_after_id = None
        if self.val('draw_mode', 'colors') == 'bw_edges':
            self._request_reconvert()

    def _request_reconvert(self):
        """Reconvert the loaded image now, or queue it if busy."""
        if not self.source_path:
            return
        # Whatever is on screen belongs to the previous settings.
        self._layers_stale = True
        if self._proc_busy:
            self._pending_reconvert = True
            self._refresh_vectorize_visuals()
            return
        self._process_image(self.source_path)

    def _choose_image(self):
        """Open a file picker for common raster image formats."""
        path = filedialog.askopenfilename(
            filetypes=[
                ('Image files', '*.png *.jpg *.jpeg *.bmp *.webp *.tif *.tiff'),
            ]
        )
        if path:
            self._process_image(path)

    def _process_image(self, source=None):
        """Convert the selected image in a worker thread so the UI stays responsive.

        Only one conversion runs at a time (the underlying converter has
        no cancellation hook, so duplicates are refused rather than
        queued); a superseded result is discarded by generation number.
        All inputs are validated before any state changes.
        """
        if self._proc_busy:
            raise RuntimeError(
                'An image conversion is already running. Wait for it to '
                'finish before starting another.'
            )
        path = source or self.source_path
        if not path:
            raise ValueError('Choose an image first.')
        if not Path(path).is_file():
            raise ValueError(f'Image file not found: {path}')
        if not any(marker.enabled for marker in self.markers):
            raise ValueError('Enable at least one marker on the Marker Palette page.')
        width = parse_positive(self.val('plot_width', '140'), 'drawing width')
        if not 5.0 <= width <= 2000.0:
            raise ValueError('Drawing width must be between 5 and 2000 mm.')
        angle = parse_number(self.val('angle', '0'), 'rotation angle')
        if not -360.0 <= angle <= 360.0:
            raise ValueError('Rotation angle must be between -360 and 360 degrees.')
        draw_mode = self.val('draw_mode', 'colors')
        if draw_mode not in ('colors', 'bw_edges'):
            raise ValueError(f'Unknown drawing mode: {draw_mode!r}')
        bw_edges = draw_mode == 'bw_edges'
        edge_sensitivity = parse_number(
            self.val('edge_sensitivity', '50'), 'edge sensitivity')
        if not 0.0 <= edge_sensitivity <= 100.0:
            raise ValueError('Edge sensitivity must be between 0 and 100.')
        if bw_edges and convert_edges is None:
            raise RuntimeError(
                'Black & White mode is unavailable: the edge conversion '
                f'module could not be loaded ({EDGES_IMPORT_ERROR}).'
            )
        # Colour/Exact settings only gate the Colors mode; in Black &
        # White mode they are disabled in the UI and not validated.
        exact_mode = bool(self.bvar('exact_mode').get()) and not bw_edges
        exact_tolerance = 0.01
        if not bw_edges:
            exact_tolerance = parse_number(
                self.val('exact_tolerance', '0.01'),
                'Exact simplify tolerance',
            )
            if not 0.0 <= exact_tolerance <= 1.0:
                raise ValueError(
                    'Exact simplify tolerance must be between 0 and 1 mm.'
                )
            if exact_mode and convert_exact is None:
                raise RuntimeError(
                    'Exact mode is unavailable: the exact conversion '
                    f'module could not be loaded ({EXACT_IMPORT_ERROR}).'
                )

        params = {
            'file': str(path),
            'markers': list(self.markers),
            'width': width,
            'angle': angle,
            'background': bool(self.bvar('skip_white').get()),
            'fill_regions': bool(self.bvar('fill_regions').get()),
            'detail': 1200,
            'exact_mode': exact_mode,
            'exact_tolerance': exact_tolerance,
            'exact_edge_cleanup': bool(self.bvar('exact_edge_cleanup').get()),
            'draw_mode': draw_mode,
            'edge_sensitivity': edge_sensitivity,
            'bw_shading': bool(self.bvar('bw_shading').get()),
            'flip_y': bool(self.bvar('flip_y').get()),
        }

        self.source_path = str(path)
        if hasattr(self, 'src_name_lbl') and self.src_name_lbl.winfo_exists():
            self.src_name_lbl.configure(text=Path(self.source_path).name)
        self._proc_gen += 1
        generation = self._proc_gen
        self._proc_busy = True
        self._conversion_mode = draw_mode
        self._pending_reconvert = False
        self._layers_stale = False
        self.var('footer_note').set(
            f"Creating {'black & white edge' if bw_edges else 'marker'} "
            f"paths for {Path(self.source_path).name}…")
        self._refresh_vectorize_visuals()

        def worker():
            """Run image conversion away from the Tkinter UI thread."""
            started = time.monotonic()
            try:
                report = None
                if params['draw_mode'] == 'bw_edges':
                    result = convert_edges(
                        params['file'], params['markers'],
                        EdgeOptions(
                            width_mm=params['width'],
                            angle_degrees=params['angle'],
                            sensitivity=params['edge_sensitivity'],
                            shading=params['bw_shading'],
                            flip_y=params['flip_y'],
                        ),
                    )
                    image = result.image
                    layers = result.layers
                    extent = result.extent
                    report = result.report
                    # Empty layers are a valid, explained outcome here
                    # (blank / low-contrast image), not an error.
                elif params['exact_mode']:
                    options = ExactOptions(
                        width_mm=params['width'],
                        angle_degrees=params['angle'],
                        ignore_paper_white=params['background'],
                        fill_wide_regions=params['fill_regions'],
                        simplify_tolerance_mm=params['exact_tolerance'],
                        edge_cleanup=params['exact_edge_cleanup'],
                        flip_y=params['flip_y'],
                    )
                    result = convert_exact(
                        params['file'], params['markers'], options,
                    )
                    image = result.image
                    layers = result.layers
                    extent = result.extent
                    report = result.report
                    if not layers or not any(layer.paths for layer in layers):
                        warnings = list(getattr(report, 'warnings', []) or [])
                        detail = (
                            '\n' + '\n'.join(f'• {w}' for w in warnings)
                            if warnings else ''
                        )
                        raise ValueError(
                            'Exact mode found no drawable layers in this '
                            'image with the enabled markers. Check the '
                            'marker palette and the paper-white setting.'
                            f'{detail}'
                        )
                else:
                    image, layers, extent = convert(
                        file=params['file'],
                        markers=params['markers'],
                        width=params['width'],
                        angle=params['angle'],
                        background=params['background'],
                        fill_regions=params['fill_regions'],
                        detail=params['detail'],
                        flip_y=params['flip_y'],
                    )
                preview = render_preview_image(layers, extent, max_px=560)
                elapsed_ms = (time.monotonic() - started) * 1000.0
                self._ui_queue.put((generation, image, layers, extent, preview, elapsed_ms, report, None))
            except Exception as error:
                self._ui_queue.put((generation, None, None, None, None, 0.0, None, error))

        self._conversion_thread = threading.Thread(target=worker, daemon=True)
        self._conversion_thread.start()

    @staticmethod
    def _exact_percent(value):
        """Format an IoU/recall/precision value as a percentage.

        Values are expected as 0..1 fractions; a value above 1 is taken
        to already be a percentage so the display stays truthful either way.
        """
        number = float(value)
        return number * 100.0 if number <= 1.0 else number

    def _exact_report_lines(self, report):
        """Return display lines for an Exact report, warnings included."""
        lines = [
            (
                f'Exact match: IoU {self._exact_percent(report.iou):.1f}% · '
                f'recall {self._exact_percent(report.recall):.1f}% · '
                f'precision {self._exact_percent(report.precision):.1f}% · '
                f'mean color error ΔE00 {float(report.color_mean_delta_e):.2f} '
                f'(max {float(report.color_max_delta_e):.2f}, '
                f'{float(getattr(report, "color_pixels_over_delta_e_10", 0.0)) * 100:.1f}% '
                f'of ink over ΔE00 10)'
            )
        ]
        clusters = getattr(report, 'gamut_clusters', None) or []
        if clusters:
            lines.append('Uncovered colours: ' + ' · '.join(
                f'{c.hex_color} ({c.percent_of_ink:.1f}% of ink, '
                f'ΔE00 {c.mean_delta_e:.1f})' for c in clusters))
        suggestion = getattr(report, 'gamut_suggestion', '') or ''
        if suggestion:
            lines.append(f'💡 {suggestion}')
        cleaned = int(getattr(report, 'edge_cleanup_pixels', 0) or 0)
        if cleaned:
            lines.append(
                f'Ambiguous edge pixels reassigned: {cleaned:,}')
        for warning in getattr(report, 'warnings', None) or []:
            lines.append(f'⚠ Exact: {warning}')
        return lines

    def _edge_report_lines(self, report):
        """Return display lines for a Black & White edge report."""
        if report.message:
            lines = [report.message]
        else:
            lines = [
                f'Black & White edges: {report.paths:,} paths · '
                f'{report.ink_length_mm / 1000.0:.2f} m of ink · '
                f'pen {report.pen_name} ({report.pen_tip_mm:g} mm) · '
                f'sensitivity {report.sensitivity:g}'
                + (' · line art centre-lines' if report.line_art_detected
                   else '')
            ]
        for warning in getattr(report, 'warnings', None) or []:
            if warning != report.message:
                lines.append(f'⚠ {warning}')
        return lines

    def _exact_footer_suffix(self, report):
        """Return a one-line report summary for the footer, warnings counted."""
        if report is None:
            return ''
        is_edge = EdgeReport is not None and isinstance(report, EdgeReport)
        try:
            summary = str(report.summary()).strip()
        except Exception:
            summary = ''
        if not summary:
            summary = (self._edge_report_lines(report)[0] if is_edge
                       else self._exact_report_lines(report)[0])
        suffix = f' {summary}'
        warnings = [
            w for w in (getattr(report, 'warnings', None) or [])
            if w != getattr(report, 'message', '')
        ]
        if warnings:
            kind = 'Black & White' if is_edge else 'Exact'
            suffix += (
                f' ⚠ {len(warnings)} {kind} warning(s) — see the '
                'conversion stats on the Load Image page.'
            )
        return suffix

    def _on_vectorize_done(self, generation, image, layers, extent, preview, elapsed_ms, report, error):
        """Update the UI after image conversion finishes."""
        if generation != self._proc_gen:
            return
        self._proc_busy = False
        self._conversion_thread = None
        # A mode/sensitivity change during conversion queues exactly
        # one follow-up conversion with the current settings.
        reconvert = bool(getattr(self, '_pending_reconvert', False)) or (
            self.source_path
            and getattr(self, '_conversion_mode', None) is not None
            and self.val('draw_mode', 'colors') != self._conversion_mode)
        self._pending_reconvert = False
        if error is not None:
            self.var('footer_note').set(f'Image conversion failed: {error}')
            self._refresh_vectorize_visuals()
            if reconvert:
                self._guard(lambda: self._process_image(self.source_path))
            else:
                messagebox.showerror('Image conversion failed', str(error))
            return

        self.original_img = image
        self.layers = layers
        # Keep only the report matching this conversion, clearing any
        # previous mode's report so it is never shown for new layers.
        is_edge = EdgeReport is not None and isinstance(report, EdgeReport)
        self.exact_report = None if is_edge else report
        self.edge_report = report if is_edge else None
        self.extent = extent
        self.vector_preview_img = preview
        self._layers_stale = False
        self._queue_signature = None
        replan_error = None
        try:
            self._replan_actions()
        except Exception as exc:
            replan_error = exc
            self.actions = []
        self._refresh_vectorize_visuals()
        # If the user navigated to Preview/Plotter during conversion,
        # repaint that canvas with the fresh layers immediately.
        if self.canvas is not None and self.canvas.winfo_exists():
            self._paint_canvas()
        self._persist_ui_settings(show_error=False)
        stroke_count = sum(len(layer.paths) for layer in layers)
        exact_suffix = self._exact_footer_suffix(report)
        if replan_error is not None:
            self.var('footer_note').set(
                f'Paths created, but paper planning failed: {replan_error}'
                f'{exact_suffix}'
            )
            messagebox.showerror(
                'Paper Planning Failed',
                f'The image was converted, but the drawing does not fit '
                f'the current paper settings:\n{replan_error}',
            )
        elif is_edge and not layers:
            self.var('footer_note').set(
                f'No edges to draw. {report.message}')
        elif is_edge:
            self.var('footer_note').set(
                f'Created 1 black & white edge layer '
                f'({stroke_count:,} strokes) in {elapsed_ms:.0f} ms.'
                f'{exact_suffix}'
            )
        else:
            self.var('footer_note').set(
                f'Created {len(layers)} color layers ({stroke_count:,} strokes) '
                f'in {elapsed_ms:.0f} ms.{exact_suffix}'
            )
        if reconvert:
            # Settings changed mid-conversion; the result just shown
            # is already stale, so convert again with current ones.
            self._layers_stale = True
            self._guard(lambda: self._process_image(self.source_path))

    def _refresh_vectorize_visuals(self):
        """Refresh the source image, path preview, and color layer list."""
        if self.page_id != 'Vectorize':
            return

        if hasattr(self, 'orig_lbl') and self.orig_lbl.winfo_exists():
            if self.original_img is not None:
                image = self.original_img.copy()
                image.thumbnail((420, 400), Image.Resampling.LANCZOS)
                self._orig_photo = ImageTk.PhotoImage(image)
                self.orig_lbl.configure(image=self._orig_photo, text='')
            else:
                self.orig_lbl.configure(image='', text='Load an image')

        if hasattr(self, 'vec_lbl') and self.vec_lbl.winfo_exists():
            if self._proc_busy:
                # Never leave the previous mode's preview on screen
                # while its replacement is being converted.
                self._vec_photo = None
                self.vec_lbl.configure(
                    image='',
                    text=('Tracing black & white edges…'
                          if self.val('draw_mode', 'colors') == 'bw_edges'
                          else 'Separating colours…'))
            elif self.vector_preview_img is not None:
                preview = self.vector_preview_img.copy()
                preview.thumbnail((420, 400), Image.Resampling.LANCZOS)
                self._vec_photo = ImageTk.PhotoImage(preview)
                self.vec_lbl.configure(image=self._vec_photo, text='')
            else:
                self.vec_lbl.configure(image='', text='Drawing preview appears here')

        if hasattr(self, 'vec_stats_lbl') and self.vec_stats_lbl.winfo_exists():
            if self._proc_busy:
                if self.val('draw_mode', 'colors') == 'bw_edges':
                    busy_text = 'Tracing black & white edges…'
                elif self.bvar('exact_mode').get():
                    busy_text = (
                        'Exact mode: tracing every region at maximum '
                        'fidelity…')
                else:
                    busy_text = (
                        'Separating the image into physical marker '
                        'colors…')
                self.vec_stats_lbl.configure(text=busy_text, fg=WARN)
            elif self.layers or getattr(self, 'edge_report', None) is not None:
                active_layers = [layer for layer in self.layers if layer.enabled]
                strokes = sum(len(layer.paths) for layer in active_layers)
                points = sum(len(path) for layer in active_layers for path in layer.paths)
                try:
                    start_pt = paper_start_point(
                        (0.0, 0.0),
                        (parse_positive(self.val('paper_w', '297'), 'paper width'),
                         parse_positive(self.val('paper_h', '210'), 'paper height')),
                        max(0.0, parse_number(self.val('margin', '15'), 'margin')),
                        self.profile,
                    )
                except Exception:
                    start_pt = (0.0, 0.0)
                _travel, ink, seconds = metrics(
                    self.actions, start_pt,
                    float(self.profile.get('settle_ms', 500)),
                    float(self.profile.get('travel_feed', 250)),
                    float(self.profile.get('draw_feed', 250)),
                )
                edge_report = getattr(self, 'edge_report', None)
                if edge_report is not None:
                    layer_text = '1 black & white layer (no pen swaps)'
                else:
                    layer_text = f'{len(active_layers)}/{len(self.layers)} colors'
                stats_text = (
                    f'{layer_text} · '
                    f'{strokes:,} strokes · {points:,} points · '
                    f'{self.extent[0]:.1f} × {self.extent[1]:.1f} mm · '
                    f'{ink / 1000:.2f} m drawing (~{seconds / 60:.1f} min)'
                )
                stats_fg = ACCENT
                if edge_report is not None:
                    stats_text += '\n' + '\n'.join(
                        self._edge_report_lines(edge_report)
                    )
                    if edge_report.message or edge_report.warnings:
                        stats_fg = WARN
                else:
                    report = getattr(self, 'exact_report', None)
                    if report is not None:
                        stats_text += '\n' + '\n'.join(
                            self._exact_report_lines(report)
                        )
                        if getattr(report, 'warnings', None):
                            stats_fg = WARN
                self.vec_stats_lbl.configure(text=stats_text, fg=stats_fg)
            else:
                self.vec_stats_lbl.configure(text='Load an image to begin.', fg=ACCENT)

        if hasattr(self, 'layer_strip') and self.layer_strip.winfo_exists():
            for widget in self.layer_strip.winfo_children():
                widget.destroy()
            if self._proc_busy:
                tk.Label(
                    self.layer_strip,
                    text='Converting with the current drawing mode…',
                    font=FONT_SMALL, bg=BG_CARD, fg=TEXT_DIM,
                ).pack(anchor='w', pady=4)
                return
            if not self.layers:
                edge_report = getattr(self, 'edge_report', None)
                tk.Label(
                    self.layer_strip,
                    text=(edge_report.message if edge_report is not None
                          and edge_report.message
                          else 'No drawing layers yet.'),
                    font=FONT_SMALL, bg=BG_CARD, fg=TEXT_DIM,
                    wraplength=700, justify='left',
                ).pack(anchor='w', pady=4)
                return

            for layer in self.layers:
                pill = tk.Frame(
                    self.layer_strip, bg=BG_SUBCARD,
                    highlightbackground=BORDER, highlightthickness=1,
                )
                pill.pack(side='left', padx=4, pady=3)
                swatch = tk.Frame(pill, width=16, height=28, bg=layer.color)
                swatch.pack(side='left', padx=(6, 6), pady=4)
                swatch.pack_propagate(False)
                info = tk.Frame(pill, bg=BG_SUBCARD)
                info.pack(side='left', padx=(0, 6), pady=2)
                enabled = tk.BooleanVar(value=layer.enabled)

                def toggle_layer(current_layer=layer, variable=enabled):
                    """Enable or disable one marker layer and refresh the preview."""
                    current_layer.enabled = bool(variable.get())
                    self._replan_actions()
                    self.vector_preview_img = render_preview_image(self.layers, self.extent, max_px=560)
                    self._refresh_vectorize_visuals()

                tk.Checkbutton(
                    info, text=f'{layer.name} ({len(layer.paths)})',
                    variable=enabled, command=lambda: self._guard(toggle_layer),
                    bg=BG_SUBCARD, fg=TEXT_MAIN, selectcolor=BG_INPUT,
                    activebackground=BG_SUBCARD, font=FONT_BOLD,
                    highlightthickness=0, bd=0, cursor='hand2',
                ).pack(anchor='w')
                tk.Label(
                    info, text=layer.color, font=('Consolas', 8),
                    bg=BG_SUBCARD, fg=TEXT_MUTED,
                ).pack(anchor='w')

    def _goto_preview(self):
        """Move to the preview page after an image has been converted."""
        if self._proc_busy:
            raise RuntimeError(
                'Image conversion is still running. Wait for it to finish '
                'before previewing.'
            )
        if self._layers_stale:
            raise RuntimeError(
                'The marker palette or conversion settings changed since '
                'the paths were created. Create the drawing paths again first.'
            )
        if not self.layers:
            edge_report = getattr(self, 'edge_report', None)
            if edge_report is not None and edge_report.message:
                raise ValueError(edge_report.message)
            if self.source_path:
                self._process_image(self.source_path)
                self.var('footer_note').set(
                    'Creating drawing paths — preview will be ready when '
                    'conversion finishes.'
                )
                return
            raise ValueError('Load and convert an image first.')
        self._replan_actions()
        self.show_page('Preview')
