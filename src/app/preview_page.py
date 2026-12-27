"""Preview the drawing paths before sending them to the plotter."""

from ._ui_shared import *  # Shared Tkinter widgets, project services, and theme values.


class PreviewPageMixin:
    """Build the preview canvas and start the prepared drawing."""

    def _build_preview_page(self):
        """Build the preview page interface."""
        try:
            self._replan_actions()
        except Exception as exc:
            self.var('footer_note').set(f'Paper settings error: {exc}')
        root = tk.Frame(self.body, bg=BG_APP)
        root.pack(fill='both', expand=True, padx=14, pady=12)
        root.grid_rowconfigure(1, weight=1)
        root.grid_columnconfigure(0, weight=1)
        root.grid_columnconfigure(1, weight=0)

        bar = self._card(root)
        bar.grid(row=0, column=0, columnspan=2, sticky='ew', pady=(0, 10))
        bi = tk.Frame(bar, bg=BG_CARD)
        bi.pack(fill='x', padx=12, pady=8)

        FlatButton(bi, 'Fit Sheet', command=lambda: self._guard(self._fit_canvas), style='neutral').pack(side='left', padx=(0, 6))
        FlatButton(bi, 'Zoom +', command=lambda: self._guard(lambda: self._zoom_step(1.25)), style='neutral').pack(side='left', padx=(0, 6))
        FlatButton(bi, 'Zoom −', command=lambda: self._guard(lambda: self._zoom_step(0.8)), style='neutral').pack(side='left', padx=(0, 12))

        tk.Checkbutton(
            bi, text='Show travel', variable=self.bvar('show_travel'), command=lambda: self._guard(self._paint_canvas),
            bg=BG_CARD, fg=TEXT_MAIN, selectcolor=BG_INPUT, activebackground=BG_CARD, font=FONT_BODY, highlightthickness=0, bd=0,
        ).pack(side='left', padx=(0, 10))
        tk.Checkbutton(
            bi, text='Paper sheet', variable=self.bvar('show_frame'), command=lambda: self._guard(self._paint_canvas),
            bg=BG_CARD, fg=TEXT_MAIN, selectcolor=BG_INPUT, activebackground=BG_CARD, font=FONT_BODY, highlightthickness=0, bd=0,
        ).pack(side='left')

        FlatButton(bi, '▶ One-Click Plot', command=lambda: self._guard(self._one_click_plot), style='primary').pack(side='right')
        FlatButton(bi, '4 · Plotter →', command=lambda: self._guard(lambda: self.show_page('Plotter')), style='neutral').pack(side='right', padx=(0, 8))

        self._build_canvas_widget(root).grid(row=1, column=0, sticky='nsew', padx=(0, 10))

        # Inspector
        insp = self._card(root, 'Toolpath & Color Layers')
        insp.grid(row=1, column=1, sticky='ns')
        insp.configure(width=270)
        insp.grid_propagate(False)

        if self.actions:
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
            trv, ink, sec = metrics(
                self.actions, start_pt,
                float(self.profile.get('settle_ms', 500)),
                float(self.profile.get('travel_feed', 250)),
                float(self.profile.get('draw_feed', 250)),
            )
            st_txt = (
                f'Ink distance:    {ink / 1000:.2f} m\n'
                f'Travel distance: {trv / 1000:.2f} m\n'
                f'Est. duration:   ~{sec / 60:.1f} min (excl. swaps)\n'
                f'Total actions:   {len(self.actions):,}'
            )
        else:
            st_txt = 'No drawing paths yet.\nLoad and convert an image first.'
        tk.Label(insp, text=st_txt, font=FONT_MONO, bg=BG_CARD, fg=TEXT_MUTED, justify='left').pack(anchor='w', padx=14, pady=(4, 10))

        sw_wrap, sw_in = self._scrollable(insp, bg=BG_CARD)
        sw_wrap.pack(fill='both', expand=True, padx=10, pady=(0, 10))
        for idx, lyr in enumerate(self.layers):
            row = tk.Frame(sw_in, bg=BG_SUBCARD)
            row.pack(fill='x', pady=3)
            tk.Frame(row, width=14, height=22, bg=lyr.color or '#18181b').pack(side='left', padx=(8, 6), pady=5)
            en_v = tk.BooleanVar(value=lyr.enabled)

            def _tog(l=lyr, v=en_v):
                """Update the selected option and rebuild the preview when needed."""
                l.enabled = bool(v.get())
                self._replan_actions()
                self._paint_canvas()

            tk.Checkbutton(
                row, text=f'{idx + 1}. {lyr.name} ({len(lyr.paths)})', variable=en_v, command=lambda: self._guard(_tog),
                bg=BG_SUBCARD, fg=TEXT_MAIN, selectcolor=BG_INPUT, activebackground=BG_SUBCARD,
                font=FONT_SMALL, highlightthickness=0, bd=0,
            ).pack(side='left', pady=4)

        self.after(60, lambda: self._guard(self._fit_canvas))

    def _one_click_plot(self):
        """Inspect → connect (offline by default) → stream in one action."""
        self._check_can_plot()
        self._replan_actions()
        if not self.actions:
            raise ValueError(
                'No drawable paths inside the paper area. Check the paper '
                'size, margin, and drawing width.'
            )
        if not self.controller.is_connected():
            self._toggle_connect()  # starts the built-in GRBL simulator
        self.show_page('Plotter')
        self._start_plot()

    def _build_canvas_widget(self, parent):
        """Build the canvas widget interface."""
        wrap = tk.Frame(parent, bg=CANVAS_MAT, highlightbackground=BORDER, highlightthickness=1)
        self.canvas = tk.Canvas(wrap, bg=CANVAS_MAT, highlightthickness=0, cursor='hand2')
        self.canvas.pack(fill='both', expand=True, padx=4, pady=4)
        self.canvas.bind('<MouseWheel>', self._on_canvas_wheel)
        self.canvas.bind('<ButtonPress-1>', lambda e: setattr(self, '_drag_anchor', (e.x, e.y)))
        self.canvas.bind('<ButtonRelease-1>', lambda _e: setattr(self, '_drag_anchor', None))
        self.canvas.bind('<B1-Motion>', self._on_canvas_drag)
        return wrap

    def _world_to_screen(self, pt):
        """Convert world coordinates to screen coordinates."""
        return (self.pan[0] + pt[0] * self.zoom, self.pan[1] - pt[1] * self.zoom)

    def _fit_canvas(self):
        """Fit the canvas to the available area."""
        if self.canvas is None or not self.canvas.winfo_exists():
            return
        w = max(220, self.canvas.winfo_width())
        h = max(220, self.canvas.winfo_height())
        try:
            pw = parse_positive(self.val('paper_w', '297'), 'paper width')
            ph = parse_positive(self.val('paper_h', '210'), 'paper height')
        except ValueError as exc:
            self.var('footer_note').set(f'Paper settings error: {exc}')
            return
        scale = min((w - 50) / max(1.0, pw), (h - 50) / max(1.0, ph))
        self.zoom = max(0.3, scale)
        self.pan = [w * 0.5 - (pw * 0.5) * self.zoom,
                    h * 0.5 + (ph * 0.5) * self.zoom]
        self._paint_canvas()

    def _zoom_step(self, factor):
        """Adjust the zoom level."""
        if self.canvas is None or not self.canvas.winfo_exists():
            return
        cx = self.canvas.winfo_width() * 0.5
        cy = self.canvas.winfo_height() * 0.5
        nz = max(0.25, min(25.0, self.zoom * factor))
        r = nz / max(1e-6, self.zoom)
        self.pan[0] = cx - (cx - self.pan[0]) * r
        self.pan[1] = cy - (cy - self.pan[1]) * r
        self.zoom = nz
        self._paint_canvas()

    def _on_canvas_wheel(self, e):
        """Handle the canvas wheel event."""
        factor = 1.15 if e.delta > 0 else 1.0 / 1.15
        nz = max(0.25, min(25.0, self.zoom * factor))
        r = nz / max(1e-6, self.zoom)
        self.pan[0] = e.x - (e.x - self.pan[0]) * r
        self.pan[1] = e.y - (e.y - self.pan[1]) * r
        self.zoom = nz
        self._paint_canvas()

    def _on_canvas_drag(self, e):
        """Handle the canvas drag event."""
        if self._drag_anchor is None:
            self._drag_anchor = (e.x, e.y)
            return
        self.pan[0] += e.x - self._drag_anchor[0]
        self.pan[1] += e.y - self._drag_anchor[1]
        self._drag_anchor = (e.x, e.y)
        self._paint_canvas()

    def _paint_canvas(self):
        """Draw the preview canvas, surfacing errors instead of dying."""
        try:
            self._paint_canvas_inner()
        except Exception as exc:
            message = f'Preview error: {exc}'
            if message != self._paint_error:
                self._paint_error = message
                self.var('footer_note').set(message)

    def _paint_canvas_inner(self):
        """Draw the current canvas on the canvas."""
        cv = self.canvas
        if cv is None or not cv.winfo_exists():
            return
        cv.delete('all')
        self._plot_stroke_ids = []

        pw = parse_positive(self.val('paper_w', '297'), 'paper width')
        ph = parse_positive(self.val('paper_h', '210'), 'paper height')
        mg = max(0.0, parse_number(self.val('margin', '15'), 'margin'))

        if self.bvar('show_frame').get():
            x0, y1 = self._world_to_screen((0.0, 0.0))
            x1, y0 = self._world_to_screen((pw, ph))
            cv.create_rectangle(x0 + 5, y0 + 5, x1 + 5, y1 + 5, fill='#04060a', outline='')
            cv.create_rectangle(x0, y0, x1, y1, fill=CANVAS_PAPER, outline='#334155', width=1.5)
            mx0, my1 = self._world_to_screen((mg, mg))
            mx1, my0 = self._world_to_screen((pw - mg, ph - mg))
            cv.create_rectangle(mx0, my0, mx1, my1, outline='#cbd5e1', dash=(3, 4))

        # Mark the shared start and pen-swap location on the paper preview.
        start_pt = paper_start_point((0.0, 0.0), (pw, ph), mg, self.profile)
        sx, sy = self._world_to_screen(start_pt)
        marker_r = max(4.0, min(7.0, self.zoom * 0.8))
        cv.create_oval(sx - marker_r, sy - marker_r, sx + marker_r, sy + marker_r,
                       fill='#16a34a', outline='#ffffff', width=1.5, tags='start_point')
        cv.create_text(sx, sy - marker_r - 5, text='START / PEN SWAP',
                       fill='#15803d', anchor='s', font=('Segoe UI', 8, 'bold'),
                       tags='start_point')

        if not self.actions:
            return

        show_trv = bool(self.bvar('show_travel').get())
        cur = self._world_to_screen((0.0, 0.0))
        run_pts = []
        run_layer = -1

        def flush():
            """Refresh the preview canvas after the visible layers change."""
            nonlocal run_pts, run_layer
            if len(run_pts) >= 4:
                layer = (self.layers[run_layer]
                         if 0 <= run_layer < len(self.layers) else None)
                col = layer.color if layer is not None and layer.color else '#18181b'
                # True tip width in screen pixels, so hatch fill reads
                # as filled exactly when the real ink would overlap.
                tip = float(getattr(layer, 'tip_mm', 0.8) or 0.8)
                sw = max(1.0, tip * self.zoom)
                if all(run_pts[i] == run_pts[0] and run_pts[i + 1] == run_pts[1]
                       for i in range(0, len(run_pts), 2)):
                    r = sw / 2.0
                    iid = cv.create_oval(
                        run_pts[0] - r, run_pts[1] - r,
                        run_pts[0] + r, run_pts[1] + r,
                        fill=col, outline='')
                else:
                    iid = cv.create_line(*run_pts, fill=col, width=sw, capstyle='round', joinstyle='round')
                self._plot_stroke_ids.append(iid)
            run_pts = []
            run_layer = -1

        for act in self.actions:
            if act.op == 'DRAW' and act.point is not None:
                sp = self._world_to_screen(act.point)
                if run_layer != act.layer or len(run_pts) >= 60:
                    if run_layer == act.layer and len(run_pts) >= 4:
                        lx, ly = run_pts[-2], run_pts[-1]
                        flush()
                        run_pts = [lx, ly, sp[0], sp[1]]
                        run_layer = act.layer
                    else:
                        flush()
                        run_pts = [cur[0], cur[1], sp[0], sp[1]]
                        run_layer = act.layer
                else:
                    run_pts.extend((sp[0], sp[1]))
                cur = sp
            elif act.op == 'TRAVEL' and act.point is not None:
                flush()
                sp = self._world_to_screen(act.point)
                if show_trv:
                    cv.create_line(cur[0], cur[1], sp[0], sp[1], fill='#94a3b8', dash=(3, 4), width=1.0)
                cur = sp
            else:
                flush()
        flush()
