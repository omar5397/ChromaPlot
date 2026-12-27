"""Live machine controls, plotting, and marker-change prompts."""

from ._ui_shared import *  # Shared Tkinter widgets, project services, and theme values.


class PlotterPageMixin:
    """Reusable methods for the live machine controls, plotting, and marker-change prompts."""

    def _build_plotter_page(self):
        """Build the plotter page interface."""
        root = tk.Frame(self.body, bg=BG_APP)
        root.pack(fill='both', expand=True, padx=14, pady=12)
        root.grid_rowconfigure(1, weight=1)
        root.grid_columnconfigure(0, weight=0)
        root.grid_columnconfigure(1, weight=1)

        # Execution Header Card
        top = self._card(root, 'Draw the Picture', 'The plotter pauses between colors so you can change the marker by hand.')
        top.grid(row=0, column=0, columnspan=2, sticky='ew', pady=(0, 10))
        ti = tk.Frame(top, bg=BG_CARD)
        ti.pack(fill='x', padx=14, pady=(4, 12))

        brow = tk.Frame(ti, bg=BG_CARD)
        brow.pack(fill='x')
        FlatButton(brow, '▶ Start Drawing', command=lambda: self._guard(self._start_plot), style='primary', padx=14).pack(side='left', padx=(0, 8))
        FlatButton(brow, '⏸ Pause', command=lambda: self._guard(self.controller.pause_job), style='neutral', padx=12).pack(side='left', padx=(0, 8))
        FlatButton(brow, '⏯ Resume', command=lambda: self._guard(self.controller.resume_job), style='blue', padx=12).pack(side='left', padx=(0, 8))
        FlatButton(brow, '⏹ Stop Drawing', command=lambda: self._guard(self.controller.abort_job), style='danger', padx=12).pack(side='left', padx=(0, 14))
        FlatButton(brow, '📐 Calibration Pattern', command=lambda: self._guard(self._start_calibration), style='blue', padx=12).pack(side='left', padx=(0, 8))

        self.active_layer_lbl = tk.Label(brow, text='', font=FONT_BOLD, bg=BG_CARD, fg=ACCENT)
        self.active_layer_lbl.pack(side='right')

        p_row = tk.Frame(ti, bg=BG_CARD)
        p_row.pack(fill='x', pady=(10, 0))
        tk.Label(p_row, textvariable=self.var('plot_progress_txt'), font=FONT_BOLD, bg=BG_CARD, fg=TEXT_MAIN).pack(anchor='w')
        self.progress_bar = ttk.Progressbar(p_row, style='Teal.Horizontal.TProgressbar', mode='determinate', maximum=100)
        self.progress_bar.pack(fill='x', pady=(4, 0))

        # Left Panel: Manual Jog + Layer Queue
        left = tk.Frame(root, width=320, bg=BG_APP)
        left.grid(row=1, column=0, sticky='ns', padx=(0, 10))
        left.grid_propagate(False)

        jog_card = self._card(left, 'Move the Machine and Test the Pen')
        jog_card.pack(fill='x', pady=(0, 8))
        ji = tk.Frame(jog_card, bg=BG_CARD)
        ji.pack(fill='x', padx=12, pady=(2, 10))

        step_row = tk.Frame(ji, bg=BG_CARD)
        step_row.pack(fill='x', pady=3)
        tk.Label(step_row, text='Step (mm):', font=FONT_SMALL, bg=BG_CARD, fg=TEXT_MUTED).pack(side='left')
        for stp in ('0.5', '1', '5', '10', '50'):
            FlatButton(step_row, stp, command=lambda s=stp: self._guard(lambda: self.var('jog_step').set(s)), style='neutral', padx=6, pady=2, font=FONT_SMALL).pack(side='left', padx=2)
        self._entry_row(ji, 'Active step (mm)', 'jog_step', width=8)
        self._entry_row(ji, 'Jog feed (mm/min)', 'jog_feed', width=8)

        dpad = tk.Frame(ji, bg=BG_SUBCARD, highlightbackground=BORDER_SOFT, highlightthickness=1)
        dpad.pack(pady=8)
        # Direction labels follow the machine's requested manual mapping:
        # R = right, L = left, B = forward (+Y), F = backward (-Y).
        for r, col, txt, dx, dy in (
            (0, 1, 'B · FORWARD ↑', 0, 1),
            (1, 0, 'L · LEFT ←', -1, 0),
            (1, 1, 'Go to Start', 0, 0),
            (1, 2, 'R · RIGHT →', 1, 0),
            (2, 1, 'F · BACKWARD ↓', 0, -1),
        ):
            if dx == 0 and dy == 0:
                FlatButton(dpad, txt, command=lambda: self._guard(self.controller.go_home_xy), style='blue', padx=8, pady=6, font=FONT_SMALL).grid(row=r, column=col, padx=4, pady=4)
            else:
                FlatButton(dpad, txt, command=lambda x=dx, y=dy: self._guard(lambda: self._jog_dir(x, y)), style='neutral', padx=10, pady=6, font=FONT_SMALL).grid(row=r, column=col, padx=4, pady=4)

        p_btns = tk.Frame(ji, bg=BG_CARD)
        p_btns.pack(fill='x', pady=4)
        FlatButton(p_btns, 'Pen Up', command=lambda: self._guard(self.controller.pen_up), style='primary', padx=10, pady=4).pack(side='left', expand=True, fill='x', padx=(0, 4))
        FlatButton(p_btns, 'Pen Down', command=lambda: self._guard(self.controller.pen_down), style='neutral', padx=10, pady=4).pack(side='left', expand=True, fill='x', padx=(4, 0))

        origin_row = tk.Frame(ji, bg=BG_CARD)
        origin_row.pack(fill='x', pady=(4, 0))
        FlatButton(origin_row, 'Set Drawing Origin', command=lambda: self._guard(self.controller.set_zero), style='neutral', padx=6, pady=4, font=FONT_SMALL).pack(side='left', expand=True, fill='x')

        # Layer Queue Card
        q_card = self._card(left, 'Drawing Colors')
        q_card.pack(fill='both', expand=True)
        q_wrap, q_in = self._scrollable(q_card, bg=BG_CARD)
        q_wrap.pack(fill='both', expand=True, padx=10, pady=(2, 10))
        self.queue_frame = q_in
        self._refresh_layer_queue()

        # Right Live Canvas
        self._build_canvas_widget(root).grid(row=1, column=1, sticky='nsew')
        self.after(60, lambda: self._guard(self._fit_canvas))

    def _jog_dir(self, dx, dy):
        """Move the machine in the selected jog direction."""
        step = parse_positive(self.val('jog_step', '5'), 'jog step')
        if step > MAX_JOG_STEP_MM:
            raise ValueError(f'Jog step must be at most {MAX_JOG_STEP_MM:g} mm.')
        feed = parse_positive(self.val('jog_feed', '250'), 'jog feed')
        if feed > MAX_JOG_FEED_MM_MIN:
            raise ValueError(
                f'Jog feed must be at most {MAX_JOG_FEED_MM_MIN:g} mm/min.'
            )
        max_rate = float(self.profile.get('max_rate', 250.0))
        if feed > max_rate:
            self.var('footer_note').set(
                f'Jog feed capped to the maximum axis speed {max_rate:g} mm/min.'
            )
        self.controller.jog(dx * step, dy * step, feed)
        self._persist_ui_settings(show_error=False)

    def _start_plot(self):
        """Start plot, refusing stale layers or a running conversion."""
        self._check_can_plot()
        if not self.controller.is_connected():
            raise ValueError('Connect to GRBL or Simulation in the header bar first.')
        self._replan_actions()
        if not self.actions:
            raise ValueError(
                'No drawable paths inside the paper area. Check the paper '
                'size, margin, and drawing width.'
            )
        if self.controller.mode == 'Hardware':
            active_n = sum(1 for layer in self.layers if layer.enabled and layer.paths)
            if not messagebox.askyesno(
                'Start Drawing on the Machine',
                f'Stream {active_n} color layer(s) ({len(self.actions):,} '
                f'actions) to {self.val("com_port")}?',
            ):
                return
        self.controller.profile = dict(self.profile)
        self.controller.start_job(self.layers, self.actions)
        self._queue_signature = None
        self._paint_canvas()
        self.var('footer_note').set('Drawing started.')

    def _start_calibration(self):
        """Draw the mechanical calibration pattern (100 mm square etc.).

        Runs as an ordinary single-layer job through the same safe
        streaming path as a drawing; it does not touch the loaded
        picture's layers.
        """
        if not self.controller.is_connected():
            raise ValueError('Connect to GRBL or Simulation in the header bar first.')
        pw = parse_positive(self.val('paper_w', '297'), 'paper width')
        ph = parse_positive(self.val('paper_h', '210'), 'paper height')
        mg = parse_number(self.val('margin', '15'), 'margin')
        if mg < 0 or mg * 2 >= min(pw, ph):
            raise ValueError(
                'Safe margin must be at least 0 and leave a drawable area '
                'on the paper.')
        layer, actions = calibration_actions(self.profile, (pw, ph), mg)
        if self.controller.mode == 'Hardware':
            if not messagebox.askyesno(
                'Draw Calibration Pattern',
                'Draw a 100 x 100 mm square with an 80 mm circle, both '
                'diagonals and direction arrows, centred on the paper?\n\n'
                'Stay next to the machine while it draws. Afterwards '
                'measure the square sides (100.0 mm), the circle across '
                'both axes (80.0 mm) and both diagonals (141.4 mm).',
            ):
                return
        self.controller.profile = dict(self.profile)
        self.controller.start_job([layer], actions)
        self.var('footer_note').set(
            'Calibration pattern started: measure square 100.0 mm, '
            'circle 80.0 mm both axes, diagonals 141.4 mm.')

    def _refresh_layer_queue(self):
        """Refresh the layer queue display."""
        if not hasattr(self, 'queue_frame') or not self.queue_frame.winfo_exists():
            return
        for w in self.queue_frame.winfo_children():
            w.destroy()
        for idx, lyr in enumerate(self.layers):
            if not lyr.enabled:
                continue
            st = self.controller.layer_statuses.get(idx, 'Pending')
            col_st = ACCENT if st == 'Drawing' else (SUCCESS if st == 'Done' else (WARN if st == 'Skipped' else TEXT_DIM))
            row = tk.Frame(self.queue_frame, bg=BG_SUBCARD)
            row.pack(fill='x', pady=2)
            tk.Frame(row, width=12, height=18, bg=lyr.color or '#18181b').pack(side='left', padx=(6, 6), pady=4)
            tk.Label(row, text=lyr.name, font=FONT_SMALL, bg=BG_SUBCARD, fg=TEXT_MAIN).pack(side='left')
            tk.Label(row, text=st.upper(), font=('Segoe UI', 8, 'bold'), bg=BG_SUBCARD, fg=col_st).pack(side='right', padx=8)
        self._queue_signature = (
            tuple(sorted(self.controller.layer_statuses.items())),
            self.controller.current_layer_idx,
            len(self.layers),
            tuple(bool(layer.enabled) for layer in self.layers),
        )

    def _show_pen_swap_modal(self):
        """Show the pen swap modal."""
        if self._swap_modal is not None and self._swap_modal.winfo_exists():
            return
        fin = self.controller.swap_finished_layer or Layer('Previous Color', '#64748b', [])
        nxt = self.controller.swap_next_layer or Layer('Next Color', '#18181b', [])
        strokes = self.controller.swap_finished_strokes
        done_count = sum(1 for st in self.controller.layer_statuses.values() if st in ('Done', 'Skipped'))
        total_count = max(1, self.controller.total_layers)
        tip = next((m.tip_mm for m in self.markers if m.name == nxt.name or m.hex_color.lower() == (nxt.color or '').lower()), None)

        pop = tk.Toplevel(self)
        self._swap_modal = pop
        pop.title('Swap Felt-Tip Marker')
        pop.configure(bg=BG_CARD)
        pop.resizable(False, False)
        pop.transient(self)
        pop.grab_set()

        # Center over main window
        self.update_idletasks()
        pw, ph = 470, 340
        px = self.winfo_x() + (self.winfo_width() - pw) // 2
        py = self.winfo_y() + (self.winfo_height() - ph) // 2
        pop.geometry(f'{pw}x{ph}+{max(0, px)}+{max(0, py)}')

        tk.Label(pop, text=f'PEN SWAP · LAYER {min(done_count + 1, total_count)} OF {total_count}', font=('Segoe UI', 10, 'bold'), bg=BG_CARD, fg=WARN).pack(pady=(18, 4))
        tk.Label(
            pop,
            text=f'{fin.name} layer finished ({strokes:,} strokes).',
            font=FONT_H1, bg=BG_CARD, fg=TEXT_MAIN,
        ).pack(padx=20)

        box = tk.Frame(pop, bg=BG_SUBCARD, highlightbackground=BORDER, highlightthickness=1)
        box.pack(fill='x', padx=24, pady=16)

        tk.Label(box, text='PLEASE INSERT NEXT MARKER:', font=('Segoe UI', 9, 'bold'), bg=BG_SUBCARD, fg=TEXT_MUTED).pack(pady=(10, 6))
        mid = tk.Frame(box, bg=BG_SUBCARD)
        mid.pack(pady=(0, 12))
        sw = tk.Frame(mid, width=44, height=44, bg=nxt.color or '#18181b', highlightbackground='#ffffff', highlightthickness=2)
        sw.pack(side='left', padx=(0, 12))
        sw.pack_propagate(False)
        info = tk.Frame(mid, bg=BG_SUBCARD)
        info.pack(side='left')
        tk.Label(info, text=nxt.name, font=('Segoe UI', 15, 'bold'), bg=BG_SUBCARD, fg=TEXT_MAIN).pack(anchor='w')
        tip_txt = f'  ·  {tip:.1f} mm tip' if tip is not None else ''
        tk.Label(info, text=f'{nxt.color}{tip_txt}  ·  {len(nxt.paths):,} strokes', font=FONT_MONO, bg=BG_SUBCARD, fg=ACCENT).pack(anchor='w')

        tk.Label(
            pop,
            text='Pen is raised (UP) and all G-code streaming is paused.\nSwap the felt-tip marker on your DrawBot, then click Continue.',
            font=FONT_SMALL, bg=BG_CARD, fg=TEXT_MUTED, justify='center',
        ).pack(padx=20, pady=(0, 14))

        btns = tk.Frame(pop, bg=BG_CARD)
        btns.pack(pady=(0, 18))

        def _cont():
            """Continue the drawing job after the user confirms the next marker."""
            pop.destroy()
            self._swap_modal = None
            self.controller.confirm_pen_swap()
            self._refresh_layer_queue()

        def _skip():
            """Skip the marker layer that is waiting for confirmation."""
            pop.destroy()
            self._swap_modal = None
            self.controller.skip_next_layer()
            self._refresh_layer_queue()

        def _abort():
            """Abort the drawing job from the marker-change dialog."""
            pop.destroy()
            self._swap_modal = None
            self.controller.abort_job()
            self._refresh_layer_queue()

        FlatButton(btns, f'✓ Continue ({nxt.name})', command=lambda: self._guard(_cont), style='success', padx=16, pady=8).pack(side='left', padx=6)
        FlatButton(btns, 'Skip Layer', command=lambda: self._guard(_skip), style='neutral', padx=12, pady=8).pack(side='left', padx=6)
        FlatButton(btns, 'Abort', command=lambda: self._guard(_abort), style='danger', padx=12, pady=8).pack(side='left', padx=6)
        pop.protocol('WM_DELETE_WINDOW', lambda: self._guard(_abort))
