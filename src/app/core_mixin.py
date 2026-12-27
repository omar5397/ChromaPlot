"""Shared window behavior: application state, navigation, connection, and shutdown."""

from ._ui_shared import *  # Shared Tkinter widgets, project services, and theme values.


class CoreMixin:
    """Reusable methods for the shared window behavior: application state, navigation, connection, and shutdown."""

    def _setup_ttk_theme(self):
        """Configure the ttk theme."""
        style = ttk.Style(self)
        style.theme_use('clam')
        style.configure('Dark.TCombobox', fieldbackground=BG_INPUT, background=BTN_NEU, foreground=TEXT_MAIN, arrowcolor=TEXT_MAIN, bordercolor=BORDER)
        style.map('Dark.TCombobox', fieldbackground=[('readonly', BG_INPUT)], selectbackground=[('readonly', BG_INPUT)], selectforeground=[('readonly', TEXT_MAIN)])
        style.configure('Teal.Horizontal.TProgressbar', troughcolor=BG_INPUT, background=ACCENT, bordercolor=BORDER_SOFT, lightcolor=ACCENT, darkcolor=ACCENT)
        style.configure('Vertical.TScrollbar', background=BTN_NEU, troughcolor=BG_APP, bordercolor=BG_APP, arrowcolor=TEXT_MUTED)
        style.configure('Horizontal.TScrollbar', background=BTN_NEU, troughcolor=BG_APP, bordercolor=BG_APP, arrowcolor=TEXT_MUTED)

    def var(self, key, default=''):
        """Create or return a Tkinter variable."""
        if key not in self.vars:
            self.vars[key] = tk.StringVar(value=str(default))
        return self.vars[key]

    def bvar(self, key, default=False):
        """Create or return a Tkinter Boolean variable."""
        if key not in self.vars:
            self.vars[key] = tk.BooleanVar(value=bool(default))
        return self.vars[key]

    def val(self, key, default=''):
        """Read a value from an application setting."""
        v = self.vars.get(key)
        return str(v.get()).strip() if v is not None else default

    def _init_vars(self):
        """Create settings, restoring persisted paper/display/conversion values."""
        profile = self.profile

        def num(key, default):
            try:
                value = float(profile.get(key, default))
            except (TypeError, ValueError):
                return str(default)
            return f'{value:g}' if value == value and abs(value) != float('inf') else str(default)

        available_ports = list_serial_ports()
        port_names = [port[0] for port in available_ports] if available_ports else ['No ports']
        self.var('conn_mode', 'Simulation')
        self.var('com_port', port_names[0])
        self.var('baud', str(int(profile.get('baud', 115200))))

        self.var('status_badge', 'OFFLINE')
        self.var('telemetry_txt', 'Not connected\nX: 0.0  Y: 0.0\nPen: UP')
        self.var('footer_note', 'Ready — load an image to begin.')

        # Image conversion settings (persisted between sessions).
        self.var('plot_width', num('plot_width', 140))
        self.var('angle', num('angle', 0))
        self.bvar('skip_white', bool(profile.get('skip_white', True)))
        self.bvar('fill_regions', bool(profile.get('fill_regions', True)))
        self.bvar('exact_mode', bool(profile.get('exact_mode', False)))
        self.bvar('exact_edge_cleanup', bool(profile.get('exact_edge_cleanup', True)))
        # Restore the Exact tolerance, falling back to the default when the
        # saved value is not a number inside the valid 0..1 mm range.
        try:
            exact_tol = float(profile.get('exact_tolerance', 0.01))
        except (TypeError, ValueError):
            exact_tol = 0.01
        if not 0.0 <= exact_tol <= 1.0:  # also rejects NaN
            exact_tol = 0.01
        self.var('exact_tolerance', f'{exact_tol:g}')
        # Drawing mode: colour layers, or black & white edges only.
        draw_mode = profile.get('draw_mode', 'colors')
        self.var('draw_mode', draw_mode if draw_mode in ('colors', 'bw_edges')
                 else 'colors')
        try:
            edge_sens = float(profile.get('edge_sensitivity', 50.0))
        except (TypeError, ValueError):
            edge_sens = 50.0
        if not 0.0 <= edge_sens <= 100.0:  # also rejects NaN
            edge_sens = 50.0
        self.vars['edge_sensitivity'] = tk.DoubleVar(value=edge_sens)
        self.bvar('bw_shading', bool(profile.get('bw_shading', True)))
        self.bvar('flip_y', bool(profile.get('flip_y', False)))

        # Paper placement settings (persisted between sessions).
        preset = profile.get('paper_preset', 'A4 Landscape (297 x 210 mm)')
        self.var('paper_preset', preset if preset in PAPER_PRESETS else 'Custom')
        self.var('paper_w', num('paper_w', 297))
        self.var('paper_h', num('paper_h', 210))
        self.var('margin', num('margin', 15))
        self.bvar('center_art', bool(profile.get('center_art', True)))
        self.var('off_x', num('off_x', 0))
        self.var('off_y', num('off_y', 0))
        self.bvar('show_travel', bool(profile.get('show_travel', False)))
        self.bvar('show_frame', bool(profile.get('show_frame', True)))

        # Simple manual movement and plot progress controls.
        self.var('jog_step', num('jog_step', 5))
        self.var('jog_feed', num('jog_feed', 250))
        self.var('plot_progress_txt', 'Idle — 0%')

        # Pen and drawing settings. Machine steps/mm stay in the saved profile.
        for key in ('pen_up_s', 'pen_down_s', 'settle_ms', 'travel_feed', 'draw_feed',
                    'max_rate', 'acceleration'):
            self.var(f'cfg_{key}', str(profile.get(key, '')))
        self.bvar('cfg_park_on_swap', bool(profile.get('park_on_swap', True)))

        # Custom marker fields.
        self.var('new_m_name', 'Teal Marker')
        self.var('new_m_hex', '#0d9488')
        self.var('new_m_tip', '0.8')

        # Editing conversion inputs makes existing layers stale; editing
        # paper placement replans (debounced) so the preview never lies.
        for key in ('plot_width', 'angle', 'skip_white', 'fill_regions',
                    'exact_mode', 'exact_tolerance', 'exact_edge_cleanup',
                    'draw_mode', 'edge_sensitivity', 'bw_shading', 'flip_y'):
            self.vars[key].trace_add(
                'write', lambda *_args: self._mark_conversion_stale()
            )
        for key in ('paper_w', 'paper_h', 'margin', 'off_x', 'off_y', 'center_art'):
            self.vars[key].trace_add(
                'write', lambda *_args: self._schedule_replan()
            )
        for key in ('show_travel', 'show_frame'):
            self.vars[key].trace_add(
                'write', lambda *_args: self._schedule_replan(repaint_only=True)
            )

    def _card(self, parent, title=None, subtitle=None, bg=BG_CARD):
        """Create a styled section card."""
        outer = tk.Frame(parent, bg=bg, highlightbackground=BORDER, highlightthickness=1)
        if title:
            hdr = tk.Frame(outer, bg=bg)
            hdr.pack(fill='x', padx=14, pady=(10, 4))
            tk.Label(hdr, text=title, font=FONT_H2, bg=bg, fg=TEXT_MAIN).pack(anchor='w')
            if subtitle:
                tk.Label(hdr, text=subtitle, font=FONT_SMALL, bg=bg, fg=TEXT_MUTED).pack(anchor='w', pady=(1, 0))
        return outer

    def _scrollable(self, parent, bg=BG_APP):
        """Create a scrollable container."""
        wrap = tk.Frame(parent, bg=bg)
        canvas = tk.Canvas(wrap, bg=bg, highlightthickness=0, bd=0)
        vsb = ttk.Scrollbar(wrap, orient='vertical', command=canvas.yview)
        inner = tk.Frame(canvas, bg=bg)
        win_id = canvas.create_window((0, 0), window=inner, anchor='nw')
        canvas.configure(yscrollcommand=vsb.set)

        inner.bind('<Configure>', lambda _e: canvas.configure(scrollregion=canvas.bbox('all')))
        canvas.bind('<Configure>', lambda e: canvas.itemconfigure(win_id, width=e.width))

        def _on_wheel(e):
            """Handle mouse-wheel scrolling inside the current page."""
            if canvas.winfo_exists():
                canvas.yview_scroll(int(-1 * (e.delta / 120)), 'units')

        canvas.bind('<Enter>', lambda _e: canvas.bind_all('<MouseWheel>', _on_wheel))
        canvas.bind('<Leave>', lambda _e: canvas.unbind_all('<MouseWheel>'))

        vsb.pack(side='right', fill='y')
        canvas.pack(side='left', fill='both', expand=True)
        return wrap, inner

    def _entry_row(self, parent, label, key, width=10, bg=BG_CARD):
        """Create a labeled text-entry row."""
        row = tk.Frame(parent, bg=bg)
        row.pack(fill='x', pady=3)
        tk.Label(row, text=label, font=FONT_BODY, bg=bg, fg=TEXT_MUTED).pack(side='left')
        ent = tk.Entry(
            row, textvariable=self.var(key), width=width,
            bg=BG_INPUT, fg=TEXT_MAIN, insertbackground=TEXT_MAIN,
            relief='flat', highlightthickness=1, highlightbackground=BORDER, highlightcolor=ACCENT,
            font=FONT_BODY, justify='right',
        )
        ent.pack(side='right', ipady=3)
        return ent

    def _combo_row(self, parent, label, key, values, callback=None, width=20, bg=BG_CARD):
        """Create a labeled selection row."""
        row = tk.Frame(parent, bg=bg)
        row.pack(fill='x', pady=3)
        tk.Label(row, text=label, font=FONT_BODY, bg=bg, fg=TEXT_MUTED).pack(side='left')
        cb = ttk.Combobox(row, textvariable=self.var(key), values=list(values), state='readonly', width=width, style='Dark.TCombobox', font=FONT_BODY)
        cb.pack(side='right')
        if callback:
            cb.bind('<<ComboboxSelected>>', lambda _e: self._guard(lambda: callback(self.val(key))))
        return cb

    def _check_row(self, parent, text, bkey, command=None, bg=BG_CARD):
        """Create a labeled checkbox row."""
        chk = tk.Checkbutton(
            parent, text=text, variable=self.bvar(bkey),
            command=(lambda: self._guard(command)) if command else None,
            bg=bg, fg=TEXT_MAIN, selectcolor=BG_INPUT, activebackground=bg, activeforeground=TEXT_MAIN,
            font=FONT_BODY, highlightthickness=0, bd=0, anchor='w', cursor='hand2',
        )
        chk.pack(fill='x', pady=2)
        return chk

    def _guard(self, fn):
        """Run an action safely and report any error to the user."""
        try:
            fn()
        except Exception as exc:
            self.var('footer_note').set(f'Error: {exc}')
            try:
                messagebox.showerror('ChromaPlot Studio', str(exc))
            except Exception:
                pass

    def _mark_conversion_stale(self):
        """Mark converted layers stale after conversion settings change."""
        if self.layers and not self._proc_busy:
            self._layers_stale = True
            # The Exact report describes the previous settings; do not keep
            # presenting it as the match quality of the current settings.
            had_report = (getattr(self, 'exact_report', None) is not None
                          or getattr(self, 'edge_report', None) is not None)
            self.exact_report = None
            self.edge_report = None
            if had_report:
                self._guard(self._refresh_vectorize_visuals)
            self.var('footer_note').set(
                'Conversion settings changed — create the drawing paths '
                'again before plotting.'
            )

    def _invalidate_layers(self, reason):
        """Drop converted layers that no longer match the palette/settings."""
        had_layers = bool(self.layers)
        self.layers = []
        self.exact_report = None
        self.edge_report = None
        self.actions = []
        self.vector_preview_img = None
        self._layers_stale = True
        self._queue_signature = None
        if had_layers:
            self.var('footer_note').set(reason)
        if self.page_id == 'Vectorize':
            self._guard(self._refresh_vectorize_visuals)
        elif self.canvas is not None:
            self._paint_canvas()

    def _check_can_plot(self):
        """Refuse to plot stale layers or while a conversion is running."""
        if self._proc_busy:
            raise RuntimeError(
                'Image conversion is still running. Wait for it to finish '
                'before plotting, so old layers are not drawn by mistake.'
            )
        if self._layers_stale:
            raise RuntimeError(
                'The marker palette or conversion settings changed since '
                'the paths were created. Create the drawing paths again '
                'before plotting.'
            )
        if not self.layers:
            raise ValueError('Load and convert an image first.')

    def _schedule_replan(self, repaint_only=False):
        """Debounce preview replans while the user edits paper fields."""
        if self._replan_after_id is not None:
            try:
                self.after_cancel(self._replan_after_id)
            except Exception:
                pass
        self._replan_after_id = self.after(
            350, lambda: self._replan_from_trace(repaint_only)
        )

    def _replan_from_trace(self, repaint_only=False):
        """Replan/repaint after a paper/display edit, surfacing errors."""
        self._replan_after_id = None
        try:
            if not repaint_only:
                self._replan_actions()
            if self.canvas is not None and self.canvas.winfo_exists():
                self._paint_canvas()
        except Exception as exc:
            self.var('footer_note').set(f'Paper settings error: {exc}')

    def _collect_ui_settings(self):
        """Collect persistable UI settings, skipping individually invalid fields."""
        collected = {}
        preset = self.val('paper_preset')
        if preset in PAPER_PRESETS:
            collected['paper_preset'] = preset
        for key, name in (
            ('paper_w', 'paper width'), ('paper_h', 'paper height'),
            ('margin', 'safe margin'), ('off_x', 'offset X'),
            ('off_y', 'offset Y'), ('plot_width', 'drawing width'),
            ('angle', 'rotation angle'), ('jog_step', 'jog step'),
            ('jog_feed', 'jog feed'),
        ):
            try:
                collected[key] = parse_number(self.val(key), name)
            except ValueError:
                continue
        for key in ('center_art', 'show_travel', 'show_frame',
                    'skip_white', 'fill_regions', 'exact_mode',
                    'exact_edge_cleanup', 'bw_shading', 'flip_y'):
            try:
                collected[key] = bool(self.bvar(key).get())
            except Exception:
                continue
        # Exact tolerance is only persisted when inside its valid range;
        # an invalid field is skipped like the other numeric settings.
        try:
            exact_tol = parse_number(
                self.val('exact_tolerance', '0.01'),
                'Exact simplify tolerance',
            )
        except ValueError:
            exact_tol = None
        if exact_tol is not None and 0.0 <= exact_tol <= 1.0:
            collected['exact_tolerance'] = exact_tol
        draw_mode = self.val('draw_mode', 'colors')
        if draw_mode in ('colors', 'bw_edges'):
            collected['draw_mode'] = draw_mode
        try:
            edge_sens = parse_number(
                self.val('edge_sensitivity', '50'), 'edge sensitivity')
        except ValueError:
            edge_sens = None
        if edge_sens is not None and 0.0 <= edge_sens <= 100.0:
            collected['edge_sensitivity'] = edge_sens
        try:
            baud = int(parse_positive(self.val('baud', '115200'), 'baud rate'))
            collected['baud'] = baud
        except ValueError:
            pass
        # Keep the park/start point in sync with the paper geometry.
        if all(k in collected for k in ('paper_w', 'paper_h', 'margin')):
            try:
                park_x, park_y = paper_start_point(
                    (0.0, 0.0),
                    (collected['paper_w'], collected['paper_h']),
                    collected['margin'],
                    self.profile,
                )
                collected['park_x'] = park_x
                collected['park_y'] = park_y
            except Exception:
                pass
        return collected

    def _persist_ui_settings(self, show_error=True):
        """Save paper/display/rotation/jog settings for the next session."""
        try:
            candidate = dict(self.profile)
            candidate.update(self._collect_ui_settings())
            save_profile(PROFILE_PATH, candidate)
            self.profile = candidate
            return True
        except Exception as exc:
            self.var('footer_note').set(f'Could not save settings: {exc}')
            if show_error:
                try:
                    messagebox.showerror(
                        'ChromaPlot Studio', f'Could not save settings: {exc}'
                    )
                except Exception:
                    pass
            return False

    def _build_layout(self):
        """Build the layout interface."""
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(1, weight=1)

        # Left Navigation Sidebar
        sidebar = tk.Frame(self, width=230, bg=BG_SIDEBAR, highlightbackground=BORDER_SOFT, highlightthickness=1)
        sidebar.grid(row=0, column=0, rowspan=3, sticky='nsw')
        sidebar.grid_propagate(False)

        brand = tk.Frame(sidebar, bg=BG_SIDEBAR)
        brand.pack(fill='x', padx=16, pady=(16, 14))
        tk.Label(brand, text='ChromaPlot', font=('Segoe UI', 18, 'bold'), bg=BG_SIDEBAR, fg=TEXT_MAIN).pack(anchor='w')
        tk.Label(brand, text='STUDENT MULTI-COLOR PLOTTER', font=('Segoe UI', 8, 'bold'), bg=BG_SIDEBAR, fg=ACCENT).pack(anchor='w')

        step_card = tk.Frame(sidebar, bg=BG_CARD, highlightbackground=BORDER_SOFT, highlightthickness=1)
        step_card.pack(fill='x', padx=12, pady=(0, 10))
        self.step_lbl = tk.Label(step_card, text='STEP 1 / 4 · LOAD IMAGE', font=('Segoe UI', 9, 'bold'), bg=BG_CARD, fg=ACCENT)
        self.step_lbl.pack(anchor='w', padx=10, pady=(8, 2))
        tk.Label(step_card, text='Image → Markers → Preview → Draw', font=FONT_SMALL, bg=BG_CARD, fg=TEXT_DIM).pack(anchor='w', padx=10, pady=(0, 8))

        nav_wrap = tk.Frame(sidebar, bg=BG_SIDEBAR)
        nav_wrap.pack(fill='both', expand=True, padx=10)
        for pid, title in NAV_ITEMS:
            btn = FlatButton(nav_wrap, f'  {title}', command=lambda p=pid: self.show_page(p), style='ghost', anchor='w', pady=9)
            btn.pack(fill='x', pady=2)
            self.nav_buttons[pid] = btn

        # Sidebar Telemetry Card
        tele = self._card(sidebar, bg=BG_CARD)
        tele.pack(fill='x', padx=12, pady=12)
        self.badge_lbl = tk.Label(tele, textvariable=self.var('status_badge'), font=('Segoe UI', 9, 'bold'), bg=BG_CARD, fg=ACCENT)
        self.badge_lbl.pack(anchor='w', padx=12, pady=(10, 4))
        tk.Label(tele, textvariable=self.var('telemetry_txt'), font=FONT_MONO, bg=BG_CARD, fg=TEXT_MUTED, justify='left').pack(anchor='w', padx=12, pady=(0, 10))

        # Top Header Bar
        header = tk.Frame(self, height=56, bg=BG_HEADER, highlightbackground=BORDER_SOFT, highlightthickness=1)
        header.grid(row=0, column=1, sticky='ew')
        header.grid_propagate(False)

        self.header_title = tk.Label(header, text='Load Image', font=FONT_H1, bg=BG_HEADER, fg=TEXT_MAIN)
        self.header_title.pack(side='left', padx=18)

        hdr_r = tk.Frame(header, bg=BG_HEADER)
        hdr_r.pack(side='right', padx=14)

        ttk.Combobox(hdr_r, textvariable=self.var('conn_mode'), values=('Simulation', 'Hardware'), state='readonly', width=11, style='Dark.TCombobox', font=FONT_BODY).pack(side='left', padx=(0, 6))
        self.hdr_port_cb = ttk.Combobox(hdr_r, textvariable=self.var('com_port'), values=self._port_values(), state='readonly', width=10, style='Dark.TCombobox', font=FONT_BODY)
        self.hdr_port_cb.pack(side='left', padx=(0, 4))
        FlatButton(hdr_r, '↻', command=self._refresh_ports, style='neutral', padx=8, pady=4).pack(side='left', padx=(0, 6))

        self.hdr_conn_btn = FlatButton(hdr_r, 'Connect', command=lambda: self._guard(self._toggle_connect), style='primary', padx=12, pady=5)
        self.hdr_conn_btn.pack(side='left', padx=(0, 8))
        FlatButton(hdr_r, 'STOP (Ctrl-X)', command=lambda: self._guard(self.controller.abort_job), style='danger', padx=12, pady=5).pack(side='left')

        # Main Page Host
        self.body = tk.Frame(self, bg=BG_APP)
        self.body.grid(row=1, column=1, sticky='nsew')

        # Status Bar
        footer = tk.Frame(self, height=28, bg=BG_SIDEBAR, highlightbackground=BORDER_SOFT, highlightthickness=1)
        footer.grid(row=2, column=1, sticky='ew')
        footer.grid_propagate(False)
        tk.Label(footer, textvariable=self.var('footer_note'), font=FONT_SMALL, bg=BG_SIDEBAR, fg=TEXT_MUTED).pack(side='left', padx=14)

    def _port_values(self):
        """Return the available values."""
        found = list_serial_ports()
        return [p[0] for p in found] if found else ['No ports']

    def _refresh_ports(self):
        """Refresh the ports display."""
        vals = self._port_values()
        if hasattr(self, 'hdr_port_cb') and self.hdr_port_cb.winfo_exists():
            self.hdr_port_cb.configure(values=vals)
        if self.val('com_port') not in vals:
            self.var('com_port').set(vals[0])
        self.var('footer_note').set(f'Serial ports refreshed: {", ".join(vals)}')

    def _toggle_connect(self):
        """Toggle connect, validating everything before changing any state."""
        if self.controller.is_connected():
            if self.controller.job_running and not messagebox.askyesno(
                'Disconnect',
                'A drawing job is active. Disconnecting will abort it. Continue?',
            ):
                return
            self.controller.disconnect()
            self.hdr_conn_btn.configure(text='Connect', bg=ACCENT, fg='#042622')
            self.hdr_conn_btn._bg_normal = ACCENT
            self.hdr_conn_btn._bg_hover = ACCENT_HOV
            self.var('footer_note').set('Disconnected.')
            return
        mode = self.val('conn_mode', 'Simulation')
        if mode not in ('Simulation', 'Hardware'):
            raise ValueError(f'Unknown connection mode: {mode!r}')
        baud_value = parse_positive(self.val('baud', '115200'), 'baud rate')
        baud = int(baud_value)
        if baud != baud_value or not 9600 <= baud <= 1000000:
            raise ValueError('Baud rate must be a whole number between 9600 and 1000000.')
        port = self.val('com_port')
        if mode == 'Hardware':
            port = validate_serial_port(port)
        candidate = dict(self.profile)
        candidate['baud'] = baud
        previous_controller_profile = self.controller.profile
        self.controller.profile = dict(candidate)
        try:
            self.controller.connect(mode, port=port, baudrate=baud)
        except Exception:
            self.controller.profile = previous_controller_profile
            raise
        self.profile = candidate
        self._persist_ui_settings(show_error=False)
        self.hdr_conn_btn.configure(text='Disconnect', bg=BTN_NEU, fg=TEXT_MAIN)
        self.hdr_conn_btn._bg_normal = BTN_NEU
        self.hdr_conn_btn._bg_hover = BTN_NEU_HOV
        self.var('footer_note').set(f'Connected ({mode}) — Ready.')

    def show_page(self, page_id):
        """Show the page."""
        self.page_id = page_id
        for pid, title in NAV_ITEMS:
            btn = self.nav_buttons[pid]
            if pid == page_id:
                btn.configure(bg='#172936', fg=ACCENT, font=FONT_BOLD)
                btn._bg_normal = '#172936'
                btn._bg_hover = '#1d3444'
                self.header_title.configure(text=title)
                step_no = {pid: i + 1 for i, (pid, _) in enumerate(NAV_ITEMS[:4])}.get(page_id)
                if hasattr(self, 'step_lbl') and self.step_lbl.winfo_exists():
                    self.step_lbl.configure(
                        text=f'STEP {step_no} / 4 · {title.upper()}' if step_no else f'TOOL · {title.upper()}'
                    )
            else:
                btn.configure(bg=BG_SIDEBAR, fg=TEXT_MUTED, font=FONT_BODY)
                btn._bg_normal = BG_SIDEBAR
                btn._bg_hover = '#1a2436'

        for child in self.body.winfo_children():
            child.destroy()
        self.canvas = None
        self.progress_bar = None

        builders = {
            'Vectorize': self._build_vectorize_page,
            'Palette': self._build_palette_page,
            'Preview': self._build_preview_page,
            'Plotter': self._build_plotter_page,
            'Settings': self._build_settings_page,
        }
        try:
            builders[page_id]()
        except Exception as exc:
            # Never leave a half-built page with an invisible error.
            self.var('footer_note').set(f'Could not open {page_id} page: {exc}')
            for child in self.body.winfo_children():
                child.destroy()
            tk.Label(
                self.body,
                text=f'The {page_id} page could not be built:\n{exc}',
                font=FONT_BODY, bg=BG_APP, fg=DANGER, justify='left',
            ).pack(anchor='w', padx=20, pady=20)
            try:
                messagebox.showerror('ChromaPlot Studio', str(exc))
            except Exception:
                pass

    def _tick(self):
        """Update the live interface; rescheduling is guaranteed by finally."""
        try:
            self._tick_inner()
        except Exception as exc:
            # Surface the error once per distinct failure instead of dying
            # silently (which used to kill telemetry and the swap dialog).
            message = f'UI update error: {exc}'
            if message != self._tick_error:
                self._tick_error = message
                try:
                    self.var('footer_note').set(message)
                except Exception:
                    pass
        finally:
            self.after(60, self._tick)

    def _tick_inner(self):
        """One telemetry/UI refresh pass (see _tick for the guard)."""
        while not self._ui_queue.empty():
            try:
                args = self._ui_queue.get_nowait()
            except queue.Empty:
                break
            try:
                self._on_vectorize_done(*args)
            except Exception as exc:
                self.var('footer_note').set(f'Conversion result error: {exc}')

        ctrl = self.controller
        connected = ctrl.is_connected()
        if self._was_connected and not connected and ctrl.disconnect_reason:
            if ctrl.disconnect_reason != self._disconnect_shown:
                self._disconnect_shown = ctrl.disconnect_reason
                self.var('footer_note').set(
                    f'Connection lost: {ctrl.disconnect_reason}'
                )
                try:
                    messagebox.showerror(
                        'Connection Lost',
                        f'The machine connection was lost:\n{ctrl.disconnect_reason}',
                    )
                except Exception:
                    pass
                if hasattr(self, 'hdr_conn_btn'):
                    self.hdr_conn_btn.configure(text='Connect', bg=ACCENT, fg='#042622')
                    self.hdr_conn_btn._bg_normal = ACCENT
                    self.hdr_conn_btn._bg_hover = ACCENT_HOV
        self._was_connected = connected

        # Close the swap dialog if the gate was released by alarm/abort.
        if self._swap_modal is not None and not ctrl.swap_pending:
            try:
                if self._swap_modal.winfo_exists():
                    self._swap_modal.destroy()
            except Exception:
                pass
            self._swap_modal = None

        if connected:
            st = ctrl.state
            mode_tag = 'SIM' if ctrl.mode == 'Simulation' else 'GRBL'
            self.var('status_badge').set(f'{st.upper()} · {mode_tag}')
            badge_col = WARN if st in ('Waiting Pen Swap', 'Aborting') else (
                DANGER if st in ('Alarm', 'Error') else (BLUE if st == 'Run' else ACCENT)
            )
            self.badge_lbl.configure(fg=badge_col)

            px, py, _pz = ctrl.pos
            pen_txt = 'UP' if ctrl.pen_up_state else 'DOWN'
            lyr_txt = ctrl.current_layer_name or 'None'
            self.var('telemetry_txt').set(
                f'{ctrl.grbl_state}\nX: {px:6.1f}  Y: {py:6.1f}\n'
                f'Pen: {pen_txt}\nColor: {lyr_txt[:18]}'
            )

            if ctrl.swap_pending and (
                self._swap_modal is None or not self._swap_modal.winfo_exists()
            ):
                self._show_pen_swap_modal()

            if ctrl.job_running or ctrl.job_finished or st == 'Aborting':
                tot = max(1, ctrl.total_commands)
                done = min(tot, ctrl.completed_commands)
                frac = done / tot
                elapsed = max(0.0, time.monotonic() - ctrl.job_started_at) \
                    if ctrl.job_started_at else 0.0
                eta = (elapsed / frac - elapsed) \
                    if frac > 0.02 and not ctrl.job_finished else 0.0
                lyr_info = f' · {ctrl.current_layer_name}' if ctrl.current_layer_name else ''
                self.var('plot_progress_txt').set(
                    f'{ctrl.state} — {frac * 100:.0f}% ({done}/{tot} cmds)'
                    f'{lyr_info} · {elapsed:.0f}s elapsed, ~{eta:.0f}s left'
                )
                if self.progress_bar is not None and self.progress_bar.winfo_exists():
                    self.progress_bar['value'] = frac * 100.0
                if hasattr(self, 'active_layer_lbl') and self.active_layer_lbl.winfo_exists():
                    self.active_layer_lbl.configure(
                        text=ctrl.current_layer_name,
                        fg=ctrl.current_layer_color
                        if ctrl.current_layer_color != '#18181b' else ACCENT,
                    )
                if self.page_id == 'Plotter':
                    signature = (
                        tuple(sorted(ctrl.layer_statuses.items())),
                        ctrl.current_layer_idx,
                        len(self.layers),
                        tuple(bool(layer.enabled) for layer in self.layers),
                    )
                    if signature != self._queue_signature:
                        self._queue_signature = signature
                        self._refresh_layer_queue()

            # Live pen head crosshair on canvas
            if self.page_id in ('Plotter', 'Preview') and self.canvas is not None \
                    and self.canvas.winfo_exists():
                self.canvas.delete('head')
                hx, hy = self._world_to_screen((px, py))
                fill_c = SUCCESS if ctrl.pen_up_state else DANGER
                self.canvas.create_oval(hx - 6, hy - 6, hx + 6, hy + 6,
                                        fill=fill_c, outline='#ffffff',
                                        width=1.5, tags='head')
                self.canvas.create_line(hx - 10, hy, hx + 10, hy,
                                        fill='#ffffff', width=1, tags='head')
                self.canvas.create_line(hx, hy - 10, hx, hy + 10,
                                        fill='#ffffff', width=1, tags='head')
        else:
            self.var('status_badge').set('OFFLINE')
            self.badge_lbl.configure(fg=TEXT_DIM)
            self.var('telemetry_txt').set('Disconnected\nSelect COM / Sim\nin top bar')

    def _on_close(self):
        """Handle the close event: confirm abort, persist settings, disconnect."""
        if self.controller.job_running and not messagebox.askyesno(
            'Close ChromaPlot Studio',
            'A drawing job is active. Closing will abort it. Continue?',
        ):
            return
        self._persist_ui_settings(show_error=True)
        try:
            self.controller.disconnect()
        except Exception as exc:
            try:
                messagebox.showerror(
                    'ChromaPlot Studio', f'Error while disconnecting: {exc}'
                )
            except Exception:
                pass
        self.destroy()

