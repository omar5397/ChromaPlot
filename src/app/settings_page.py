"""Simple paper and servo settings for the student plotter."""

from ._ui_shared import *


class SettingsPageMixin:
    """Manage the few machine settings students may need to adjust."""

    def _build_settings_page(self):
        """Build the simple settings page."""
        root = tk.Frame(self.body, bg=BG_APP)
        root.pack(fill='both', expand=True, padx=14, pady=12)
        root.grid_columnconfigure(0, weight=1)
        root.grid_columnconfigure(1, weight=1)

        paper_card = self._card(root, 'Paper and Drawing Area')
        paper_card.grid(row=0, column=0, sticky='nsew', padx=(0, 8))
        paper_options = tk.Frame(paper_card, bg=BG_CARD)
        paper_options.pack(fill='x', padx=14, pady=(2, 12))
        self._combo_row(
            paper_options, 'Paper size', 'paper_preset',
            list(PAPER_PRESETS.keys()), callback=self._on_paper_preset, width=24,
        )
        self._entry_row(paper_options, 'Paper width (mm)', 'paper_w')
        self._entry_row(paper_options, 'Paper height (mm)', 'paper_h')
        self._entry_row(paper_options, 'Safe margin (mm)', 'margin')
        self._check_row(paper_options, 'Center the drawing on the paper', 'center_art')

        pen_card = self._card(root, 'Pen and Drawing Speed')
        pen_card.grid(row=0, column=1, sticky='nsew', padx=(8, 0))
        pen_options = tk.Frame(pen_card, bg=BG_CARD)
        pen_options.pack(fill='x', padx=14, pady=(2, 12))
        self._entry_row(pen_options, 'Pen UP angle (degrees)', 'cfg_pen_up_s')
        self._entry_row(pen_options, 'Pen DOWN angle (degrees)', 'cfg_pen_down_s')
        self._entry_row(pen_options, 'Servo settle time (ms)', 'cfg_settle_ms')
        self._entry_row(pen_options, 'Travel speed (mm/min)', 'cfg_travel_feed')
        self._entry_row(pen_options, 'Drawing speed (mm/min)', 'cfg_draw_feed')
        self._entry_row(pen_options, 'Maximum axis speed (mm/min)', 'cfg_max_rate')
        self._entry_row(pen_options, 'Acceleration (mm/s²)', 'cfg_acceleration')
        self._check_row(
            pen_options, 'Move to the start point between colors',
            'cfg_park_on_swap',
        )

        buttons = tk.Frame(pen_options, bg=BG_CARD)
        buttons.pack(fill='x', pady=(12, 4))
        FlatButton(
            buttons, 'Save Settings', command=lambda: self._guard(self._save_settings),
            style='primary',
        ).pack(side='left', padx=(0, 8))
        FlatButton(
            buttons, 'Test Pen UP',
            command=lambda: self._guard(lambda: (self._save_settings(), self.controller.pen_up())),
            style='neutral',
        ).pack(side='left', padx=(0, 6))
        FlatButton(
            buttons, 'Test Pen DOWN',
            command=lambda: self._guard(lambda: (self._save_settings(), self.controller.pen_down())),
            style='neutral',
        ).pack(side='left')

        note_card = self._card(root, 'Before Changing Settings')
        note_card.grid(row=1, column=0, columnspan=2, sticky='ew', pady=(12, 0))
        tk.Label(
            note_card,
            text=(
                'Start with the conservative motion values supplied for the first physical drawing test. '
                'Increase travel/drawing speed and acceleration gradually only after the machine follows '
                'the path accurately. Steps/mm and machine travel limits should only be changed after measuring the machine.'
            ),
            font=FONT_SMALL, bg=BG_CARD, fg=TEXT_MUTED,
            justify='left', wraplength=850,
        ).pack(anchor='w', padx=14, pady=(4, 12))

    def _on_paper_preset(self, name):
        """Fill the paper dimensions when a standard paper size is selected."""
        dimensions = PAPER_PRESETS.get(name)
        if dimensions:
            self.var('paper_w').set(f'{dimensions[0]:g}')
            self.var('paper_h').set(f'{dimensions[1]:g}')

    def _save_settings(self):
        """Validate everything, then save and apply pen/speed/paper settings.

        Nothing is mutated until every field has been validated, so a bad
        value cannot leave a half-updated profile.  Saving is refused
        while a job is running or waiting for a pen swap.
        """
        if self.controller.job_running or self.controller.swap_pending:
            raise RuntimeError(
                'Cannot change settings while a drawing job is active or '
                'waiting for a pen swap. Stop the job first.'
            )
        pen_up = int(round(parse_number(self.val('cfg_pen_up_s', '80'), 'pen UP angle')))
        pen_down = int(round(parse_number(self.val('cfg_pen_down_s', '40'), 'pen DOWN angle')))
        if not (0 <= pen_up <= 180 and 0 <= pen_down <= 180):
            raise ValueError('Servo angles must be between 0 and 180 degrees.')
        if pen_up == pen_down:
            raise ValueError('Pen UP and DOWN angles must be different.')

        settle_ms = int(round(parse_number(self.val('cfg_settle_ms', '500'), 'servo settle time')))
        if not 20 <= settle_ms <= 5000:
            raise ValueError('Servo settle time must be between 20 and 5000 ms.')

        travel_feed = parse_positive(self.val('cfg_travel_feed', '250'), 'travel speed')
        draw_feed = parse_positive(self.val('cfg_draw_feed', '250'), 'drawing speed')
        max_rate = parse_positive(self.val('cfg_max_rate', '250'), 'maximum axis speed')
        acceleration = parse_positive(self.val('cfg_acceleration', '5'), 'acceleration')
        for name, value in (
            ('Travel speed', travel_feed), ('Drawing speed', draw_feed),
            ('Maximum axis speed', max_rate),
        ):
            if not 1.0 <= value <= MAX_FEED_MM_MIN:
                raise ValueError(
                    f'{name} must be between 1 and {MAX_FEED_MM_MIN:g} mm/min.'
                )
        if not 1.0 <= acceleration <= MAX_ACCELERATION_MM_S2:
            raise ValueError(
                f'Acceleration must be between 1 and '
                f'{MAX_ACCELERATION_MM_S2:g} mm/s².'
            )
        if travel_feed > max_rate or draw_feed > max_rate:
            raise ValueError('Travel and drawing speeds cannot exceed the maximum axis speed.')

        paper_w = parse_positive(self.val('paper_w', '297'), 'paper width')
        paper_h = parse_positive(self.val('paper_h', '210'), 'paper height')
        if not (10.0 <= paper_w <= 5000.0 and 10.0 <= paper_h <= 5000.0):
            raise ValueError('Paper width and height must be between 10 and 5000 mm.')
        margin = parse_number(self.val('margin', '15'), 'safe margin')
        if margin < 0 or margin * 2 >= min(paper_w, paper_h):
            raise ValueError(
                'Safe margin must be at least 0 and leave a drawable area '
                'on the paper.'
            )

        # Build the candidate profile without touching live state.
        candidate = dict(self.profile)
        candidate.update(self._collect_ui_settings())
        candidate.update({
            'pen_up_s': pen_up,
            'pen_down_s': pen_down,
            'settle_ms': settle_ms,
            'travel_feed': travel_feed,
            'draw_feed': draw_feed,
            'max_rate': max_rate,
            'acceleration': acceleration,
            'park_on_swap': bool(self.bvar('cfg_park_on_swap').get()),
            'paper_w': paper_w,
            'paper_h': paper_h,
            'margin': margin,
            'servo_hold_at_up': True,
            # Deprecated: this firmware has no $J jog; jogging uses a
            # checked relative G1 move regardless of this key.
            'use_grbl_jog': False,
        })
        park_x, park_y = paper_start_point(
            (0.0, 0.0), (paper_w, paper_h), margin, candidate
        )
        candidate['park_x'] = park_x
        candidate['park_y'] = park_y

        # Persist first (atomic, validated); only then swap live state.
        save_profile(PROFILE_PATH, candidate)
        self.profile = candidate
        self.controller.profile = dict(candidate)

        if self.controller.is_connected() and self.controller.mode == 'Hardware':
            try:
                self.controller.apply_motion_settings()
                self.controller.apply_travel_settings()
                self.controller.apply_pen_settings()
            except Exception as exc:
                raise RuntimeError(
                    'Settings were saved to the profile but could not be '
                    f'applied to the machine: {exc}. Reconnect before plotting.'
                ) from exc

        # Paper/speed changes immediately replan and repaint the preview.
        try:
            self._replan_actions()
            if self.canvas is not None and self.canvas.winfo_exists():
                self._paint_canvas()
        except Exception as exc:
            self.var('footer_note').set(
                f'Settings saved, but preview replan failed: {exc}'
            )
            return
        self.var('footer_note').set('Student settings saved.')
