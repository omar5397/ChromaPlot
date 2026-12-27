"""High-level GRBL controller: machine state, jogs, pen control, and plot jobs.

Job lifecycle safety
--------------------
Every job runs under a generation number.  ``abort_job``/disconnect bump
the generation, release every gate (pause, pen-swap) and send a soft
reset, so a worker from an older generation can never be revived by a
new job, send stale G-code into it, or clear the new job's state when it
finally exits.  A new job cannot start while a previous worker thread is
still alive or while abort cleanup (join worker, confirm pen-up) is in
progress.  Abort itself never blocks the caller: cleanup runs on its own
thread and only reports ``Idle`` once the pen-up is confirmed and the
controller is not in Alarm.
"""

from collections import deque
import math
import re
import threading
import time

from calibration.profile import pen_commands
from image_processing.exact_gcode import build_exact_layer_gcode
from motion_planning.gcode import build_layer_gcode
from motion_planning.plan import capped_feed
from .transports import (
    SerialGrblTransport,
    SimulatorGrblTransport,
    validate_command_line,
    validate_serial_port,
)


class _JobAborted(Exception):
    """Internal control flow: the current job generation was aborted."""


def split_actions_by_layer(actions, layers):
    """Split planned Action sequence into [(layer_index, Layer, [Action, ...]), ...].

    Only groups containing at least one DRAW action are returned, so a
    degenerate layer (travel/pen actions only, e.g. fully clipped away)
    never forces a pen-swap pause.
    """
    groups = []
    cur_idx = None
    cur_list = []

    def _has_draw(acts):
        return any(a.op == 'DRAW' for a in acts)

    def _flush():
        if _has_draw(cur_list) and cur_idx is not None and 0 <= cur_idx < len(layers):
            groups.append((cur_idx, layers[cur_idx], list(cur_list)))

    for act in actions:
        if act.op == 'SWAP':
            _flush()
            cur_idx = act.layer
            cur_list = []
            continue
        if cur_idx is None:
            cur_idx = act.layer
        elif act.layer != cur_idx and cur_list:
            _flush()
            cur_idx = act.layer
            cur_list = []
        cur_list.append(act)
    _flush()
    return groups


def _format_feed(feed):
    """Format a feed rate without rounding a slow feed down to F0."""
    return f'{float(feed):g}'


# High-level machine state, jog, pen, and drawing-job coordination.
class GrblController:
    """High-level plotter controller managing GRBL connection, manual jog, and layer-gated plotting."""

    def __init__(self, profile):
        """Set up the transport or controller state."""
        self.profile = dict(profile)
        self.transport = None
        self.mode = 'Simulation'
        self.state = 'Offline'  # Offline, Idle, Run, Hold, Waiting Pen Swap, Aborting, Alarm, Error
        self.grbl_state = 'Offline'
        self.pos = (0.0, 0.0, 5.0)
        self.pen_up_state = True
        self.log_buffer = deque(maxlen=800)
        self._status_event = threading.Event()
        self._status_sequence = 0
        self.applied_steps_per_mm = None
        self.applied_travel_limits = None
        self.applied_motion_settings = None
        self.applied_pen_settings = None
        self.applied_invert_mask = None
        self.disconnect_reason = ''

        # Job tracking
        self.job_running = False
        self.job_paused = False
        self.job_finished = False
        self.total_commands = 0
        self.completed_commands = 0
        self.current_layer_idx = 0
        self.current_layer_name = ''
        self.current_layer_color = '#18181b'
        self.total_layers = 0
        self.layer_statuses = {}  # layer_idx -> 'Pending' | 'Drawing' | 'Done' | 'Skipped'
        self.job_started_at = 0.0
        self.current_action_idx = 0
        self.last_error = ''

        # Pen-swap synchronization gate
        self.swap_pending = False
        self.swap_finished_layer = None
        self.swap_next_layer = None
        self.swap_finished_strokes = 0
        self._swap_event = threading.Event()
        self._swap_decision = 'continue'

        # Pause & abort gates.  _job_generation identifies the live job;
        # abort/disconnect increment it so stale workers stop and cannot
        # touch newer state.
        self._resume_event = threading.Event()
        self._resume_event.set()
        self._abort_flag = False
        self._job_thread = None
        self._job_generation = 0
        self._aborting = False
        self._abort_cleanup_thread = None
        self._state_lock = threading.RLock()
        # Serialises manual operations (jog/pen/settings/connect) against
        # each other; job streaming itself is gated by job_running checks
        # taken while holding this lock.
        self._exclusive_lock = threading.RLock()

    # -- logging / transport callbacks ------------------------------------

    def _append_log(self, msg):
        """Append a message to the controller log."""
        ts = time.strftime('%H:%M:%S')
        self.log_buffer.append(f'[{ts}] {msg}')

    def _release_gates_locked(self, swap_decision='abort'):
        """Release pause/swap gates; caller must hold _state_lock."""
        self._resume_event.set()
        if self.swap_pending:
            self._swap_decision = swap_decision
            self.swap_pending = False
        self._swap_event.set()

    def _handle_alarm_locked(self, message):
        """Record an alarm and stop any job; caller must hold _state_lock."""
        self.state = 'Alarm'
        self.last_error = message
        if self.job_running:
            self._abort_flag = True
            self.job_paused = False
            self._release_gates_locked('abort')

    def _on_status(self, grbl_st, pos, _raw):
        """Update the controller state from a transport status report."""
        with self._state_lock:
            self.grbl_state = grbl_st
            self._status_sequence += 1
            self._status_event.set()
            if pos is not None:
                self.pos = pos
            if grbl_st == 'Alarm':
                # Stop the worker even if the alarm arrives while the
                # color-swap dialog is open; otherwise it could wait forever.
                self._handle_alarm_locked('Controller is in ALARM state.')

    def _on_rx(self, line):
        """Handle a line received from the GRBL transport."""
        if line.upper().startswith('ALARM:'):
            with self._state_lock:
                self._handle_alarm_locked(line)

    def _on_transport_disconnect(self, reason):
        """Reflect an unexpected link loss (e.g. USB unplugged) in state."""
        with self._state_lock:
            self.disconnect_reason = str(reason)
            self.last_error = f'Connection lost: {reason}'
            if self.job_running:
                self._abort_flag = True
                self.job_paused = False
                self._release_gates_locked('abort')
            self.state = 'Offline'
            self.grbl_state = 'Offline'
            self._status_event.set()
        self._append_log(f'ERR Connection lost: {reason}')

    # -- connection --------------------------------------------------------

    def connect(self, mode, port=None, baudrate=115200, apply_settings=True):
        """Connect to the simulator or to the project-specific ChromaPlot firmware."""
        # Validate everything before touching any existing connection, so a
        # typo cannot tear down a working session (no partial modification).
        if mode not in ('Simulation', 'Hardware'):
            raise ValueError(f'Unknown connection mode: {mode!r}')
        baud = int(baudrate)
        if not 300 <= baud <= 1000000:
            raise ValueError(f'Invalid baud rate: {baudrate!r}')
        if mode == 'Hardware':
            port = validate_serial_port(port)
        with self._state_lock:
            if self.job_running or self._aborting:
                raise RuntimeError('Stop the active plot job before reconnecting.')
        if not self._exclusive_lock.acquire(blocking=False):
            raise RuntimeError('Another manual operation is still in progress.')
        try:
            self.disconnect()
            self.mode = mode
            if mode == 'Hardware':
                self.transport = SerialGrblTransport(
                    port=port,
                    baudrate=baud,
                    on_rx_line=self._on_rx,
                    on_status=self._on_status,
                    on_log=self._append_log,
                    on_disconnect=self._on_transport_disconnect,
                )
                self._append_log(f'SYS Connecting to {port} @ {baud} baud…')
            else:
                self.transport = SimulatorGrblTransport(
                    on_status=self._on_status,
                    on_log=self._append_log,
                    on_disconnect=self._on_transport_disconnect,
                )
                self._append_log('SYS Starting offline GRBL simulator…')

            self.grbl_state = ''
            self.disconnect_reason = ''
            try:
                self.transport.connect()

                # A normal GRBL banner is not enough: stock GRBL controls a
                # spindle, not this project's servo pen. Verify via $I.
                if mode == 'Hardware':
                    ok, message = self.transport.send_line_sync('$I', timeout=4.0)
                    build_info = str(getattr(self.transport, 'build_info', '') or '')
                    if not ok or 'chromaplot' not in build_info.lower():
                        raise ConnectionError(
                            'Incompatible Arduino firmware. The board must run the '
                            'project-specific ChromaPlotGRBL firmware, not stock GRBL '
                            'or the older CHROMAPLOT/1.2 sketch. Upload '
                            'ChromaPlotGRBL/ChromaPlotGRBL.ino. '
                            f'Firmware identity: {build_info or message}'
                        )
                    self._append_log(f'SYS Verified firmware: {build_info}')

                # Wait for a status report so we never assume the machine is Idle.
                status_deadline = time.monotonic() + 1.5
                while time.monotonic() < status_deadline and not self.grbl_state:
                    if not self.is_connected():
                        raise ConnectionError(
                            self.disconnect_reason or 'Connection lost while connecting.'
                        )
                    time.sleep(0.05)
                if not self.grbl_state:
                    raise ConnectionError(
                        'No status response from the Arduino. Check the serial '
                        'connection and firmware.'
                    )
                if self.grbl_state.startswith('Alarm'):
                    self.state = 'Alarm'
                    self._append_log(
                        'SYS GRBL is ALARMED. Homing is not implemented in this '
                        'firmware; check the machine before using $X to clear an alarm.'
                    )
                else:
                    self.state = 'Idle'

                self.last_error = ''
                if apply_settings and not self.grbl_state.startswith('Alarm'):
                    # In Simulation, the same setup lines are routed to the
                    # offline transport and printed as WOULD SEND.
                    self.apply_machine_settings()
                elif mode == 'Hardware' and self.grbl_state.startswith('Alarm'):
                    self._append_log('WARN Settings were not written because the controller is in ALARM.')
                elif mode == 'Hardware' and not apply_settings:
                    self._append_log('SYS Read-only connection: machine settings were not changed.')
                self._append_log(f'SYS Connected ({self.transport.grbl_version or "GRBL Ready"}).')
            except Exception as exc:
                if self.transport is not None:
                    try:
                        self.transport.disconnect()
                    except Exception:
                        pass
                self.transport = None
                self.state = 'Offline'
                self.grbl_state = 'Offline'
                self.last_error = str(exc)
                raise
        finally:
            self._exclusive_lock.release()

    def disconnect(self):
        """Stop background threads and close the serial connection."""
        with self._state_lock:
            was_job = self.job_running or self.swap_pending or self._aborting
            transport = self.transport
        if was_job:
            # Signal abort and reset, wait (bounded) for the worker to
            # actually stop, then make a bounded pen-up attempt before
            # closing the link.  The abort button path stays non-blocking;
            # an explicit disconnect/close may take about a second.
            self._signal_abort()
            if transport is not None and transport.is_open():
                try:
                    transport.send_realtime('\x18')
                except Exception as exc:
                    self._append_log(f'WARN Reset on disconnect failed: {exc}')
            worker = self._job_thread
            if worker is not None and worker is not threading.current_thread():
                worker.join(timeout=3.0)
                if worker.is_alive():
                    self._append_log('WARN Plot worker did not stop within 3 s of disconnect.')
            if transport is not None and transport.is_open() \
                    and not self.grbl_state.startswith('Alarm'):
                ok, message = self._pen_up_after_reset(transport, attempts=2)
                if not ok:
                    self._append_log(f'WARN Could not confirm pen-up before disconnect: {message}')
        elif self.is_connected() and not self.pen_up_state:
            try:
                self.pen_up(timeout=5.0)
            except Exception as exc:
                self._append_log(f'WARN Could not lift pen before disconnect: {exc}')
        cleanup = self._abort_cleanup_thread
        if cleanup is not None and cleanup is not threading.current_thread() \
                and cleanup.is_alive():
            cleanup.join(timeout=3.0)
        if self.transport is not None:
            try:
                self.transport.disconnect()
            except Exception:
                pass
            self.transport = None
        with self._state_lock:
            self.state = 'Offline'
            self.grbl_state = 'Offline'
            self.job_running = False
            self.job_paused = False
            self.swap_pending = False
            self._aborting = False
            self.applied_steps_per_mm = None
            self.applied_travel_limits = None
            self.applied_motion_settings = None
            self.applied_pen_settings = None
            self.applied_invert_mask = None

    def is_connected(self):
        """Return whether the controller has an active transport."""
        return self.transport is not None and self.transport.is_open()

    # -- manual operations (never during a job / pen swap) -----------------

    def _require_manual(self, action):
        """Raise unless a manual operation may run right now."""
        with self._state_lock:
            busy = self.job_running or self.swap_pending or self._aborting
        if busy:
            raise RuntimeError(
                f'Cannot {action} while a plot job is active or waiting for '
                'a pen swap. Pause is not enough: stop the job first.'
            )
        if not self.is_connected():
            raise ConnectionError('Connect to GRBL or Simulation first.')

    def send_manual(self, cmd):
        """Send an immediate single G-code/GRBL command when no job is active."""
        with self._exclusive_lock:
            self._require_manual('send manual commands')
            clean = validate_command_line(cmd)
            if not clean:
                return 'ok (comment skipped)'
            ok, msg = self.transport.send_line_sync(clean)
            if not ok:
                self.last_error = msg
                raise RuntimeError(msg)
            # Keep the pen indicator correct after a direct pen command.
            up_cmd, down_cmd, _settle_s = self._pen_servo_commands()
            clean_upper = clean.upper()
            if clean_upper == up_cmd.upper() or re.match(r'^M(?:5|2|30)\b', clean_upper):
                self.pen_up_state = True
            elif clean_upper == down_cmd.upper() or re.match(r'^M(?:3|4)\b', clean_upper):
                self.pen_up_state = False
            return msg

    def jog(self, dx, dy, feed_mm_min=250.0):
        """Move the machine by a relative distance after checking travel limits.

        Jogging always uses a checked relative G1 move: this firmware does
        not implement GRBL $J, and a failed $J must never silently fall
        back to a G1 (the old ``use_grbl_jog`` profile key is deprecated
        and ignored).
        """
        with self._exclusive_lock:
            self._require_manual('jog')
            if self.grbl_state.startswith('Alarm'):
                raise RuntimeError(
                    'GRBL is alarmed. Homing is not implemented; inspect the '
                    'machine before using $X.'
                )
            if self.grbl_state not in ('Idle', ''):
                raise RuntimeError(
                    f'Cannot jog while the controller reports {self.grbl_state}; '
                    'wait for Idle first.'
                )
            dx = float(dx)
            dy = float(dy)
            feed = float(feed_mm_min)
            if not all(math.isfinite(value) for value in (dx, dy, feed)):
                raise ValueError('Jog distance and feed must be finite numbers.')
            if dx == 0.0 and dy == 0.0:
                raise ValueError('Jog distance must not be zero.')
            if feed <= 0:
                raise ValueError('Jog feed must be greater than zero.')
            feed = capped_feed(feed, self.profile.get('max_rate', 250.0))
            width = float(self.profile.get('width', 297.0))
            height = float(self.profile.get('height', 210.0))

            def _check_target():
                target_x = self.pos[0] + dx
                target_y = self.pos[1] + dy
                if target_x < -0.01 or target_y < -0.01 \
                        or target_x > width + 0.01 or target_y > height + 0.01:
                    raise ValueError(
                        'Jog would leave the configured travel area: '
                        f'X={target_x:.2f}, Y={target_y:.2f} mm.'
                    )

            # Validate before lifting the pen or moving anything, then
            # re-validate against the freshest position after pen-up.
            _check_target()
            self.pen_up()
            _check_target()

            ok, message = self.transport.send_line_sync('G91')
            if not ok:
                raise RuntimeError(f'Could not enable relative movement: {message}')
            move_error = None
            try:
                ok, message = self.transport.send_line_sync(
                    f'G1 X{dx:.3f} Y{dy:.3f} F{_format_feed(feed)}'
                )
                if not ok:
                    move_error = RuntimeError(message)
                else:
                    self.wait_until_idle()
            except Exception as exc:
                move_error = exc
            finally:
                # Always restore absolute mode; leaving the machine in G91
                # would corrupt the next job's coordinates.
                try:
                    ok, message = self.transport.send_line_sync('G90')
                    if not ok and move_error is None:
                        move_error = RuntimeError(
                            f'Could not restore absolute mode: {message}'
                        )
                except Exception as exc:
                    if move_error is None:
                        move_error = RuntimeError(
                            f'Could not restore absolute mode: {exc}'
                        )
                    self._append_log(f'ERR Could not restore G90 after jog: {exc}')
            if move_error is not None:
                self.last_error = str(move_error)
                raise move_error

    def _is_chromaplot_firmware(self):
        """True only for the custom firmware that knows the servo-pen commands."""
        identity = str(getattr(self.transport, 'build_info', '') or '')
        if not identity:
            identity = str(getattr(self.transport, 'grbl_version', '') or '')
        return 'chromaplot' in identity.lower()

    def _require_settings_apply(self):
        """Gate for apply_* methods: connected, right firmware, no job."""
        with self._state_lock:
            if self.job_running or self.swap_pending or self._aborting:
                raise RuntimeError(
                    'Cannot change machine settings while a plot job is '
                    'active or waiting for a pen swap.'
                )
        if not self.is_connected() or self.mode not in ('Hardware', 'Simulation'):
            return False
        if not self._is_chromaplot_firmware():
            raise ConnectionError('Machine settings require the ChromaPlotGRBL firmware.')
        return True

    def _send_setting(self, name, value):
        ok, message = self.transport.send_line_sync(f'{name}={value:g}', timeout=4.0)
        if not ok:
            raise RuntimeError(f'Could not apply {name}: {message}')

    def _try_send_setting(self, name, value):
        ok, _message = self.transport.send_line_sync(
            f'{name}={value:g}', timeout=4.0)
        return bool(ok)

    def apply_pen_settings(self):
        """Apply servo angles and timing without changing the motion scale."""
        with self._exclusive_lock:
            if not self._require_settings_apply():
                return
            pen_up = int(round(float(self.profile.get('pen_up_s', 80))))
            pen_down = int(round(float(self.profile.get('pen_down_s', 40))))
            settle_ms = int(round(float(self.profile.get('settle_ms', 500))))
            hold = bool(self.profile.get('servo_hold_at_up', True))
            if not 0 <= pen_up <= 180 or not 0 <= pen_down <= 180:
                raise ValueError('Servo angles must be between 0 and 180 degrees.')
            if pen_up == pen_down:
                raise ValueError('Pen UP and DOWN angles must be different.')
            if not 20 <= settle_ms <= 5000:
                raise ValueError('Servo settle time must be between 20 and 5000 ms.')
            # The firmware rejects pen angles within 1 degree of each
            # other, so an exact up/down swap cannot be written in either
            # order directly.  Route through an intermediate DOWN angle
            # (changing $141 does not move a raised pen) when needed.
            if not self._try_send_setting('$141', pen_down):
                applied = False
                for intermediate in (0, 180, 90, (pen_up + pen_down) // 2):
                    if self._try_send_setting('$141', intermediate) and \
                            self._try_send_setting('$140', pen_up):
                        applied = True
                        break
                if not applied:
                    raise RuntimeError(
                        'Could not apply pen angles $140/$141.')
                self._send_setting('$141', pen_down)
            else:
                self._send_setting('$140', pen_up)
            for name, value in (
                ('$142', settle_ms), ('$143', 0 if hold else 1),
            ):
                self._send_setting(name, value)
            self.applied_pen_settings = (pen_up, pen_down, settle_ms, hold)
            self._append_log('SYS Servo angles and settle settings applied.')

    def apply_travel_settings(self):
        """Apply the configured X/Y travel envelope without changing position scale."""
        with self._exclusive_lock:
            if not self._require_settings_apply():
                return
            width = float(self.profile.get('width', 297.0))
            height = float(self.profile.get('height', 210.0))
            if not (1.0 <= width <= 5000.0 and 1.0 <= height <= 5000.0):
                raise ValueError('Machine width and height must be between 1 and 5000 mm.')
            for name, value in (('$130', width), ('$131', height)):
                self._send_setting(name, value)
            self.applied_travel_limits = (width, height)

    def apply_motion_settings(self):
        """Apply conservative logical-axis speed and acceleration limits."""
        with self._exclusive_lock:
            if not self._require_settings_apply():
                return
            max_rate = float(self.profile.get('max_rate', 250.0))
            acceleration = float(self.profile.get('acceleration', 5.0))
            junction_dev = float(self.profile.get('junction_deviation', 0.05))
            if not (1.0 <= max_rate <= 10000.0):
                raise ValueError('Maximum axis speed must be between 1 and 10000 mm/min.')
            if not (1.0 <= acceleration <= 2000.0):
                raise ValueError('Axis acceleration must be between 1 and 2000 mm/s^2.')
            if not (0.001 <= junction_dev <= 1.0):
                raise ValueError('Junction deviation must be between 0.001 and 1 mm.')
            for name, value in (
                ('$110', max_rate), ('$111', max_rate),
                ('$120', acceleration), ('$121', acceleration),
                ('$11', junction_dev),
            ):
                self._send_setting(name, value)
            self.applied_motion_settings = (max_rate, acceleration, junction_dev)
            self._append_log(
                f'SYS Motion limits applied: max rate {max_rate:g} mm/min, '
                f'acceleration {acceleration:g} mm/s^2.'
            )

    def _invert_mask(self):
        """Map invert_x/invert_y to the firmware $3 direction-invert mask.

        On this CoreXY firmware $3 inverts the A/B motors, not the logical
        X/Y axes, so only "both axes" (mask 3) or "neither" (mask 0) can
        be honoured.  A single inverted axis is rejected loudly instead of
        being silently ignored or mirrored.
        """
        invert_x = bool(self.profile.get('invert_x', False))
        invert_y = bool(self.profile.get('invert_y', False))
        if invert_x and invert_y:
            return 3
        if not invert_x and not invert_y:
            return 0
        raise ValueError(
            'invert_x/invert_y: inverting a single logical axis is not '
            'possible on this CoreXY firmware ($3 inverts the A/B motors). '
            'Set both invert_x and invert_y, or neither, in the profile.'
        )

    def apply_machine_settings(self):
        """Apply steps/mm, direction inversion, travel limits, and pen settings."""
        with self._exclusive_lock:
            if not self._require_settings_apply():
                return
            steps_x = float(self.profile.get('sx', 5.0))
            steps_y = float(self.profile.get('sy', 5.0))
            if not (1.0 <= steps_x <= 2000.0 and 1.0 <= steps_y <= 2000.0):
                raise ValueError('Steps/mm must be between 1 and 2000.')
            if abs(steps_x - steps_y) > 1e-9:
                # CoreXY sums X/Y steps directly and the firmware keeps a
                # single steps/mm value ($100/$101 write the same slot),
                # so differing values would silently distort geometry.
                raise ValueError(
                    f'Steps/mm must be equal for X and Y on CoreXY '
                    f'(got X {steps_x:g}, Y {steps_y:g}).'
                )
            invert_mask = self._invert_mask()
            # Force status reports to millimetres; the preview assumes mm.
            for name, value in (('$13', 0), ('$3', invert_mask),
                                ('$100', steps_x), ('$101', steps_y)):
                self._send_setting(name, value)
            self.applied_invert_mask = invert_mask
            self.applied_steps_per_mm = (steps_x, steps_y)
            self.apply_motion_settings()
            self.apply_travel_settings()
            self.apply_pen_settings()
            self._append_log(
                'SYS Motion calibration, direction inversion, speed/acceleration '
                'limits, travel limits, and pen settings applied.'
            )

    def _pen_servo_commands(self):
        """Return the configured pen-up and pen-down G-code commands."""
        return pen_commands(self.profile)

    def wait_until_idle(self, timeout=45.0, generation=None, allow_abort=False):
        """Wait for a fresh status report confirming the motion/servo queue is empty.

        Aborts promptly on job abort, generation change, disconnect, or
        Alarm instead of waiting out the full timeout.
        """
        if not self.is_connected():
            raise ConnectionError('Cannot wait for Idle: controller is disconnected.')
        deadline = time.monotonic() + float(timeout)
        last_sequence = self._status_sequence
        self._status_event.clear()
        self.transport.send_realtime('?')
        last_query = time.monotonic()

        while time.monotonic() < deadline:
            if not allow_abort:
                if self._abort_flag:
                    raise _JobAborted('Job aborted while waiting for Idle.')
                if generation is not None and generation != self._job_generation:
                    raise _JobAborted('Job superseded while waiting for Idle.')
            if not self.is_connected():
                raise ConnectionError(
                    'Disconnected while waiting for Idle: '
                    f'{self.disconnect_reason or "link closed"}'
                )
            if self.grbl_state.startswith('Alarm'):
                raise RuntimeError(
                    f'Controller entered {self.grbl_state} while waiting for '
                    'Idle. Homing is not implemented.'
                )
            if self._status_sequence > last_sequence:
                last_sequence = self._status_sequence
                if self.grbl_state == 'Idle':
                    return True
            now = time.monotonic()
            if now - last_query >= 0.25:
                self.transport.send_realtime('?')
                last_query = now
            self._status_event.wait(0.05)
            self._status_event.clear()
        raise TimeoutError(
            f'Controller did not become Idle; last state={self.grbl_state!r}.'
        )

    def pen_up(self, timeout=45.0):
        """Raise the pen and wait for the servo movement to finish."""
        with self._exclusive_lock:
            self._require_manual('move the pen')
            up_cmd, _down_cmd, _settle_s = self._pen_servo_commands()
            self._append_log(f'SYS Pen Up: {up_cmd}')
            self.send_manual(up_cmd)
            self.wait_until_idle(timeout=timeout)
            self.pen_up_state = True

    def pen_down(self, timeout=45.0):
        """Lower the pen and wait for the servo movement to finish."""
        with self._exclusive_lock:
            self._require_manual('move the pen')
            _up_cmd, down_cmd, _settle_s = self._pen_servo_commands()
            self._append_log(f'SYS Pen Down: {down_cmd}')
            self.send_manual(down_cmd)
            self.wait_until_idle(timeout=timeout)
            self.pen_up_state = False

    def set_zero(self):
        """Set the current carriage position as the work origin."""
        with self._exclusive_lock:
            self._require_manual('set the work origin')
            self.send_manual('G92 X0 Y0')
            self.wait_until_idle(timeout=5.0)

    def unlock(self):
        """Clear a GRBL alarm when the controller allows it."""
        with self._exclusive_lock:
            self._require_manual('unlock the controller')
            self.send_manual('$X')
            self.wait_until_idle(timeout=5.0)
            if self.grbl_state.startswith('Alarm'):
                raise RuntimeError('Controller is still in ALARM after $X.')
            if self.mode == 'Hardware' and self.applied_steps_per_mm is None:
                self.apply_machine_settings()
            self.state = 'Idle' if self.grbl_state == 'Idle' else self.grbl_state

    def go_home_xy(self):
        """Move pen-up to the configured bottom-center start/pen-swap point."""
        with self._exclusive_lock:
            self._require_manual('move to the start point')
            park_x = float(self.profile.get('park_x', 148.5))
            park_y = float(self.profile.get('park_y', 15.0))
            width = float(self.profile.get('width', 297.0))
            height = float(self.profile.get('height', 210.0))
            if not (math.isfinite(park_x) and math.isfinite(park_y)
                    and 0.0 <= park_x <= width and 0.0 <= park_y <= height):
                raise ValueError(
                    'Start/park position must be inside the configured travel area.'
                )
            travel_f = capped_feed(
                self.profile.get('travel_feed', 250.0),
                self.profile.get('max_rate', 250.0),
            )
            self.pen_up()
            self.send_manual(
                f'G0 X{park_x:.3f} Y{park_y:.3f} F{_format_feed(travel_f)}'
            )
            self.wait_until_idle()

    # -- job start ---------------------------------------------------------

    def _check_applied_settings(self, profile):
        """Refuse to plot on hardware whose applied settings are stale."""
        current_scale = (float(profile.get('sx', 5.0)), float(profile.get('sy', 5.0)))
        if self.applied_steps_per_mm != current_scale:
            raise RuntimeError(
                'Steps/mm changed after connecting. Disconnect and reconnect '
                'the Arduino, then set the work zero again before plotting.'
            )
        current_motion = (
            float(profile.get('max_rate', 250.0)),
            float(profile.get('acceleration', 5.0)),
            float(profile.get('junction_deviation', 0.05)),
        )
        if self.applied_motion_settings != current_motion:
            raise RuntimeError(
                'Motion speed/acceleration settings changed after connecting. '
                'Reconnect the Arduino or apply machine settings before plotting.'
            )
        current_pen = (
            int(round(float(profile.get('pen_up_s', 80)))),
            int(round(float(profile.get('pen_down_s', 40)))),
            int(round(float(profile.get('settle_ms', 500)))),
            bool(profile.get('servo_hold_at_up', True)),
        )
        if self.applied_pen_settings != current_pen:
            raise RuntimeError(
                'Pen settings changed after connecting. Reconnect the '
                'Arduino or apply machine settings before plotting.'
            )
        if self.applied_invert_mask != self._invert_mask():
            raise RuntimeError(
                'Direction inversion changed after connecting. Reconnect '
                'the Arduino before plotting.'
            )
        current_travel = (
            float(profile.get('width', 297.0)), float(profile.get('height', 210.0))
        )
        if self.applied_travel_limits != current_travel:
            raise RuntimeError(
                'Travel limits changed after connecting. Reconnect the '
                'Arduino or apply machine settings before plotting.'
            )

    def _begin_job_locked(self, total_commands, total_layers, layer_statuses):
        """Initialise job state; caller must hold _state_lock. Returns generation."""
        self._job_generation += 1
        generation = self._job_generation
        self._abort_flag = False
        self._resume_event.set()
        self.job_paused = False
        self.job_finished = False
        self.swap_pending = False
        self.last_error = ''
        self.job_running = True
        self.state = 'Run'
        self.job_started_at = time.monotonic()
        self.completed_commands = 0
        self.current_action_idx = 0
        self.total_layers = total_layers
        self.layer_statuses = dict(layer_statuses)
        self.total_commands = max(1, total_commands)
        return generation

    def _check_can_start_locked(self):
        if not self.is_connected():
            raise ConnectionError('Connect to GRBL or Simulation first.')
        if self.job_running or self.swap_pending:
            raise RuntimeError('A plot job is already active.')
        if self._aborting:
            raise RuntimeError(
                'The previous job is still stopping; wait for abort cleanup '
                'to finish before starting another job.'
            )
        worker = self._job_thread
        if worker is not None and worker.is_alive():
            raise RuntimeError(
                'The previous plot worker is still stopping; wait for it to '
                'finish before starting another job.'
            )
        if self.grbl_state.startswith('Alarm'):
            raise RuntimeError(
                'GRBL is alarmed. Inspect the machine and clear the alarm '
                'before plotting.'
            )

    def start_job(self, layers, actions):
        """Prepare and start a multi-layer drawing job."""
        with self._state_lock:
            self._check_can_start_locked()
        profile = dict(self.profile)
        layer_groups = split_actions_by_layer(actions, layers)
        if not layer_groups:
            raise ValueError('No active plottable paths found.')
        if self.mode == 'Hardware':
            self._check_applied_settings(profile)

        # Pre-build every layer before changing controller state. A bad
        # profile or invalid toolpath must not leave a false Run state.
        compiled_layers = []
        _up, _down, settle_s = pen_commands(profile)
        park_on_swap = bool(profile.get('park_on_swap', True))
        park_x = float(profile.get('park_x', 0.0))
        park_y = float(profile.get('park_y', 0.0))
        if park_on_swap and not (
            math.isfinite(park_x) and math.isfinite(park_y)
            and 0.0 <= park_x <= float(profile.get('width', 297.0))
            and 0.0 <= park_y <= float(profile.get('height', 210.0))
        ):
            raise ValueError(
                'Pen-swap park position must be inside the configured X/Y travel area.'
            )
        total_cmds = 3 + (1 if settle_s > 0 else 0)  # G21, G90, pen up, optional dwell
        for lyr_idx, lyr_obj, lyr_acts in layer_groups:
            if getattr(lyr_obj, 'exact', False):
                # Exact layers are plotted with the library's own G1-only
                # builder: no arc fitting or point compression may alter
                # the measured geometry.
                gcode_lines = build_exact_layer_gcode(
                    lyr_obj, lyr_idx, profile, lyr_acts)
            else:
                gcode_lines = build_layer_gcode(lyr_obj, lyr_idx, profile, lyr_acts)
            exec_lines = [ln for ln in gcode_lines if ln.split(';', 1)[0].strip()]
            compiled_layers.append((lyr_idx, lyr_obj, lyr_acts, gcode_lines, len(exec_lines)))
            total_cmds += len(exec_lines) + (1 if settle_s > 0 else 0)
            total_cmds += 1 if park_on_swap else 0

        # In Simulation, each new drawing gets a fresh trace.  Begin it
        # before marking the job running so a trace failure cannot strand
        # job_running with no worker.
        if self.mode == 'Simulation' and isinstance(self.transport, SimulatorGrblTransport):
            self.transport.begin_job_trace()

        with self._state_lock:
            self._check_can_start_locked()
            generation = self._begin_job_locked(
                total_cmds,
                len(layer_groups),
                {lyr_idx: 'Pending' for lyr_idx, _, _ in layer_groups},
            )
            worker = threading.Thread(
                target=self._stream_worker,
                args=(compiled_layers, generation, profile),
                daemon=True,
            )
            self._job_thread = worker
        try:
            worker.start()
        except Exception as exc:
            with self._state_lock:
                if generation == self._job_generation:
                    self.job_running = False
                    self.state = 'Error'
                    self.last_error = str(exc)
            raise

    def stream_lines(self, lines, on_progress=None):
        """Stream an explicit line list using the normal safety gates.

        Used by the automated bring-up dry run.  Pause, abort, disconnect
        and pen-swap gates are enforced by ``_stream_cmd`` exactly as for a
        normal plotted job.  ``job_running`` is always cleared, even if
        setup or a progress callback raises.
        """
        with self._state_lock:
            self._check_can_start_locked()
        exec_lines = []
        for ln in lines:
            clean = validate_command_line(ln)
            if clean:
                exec_lines.append(clean)
        if not exec_lines:
            raise ValueError('No executable G-code lines were provided.')

        with self._state_lock:
            self._check_can_start_locked()
            generation = self._begin_job_locked(len(exec_lines), 1, {0: 'Drawing'})
            self.current_layer_idx = 0
            self.current_layer_name = 'Safe Dry Run'
            self.current_layer_color = '#18181b'
        try:
            for clean in exec_lines:
                if on_progress:
                    on_progress('TX', clean, self.completed_commands, self.total_commands)
                if not self._stream_cmd(clean, generation):
                    return False
                if on_progress:
                    on_progress('OK', clean, self.completed_commands, self.total_commands)
            self.wait_until_idle(generation=generation)
            with self._state_lock:
                if generation == self._job_generation and not self._abort_flag:
                    self.layer_statuses[0] = 'Done'
                    self.job_finished = True
                    self.state = 'Idle'
            self._append_log('SYS Safe dry run completed with strict ok flow control.')
            return True
        except _JobAborted:
            self._append_log('SYS Safe dry run aborted.')
            return False
        except Exception as exc:
            if self._abort_flag or generation != self._job_generation:
                self._append_log(f'WARN Safe dry run stopped: {exc}')
                return False
            with self._state_lock:
                self.last_error = str(exc)
                self.state = 'Error'
            self._append_log(f'ERR {exc}')
            return False
        finally:
            with self._state_lock:
                if generation == self._job_generation:
                    self.job_running = False
                    self.job_paused = False
                    self.swap_pending = False

    # -- pause / resume / swap / abort -------------------------------------

    def pause_job(self):
        """Pause the current drawing job (feed hold)."""
        with self._state_lock:
            if not self.job_running or self.swap_pending or self._aborting:
                return
            if not self.is_connected():
                raise ConnectionError(
                    f'Disconnected: {self.disconnect_reason or "link closed"}'
                )
            self.job_paused = True
            self._resume_event.clear()
            self.state = 'Hold'
            transport = self.transport
        if transport is not None:
            transport.send_realtime('!')
        self._append_log('SYS Feed Hold (!) sent — plotting paused.')

    def resume_job(self):
        """Resume a paused drawing job, re-sending cycle start until it takes.

        A single ``~`` sent while the planner is still decelerating into
        Hold is discarded by the firmware, so a helper thread repeats it
        (harmless when already running) until the status leaves Hold.
        """
        with self._state_lock:
            if not self.job_running or self._aborting:
                return
            if not self.is_connected():
                raise ConnectionError(
                    f'Disconnected: {self.disconnect_reason or "link closed"}'
                )
            if self.swap_pending:
                self.confirm_pen_swap()
                return
            self.job_paused = False
            self._resume_event.set()
            self.state = 'Run'
            generation = self._job_generation
        self._append_log('SYS Cycle Start (~) sent — plotting resumed.')
        threading.Thread(
            target=self._resume_worker, args=(generation,), daemon=True
        ).start()

    def _resume_worker(self, generation):
        """Repeat '~' until the controller leaves Hold (bounded)."""
        for _attempt in range(20):
            with self._state_lock:
                if generation != self._job_generation or not self.job_running \
                        or self.job_paused or self._abort_flag or self._aborting:
                    return
                transport = self.transport
            if transport is None or not transport.is_open():
                return
            try:
                transport.send_realtime('~')
            except Exception as exc:
                self._append_log(f'WARN Cycle start failed: {exc}')
                return
            time.sleep(0.3)
            if self.grbl_state != 'Hold':
                return
        if self.job_running and generation == self._job_generation \
                and self.grbl_state == 'Hold':
            with self._state_lock:
                self.state = 'Hold'
                self.last_error = 'Controller did not leave Hold after repeated cycle start.'
            self._append_log('WARN Controller is still in Hold after repeated ~; check the machine.')

    def confirm_pen_swap(self):
        """Allow the drawing job to continue after a marker change."""
        with self._state_lock:
            if self.swap_pending and not self._abort_flag:
                self._swap_decision = 'continue'
                self.swap_pending = False
                self.state = 'Run'
                self._swap_event.set()
                self._append_log('SYS Pen swap confirmed by user — continuing next layer.')

    def skip_next_layer(self):
        """Skip the marker layer that is waiting to be drawn."""
        with self._state_lock:
            if self.swap_pending and not self._abort_flag:
                self._swap_decision = 'skip'
                self.swap_pending = False
                self.state = 'Run'
                self._swap_event.set()
                self._append_log('SYS User chose to skip next color layer.')

    def _signal_abort(self):
        """Bump the generation and release every gate; returns (generation, transport)."""
        with self._state_lock:
            self._job_generation += 1
            generation = self._job_generation
            self._abort_flag = True
            self.job_paused = False
            self._release_gates_locked('abort')
            return generation, self.transport

    def abort_job(self, quiet=False):
        """Stop the current job without blocking the caller (Tk-safe).

        Signals the worker, sends a soft reset immediately, and hands the
        join + pen-up confirmation to a cleanup thread.  ``Idle`` is only
        reported once the pen-up is confirmed and no Alarm is present.
        """
        with self._state_lock:
            if self._aborting:
                transport = self.transport
                generation = None
            else:
                self._aborting = True
                generation, transport = self._signal_abort()
                self.state = 'Aborting' if self.is_connected() else 'Offline'
        if transport is not None and transport.is_open():
            try:
                transport.send_realtime('\x18')  # GRBL soft reset
            except Exception as exc:
                self._append_log(f'WARN Soft reset on abort failed: {exc}')
        if generation is None:
            return  # cleanup already in progress; reset re-sent above
        cleanup = threading.Thread(
            target=self._abort_cleanup,
            args=(generation, transport, quiet),
            daemon=True,
        )
        self._abort_cleanup_thread = cleanup
        cleanup.start()

    def _pen_up_after_reset(self, transport, attempts=3):
        """Confirm pen-up after a soft reset, retrying past the RX flush.

        The firmware flushes its serial buffer for up to ~500 ms after
        Ctrl-X, which used to swallow an M5 sent after only 200 ms.  Wait
        past that window, then retry a bounded number of times.
        Returns (ok, message).
        """
        up_cmd, _down_cmd, _settle_s = self._pen_servo_commands()
        time.sleep(0.65)
        message = 'pen-up not attempted'
        for attempt in range(max(1, attempts)):
            if transport is not self.transport or not transport.is_open():
                return False, 'disconnected before pen-up could be confirmed'
            if self.grbl_state.startswith('Alarm'):
                return False, f'controller in {self.grbl_state}'
            try:
                ok, message = transport.send_line_sync(up_cmd, timeout=3.0)
                if ok:
                    self.wait_until_idle(timeout=8.0, allow_abort=True)
                    self.pen_up_state = True
                    return True, 'pen up confirmed'
            except Exception as exc:
                message = str(exc)
            if attempt + 1 < attempts:
                time.sleep(0.5)
        return False, message

    def _abort_cleanup(self, generation, transport, quiet):
        """Join the worker and confirm pen-up after an abort (background)."""
        worker = self._job_thread
        if worker is not None and worker is not threading.current_thread():
            worker.join(timeout=15.0)
            if worker.is_alive():
                self._append_log(
                    'WARN Plot worker did not stop within 15 s of abort; '
                    'it cannot affect a new job (generation guard).'
                )
        with self._state_lock:
            if generation == self._job_generation:
                self.job_running = False
                self.job_paused = False
                self.swap_pending = False
        pen_ok = False
        pen_message = ''
        if transport is not None and transport is self.transport \
                and transport.is_open() \
                and not self.grbl_state.startswith('Alarm'):
            pen_ok, pen_message = self._pen_up_after_reset(transport)
        if isinstance(transport, SimulatorGrblTransport):
            try:
                transport.end_job_trace('aborted/stopped by user')
            except Exception:
                pass
        with self._state_lock:
            if generation == self._job_generation:
                self.job_running = False
                self.job_paused = False
                self.swap_pending = False
                self._aborting = False
                if transport is None or transport is not self.transport \
                        or not self.is_connected():
                    self.state = 'Offline'
                    if self.disconnect_reason:
                        self.last_error = f'Connection lost: {self.disconnect_reason}'
                elif self.grbl_state.startswith('Alarm'):
                    self.state = 'Alarm'
                    self.last_error = (
                        self.last_error or 'Controller in ALARM after abort.'
                    )
                elif pen_ok:
                    self.state = 'Idle'
                else:
                    self.state = 'Error'
                    self.last_error = (
                        f'Abort could not confirm pen-up: {pen_message}'
                    )
        if not quiet:
            self._append_log('SYS Job aborted (soft reset; pen-up requested).')

    # -- streaming worker ----------------------------------------------------

    def _generation_stale(self, generation):
        return generation is not None and generation != self._job_generation

    def _stream_ack_timeout(self):
        """Per-line ack timeout for job streaming, from machine geometry.

        'ok' is delayed while the planner queue is full until the
        oldest queued block finishes, so the timeout must cover the
        longest legitimate block: a full work-area diagonal at the
        slowest job feed, plus accel/decel and pen-settle allowance.
        With the default profile that is ~364 mm at 250 mm/min
        (~88 s); the old fixed 20 s killed jobs during the ~37 s
        park travel.  The transport additionally extends the wait
        while status reports show motion progressing.
        """
        profile = self.profile
        try:
            width = float(profile.get('width', 297.0))
            height = float(profile.get('height', 210.0))
            max_rate = float(profile.get('max_rate', 250.0))
            feeds = [
                capped_feed(profile.get(key, max_rate), max_rate)
                for key in ('travel_feed', 'draw_feed')
            ]
            accel = float(profile.get('acceleration', 5.0))
        except (TypeError, ValueError):
            return 180.0
        diagonal = math.hypot(max(width, 0.0), max(height, 0.0))
        slowest = min(feeds) if feeds else max_rate
        if not math.isfinite(slowest) or slowest <= 0:
            slowest = 250.0
        cruise_s = diagonal / slowest * 60.0
        ramp_s = (slowest / 60.0) / accel if accel > 0 else 0.0
        return min(1800.0, max(60.0, cruise_s * 1.25 + ramp_s + 30.0))

    def _stream_cmd(self, cmd, generation=None):
        """Send one line, wait for its acknowledgement, then update pen state.

        Returns False when the job was aborted/superseded; raises on real
        command failures.
        """
        if self.swap_pending and not self._generation_stale(generation):
            raise RuntimeError('Internal error: G-code attempted while pen-swap gate is active.')
        while not self._resume_event.is_set():
            if self._abort_flag or self._generation_stale(generation):
                return False
            if not self.is_connected():
                raise ConnectionError(
                    f'Disconnected while paused: {self.disconnect_reason or "link closed"}'
                )
            self._resume_event.wait(0.05)
        if self._abort_flag or self._generation_stale(generation):
            return False
        if not self.is_connected():
            raise ConnectionError(
                f'Disconnected: {self.disconnect_reason or "link closed"}'
            )
        clean = validate_command_line(cmd)
        if not clean:
            return True

        # If a feed hold is still latched despite resume, nudge cycle
        # start again before queueing more motion (the resume thread also
        # repeats '~'; sending it here too is harmless).
        if self.grbl_state == 'Hold' and not self.job_paused:
            try:
                self.transport.send_realtime('~')
            except Exception:
                pass

        up_cmd, down_cmd, _settle_s = self._pen_servo_commands()
        clean_upper = clean.upper()
        new_pen_state = None
        if clean_upper == up_cmd.upper():
            new_pen_state = True
        elif clean_upper == down_cmd.upper():
            new_pen_state = False
        else:
            m_match = re.match(r'^M(\d+)\b', clean_upper)
            if m_match:
                m_code = int(m_match.group(1))
                if m_code in (3, 4):
                    new_pen_state = False
                elif m_code in (5, 2, 30):
                    new_pen_state = True

        try:
            ok, message = self.transport.send_line_sync(
                clean, timeout=self._stream_ack_timeout())
        except Exception:
            if self._abort_flag or self._generation_stale(generation):
                return False
            raise
        if not ok:
            if self._abort_flag or self._generation_stale(generation):
                return False
            raise RuntimeError(f'GRBL rejected "{clean}": {message}')
        if new_pen_state is not None:
            self.pen_up_state = new_pen_state
        self.completed_commands += 1
        return True

    def _stream_worker(self, compiled_layers, generation, profile):
        """Run the drawing job in a background thread."""
        try:
            # Everything that can raise lives inside the try, and the
            # finally always clears job_running for the live generation,
            # so an early error can never strand the controller.
            up_cmd, _down_cmd, settle_s = pen_commands(profile)
            travel_feed = capped_feed(
                profile.get('travel_feed', 250.0), profile.get('max_rate', 250.0)
            )
            park_on_swap = bool(profile.get('park_on_swap', True))
            park_x = float(profile.get('park_x', 0.0))
            park_y = float(profile.get('park_y', 0.0))

            init_commands = ['G21', 'G90', up_cmd]
            if settle_s > 0:
                init_commands.append(f'G4 P{settle_s:.2f}')
            for command in init_commands:
                if not self._stream_cmd(command, generation):
                    return

            skipped = set()
            for layer_position, (layer_index, layer, layer_actions,
                                 gcode_lines, command_count) in enumerate(compiled_layers):
                if self._abort_flag or self._generation_stale(generation):
                    return
                if layer_position in skipped:
                    self.layer_statuses[layer_index] = 'Skipped'
                    skipped_commands = command_count + (1 if settle_s > 0 else 0)
                    if park_on_swap:
                        skipped_commands += 1
                    self.total_commands = max(
                        self.completed_commands,
                        self.total_commands - skipped_commands,
                    )
                    self._append_log(f'SYS Skipped layer: {layer.name}')
                    continue

                self.current_layer_idx = layer_index
                self.current_layer_name = layer.name
                self.current_layer_color = layer.color
                self.layer_statuses[layer_index] = 'Drawing'
                self._append_log(
                    f'SYS Starting layer {layer_position + 1}/{len(compiled_layers)}: '
                    f'{layer.name} ({layer.color})'
                )

                for line in gcode_lines:
                    if not self._stream_cmd(line, generation):
                        return
                    clean = line.split(';', 1)[0].strip().upper()
                    if clean.startswith(('G0 ', 'G1 ', 'G2 ', 'G3 ')) \
                            and ('X' in clean or 'Y' in clean):
                        self.current_action_idx += 1

                if not self.pen_up_state:
                    if not self._stream_cmd(up_cmd, generation):
                        return
                if settle_s > 0 and not self._stream_cmd(
                        f'G4 P{settle_s:.2f}', generation):
                    return
                if park_on_swap:
                    if not self._stream_cmd(
                        f'G0 X{park_x:.3f} Y{park_y:.3f} F{_format_feed(travel_feed)}',
                        generation,
                    ):
                        return
                # A real colour layer can take several minutes; abort and
                # disconnect are still honoured immediately inside the wait.
                self.wait_until_idle(timeout=1800.0, generation=generation)
                if self._abort_flag or self._generation_stale(generation):
                    return
                self.layer_statuses[layer_index] = 'Done'

                next_position = next(
                    (index for index in range(layer_position + 1, len(compiled_layers))
                     if index not in skipped),
                    None,
                )
                if next_position is None:
                    continue

                next_index, next_layer, *_ = compiled_layers[next_position]
                self._wait_for_pen_swap(layer, next_layer, len(layer.paths), generation)
                if self._swap_decision == 'abort' or self._abort_flag \
                        or self._generation_stale(generation):
                    return

                while self._swap_decision == 'skip':
                    skipped.add(next_position)
                    self.layer_statuses[next_index] = 'Skipped'
                    self._append_log(f'SYS Skipped layer: {next_layer.name}')
                    next_position = next(
                        (index for index in range(next_position + 1, len(compiled_layers))
                         if index not in skipped),
                        None,
                    )
                    if next_position is None:
                        break
                    next_index, next_layer, *_ = compiled_layers[next_position]
                    self._wait_for_pen_swap(
                        layer, next_layer, len(layer.paths), generation
                    )
                    if self._swap_decision == 'abort' or self._abort_flag \
                            or self._generation_stale(generation):
                        return

            with self._state_lock:
                if not self._abort_flag and generation == self._job_generation:
                    self.job_finished = True
                    self.state = 'Idle'
                    self._append_log('SYS Plot job completed cleanly; planner is Idle.')
        except _JobAborted:
            self._append_log('SYS Plot job aborted.')
        except Exception as exc:
            if self._abort_flag or self._generation_stale(generation):
                self._append_log(f'WARN Plot worker stopped after abort: {exc}')
            else:
                # The firmware still holds queued blocks and would
                # keep executing them pen-down after the host gave
                # up (exactly what the ack-timeout failure looked
                # like on the machine).  Stop it and raise the pen
                # via soft reset before reporting the error.
                transport = self.transport
                if isinstance(transport, SerialGrblTransport) \
                        and transport.is_open():
                    try:
                        transport.send_realtime('\x18')
                        self._append_log(
                            'SYS Soft reset sent after job error; '
                            'queued motion stopped and pen raised.')
                    except Exception as reset_exc:
                        self._append_log(
                            f'WARN Soft reset after job error failed: '
                            f'{reset_exc}')
                with self._state_lock:
                    self.last_error = str(exc)
                    self.state = 'Error'
                self._append_log(f'ERR {exc}')
        finally:
            with self._state_lock:
                current = generation == self._job_generation
                # Also clear while abort cleanup is in progress: no new
                # job can start until cleanup finishes (_aborting gate),
                # so this cannot clear a newer job's state, and
                # job_running truthfully reflects the dead worker while
                # pen-up confirmation continues in the background.
                if current or self._aborting:
                    self.job_running = False
                    self.job_paused = False
                    self.swap_pending = False
            if current and self.mode == 'Simulation' \
                    and isinstance(self.transport, SimulatorGrblTransport):
                if self.job_finished:
                    trace_status = 'completed successfully'
                elif self.last_error:
                    trace_status = f'error: {self.last_error}'
                elif self._abort_flag:
                    trace_status = 'aborted/stopped by user'
                else:
                    trace_status = 'stopped before completion'
                try:
                    self.transport.end_job_trace(trace_status)
                except Exception:
                    pass

    def _wait_for_pen_swap(self, finished_layer, next_layer, stroke_count, generation=None):
        """Halt all G-code streaming and block until user confirms marker swap.

        The wait re-checks abort/alarm/disconnect/generation every 100 ms,
        so an alarm or abort that lands before or during the wait always
        releases it -- the job can never hang here forever.
        """
        with self._state_lock:
            if self._abort_flag or self._generation_stale(generation) \
                    or self.grbl_state.startswith('Alarm') \
                    or not self.is_connected():
                self._swap_decision = 'abort'
                return
            self.swap_finished_layer = finished_layer
            self.swap_next_layer = next_layer
            self.swap_finished_strokes = stroke_count
            self._swap_decision = 'continue'
            self._swap_event.clear()
            self.swap_pending = True
            self.state = 'Waiting Pen Swap'
        self._append_log(
            f'SYS PAUSED for Pen Swap (Pen UP / Z-up held): "{finished_layer.name}" '
            f'finished -> insert "{next_layer.name}" ({next_layer.color}).'
        )
        while not self._swap_event.wait(0.1):
            with self._state_lock:
                if self._abort_flag or self._generation_stale(generation) \
                        or self.grbl_state.startswith('Alarm') \
                        or not self.is_connected():
                    self._swap_decision = 'abort'
                    if generation is None or generation == self._job_generation:
                        self.swap_pending = False
                    self._swap_event.set()
                    break
