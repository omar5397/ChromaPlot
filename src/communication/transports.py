"""Serial and simulated GRBL transports. These classes move bytes and lines only.

Acknowledgement discipline: exactly one single-line, pure-ASCII command is
outstanding at a time.  Multi-line input, non-ASCII characters (for example
a Unicode minus sign, which must never be silently dropped and turn
``X-10`` into ``X10``), embedded real-time characters (``! ~ ?`` -- the
firmware extracts those even inside comments) and over-long lines are
rejected *before* anything is written, so the ok/error stream can never
desynchronise.  Stale acknowledgements found before a send are logged, and
a stale alarm/disconnect is surfaced instead of being thrown away.

pyserial is optional at import time: without it the simulator still works
and only opening real hardware reports the missing dependency.
"""

import math
import queue
import re
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

try:  # Hardware support is optional; the simulator must work without it.
    import serial
    import serial.tools.list_ports
except ImportError:  # pragma: no cover - exercised only without pyserial
    serial = None

GRBL_ERRORS = {
    1: 'G-code words consist of a letter and a value. Letter was not found.',
    2: 'Numeric value format is not valid or missing.',
    3: 'Grbl "$" system command was not recognized or supported.',
    8: 'Grbl "$" command cannot be used unless Grbl is IDLE.',
    9: 'G-code locked out during alarm or jog state.',
    20: 'Unsupported or invalid g-code command found in block.',
    22: 'Feed rate has not yet been set or is undefined.',
    24: 'Two G-code commands that both require the use of the XYZ axis words were detected.',
    33: 'Motion command target is invalid.',
}

_STATUS_RE = re.compile(r'^<([^|>]+)(.*)>')

_MPOS_RE = re.compile(r'MPos:([-+]?\d*\.?\d+),([-+]?\d*\.?\d+),([-+]?\d*\.?\d+)')

_WPOS_RE = re.compile(r'WPos:([-+]?\d*\.?\d+),([-+]?\d*\.?\d+),([-+]?\d*\.?\d+)')

_WCO_RE = re.compile(r'WCO:([-+]?\d*\.?\d+),([-+]?\d*\.?\d+),([-+]?\d*\.?\d+)')

_REALTIME_BYTES = {b'?', b'!', b'~', b'\x18'}

# The firmware rejects lines longer than its 127-byte receive buffer;
# reject them here with a clear message instead of a cryptic error.
MAX_COMMAND_LENGTH = 127


def validate_command_line(line):
    """Validate one outbound command and return its cleaned form.

    Raises ValueError for anything that could desynchronise the
    acknowledgement stream or change meaning in transit: multiple lines,
    non-ASCII or control characters, embedded real-time bytes, or a line
    longer than the firmware buffer.  Tabs are converted to spaces (the
    firmware parser does not accept tabs).  A comment-only line cleans to
    ``''``.
    """
    if not isinstance(line, str):
        raise ValueError(f'Command must be text, got {type(line).__name__}.')
    if '\n' in line or '\r' in line:
        raise ValueError(
            'Refusing to send a multi-line command: send one G-code line at '
            'a time so each acknowledgement matches its command.'
        )
    # A ';' comment is stripped here and never reaches the wire, so
    # real-time/non-ASCII characters inside it cannot desynchronise
    # anything.  (Rejecting them there once made every Black & White
    # job fail on its layer-header comment before the first move.)
    # The executable part is still checked strictly.
    executable = line.split(';', 1)[0]
    for ch in executable:
        if ord(ch) > 127:
            raise ValueError(
                f'Refusing to send non-ASCII character {ch!r} (U+{ord(ch):04X}) '
                'in a command; it would be dropped or mangled in transit. '
                'Use plain ASCII (for example a hyphen-minus for negatives).'
            )
        if ord(ch) < 32 and ch != '\t':
            raise ValueError(f'Refusing to send control character {ch!r} in a command.')
    if any(ch in executable for ch in '!~?'):
        raise ValueError(
            'Refusing to send a line containing a real-time character '
            '(!, ~ or ?) outside a comment; the firmware acts on those '
            'immediately, which would desynchronise acknowledgements.'
        )
    clean = ' '.join(executable.replace('\t', ' ').split())
    if len(clean) > MAX_COMMAND_LENGTH:
        raise ValueError(
            f'Command is {len(clean)} characters; the firmware accepts at '
            f'most {MAX_COMMAND_LENGTH}.'
        )
    return clean


def validate_serial_port(port):
    """Validate a serial device name; reject pyserial URL handlers."""
    if not isinstance(port, str):
        raise ValueError('Select a valid COM port first.')
    name = port.strip()
    if not name or name == 'No ports':
        raise ValueError('Select a valid COM port first.')
    if '://' in name or any(ch.isspace() or ord(ch) < 32 for ch in name):
        raise ValueError(
            f'Invalid serial port {port!r}: expected a device name such as '
            'COM3 or /dev/ttyUSB0 (network/socket URLs are not accepted).'
        )
    return name


def _trace_tx(mode, payload, logger=None):
    """Print an outbound command and optionally persist it to the active trace."""
    line = f"[PY -> ARDUINO | {mode}] {payload}"
    if logger is not None:
        logger.write(line)
    else:
        print(line, flush=True)


def _trace_realtime_tx(mode, byte_char, logger=None):
    """Print a readable description of an outbound GRBL real-time byte."""
    data = byte_char.encode('latin-1') if isinstance(byte_char, str) else bytes(byte_char)
    labels = {
        b'?': 'STATUS QUERY',
        b'!': 'FEED HOLD / PAUSE',
        b'~': 'CYCLE START / RESUME',
        b'\x18': 'SOFT RESET (Ctrl+X)',
    }
    if len(data) == 1:
        raw = repr(data.decode('latin-1'))
    else:
        raw = ' '.join(f'0x{value:02X}' for value in data)
    label = labels.get(data, 'REALTIME CONTROL')
    _trace_tx(mode, f'REALTIME {raw} - {label}', logger=logger)


def _realtime_bytes(byte_char):
    """Validate and normalise one real-time control byte."""
    data = byte_char.encode('latin-1') if isinstance(byte_char, str) else bytes(byte_char)
    if data not in _REALTIME_BYTES:
        raise ValueError(f'Invalid real-time control byte: {byte_char!r}')
    return data


def list_serial_ports():
    """Return list of (device, description) tuples for available serial COM ports."""
    if serial is None:
        return []
    try:
        infos = serial.tools.list_ports.comports()
    except Exception:
        return []
    return [(info.device, info.description or info.device) for info in infos]


# Shared transport interface and available COM-port discovery.
class BaseTransport:
    """Common transport interface for live GRBL Serial and Offline Simulator."""

    def connect(self):
        """Open the connection and verify that the expected firmware responds."""
        raise NotImplementedError

    def disconnect(self):
        """Stop background threads and close the serial connection."""
        raise NotImplementedError

    def send_line_sync(self, line, timeout=15.0):
        """Send one command and wait for its acknowledgement."""
        raise NotImplementedError

    def send_realtime(self, byte_char):
        """Send an immediate GRBL control byte."""
        raise NotImplementedError

    def is_open(self):
        """Return whether the transport connection is currently open."""
        return False


# Physical USB serial transport.
class SerialGrblTransport(BaseTransport):
    """PySerial GRBL transport with background reader and strict line-by-line ack queue."""

    def __init__(self, port, baudrate=115200, on_rx_line=None, on_status=None,
                 on_log=None, on_disconnect=None):
        """Set up the transport or controller state."""
        self.port = validate_serial_port(port)
        baud = int(baudrate)
        if not 300 <= baud <= 1000000:
            raise ValueError(f'Invalid baud rate: {baudrate!r}')
        self.baudrate = baud
        self.on_rx_line = on_rx_line
        self.on_status = on_status
        self.on_log = on_log
        self.on_disconnect = on_disconnect

        self._ser = None
        self._stop_evt = threading.Event()
        self._reader_thread = None
        self._poller_thread = None
        self._tx_lock = threading.Lock()
        self._cmd_lock = threading.Lock()
        self._ack_queue = queue.Queue()
        self._cancel_ack_evt = threading.Event()
        self._link_dead = False
        self._disconnect_notified = False
        self._ack_desynced = False
        self._last_wco = None
        self._seen_work_coords = False
        # Latest status report, for progress-aware ack waiting: when the
        # planner queue is full the firmware delays 'ok' until the oldest
        # queued block finishes, which for a long travel move at this
        # machine's feed/accel takes far longer than a fixed timeout.
        self._status_state = ''
        self._status_pos = None
        self._status_at = 0.0
        self._status_progress_at = 0.0
        self.grbl_version = ''
        self.firmware_id = ''
        self.build_info = ''

    def is_open(self):
        """Return whether the transport connection is currently open."""
        return (
            self._ser is not None
            and self._ser.is_open
            and not self._link_dead
            and not self._stop_evt.is_set()
        )

    def _log(self, msg):
        """Send a message to the configured log callback (never raises)."""
        if self.on_log:
            try:
                self.on_log(msg)
            except Exception:
                pass

    def _mark_link_dead(self, reason):
        """Record an unexpected link loss and notify exactly once."""
        if self._stop_evt.is_set() or self._disconnect_notified:
            return
        self._link_dead = True
        self._disconnect_notified = True
        self._log(f'ERR Serial link lost: {reason}')
        self._ack_queue.put(('disconnect', str(reason)))
        if self.on_disconnect:
            try:
                self.on_disconnect(str(reason))
            except Exception as exc:  # a broken callback must not kill us
                self._log(f'WARN Disconnect callback failed: {exc}')

    def connect(self, wait_for_banner=True, banner_timeout=6.0):
        """Open with DTR/RTS held low where supported, then verify the firmware.

        Ctrl-X asks the running firmware to stop queued motion; the ChromaPlot
        firmware preserves the current step position and G92 offset. Some USB
        adapters may still reset the Uno when a port opens, so the operator must
        confirm/set the work zero whenever the reported position is uncertain.
        """
        if serial is None:
            raise ConnectionError(
                'pyserial is not installed, so hardware cannot be opened. '
                'Install pyserial or use Simulation mode.'
            )
        self._stop_evt.clear()
        self._link_dead = False
        self._disconnect_notified = False
        self._ack_desynced = False
        self._cancel_ack_evt.clear()
        self._last_wco = None
        self._seen_work_coords = False
        self.grbl_version = ''
        self.firmware_id = ''
        self.build_info = ''
        # Request DTR/RTS low before opening. Some USB adapters still create a
        # reset edge; the UI therefore never assumes the physical work zero.
        try:
            self._ser = serial.Serial(
                port=None,
                baudrate=self.baudrate,
                bytesize=serial.EIGHTBITS,
                parity=serial.PARITY_NONE,
                stopbits=serial.STOPBITS_ONE,
                timeout=0.1,
                write_timeout=2.0,
            )
            self._ser.dtr = False
            self._ser.rts = False
            self._ser.port = self.port
            self._ser.open()
        except Exception as exc:
            self._ser = None
            raise ConnectionError(f'Could not open {self.port}: {exc}') from exc
        time.sleep(0.15)
        self._reader_thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._reader_thread.start()

        if wait_for_banner:
            timeout = float(banner_timeout)
            identify_deadline = time.monotonic() + min(1.5, timeout)
            # First accept a banner if one is already buffered. Otherwise
            # request a fresh firmware banner with a non-destructive Ctrl-X.
            while time.monotonic() < identify_deadline and not self.firmware_id:
                time.sleep(0.05)

            # If nothing arrived, inject soft reset until a device answers.
            if not self.firmware_id:
                retry_deadline = time.monotonic() + timeout
                next_reset = time.monotonic() + 0.05
                while time.monotonic() < retry_deadline and not self.firmware_id:
                    if time.monotonic() >= next_reset:
                        self.send_realtime('\x18')  # GRBL soft reset, not a line command
                        next_reset = time.monotonic() + 0.8
                    time.sleep(0.05)

            if not self.firmware_id:
                self.disconnect()
                raise ConnectionError(
                    f'No GRBL banner received on {self.port} within '
                    f'{timeout:.1f}s. Check baud rate, cable, power and firmware.'
                )
            low_id = self.firmware_id.lower()
            if 'chromaplot' in low_id and 'grbl' not in low_id:
                ident = self.firmware_id
                self.disconnect()
                raise ConnectionError(
                    'Custom CHROMAPLOT/1.2 firmware detected. This app controller '
                    'requires ChromaPlotGRBL. Upload ChromaPlotGRBL/ChromaPlotGRBL.ino, '
                    'not stock GRBL, or use the legacy controller for this firmware. '
                    f'Banner: {ident}'
                )

            # Always perform an explicit soft reset and require a FRESH GRBL
            # banner.  No G-code is written before this point.
            self.grbl_version = ''
            reset_deadline = time.monotonic() + max(2.0, timeout)
            next_reset = time.monotonic() + 0.05
            while time.monotonic() < reset_deadline and not self.grbl_version:
                if time.monotonic() >= next_reset:
                    self.send_realtime('\x18')
                    next_reset = time.monotonic() + 0.8
                time.sleep(0.05)
            if not self.grbl_version:
                self.disconnect()
                raise ConnectionError('GRBL soft reset did not produce a fresh welcome banner.')

        self.clear_acks()
        self.send_realtime('?')
        self._poller_thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._poller_thread.start()

    def disconnect(self):
        """Stop background threads and close the serial connection."""
        self._stop_evt.set()
        self._cancel_ack_evt.set()
        if self._ser is not None:
            try:
                self._ser.close()
            except Exception:
                pass
            self._ser = None
        current = threading.current_thread()
        for thread in (self._reader_thread, self._poller_thread):
            if thread is not None and thread is not current and thread.is_alive():
                thread.join(timeout=1.0)
        self._reader_thread = None
        self._poller_thread = None

    def _poll_loop(self):
        """Request machine status at a steady interval."""
        while not self._stop_evt.is_set():
            if self.is_open():
                try:
                    with self._tx_lock:
                        # Periodic '?' polling is intentionally not printed;
                        # otherwise the console would fill with status queries.
                        self._ser.write(b'?')
                except Exception as exc:
                    self._mark_link_dead(f'status poll write failed: {exc}')
                    break
            self._stop_evt.wait(0.25)

    def _reader_loop(self):
        """Read serial responses and route acknowledgements and status reports."""
        while not self._stop_evt.is_set():
            if self._ser is None or not self._ser.is_open:
                self._mark_link_dead('serial port closed unexpectedly')
                break
            try:
                raw = self._ser.readline()
            except Exception as exc:
                self._mark_link_dead(f'serial read error: {exc}')
                break
            if not raw:
                continue
            # A misbehaving callback must never kill the reader thread:
            # each line is handled inside its own guard.
            try:
                self._handle_rx_line(raw)
            except Exception as exc:
                self._log(f'WARN Error handling received line {raw!r}: {exc}')

    def _handle_rx_line(self, raw):
        """Route one received line to status, identity, or ack handling."""
        line = raw.decode('utf-8', errors='replace').strip()
        if not line:
            return
        if line.startswith('<'):
            self._parse_status(line)
            return

        self._log(f'RX < {line}')
        if self.on_rx_line:
            try:
                self.on_rx_line(line)
            except Exception as exc:
                self._log(f'WARN RX callback failed: {exc}')

        low = line.lower()
        if low.startswith('[ver:'):
            self.build_info = line
        if not self.firmware_id and any(
            token in low for token in ('grbl', 'fluidnc', 'grblhal', 'chromaplot')
        ):
            self.firmware_id = line
        if 'grbl' in low and not self.grbl_version:
            self.grbl_version = line
        elif low == 'ok':
            self._ack_queue.put(('ok', line))
        elif low.startswith('error:'):
            self._ack_queue.put(('error', line))
        elif low.startswith('alarm:'):
            self._ack_queue.put(('alarm', line))

    def _parse_status(self, line):
        """Convert a GRBL status line into machine state and work coordinates.

        The reported position must stay in one coordinate frame: once work
        coordinates (WPos, or MPos+WCO) have been seen, a bare MPos report
        is converted with the last known WCO instead of being mistaken for
        work coordinates, which would make the position (and the jog
        travel check) jump by the work offset.
        """
        m = _STATUS_RE.match(line)
        if not m:
            return
        state_full = m.group(1).strip()
        state = state_full.split(':', 1)[0]
        rest = m.group(2)
        pos = None
        offset_match = _WCO_RE.search(rest)
        if offset_match:
            self._last_wco = tuple(float(offset_match.group(i)) for i in range(1, 4))
            self._seen_work_coords = True
        work_match = _WPOS_RE.search(rest)
        if work_match:
            self._seen_work_coords = True
            pos = tuple(float(work_match.group(i)) for i in range(1, 4))
        else:
            machine_match = _MPOS_RE.search(rest)
            if machine_match:
                machine = tuple(float(machine_match.group(i)) for i in range(1, 4))
                if self._last_wco is not None:
                    pos = tuple(machine[i] - self._last_wco[i] for i in range(3))
                elif not self._seen_work_coords:
                    # No work offset has ever been reported, so machine
                    # coordinates are the only frame available; using them
                    # consistently cannot cause a jump.
                    pos = machine
                # else: work frame is known but this report cannot be
                # converted; keep the previous position rather than jump.
        now = time.monotonic()
        moved = (
            pos is not None and getattr(self, '_status_pos', None) is not None
            and any(abs(pos[i] - self._status_pos[i]) > 0.005
                    for i in range(2))
        )
        if moved or state != getattr(self, '_status_state', ''):
            self._status_progress_at = now
        self._status_state = state
        if pos is not None:
            self._status_pos = pos
        self._status_at = now
        if not self.on_status:
            return
        try:
            self.on_status(state, pos, line)
        except Exception as exc:
            self._log(f'WARN Status callback failed: {exc}')

    def clear_acks(self):
        """Remove old acknowledgements before a new command; return what was dropped.

        Dropped acknowledgements are logged, never silently discarded, so
        a stale alarm or disconnect remains visible to the caller.
        """
        discarded = []
        while True:
            try:
                discarded.append(self._ack_queue.get_nowait())
            except queue.Empty:
                break
        for kind, msg in discarded:
            self._log(f'WARN Discarded stale {kind} acknowledgement: {msg}')
        return discarded

    def send_realtime(self, byte_char):
        """Send an immediate GRBL control byte."""
        data = _realtime_bytes(byte_char)
        if not self.is_open():
            raise ConnectionError('Serial port is closed; cannot send real-time command.')
        _trace_realtime_tx('HARDWARE', data)
        try:
            with self._tx_lock:
                self._ser.write(data)
                self._ser.flush()
        except Exception as exc:
            self._mark_link_dead(f'real-time write failed: {exc}')
            raise ConnectionError(f'Serial write failed: {exc}') from exc
        if data == b'\x18':
            # A reset abandons any command still waiting for its ack and
            # resynchronises the ack stream.
            self._cancel_ack_evt.set()
            self._ack_desynced = False

    def send_line_sync(self, line, timeout=20.0):
        """Send one G-code block and wait strictly for GRBL 'ok' (or error/alarm)."""
        clean = validate_command_line(line)
        if not clean:
            return True, 'ok (comment skipped)'
        if not self.is_open():
            raise ConnectionError('Serial port is closed.')
        if self._ack_desynced:
            raise ConnectionError(
                'Acknowledgement stream is desynchronised after a timeout; '
                'reset (Ctrl-X) or reconnect before sending more commands.'
            )

        with self._cmd_lock:
            for kind, msg in self.clear_acks():
                if kind == 'disconnect':
                    raise ConnectionError(msg)
                if kind == 'alarm':
                    return False, f'{msg} (received before sending; command not sent)'
            self._cancel_ack_evt.clear()
            _trace_tx('HARDWARE', clean)
            self._log(f'TX > {clean}')
            try:
                with self._tx_lock:
                    self._ser.write((clean + '\n').encode('ascii'))
                    self._ser.flush()
            except Exception as exc:
                self._mark_link_dead(f'command write failed: {exc}')
                raise ConnectionError(f'Serial write failed: {exc}') from exc

            # 'ok' means "accepted into the planner queue", so with a
            # full queue it is delayed until the oldest queued block
            # finishes executing.  At this machine's 250 mm/min feed
            # and 5 mm/s^2 accel the park travel alone (~149 mm)
            # takes ~37 s, so a fixed 20 s deadline killed every job
            # whose queue filled during a long travel -- the firmware
            # then kept executing the queued blocks pen-down after
            # the host had already declared an error.  Treat the
            # timeout as an inactivity deadline instead: while fresh
            # status reports show the machine in Run with the position
            # progressing, or in Hold (paused on purpose), keep
            # waiting, bounded by a generous absolute cap.
            start = time.monotonic()
            deadline = start + timeout
            absolute_deadline = start + max(float(timeout), 1800.0)
            while True:
                now = time.monotonic()
                if now >= deadline:
                    fresh = (now - getattr(self, '_status_at', 0.0)) < 2.0
                    progressing = fresh and (
                        getattr(self, '_status_state', '') == 'Hold'
                        or (getattr(self, '_status_state', '') == 'Run'
                            and (now - getattr(self, '_status_progress_at', 0.0)) < timeout)
                    )
                    if not progressing or now >= absolute_deadline:
                        break
                    extend_to = (
                        now + timeout if getattr(self, '_status_state', '') == 'Hold'
                        else getattr(self, '_status_progress_at', 0.0) + timeout
                    )
                    deadline = min(
                        absolute_deadline, max(deadline, extend_to))
                    if now >= deadline:
                        break
                if self._stop_evt.is_set():
                    return False, 'stopped'
                if self._cancel_ack_evt.is_set():
                    return False, 'reset while waiting for acknowledgement'
                try:
                    kind, msg = self._ack_queue.get(timeout=0.05)
                except queue.Empty:
                    continue
                if kind == 'ok':
                    return True, msg
                if kind == 'error':
                    code_m = re.search(r'error:(\d+)', msg, re.I)
                    hint = GRBL_ERRORS.get(int(code_m.group(1)), '') if code_m else ''
                    return False, f'{msg} ({hint})' if hint else msg
                if kind == 'alarm':
                    return False, msg
                if kind == 'disconnect':
                    raise ConnectionError(msg)
            # A late ack would now be mistaken for the next command's ack;
            # refuse further sends until a reset/reconnect resynchronises.
            self._ack_desynced = True
            self._log(f'ERR GRBL timeout waiting for ok on: {clean}')
            raise TimeoutError(f'GRBL timeout waiting for ok on: {clean}')


class SimulationTraceLogger:
    """Write each simulated drawing to a fresh console view and durable log files."""

    def __init__(self, log_dir=None, keep_archives=10):
        project_root = Path(__file__).resolve().parents[2]
        self.log_dir = Path(log_dir) if log_dir is not None else project_root / 'logs'
        self.keep_archives = max(1, int(keep_archives))
        self.latest_path = self.log_dir / 'latest_simulation_trace.log'
        self.archive_path = None
        self._handles = []
        self._saved = False
        self._lock = threading.RLock()

    @staticmethod
    def _clear_console_for_new_job():
        """Clear an attached terminal once per new simulation drawing, not per command."""
        try:
            if not getattr(sys.stdout, 'isatty', lambda: False)():
                return False
            sys.stdout.write('\033[2J\033[H')
            sys.stdout.flush()
            return True
        except (OSError, AttributeError):
            return False

    def begin_job(self, setup_commands=(), context_commands=()):
        """Start a fresh trace, retaining prior jobs as timestamped archives."""
        self.close()
        self._clear_console_for_new_job()

        stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        fallback_dir = Path.home() / 'Documents' / 'ChromaPlot' / 'logs'
        candidates = [self.log_dir]
        if fallback_dir != self.log_dir:
            candidates.append(fallback_dir)

        self._saved = False
        for target_dir in candidates:
            opened = []
            try:
                target_dir.mkdir(parents=True, exist_ok=True)
                archive_path = target_dir / f'simulation_trace_{stamp}.log'
                latest_path = target_dir / 'latest_simulation_trace.log'
                opened.append(archive_path.open('w', encoding='utf-8', newline='\n'))
                opened.append(latest_path.open('w', encoding='utf-8', newline='\n'))
                self.log_dir = target_dir
                self.archive_path = archive_path
                self.latest_path = latest_path
                self._handles = opened
                self._saved = True
                break
            except OSError:
                for handle in opened:
                    try:
                        handle.close()
                    except OSError:
                        pass

        if not self._saved:
            self.archive_path = self.log_dir / f'simulation_trace_{stamp}.log'

        self.write('=' * 72)
        self.write(f'[SIMULATION] NEW DRAWING TRACE — {datetime.now().isoformat(timespec="seconds")}')
        self.write('[SIMULATION] No Arduino or COM port is used; commands below are simulated.')
        self.write('[SIMULATION] Setup/context commands below were already sent before this drawing.')

        for command in setup_commands:
            self.write(f'[PY -> ARDUINO | SIM SETUP ALREADY SENT] {command}')
        for command in context_commands:
            self.write(f'[PY -> ARDUINO | SIM CONTEXT ALREADY SENT] {command}')

        if self._saved:
            self.write(f'[SIMULATION] Latest trace file: {self.latest_path}')
            self._prune_archives()
        else:
            self.write('[WARN] Could not create trace files; PowerShell output is still available.')

    def write(self, line):
        """Echo one line to PowerShell and persist it to active trace destinations."""
        try:
            print(line, flush=True)
        except OSError:
            pass
        with self._lock:
            active = []
            for handle in self._handles:
                try:
                    handle.write(str(line) + '\n')
                    handle.flush()
                    active.append(handle)
                except OSError:
                    try:
                        handle.close()
                    except OSError:
                        pass
            self._handles = active

    def finish(self, status='finished'):
        """Write the job result and close the active log files."""
        self.write(f'[SIMULATION] Drawing trace finished: {status}.')
        if self._saved:
            self.write(f'[SIMULATION] Full trace saved to: {self.latest_path}')
        else:
            self.write('[WARN] This trace was not saved to disk; check folder permissions.')
        self.close()

    def close(self):
        """Close active log handles safely."""
        with self._lock:
            for handle in self._handles:
                try:
                    handle.close()
                except OSError:
                    pass
            self._handles = []

    def _prune_archives(self):
        """Keep only the newest configured number of timestamped job logs."""
        try:
            archives = sorted(
                self.log_dir.glob('simulation_trace_*.log'),
                key=lambda path: path.stat().st_mtime,
                reverse=True,
            )
            for old_path in archives[self.keep_archives:]:
                try:
                    old_path.unlink()
                except OSError:
                    pass
        except OSError:
            pass


# Offline simulator used for safe UI and workflow testing.
_WORD_RE = re.compile(r'([A-Z])([-+]?(?:\d+\.?\d*|\.\d+))')
_SIM_G_CODES = {0, 1, 2, 3, 4, 21, 90, 91, 92}
_SIM_M_CODES = {2, 3, 4, 5, 30}
_SIM_SETTING_RANGES = {
    0: (1, 255), 1: (0, 255), 2: (0, 255), 3: (0, 255), 4: (0, 1),
    11: (0.001, 1.0), 12: (0.001, 1.0), 13: (0, 1),
    100: (1.0, 10000.0), 101: (1.0, 10000.0),
    110: (1.0, 100000.0), 111: (1.0, 100000.0),
    120: (1.0, 100000.0), 121: (1.0, 100000.0),
    130: (0.001, 100000.0), 131: (0.001, 100000.0),
    140: (0, 180), 141: (0, 180), 142: (0, 10000), 143: (0, 1),
}


class SimulatorGrblTransport(BaseTransport):
    """Offline GRBL simulator matching ok/status/!/~ timing.

    Unlike a permissive stub, the simulator validates commands the way
    the ChromaPlot firmware does -- unknown G/M/$ codes, malformed words,
    conflicting modal commands, non-positive feeds and impossible arcs
    return GRBL-style errors instead of ``ok`` -- so simulation cannot
    hide mistakes that hardware would reject.  Common forms are accepted:
    lowercase, missing spaces (``G1X10Y10``), ``G01``, combined modal
    blocks (``G91 G1 X10``) and axis-only continuation lines.  ``$J`` jog
    is rejected because this firmware does not implement it.
    """

    def __init__(self, on_status=None, on_log=None, speed_multiplier=3.5,
                 on_disconnect=None):
        """Set up the transport or controller state."""
        multiplier = float(speed_multiplier)
        if not math.isfinite(multiplier) or multiplier <= 0:
            raise ValueError(
                f'speed_multiplier must be a positive finite number, got {speed_multiplier!r}'
            )
        self.on_status = on_status
        self.on_log = on_log
        self.on_disconnect = on_disconnect
        self.speed_multiplier = multiplier
        self._open = False
        self._pos = [0.0, 0.0, 5.0]
        self._feed = 250.0
        self._abs = True
        self._motion_mode = 1
        self._paused = False
        self._abort = False
        self._running = False
        self._lock = threading.Lock()
        self.grbl_version = 'Grbl 1.1h [ChromaPlot Simulator]'
        self.build_info = '[VER:ChromaPlot Simulator]'
        self.trace_logger = SimulationTraceLogger()
        self._job_trace_active = False
        self._setup_commands = {}
        self._context_commands = []

    def is_open(self):
        """Return whether the transport connection is currently open."""
        return self._open

    def _log(self, msg):
        if self.on_log:
            try:
                self.on_log(msg)
            except Exception:
                pass

    def _emit_status(self, state):
        if self.on_status:
            raw = (f'<{state}|WPos:{self._pos[0]:.3f},{self._pos[1]:.3f},'
                   f'{self._pos[2]:.3f}>')
            try:
                self.on_status(state, tuple(self._pos), raw)
            except Exception as exc:
                self._log(f'WARN Status callback failed: {exc}')

    def _remember_pre_job_command(self, clean):
        """Remember setup/work-zero commands so a new job trace is self-contained."""
        upper = clean.upper()
        if upper.startswith('$') and '=' in clean:
            key = clean.split('=', 1)[0].strip().upper()
            self._setup_commands[key] = clean
        elif upper.startswith('G92'):
            self._context_commands = [clean]

    def begin_job_trace(self):
        """Clear old PowerShell output and start a fresh log for the next drawing."""
        if self._job_trace_active:
            self.end_job_trace('previous trace closed before a new drawing')
        self.trace_logger.begin_job(
            setup_commands=list(self._setup_commands.values()),
            context_commands=list(self._context_commands),
        )
        self._job_trace_active = True

    def end_job_trace(self, status='finished'):
        """Finish the current drawing trace and leave the log on disk."""
        if self._job_trace_active:
            self.trace_logger.finish(status)
            self._job_trace_active = False

    def connect(self):
        """Open the connection and verify that the expected firmware responds."""
        self._open = True
        self._paused = False
        self._abort = False
        self._running = False
        print('[SIMULATION] Offline transport connected. No Arduino or COM port is used.', flush=True)
        print('[SIMULATION] Outbound commands are shown below as they would be sent to the Arduino.', flush=True)
        self._log(f'RX < {self.grbl_version}')
        self._emit_status('Idle')

    def disconnect(self):
        """Stop background threads and close the serial connection."""
        if self._job_trace_active:
            self.end_job_trace('disconnected')
        self._abort = True
        self._open = False

    def send_realtime(self, byte_char):
        """Simulate an immediate GRBL control byte and trace the outbound byte."""
        data = _realtime_bytes(byte_char)
        if not self._open:
            raise ConnectionError('Simulator disconnected.')
        _trace_realtime_tx(
            'SIM WOULD SEND', data,
            logger=self.trace_logger if self._job_trace_active else None,
        )
        if data == b'?':
            state = 'Hold' if self._paused else ('Run' if self._running else 'Idle')
            self._emit_status(state)
        elif data == b'!':
            self._paused = True
            self._emit_status('Hold')
        elif data == b'~':
            self._paused = False
            self._emit_status('Run' if self._running else 'Idle')
        elif data == b'\x18':
            self._abort = True
            self._paused = False
            self._abs = True
            self._log('RX < Grbl 1.1h [Reset]')
            self._emit_status('Idle')

    def _error(self, code, detail=''):
        message = f'error:{code}'
        hint = GRBL_ERRORS.get(code, '')
        if detail:
            message = f'{message} {detail}'
        self._log(f'RX < {message}')
        return False, f'{message} ({hint})' if hint else message

    def _parse_words(self, clean):
        """Tokenise a G-code block into [(letter, value), ...] or raise ValueError."""
        compact = clean.upper().replace(' ', '')
        words = []
        pos = 0
        while pos < len(compact):
            match = _WORD_RE.match(compact, pos)
            if not match:
                raise ValueError(f'malformed word at {compact[pos:]!r}')
            value = float(match.group(2))
            if not math.isfinite(value):
                raise ValueError('non-finite word value')
            words.append((match.group(1), value))
            pos = match.end()
        if not words:
            raise ValueError('empty command')
        return words

    def send_line_sync(self, line, timeout=20.0):
        """Send one command and wait for its acknowledgement."""
        clean = validate_command_line(line)
        if not clean:
            return True, 'ok'
        if not self._open:
            raise ConnectionError('Simulator disconnected.')
        self._abort = False

        with self._lock:
            if not self._job_trace_active:
                self._remember_pre_job_command(clean)
            _trace_tx(
                'SIM WOULD SEND', clean,
                logger=self.trace_logger if self._job_trace_active else None,
            )
            self._log(f'TX > {clean}')
            result = self._execute(clean)
            if result[0]:
                self._log('RX < ok')
            return result

    def _execute(self, clean):
        """Validate and simulate one cleaned command; return (ok, message)."""
        upper = clean.upper()
        if upper.startswith('$'):
            return self._execute_system(upper)
        try:
            words = self._parse_words(clean)
        except ValueError as exc:
            return self._error(2, str(exc))

        g_codes = []
        m_codes = []
        axes = {}
        feed = None
        dwell = None
        for letter, value in words:
            if letter == 'G':
                if value != int(value) or int(value) not in _SIM_G_CODES:
                    return self._error(20, f'unsupported G{value:g}')
                g_codes.append(int(value))
            elif letter == 'M':
                if value != int(value) or int(value) not in _SIM_M_CODES:
                    return self._error(20, f'unsupported M{value:g}')
                m_codes.append(int(value))
            elif letter in 'XYZIJ':
                if letter in axes:
                    return self._error(24, f'duplicate {letter} word')
                axes[letter] = value
            elif letter == 'F':
                if value <= 0:
                    return self._error(22, 'feed rate must be positive')
                feed = value
            elif letter == 'P':
                dwell = value
            elif letter == 'S':
                if value < 0:
                    return self._error(2, 'spindle speed must not be negative')
            else:
                return self._error(20, f'unsupported word {letter}{value:g}')

        motion = [g for g in g_codes if g in (0, 1, 2, 3)]
        if len(motion) > 1:
            return self._error(24, 'conflicting motion commands in one block')
        if 90 in g_codes and 91 in g_codes:
            return self._error(20, 'G90 and G91 in one block')
        if len(m_codes) > 1:
            return self._error(20, 'multiple M commands in one block')
        if dwell is not None and 4 not in g_codes:
            return self._error(20, 'P word without G4')
        if 4 in g_codes and (motion or axes or m_codes):
            return self._error(20, 'G4 dwell cannot combine with motion')
        if 92 in g_codes and (motion or m_codes):
            return self._error(20, 'G92 cannot combine with motion')
        if ('I' in axes or 'J' in axes) and not (motion and motion[0] in (2, 3)):
            return self._error(20, 'I/J words require G2/G3')
        # Validate everything before committing modal state, mirroring
        # the firmware: a rejected block must not change distance mode
        # or feed.
        if 4 in g_codes and (dwell is None or dwell < 0):
            return self._error(2, 'G4 requires a non-negative P dwell')
        if 92 in g_codes and not any(axis in axes for axis in 'XYZ'):
            return self._error(2, 'G92 requires an axis word')
        if m_codes and (axes or motion):
            return self._error(20, 'M command cannot combine with motion words')

        new_abs = self._abs
        if 90 in g_codes:
            new_abs = True
        if 91 in g_codes:
            new_abs = False
        new_feed = self._feed if feed is None else feed

        if motion or any(axis in axes for axis in 'XYZ'):
            mode = motion[0] if motion else self._motion_mode
            return self._execute_motion(mode, axes, new_abs, new_feed)
        self._abs = new_abs
        self._feed = new_feed
        if 4 in g_codes:
            self._sleep_interruptible(min(5.0, dwell / self.speed_multiplier))
            return self._finish()
        if 92 in g_codes:
            for index, axis in enumerate('XYZ'):
                if axis in axes:
                    self._pos[index] = axes[axis]
            self._emit_status('Idle')
            return True, 'ok'
        if m_codes:
            self._sleep_interruptible(0.03)
            return self._finish()
        # Modal-only block (G21/G90/G91/F...): accepted, nothing moves.
        return True, 'ok'

    def _execute_system(self, upper):
        """Validate and simulate one $-command."""
        compact = upper.replace(' ', '')
        if compact in ('$X', '$I', '$$'):
            if compact == '$I':
                self._log(f'RX < {self.build_info}')
            return True, 'ok'
        if compact == '$H':
            return self._error(3, 'homing is not implemented in this firmware')
        if compact.startswith('$J'):
            return self._error(3, '$J jog is not implemented in this firmware')
        match = re.fullmatch(r'\$(\d+)=([-+]?(?:\d+\.?\d*|\.\d+))', compact)
        if not match:
            return self._error(3, f'unrecognised system command {upper!r}')
        number = int(match.group(1))
        value = float(match.group(2))
        if number not in _SIM_SETTING_RANGES:
            return self._error(3, f'setting ${number} is not supported')
        low, high = _SIM_SETTING_RANGES[number]
        if not low <= value <= high:
            return self._error(2, f'${number} value {value:g} outside {low:g}..{high:g}')
        return True, 'ok'

    def _execute_motion(self, mode, axes, new_abs=None, new_feed=None):
        """Simulate one G0/G1/G2/G3 move, validating arc geometry."""
        if new_abs is None:
            new_abs = self._abs
        if new_feed is None:
            new_feed = self._feed
        sx, sy, sz = self._pos
        nx, ny, nz = self._pos
        for index, axis in enumerate('XYZ'):
            if axis in axes:
                value = axes[axis]
                if new_abs:
                    nx, ny, nz = (value, ny, nz) if index == 0 else (
                        (nx, value, nz) if index == 1 else (nx, ny, value))
                else:
                    nx, ny, nz = (nx + value, ny, nz) if index == 0 else (
                        (nx, ny + value, nz) if index == 1 else (nx, ny, nz + value))

        if mode in (2, 3):
            if 'I' not in axes and 'J' not in axes:
                return self._error(33, 'arc requires I/J centre offset')
            cx = sx + axes.get('I', 0.0)
            cy = sy + axes.get('J', 0.0)
            radius = math.hypot(sx - cx, sy - cy)
            if radius <= 1e-6:
                return self._error(33, 'arc radius is zero')
            end_radius = math.hypot(nx - cx, ny - cy)
            if abs(end_radius - radius) > 0.5:
                return self._error(33, 'arc endpoint is not on the circle')
            a0 = math.atan2(sy - cy, sx - cx)
            a1 = math.atan2(ny - cy, nx - cx)
            if math.hypot(nx - sx, ny - sy) <= 1e-6:
                sweep = 2.0 * math.pi
            elif mode == 2:
                sweep = (a0 - a1) % (2.0 * math.pi)
            else:
                sweep = (a1 - a0) % (2.0 * math.pi)
            dist = radius * sweep + abs(nz - sz)
        else:
            dist = math.hypot(nx - sx, ny - sy) + abs(nz - sz)

        duration = (dist / max(1e-9, new_feed / 60.0)) / self.speed_multiplier
        # Geometry validated: commit modal state as the firmware does
        # when it queues the block.
        self._abs = new_abs
        self._feed = new_feed
        self._motion_mode = mode
        self._running = True
        self._emit_status('Run')
        try:
            self._sleep_interruptible(min(0.45, duration))
        finally:
            self._running = False
        result = self._finish()
        if not result[0]:
            return result
        self._pos = [nx, ny, nz]
        self._emit_status('Idle')
        return True, 'ok'

    def _finish(self):
        """Report disconnect/abort that interrupted a simulated wait."""
        if not self._open:
            raise ConnectionError('Simulator disconnected.')
        if self._abort:
            return self._error(9, 'reset while command was executing')
        return True, 'ok'

    def _sleep_interruptible(self, sec):
        """Wait briefly while allowing the simulator to stop promptly."""
        end = time.monotonic() + max(0.0, sec)
        while time.monotonic() < end:
            if self._abort or not self._open:
                return
            while self._paused and not self._abort and self._open:
                time.sleep(0.03)
                end = max(end, time.monotonic() + 0.01)
            time.sleep(min(0.02, max(0.0, end - time.monotonic())))
