"""Regressions for a v7 job that stopped after ~15 commands.

The planner queue holds 12 blocks and 'ok' means "accepted into the
queue", so once the queue fills, the ok for the next line is delayed
until the oldest queued block finishes executing.  The first block of
the user's job was the park travel (~149 mm at 250 mm/min, accel
5 mm/s^2 -- about 37 s), but the host waited only 20 s for that ok,
declared an error, and the firmware kept executing the queued blocks
pen-down afterwards.  The machine reached the drawing start, lowered
the pen, drew the queued segments and stopped at the end of the
queue, exactly as reported.
"""

import math
import queue
import sys
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from calibration.profile import DEFAULT_PROFILE
from communication.controller import GrblController
from communication.transports import SerialGrblTransport, SimulatorGrblTransport

# The exact command sequence from the user's log (settings omitted:
# they are applied at connect, before the job).
USER_SEQUENCE = [
    'G21',
    'G90',
    'M5',
    'G0 X148.500 Y15.000 F250',
    'G0 X156.582 Y64.981 F250',
    'M3',
    'G1 X156.843 Y66.285',
    'G1 X157.103 Y66.285',
    'G1 X157.103 Y66.546',
    'G1 X158.928 Y68.371',
    'G1 X158.928 Y68.631',
    'M5',
    'G0 X160.493 Y69.935 F250',
    'M3',
    'G1 X160.493 Y70.456',
    'G1 X160.753 Y70.717',
]


def _move_seconds(distance_mm, feed_mm_min=250.0, accel=5.0):
    v = feed_mm_min / 60.0
    if distance_mm >= v * v / accel:
        return distance_mm / v + v / accel
    return 2.0 * math.sqrt(distance_mm / accel)


class _FakeSerial:
    is_open = True

    def __init__(self):
        self.written = []

    def write(self, data):
        self.written.append(data)
        return len(data)

    def flush(self):
        pass


def _bare_transport():
    transport = object.__new__(SerialGrblTransport)
    transport.port = 'TEST'
    transport.baudrate = 115200
    transport.on_rx_line = None
    transport.on_status = None
    transport.on_log = None
    transport.on_disconnect = None
    transport._ser = _FakeSerial()
    transport._stop_evt = threading.Event()
    transport._reader_thread = None
    transport._poller_thread = None
    transport._tx_lock = threading.Lock()
    transport._cmd_lock = threading.Lock()
    transport._ack_queue = queue.Queue()
    transport._cancel_ack_evt = threading.Event()
    transport._link_dead = False
    transport._disconnect_notified = False
    transport._ack_desynced = False
    transport._last_wco = None
    transport._seen_work_coords = False
    transport._status_state = ''
    transport._status_pos = None
    transport._status_at = 0.0
    transport._status_progress_at = 0.0
    transport.grbl_version = ''
    transport.firmware_id = ''
    transport.build_info = ''
    return transport


def _feed_status(transport, state, positions, interval=0.05):
    for x, y in positions:
        transport._handle_rx_line(
            f'<{state}|MPos:{x:.3f},{y:.3f},0.000|FS:250,0|WCO:0,0,0>'
            .encode('ascii'))
        time.sleep(interval)


class AckTimeoutTests(unittest.TestCase):
    def test_park_travel_alone_exceeds_old_fixed_timeout(self):
        park_s = _move_seconds(math.hypot(148.5, 15.0))
        self.assertGreater(park_s, 20.0)  # the old per-line deadline
        controller = GrblController(dict(DEFAULT_PROFILE))
        # The streaming timeout must cover the longest legitimate
        # block (full diagonal), not just the park travel.
        self.assertGreater(controller._stream_ack_timeout(), park_s)
        diagonal_s = _move_seconds(math.hypot(297.0, 210.0))
        self.assertGreater(controller._stream_ack_timeout(), diagonal_s)

    def test_ok_delayed_by_full_queue_while_motion_progresses(self):
        transport = _bare_transport()

        def machine():
            # Queue full: ok withheld while the park travel executes,
            # status reports show the position progressing.
            _feed_status(
                transport, 'Run',
                [(float(i * 10), 15.0) for i in range(16)])
            transport._handle_rx_line(b'ok')

        threading.Thread(target=machine, daemon=True).start()
        ok, _msg = transport.send_line_sync(
            'G1 X160.753 Y70.717', timeout=0.3)
        self.assertTrue(ok)

    def test_no_progress_still_times_out(self):
        transport = _bare_transport()

        def machine():
            _feed_status(transport, 'Run', [(10.0, 10.0)] * 30)

        threading.Thread(target=machine, daemon=True).start()
        started = time.monotonic()
        with self.assertRaises(TimeoutError):
            transport.send_line_sync('G1 X10 Y10', timeout=0.3)
        self.assertLess(time.monotonic() - started, 2.0)

    def test_feed_hold_does_not_time_out(self):
        transport = _bare_transport()

        def machine():
            _feed_status(transport, 'Hold', [(10.0, 10.0)] * 16)
            transport._handle_rx_line(b'ok')

        threading.Thread(target=machine, daemon=True).start()
        ok, _msg = transport.send_line_sync('G1 X10 Y10', timeout=0.3)
        self.assertTrue(ok)

    def test_user_sequence_completes_on_simulator(self):
        simulator = SimulatorGrblTransport()
        simulator.connect()
        try:
            for line in USER_SEQUENCE:
                ok, message = simulator.send_line_sync(line, timeout=20.0)
                self.assertTrue(ok, f'{line}: {message}')
        finally:
            simulator.disconnect()


if __name__ == '__main__':
    unittest.main()
