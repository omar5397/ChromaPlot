"""Safety regression tests for profile handling, planning, and commands.

These tests target the *intended* behaviour after the 2026-12-19 code
review fixes, using only the existing public entry points
(``load_profile`` / ``save_profile`` / ``plan`` / ``build_layer_gcode`` /
``send_manual`` / ``send_line_sync``). Where the fix may legitimately
either reject bad input or sanitise it to a safe default, both outcomes
are accepted -- but silently keeping a dangerous value never is.

No test here touches real hardware or the real ``logs/`` directory:
simulator trace loggers are redirected to temporary directories.
"""

import json
import math
import re
import sys
import tempfile
import types
import unittest
import warnings
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

# Stub pyserial only when it is absent (same approach as test_core.py);
# no serial port is ever opened by these tests.
try:  # pragma: no cover - normal installations use the real dependency
    import serial  # noqa: F401
except ImportError:  # pragma: no cover
    serial_stub = types.ModuleType('serial')
    serial_stub.EIGHTBITS = 8
    serial_stub.PARITY_NONE = 'N'
    serial_stub.STOPBITS_ONE = 1
    serial_stub.Serial = object
    tools_stub = types.ModuleType('serial.tools')
    list_ports_stub = types.ModuleType('serial.tools.list_ports')
    list_ports_stub.comports = lambda: []
    tools_stub.list_ports = list_ports_stub
    serial_stub.tools = tools_stub
    sys.modules['serial'] = serial_stub
    sys.modules['serial.tools'] = tools_stub
    sys.modules['serial.tools.list_ports'] = list_ports_stub

from calibration.profile import DEFAULT_PROFILE, load_profile, save_profile
from communication.controller import GrblController
from communication.transports import (
    SerialGrblTransport,
    SimulationTraceLogger,
    SimulatorGrblTransport,
)
from motion_planning.gcode import build_layer_gcode
from motion_planning.plan import Action, Layer, plan

UNICODE_MINUS = '−'  # U+2212, visually like '-' but not ASCII


def assert_command_rejected(test_case, send):
    """A send must raise ValueError/RuntimeError or return (False, msg)."""
    try:
        result = send()
    except (ValueError, RuntimeError):
        return
    test_case.assertIsInstance(result, tuple, f'expected rejection, got {result!r}')
    test_case.assertFalse(result[0], f'expected rejection, got {result!r}')


class ProfileSafetyTests(unittest.TestCase):
    def test_default_steps_per_mm_matches_machine_config(self):
        # config/grbl-profile.json uses sx=sy=5.0; the code default must
        # agree so a missing/corrupt profile cannot scale motion 16x.
        self.assertEqual(DEFAULT_PROFILE['sx'], 5.0)
        self.assertEqual(DEFAULT_PROFILE['sy'], 5.0)

    def test_missing_profile_falls_back_to_safe_steps_per_mm(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            profile = load_profile(Path(temp_dir) / 'does-not-exist.json')
        self.assertEqual(profile['sx'], 5.0)
        self.assertEqual(profile['sy'], 5.0)

    def test_corrupt_profile_never_falls_back_to_80_steps_per_mm(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / 'profile.json'
            path.write_text('{"sx": 5.0, "sy": ', encoding='utf-8')  # truncated
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                try:
                    profile = load_profile(path)
                except (ValueError, OSError):
                    return  # rejecting a corrupt profile is acceptable
        self.assertNotEqual(profile['sx'], 80.0)
        self.assertNotEqual(profile['sy'], 80.0)
        self.assertEqual(profile['sx'], 5.0)
        self.assertEqual(profile['sy'], 5.0)

    def test_non_finite_and_non_numeric_profile_values_are_rejected_or_sanitised(self):
        bad_profiles = [
            ({'sx': float('nan')}, 'sx'),
            ({'sy': float('inf')}, 'sy'),
            ({'max_rate': float('inf')}, 'max_rate'),
            ({'draw_feed': float('nan')}, 'draw_feed'),
            ({'baud': 'abc'}, 'baud'),
            ({'width': None}, 'width'),
            ({'height': 'tall'}, 'height'),
        ]
        for saved, field in bad_profiles:
            with self.subTest(field=field, saved=saved):
                with tempfile.TemporaryDirectory() as temp_dir:
                    path = Path(temp_dir) / 'profile.json'
                    # json.dumps emits NaN/Infinity tokens, which Python's
                    # json loader accepts back -- the profile loader must not.
                    path.write_text(json.dumps(saved), encoding='utf-8')
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore')
                        try:
                            profile = load_profile(path)
                        except (ValueError, OSError):
                            continue  # rejection is acceptable
                value = profile[field]
                self.assertIsInstance(value, (int, float))
                self.assertNotIsInstance(value, bool)
                self.assertTrue(math.isfinite(value),
                                f'{field} kept non-finite value {value!r}')


class AtomicSaveTests(unittest.TestCase):
    """save_profile must never leave a truncated profile behind."""

    def _assert_old_intact_or_new_complete(self, path, old_text, new_profile):
        text = path.read_text(encoding='utf-8')
        if text == old_text:
            return
        # The only other acceptable outcome is a complete new profile
        # (save_profile may legitimately merge in defaults, so check the
        # requested values rather than exact dict equality).
        try:
            parsed = json.loads(text)
        except ValueError:
            self.fail(f'profile left truncated/corrupt: {text!r}')
        self.assertIsInstance(parsed, dict)
        for key, value in new_profile.items():
            self.assertEqual(parsed.get(key), value)

    def test_successful_save_round_trips_and_leaves_no_temp_files(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / 'profile.json'
            profile = dict(DEFAULT_PROFILE, width=200.0)
            save_profile(path, profile)
            self.assertEqual(json.loads(path.read_text(encoding='utf-8')), profile)
            self.assertEqual([p.name for p in Path(temp_dir).iterdir()],
                             ['profile.json'])

    def test_unserialisable_profile_leaves_existing_file_intact(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / 'profile.json'
            old_text = json.dumps({'sx': 5.0})
            path.write_text(old_text, encoding='utf-8')
            with self.assertRaises((TypeError, ValueError)):
                save_profile(path, {'sx': object()})
            self.assertEqual(path.read_text(encoding='utf-8'), old_text)

    def test_crash_during_write_never_truncates_existing_profile(self):
        # Simulate a crash mid-write: any Path.write_text writes a partial
        # payload and then fails. An atomic (temp file + rename) save keeps
        # the old profile; a save that does not use write_text at all must
        # still produce the complete new profile -- never a partial one.
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / 'profile.json'
            old_text = json.dumps({'sx': 5.0, 'sy': 5.0})
            path.write_text(old_text, encoding='utf-8')
            new_profile = {'sx': 6.0, 'sy': 6.0}

            real_write_text = Path.write_text

            def crashing_write_text(self, data, *args, **kwargs):
                real_write_text(self, str(data)[:5], *args, **kwargs)
                raise OSError('simulated crash during save')

            with mock.patch.object(Path, 'write_text', crashing_write_text):
                try:
                    save_profile(path, new_profile)
                except OSError:
                    pass
            self._assert_old_intact_or_new_complete(path, old_text, new_profile)

    def test_failed_rename_never_truncates_existing_profile(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / 'profile.json'
            old_text = json.dumps({'sx': 5.0, 'sy': 5.0})
            path.write_text(old_text, encoding='utf-8')
            new_profile = {'sx': 6.0, 'sy': 6.0}

            with mock.patch('os.replace', side_effect=OSError('rename failed')), \
                    mock.patch.object(Path, 'replace',
                                      side_effect=OSError('rename failed')):
                try:
                    save_profile(path, new_profile)
                except OSError:
                    pass
            self._assert_old_intact_or_new_complete(path, old_text, new_profile)


def _plan_one_path(path):
    """Plan one path on 100x100 paper, margin 10 (drawable box 10..90)."""
    layer = Layer('Black', '#000000', paths=[path])
    profile = {'width': 100.0, 'height': 100.0, 'travel_feed': 60.0,
               'draw_feed': 60.0, 'max_rate': 60.0, 'park_on_swap': True}
    return plan([layer], origin=(0, 0), paper_size=(100, 100), margin=10,
                profile=profile)


def _draw_segments(actions):
    """Reconstruct pen-down segments ((x1, y1), (x2, y2)) from actions."""
    segments = []
    pen_down = False
    last_point = None
    for action in actions:
        if action.op == 'PEN_DOWN':
            pen_down = True
        elif action.op == 'PEN_UP':
            pen_down = False
        elif action.op == 'DRAW' and action.point is not None:
            if pen_down and last_point is not None:
                segments.append((last_point, action.point))
            last_point = action.point
        elif action.point is not None:
            last_point = action.point
    return segments


class PlanClippingTests(unittest.TestCase):
    def test_fully_outside_path_does_not_draw_on_the_edge(self):
        # World x=110 (box xmax=90): coordinate clamping would squash this
        # into a vertical ink line on the right edge. True clipping (or
        # dropping/rejecting the path) must not lower the pen at all.
        for path in ([(100, 10), (100, 70)],      # right of the paper
                     [(10, 100), (70, 100)]):     # above the paper
            with self.subTest(path=path):
                try:
                    actions = _plan_one_path(path)
                except ValueError:
                    continue  # rejecting out-of-area artwork is acceptable
                self.assertNotIn('PEN_DOWN', [a.op for a in actions])
                self.assertEqual(_draw_segments(actions), [])

    def test_corner_grazing_path_does_not_hug_the_boundary(self):
        # World segment (70, 110) -> (110, 70) touches the box only at the
        # corner point (90, 90); coordinate clamping would draw a long
        # chord inside the paper that was never in the artwork.
        try:
            actions = _plan_one_path([(60, 100), (100, 60)])
        except ValueError:
            return
        drawn = sum(math.hypot(x2 - x1, y2 - y1)
                    for (x1, y1), (x2, y2) in _draw_segments(actions))
        self.assertLess(drawn, 0.01)

    def test_diagonal_crossing_is_clipped_at_true_intersections(self):
        # World segment (-40, 20) -> (160, 80) enters the box at (10, 35)
        # and leaves at (90, 59). Clamping endpoints instead would draw
        # (10, 20) -> (90, 80): inside the box, but the wrong geometry.
        actions = _plan_one_path([(-50, 10), (150, 70)])
        segments = _draw_segments(actions)
        self.assertTrue(segments, 'crossing stroke should still be drawn inside')
        points = [point for segment in segments for point in segment]
        for expected in ((10.0, 35.0), (90.0, 59.0)):
            self.assertTrue(
                any(math.hypot(x - expected[0], y - expected[1]) <= 0.5
                    for x, y in points),
                f'no clipped endpoint near {expected} in {points}')

    def test_crossing_path_is_clipped_to_the_box_not_squashed(self):
        # Horizontal stroke crossing the whole paper at world y=50 must be
        # drawn as the inside portion (x 10..90), staying within the box.
        actions = _plan_one_path([(-50, 40), (150, 40)])
        for action in actions:
            if action.point is not None:
                x, y = action.point
                self.assertGreaterEqual(x, 10.0)
                self.assertLessEqual(x, 90.0)
                self.assertGreaterEqual(y, 10.0)
                self.assertLessEqual(y, 90.0)
        segments = _draw_segments(actions)
        self.assertTrue(segments, 'crossing stroke should still be drawn inside')
        drawn_xs = [x for segment in segments for x, _y in segment]
        self.assertLessEqual(min(drawn_xs), 10.01)
        self.assertGreaterEqual(max(drawn_xs), 89.99)
        for (x1, y1), (x2, y2) in segments:
            on_vertical_edge = x1 == x2 and x1 in (10.0, 90.0)
            on_horizontal_edge = y1 == y2 and y1 in (10.0, 90.0)
            self.assertFalse(on_vertical_edge or on_horizontal_edge,
                             f'draw segment hugs the boundary: {(x1, y1, x2, y2)}')


class FeedFloorTests(unittest.TestCase):
    """A feed floor must never exceed a smaller configured max_rate."""

    def test_plan_feeds_never_exceed_max_rate_30(self):
        layer = Layer('Black', '#000000', paths=[[(10, 10), (50, 10)]])
        profile = {'width': 297.0, 'height': 210.0, 'travel_feed': 250.0,
                   'draw_feed': 250.0, 'max_rate': 30.0, 'park_on_swap': True}
        actions = plan([layer], origin=(0, 0), paper_size=(297, 210),
                       margin=15, profile=profile)
        feeds = [a.feed for a in actions if a.op in ('TRAVEL', 'DRAW')]
        self.assertTrue(feeds)
        for feed in feeds:
            self.assertGreater(feed, 0.0)
            self.assertLessEqual(feed, 30.0)

    def test_gcode_feeds_never_exceed_max_rate_30(self):
        layer = Layer('Black', '#000000', paths=[])
        profile = dict(DEFAULT_PROFILE, max_rate=30.0,
                       travel_feed=250.0, draw_feed=250.0)
        actions = [
            Action('TRAVEL', (5.0, 5.0), layer=0, feed=250.0),
            Action('PEN_DOWN', layer=0),
            Action('DRAW', (20.0, 5.0), layer=0, feed=250.0),
            Action('PEN_UP', layer=0),
        ]
        commands = build_layer_gcode(layer, 0, profile, actions)
        feeds = [float(value) for line in commands
                 for value in re.findall(r'\bF(\d+(?:\.\d+)?)', line)]
        self.assertTrue(feeds, f'expected feed words in {commands}')
        for feed in feeds:
            self.assertGreater(feed, 0.0)
            self.assertLessEqual(feed, 30.0)


class CommandRejectionTests(unittest.TestCase):
    BAD_COMMANDS = [
        'G1 X10\nG1 X20',                    # two commands, one ack slot
        'G1 X10\rG1 X20',
        f'G1 X{UNICODE_MINUS}10',            # must not silently become X10
    ]

    def test_simulator_rejects_multiline_and_non_ascii_commands(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            simulator = SimulatorGrblTransport(speed_multiplier=1000.0)
            simulator.trace_logger = SimulationTraceLogger(log_dir=Path(temp_dir))
            with redirect_stdout(StringIO()):
                simulator.connect()
                try:
                    position_before = tuple(simulator._pos)
                    for command in self.BAD_COMMANDS:
                        with self.subTest(command=command):
                            assert_command_rejected(
                                self, lambda c=command: simulator.send_line_sync(c))
                    self.assertEqual(tuple(simulator._pos), position_before)
                finally:
                    simulator.disconnect()

    def test_simulator_rejects_invalid_commands_but_accepts_valid_ones(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            simulator = SimulatorGrblTransport(speed_multiplier=1000.0)
            simulator.trace_logger = SimulationTraceLogger(log_dir=Path(temp_dir))
            with redirect_stdout(StringIO()):
                simulator.connect()
                try:
                    for command in ('HELLO', 'G999 X10', 'M999'):
                        with self.subTest(command=command):
                            assert_command_rejected(
                                self, lambda c=command: simulator.send_line_sync(c))
                    for command in ('G90', 'G21', 'M5', '$100=5', 'G1 X1 Y1 F60'):
                        with self.subTest(command=command):
                            ok, message = simulator.send_line_sync(command)
                            self.assertTrue(ok, message)
                finally:
                    simulator.disconnect()

    def test_controller_send_manual_rejects_multiline_and_non_ascii(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            controller = GrblController(DEFAULT_PROFILE)
            with redirect_stdout(StringIO()):
                controller.connect('Simulation')
                controller.transport.trace_logger = SimulationTraceLogger(
                    log_dir=Path(temp_dir))
                try:
                    position_before = tuple(controller.pos)
                    for command in self.BAD_COMMANDS:
                        with self.subTest(command=command):
                            with self.assertRaises((ValueError, RuntimeError)):
                                controller.send_manual(command)
                    self.assertEqual(tuple(controller.pos), position_before)
                finally:
                    controller.disconnect()

    def test_serial_transport_rejects_before_writing_anything(self):
        # No hardware: a fake serial object records writes. Validation must
        # happen before any byte reaches the wire.
        class FakeSerial:
            is_open = True

            def __init__(self):
                self.writes = []

            def write(self, data):
                self.writes.append(data)
                return len(data)

            def flush(self):
                pass

        for command in self.BAD_COMMANDS:
            with self.subTest(command=command):
                transport = SerialGrblTransport('TEST-PORT')
                fake = FakeSerial()
                transport._ser = fake
                with redirect_stdout(StringIO()):
                    try:
                        assert_command_rejected(
                            self,
                            lambda c=command, t=transport: t.send_line_sync(c, timeout=0.2))
                    except TimeoutError:
                        # It wrote the command and waited for an ack that
                        # never comes: fall through to the writes check.
                        pass
                self.assertEqual(fake.writes, [],
                                 'invalid command reached the wire')


if __name__ == '__main__':
    unittest.main()
