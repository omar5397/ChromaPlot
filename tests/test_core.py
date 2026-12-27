"""Regression tests for the ChromaPlot Student Edition core."""

from __future__ import annotations

import json
import math
import sys
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

# The simulator tests do not open a serial port. Stub pyserial only when it is absent.
try:  # pragma: no cover - normal installations use the real dependency
    import serial  # noqa: F401
except ImportError:  # pragma: no cover - exercised in minimal test environments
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

from calibration.profile import DEFAULT_PROFILE, load_profile, pen_commands
from communication.controller import GrblController
from communication.transports import SerialGrblTransport, SimulatorGrblTransport, SimulationTraceLogger
from image_processing.palette import MarkerColor
from image_processing.vectorize import convert
from motion_planning.gcode import build_layer_gcode
from motion_planning.plan import Action, Layer, paper_start_point, plan


def use_temp_trace_log(test_case, controller):
    """Redirect a simulator's job trace to a temp dir (never real logs/)."""
    import tempfile

    temp_dir = tempfile.TemporaryDirectory()
    test_case.addCleanup(temp_dir.cleanup)
    controller.transport.trace_logger = SimulationTraceLogger(
        log_dir=Path(temp_dir.name))
    return temp_dir


class ProfileAndGcodeTests(unittest.TestCase):
    def test_default_machine_travel_matches_a4_landscape(self):
        self.assertEqual(DEFAULT_PROFILE['width'], 297.0)
        self.assertEqual(DEFAULT_PROFILE['height'], 210.0)
        self.assertEqual(DEFAULT_PROFILE['park_x'], 148.5)
        self.assertEqual(DEFAULT_PROFILE['park_y'], 15.0)
        # Defaults must match the machine config (config/grbl-profile.json):
        # steps/mm 5, acceleration 5, and feeds/max rate no faster than the
        # configured 250 mm/min -- never the old 80 steps/mm fallback.
        self.assertEqual(DEFAULT_PROFILE['sx'], 5.0)
        self.assertEqual(DEFAULT_PROFILE['sy'], 5.0)
        self.assertEqual(DEFAULT_PROFILE['acceleration'], 5.0)
        for key in ('travel_feed', 'draw_feed', 'max_rate'):
            self.assertGreater(DEFAULT_PROFILE[key], 0.0)
            self.assertLessEqual(DEFAULT_PROFILE[key], 250.0)

    def test_student_firmware_uses_fixed_servo_commands(self):
        self.assertEqual(pen_commands(DEFAULT_PROFILE), ('M5', 'M3', 0.0))

    def test_layer_gcode_uses_up_travel_down_draw_up(self):
        layer = Layer('Black', '#000000', paths=[])
        actions = [
            Action('PEN_UP', layer=0),
            Action('TRAVEL', (5.0, 5.0), layer=0, feed=3000),
            Action('PEN_DOWN', layer=0),
            Action('DRAW', (10.0, 5.0), layer=0, feed=1500),
            Action('PEN_UP', layer=0),
        ]
        # Explicit profile: requested feeds above max_rate are capped at 60.
        profile = dict(DEFAULT_PROFILE, max_rate=60.0,
                       travel_feed=60.0, draw_feed=60.0)
        commands = [
            line for line in build_layer_gcode(layer, 0, profile, actions)
            if line and not line.startswith(';')
        ]
        # The job worker sends one initial M5 before all layers; layer G-code
        # should not repeat it before the first travel.
        self.assertEqual(commands[0], 'G0 X5.000 Y5.000 F60')
        self.assertIn('M3', commands)
        self.assertEqual(commands[-1], 'M5')
        self.assertLess(commands.index('M3'), commands.index('G1 X10.000 Y5.000'))

    def test_layer_gcode_skips_duplicate_pen_and_motion_commands(self):
        layer = Layer('Black', '#000000', paths=[])
        actions = [
            Action('PEN_UP', layer=0),
            Action('TRAVEL', (5.0, 5.0), layer=0, feed=60),
            Action('TRAVEL', (5.0, 5.0), layer=0, feed=60),
            Action('PEN_DOWN', layer=0),
            Action('DRAW', (10.0, 5.0), layer=0, feed=60),
            Action('DRAW', (10.0, 5.0), layer=0, feed=60),
            Action('PEN_UP', layer=0),
            Action('PEN_UP', layer=0),
        ]
        commands = [
            line for line in build_layer_gcode(layer, 0, DEFAULT_PROFILE, actions)
            if line and not line.startswith(';')
        ]
        self.assertEqual(commands, [
            'G0 X5.000 Y5.000 F60',
            'M3',
            'G1 X10.000 Y5.000',
            'M5',
        ])

    def test_layer_gcode_fits_a_smooth_semicircle_to_g3(self):
        layer = Layer('Black', '#000000', paths=[])
        points = [
            (10.0 * math.cos(math.pi * i / 12.0),
             10.0 * math.sin(math.pi * i / 12.0))
            for i in range(13)
        ]
        actions = [
            Action('TRAVEL', points[0], layer=0, feed=60),
            Action('PEN_DOWN', layer=0),
        ]
        actions.extend(Action('DRAW', point, layer=0, feed=60) for point in points[1:])
        actions.append(Action('PEN_UP', layer=0))

        commands = [
            line for line in build_layer_gcode(layer, 0, DEFAULT_PROFILE, actions)
            if line and not line.startswith(';')
        ]
        self.assertIn('G3 X-10.000 Y0.000 I-10.000 J0.000', commands)
        self.assertNotIn('G1 X-10.000 Y0.000', commands)

    def test_layer_gcode_keeps_diagonal_as_simultaneous_xy_motion(self):
        layer = Layer('Black', '#000000', paths=[])
        points = [(float(i), float(i)) for i in range(6)]
        actions = [
            Action('TRAVEL', points[0], layer=0, feed=60),
            Action('PEN_DOWN', layer=0),
        ]
        actions.extend(Action('DRAW', point, layer=0, feed=60) for point in points[1:])
        actions.append(Action('PEN_UP', layer=0))

        commands = [
            line for line in build_layer_gcode(layer, 0, DEFAULT_PROFILE, actions)
            if line and not line.startswith(';')
        ]
        self.assertIn('G1 X5.000 Y5.000', commands)
        self.assertFalse(any(line in ('G1 X5.000', 'G1 Y5.000') for line in commands))

    def test_layer_gcode_fits_clockwise_and_full_circle_paths(self):
        layer = Layer('Black', '#000000', paths=[])
        clockwise = [
            (10.0 * math.cos(-math.pi * i / 12.0),
             10.0 * math.sin(-math.pi * i / 12.0))
            for i in range(13)
        ]
        actions = [
            Action('TRAVEL', clockwise[0], layer=0, feed=60),
            Action('PEN_DOWN', layer=0),
        ]
        actions.extend(Action('DRAW', point, layer=0, feed=60) for point in clockwise[1:])
        actions.append(Action('PEN_UP', layer=0))
        commands = [
            line for line in build_layer_gcode(layer, 0, DEFAULT_PROFILE, actions)
            if line and not line.startswith(';')
        ]
        self.assertIn('G2 X-10.000 Y0.000 I-10.000 J0.000', commands)

        circle = [
            (10.0 * math.cos(2.0 * math.pi * i / 40.0),
             10.0 * math.sin(2.0 * math.pi * i / 40.0))
            for i in range(41)
        ]
        circle_actions = [
            Action('TRAVEL', circle[0], layer=0, feed=60),
            Action('PEN_DOWN', layer=0),
        ]
        circle_actions.extend(Action('DRAW', point, layer=0, feed=60) for point in circle[1:])
        circle_actions.append(Action('PEN_UP', layer=0))
        circle_commands = [
            line for line in build_layer_gcode(layer, 0, DEFAULT_PROFILE, circle_actions)
            if line and not line.startswith(';')
        ]
        self.assertTrue(any(line.startswith(('G2 X10.000 Y0.000', 'G3 X10.000 Y0.000'))
                            and 'I-10.000 J0.000' in line for line in circle_commands))

    def test_profile_uses_safe_defaults_and_discards_advanced_legacy_options(self):
        with __import__('tempfile').TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / 'profile.json'
            path.write_text(json.dumps({
                'width': 190,
                'pen_mode': 'z_axis',
                'z_up': 5,
                'pen_up_cmd': 'CUSTOM',
            }), encoding='utf-8')
            profile = load_profile(path)

        self.assertEqual(profile['width'], 190)
        self.assertEqual(profile['pen_up_s'], DEFAULT_PROFILE['pen_up_s'])
        self.assertNotIn('pen_mode', profile)
        self.assertNotIn('z_up', profile)
        self.assertNotIn('pen_up_cmd', profile)

    def test_saved_profile_overrides_default_settings(self):
        with __import__('tempfile').TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / 'profile.json'
            path.write_text(json.dumps({'width': 190, 'draw_feed': 200}), encoding='utf-8')
            profile = load_profile(path)

        self.assertEqual(profile['width'], 190)
        self.assertEqual(profile['draw_feed'], 200)
        self.assertEqual(profile['height'], DEFAULT_PROFILE['height'])

    def test_a4_landscape_start_point_uses_bottom_center_and_margin(self):
        point = paper_start_point(
            origin=(0, 0), paper_size=(297, 210), margin=15,
            profile={'width': 297, 'height': 210},
        )
        self.assertEqual(point, (148.5, 15.0))

    def test_plan_starts_with_pen_up_travel_to_bottom_center(self):
        layer = Layer('Black', '#000000', paths=[[(10, 10), (20, 10)]])
        actions = plan(
            [layer], origin=(0, 0), paper_size=(297, 210), margin=15,
            profile={'width': 297, 'height': 210, 'travel_feed': 3000,
                     'draw_feed': 1500, 'park_on_swap': True},
        )
        self.assertTrue(actions)
        self.assertEqual(actions[0].op, 'TRAVEL')
        self.assertEqual(actions[0].point, (148.5, 15.0))

    def test_plan_does_not_add_second_g0_when_path_starts_at_bottom_center(self):
        layer = Layer('Black', '#000000', paths=[[(133.5, 0.0), (140.0, 5.0)]])
        actions = plan(
            [layer], origin=(0, 0), paper_size=(297, 210), margin=15,
            profile={'width': 297, 'height': 210, 'travel_feed': 60,
                     'draw_feed': 60, 'park_on_swap': True},
        )
        travels = [action for action in actions if action.op == 'TRAVEL']
        self.assertEqual(len(travels), 1)
        self.assertEqual(travels[0].point, (148.5, 15.0))

    def test_next_color_path_order_starts_from_pen_swap_park_point(self):
        first = Layer('Black', '#000000', paths=[[(10, 10), (20, 10)]])
        # The second layer has one path near the previous layer end and one near the park point.
        second = Layer('Red', '#ff0000', paths=[
            [(25, 20), (35, 20)],
            [(130, 0), (140, 0)],
        ])
        actions = plan(
            [first, second], origin=(0, 0), paper_size=(297, 210), margin=15,
            profile={'width': 297, 'height': 210, 'travel_feed': 3000,
                     'draw_feed': 1500, 'park_on_swap': True},
        )
        second_travels = [a.point for a in actions if a.op == 'TRAVEL' and a.layer == 1]
        # The first layer-1 travel is the nearest path start to the bottom-center park point.
        self.assertEqual(second_travels[0], (145.0, 15.0))

    def test_toolpath_is_clipped_to_page_and_machine(self):
        layer = Layer('Test', '#000000', paths=[[(0, 0), (300, 400)]])
        actions = plan(
            [layer], origin=(0, 0), paper_size=(210, 297), margin=10,
            profile={'width': 190, 'height': 390, 'travel_feed': 3000, 'draw_feed': 1500},
        )
        points = [action.point for action in actions if action.point is not None]
        self.assertTrue(points)
        for x, y in points:
            self.assertGreaterEqual(x, 10.0)
            self.assertGreaterEqual(y, 10.0)
            self.assertLessEqual(x, 190.0)
            self.assertLessEqual(y, 287.0)


class CommunicationTests(unittest.TestCase):
    def test_simulation_connection_traces_machine_setup_commands(self):
        from contextlib import redirect_stdout
        from io import StringIO

        profile = dict(DEFAULT_PROFILE, sx=5.0, sy=5.0, max_rate=60.0,
                       acceleration=5.0)
        controller = GrblController(profile)
        output = StringIO()
        with redirect_stdout(output):
            controller.connect('Simulation')
            controller.disconnect()

        trace = output.getvalue()
        self.assertIn('[PY -> ARDUINO | SIM WOULD SEND] $100=5', trace)
        self.assertIn('[PY -> ARDUINO | SIM WOULD SEND] $101=5', trace)
        self.assertIn('[PY -> ARDUINO | SIM WOULD SEND] $110=60', trace)
        self.assertIn('[PY -> ARDUINO | SIM WOULD SEND] $120=5', trace)
        self.assertIn('[PY -> ARDUINO | SIM WOULD SEND] $130=297', trace)
        self.assertIn('[PY -> ARDUINO | SIM WOULD SEND] $140=80', trace)
        self.assertIn('[PY -> ARDUINO | SIM WOULD SEND] $141=40', trace)

    def test_simulator_prints_outbound_gcode_and_realtime_commands(self):
        from contextlib import redirect_stdout
        from io import StringIO

        output = StringIO()
        simulator = SimulatorGrblTransport()
        with redirect_stdout(output):
            simulator.connect()
            ok, message = simulator.send_line_sync('G1 X12.500 Y8.000 F60')
            simulator.send_realtime('!')
            simulator.disconnect()

        trace = output.getvalue()
        self.assertTrue(ok, message)
        self.assertIn('[SIMULATION] Offline transport connected.', trace)
        self.assertIn('[PY -> ARDUINO | SIM WOULD SEND] G1 X12.500 Y8.000 F60', trace)
        self.assertIn("[PY -> ARDUINO | SIM WOULD SEND] REALTIME '!' - FEED HOLD / PAUSE", trace)

    def test_simulator_accepts_g2_g3_arc_moves_and_updates_endpoint(self):
        simulator = SimulatorGrblTransport(speed_multiplier=1000.0)
        simulator.connect()
        try:
            self.assertEqual(simulator.send_line_sync('G21')[0], True)
            self.assertEqual(simulator.send_line_sync('G90')[0], True)
            self.assertEqual(simulator.send_line_sync('G0 X10 Y0 F60')[0], True)
            ok, message = simulator.send_line_sync('G3 X-10 Y0 I-10 J0')
            self.assertTrue(ok, message)
            self.assertAlmostEqual(simulator._pos[0], -10.0, places=3)
            self.assertAlmostEqual(simulator._pos[1], 0.0, places=3)
            ok, message = simulator.send_line_sync('G2 X10 Y0 I10 J0')
            self.assertTrue(ok, message)
            self.assertAlmostEqual(simulator._pos[0], 10.0, places=3)
            self.assertAlmostEqual(simulator._pos[1], 0.0, places=3)
        finally:
            simulator.disconnect()

    def test_simulation_trace_starts_fresh_for_each_drawing_and_saves_full_log(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as temp_dir:
            simulator = SimulatorGrblTransport()
            simulator.trace_logger = SimulationTraceLogger(log_dir=Path(temp_dir))
            output = StringIO()
            with redirect_stdout(output):
                simulator.connect()
                simulator.send_line_sync('$100=5')
                simulator.send_line_sync('$141=40')
                simulator.send_line_sync('G92 X0 Y0')

                simulator.begin_job_trace()
                simulator.send_line_sync('G21')
                simulator.send_line_sync('G1 X10 Y10 F60')
                simulator.end_job_trace('completed successfully')

                first_archives = list(Path(temp_dir).glob('simulation_trace_*.log'))
                self.assertEqual(len(first_archives), 1)
                first_text = first_archives[0].read_text(encoding='utf-8')
                self.assertIn('[PY -> ARDUINO | SIM SETUP ALREADY SENT] $100=5', first_text)
                self.assertIn('[PY -> ARDUINO | SIM SETUP ALREADY SENT] $141=40', first_text)
                self.assertIn('[PY -> ARDUINO | SIM CONTEXT ALREADY SENT] G92 X0 Y0', first_text)
                self.assertIn('[PY -> ARDUINO | SIM WOULD SEND] G1 X10 Y10 F60', first_text)

                simulator.begin_job_trace()
                simulator.send_line_sync('G90')
                simulator.end_job_trace('completed successfully')

                latest_text = simulator.trace_logger.latest_path.read_text(encoding='utf-8')
                self.assertIn('[PY -> ARDUINO | SIM WOULD SEND] G90', latest_text)
                self.assertNotIn('[PY -> ARDUINO | SIM WOULD SEND] G1 X10 Y10 F60', latest_text)
                self.assertEqual(len(list(Path(temp_dir).glob('simulation_trace_*.log'))), 2)
                simulator.disconnect()

            trace = output.getvalue()
            self.assertIn('[SIMULATION] NEW DRAWING TRACE', trace)
            self.assertIn('[SIMULATION] Full trace saved to:', trace)

    def test_machine_position_is_converted_to_work_position(self):
        captured = {}
        transport = object.__new__(SerialGrblTransport)
        transport.on_status = lambda state, pos, raw: captured.update(
            state=state, pos=pos, raw=raw
        )
        transport._parse_status('<Idle|MPos:12.000,22.000,0.000|WCO:10.000,20.000,0.000>')
        self.assertEqual(captured['state'], 'Idle')
        self.assertEqual(captured['pos'], (2.0, 2.0, 0.0))

    def test_apply_machine_settings_sends_motion_rate_and_acceleration(self):
        class FakeTransport:
            build_info = '[VER:ChromaPlotGRBL]'
            grbl_version = 'Grbl 1.1h [ChromaPlotGRBL]'

            def __init__(self):
                self.commands = []

            def is_open(self):
                return True

            def send_line_sync(self, line, timeout=15.0):
                self.commands.append(line)
                return True, 'ok'

        profile = dict(DEFAULT_PROFILE, sx=5.0, sy=5.0, max_rate=60.0,
                       acceleration=5.0)
        controller = GrblController(profile)
        controller.mode = 'Hardware'
        controller.transport = FakeTransport()
        try:
            controller.apply_machine_settings()
            self.assertIn('$110=60', controller.transport.commands)
            self.assertIn('$111=60', controller.transport.commands)
            self.assertIn('$120=5', controller.transport.commands)
            self.assertIn('$121=5', controller.transport.commands)
            self.assertEqual(controller.applied_motion_settings, (60.0, 5.0, 0.05))
        finally:
            controller.disconnect()

    def test_go_to_start_moves_to_bottom_center_park_point(self):
        controller = GrblController(DEFAULT_PROFILE)
        controller.connect('Simulation')
        try:
            controller.go_home_xy()
            self.assertEqual(controller.pos[:2], (148.5, 15.0))
        finally:
            controller.disconnect()

    def test_simulator_jog_rejects_motion_outside_work_area(self):
        controller = GrblController(DEFAULT_PROFILE)
        controller.connect('Simulation')
        try:
            with self.assertRaises(ValueError):
                controller.jog(-1.0, 0.0, 300.0)
            controller.jog(1.0, 1.0, 300.0)
            self.assertEqual(controller.pos[:2], (1.0, 1.0))
        finally:
            controller.disconnect()

    def test_simulator_pen_and_plot_job_finish_idle(self):
        controller = GrblController(DEFAULT_PROFILE)
        controller.connect('Simulation')
        use_temp_trace_log(self, controller)
        try:
            controller.pen_down()
            self.assertFalse(controller.pen_up_state)
            controller.pen_up()
            self.assertTrue(controller.pen_up_state)

            layer = Layer('Black', '#000000', paths=[[(1.0, 1.0), (5.0, 1.0)]])
            actions = [
                Action('PEN_UP', layer=0),
                Action('TRAVEL', (1.0, 1.0), layer=0, feed=3000),
                Action('PEN_DOWN', layer=0),
                Action('DRAW', (5.0, 1.0), layer=0, feed=1500),
                Action('PEN_UP', layer=0),
            ]
            controller.start_job([layer], actions)
            controller._job_thread.join(timeout=10)
            self.assertFalse(controller.job_running)
            self.assertTrue(controller.job_finished)
            self.assertEqual(controller.grbl_state, 'Idle')
            self.assertTrue(controller.pen_up_state)
            self.assertEqual(controller.completed_commands, controller.total_commands)
        finally:
            controller.disconnect()

    def test_simulator_waits_for_manual_marker_swap(self):
        import time

        controller = GrblController(DEFAULT_PROFILE)
        controller.connect('Simulation')
        use_temp_trace_log(self, controller)
        try:
            layers = [
                Layer('Black', '#000000', paths=[[(1.0, 1.0), (5.0, 1.0)]]),
                Layer('Red', '#ff0000', paths=[[(2.0, 2.0), (6.0, 2.0)]]),
            ]
            actions = [
                Action('PEN_UP', layer=0),
                Action('TRAVEL', (1.0, 1.0), layer=0, feed=3000),
                Action('PEN_DOWN', layer=0),
                Action('DRAW', (5.0, 1.0), layer=0, feed=1500),
                Action('PEN_UP', layer=0),
                Action('SWAP', layer=1, note='Red'),
                Action('PEN_UP', layer=1),
                Action('TRAVEL', (2.0, 2.0), layer=1, feed=3000),
                Action('PEN_DOWN', layer=1),
                Action('DRAW', (6.0, 2.0), layer=1, feed=1500),
                Action('PEN_UP', layer=1),
            ]
            controller.start_job(layers, actions)
            deadline = time.monotonic() + 5
            while not controller.swap_pending and controller.job_running and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertTrue(controller.swap_pending)
            self.assertEqual(controller.grbl_state, 'Idle')
            self.assertTrue(controller.pen_up_state)
            controller.confirm_pen_swap()
            controller._job_thread.join(timeout=10)
            self.assertTrue(controller.job_finished)
            self.assertEqual(controller.layer_statuses[0], 'Done')
            self.assertEqual(controller.layer_statuses[1], 'Done')
        finally:
            controller.disconnect()

    def test_abort_during_pen_swap_releases_worker(self):
        import time

        controller = GrblController(DEFAULT_PROFILE)
        controller.connect('Simulation')
        use_temp_trace_log(self, controller)
        try:
            layers = [
                Layer('Black', '#000000', paths=[[(1.0, 1.0), (5.0, 1.0)]]),
                Layer('Red', '#ff0000', paths=[[(2.0, 2.0), (6.0, 2.0)]]),
            ]
            actions = [
                Action('TRAVEL', (1.0, 1.0), layer=0, feed=3000),
                Action('PEN_DOWN', layer=0),
                Action('DRAW', (5.0, 1.0), layer=0, feed=1500),
                Action('PEN_UP', layer=0),
                Action('SWAP', layer=1, note='Red'),
                Action('TRAVEL', (2.0, 2.0), layer=1, feed=3000),
                Action('PEN_DOWN', layer=1),
                Action('DRAW', (6.0, 2.0), layer=1, feed=1500),
                Action('PEN_UP', layer=1),
            ]
            controller.start_job(layers, actions)
            deadline = time.monotonic() + 5
            while not controller.swap_pending and controller.job_running and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertTrue(controller.swap_pending)
            controller.abort_job(quiet=True)
            controller._job_thread.join(timeout=5)
            self.assertFalse(controller.job_running)
            self.assertFalse(controller.swap_pending)
            self.assertFalse(controller.job_finished)
        finally:
            controller.disconnect()


class ImagePipelineTests(unittest.TestCase):
    def test_noise_filter_removes_sub_tip_fragments_but_keeps_fine_strokes(self):
        from image_processing.vectorize_masks import _simplify_and_filter_paths

        main_square = [
            (10.0, 10.0), (10.0, 75.0), (10.22, 75.22),
            (75.0, 75.22), (75.0, 10.0), (10.0, 10.0),
        ]
        corner_noise = [
            (10.0, 74.8), (10.22, 75.0), (10.44, 75.22),
            (10.22, 75.22), (10.22, 75.0), (10.0, 75.0),
        ]
        tiny_noise = [(75.0, 75.22), (75.22, 75.0)]
        fine_detail = [(30.0, 30.0), (31.2, 30.0)]
        dot = [
            (50.0, 50.0), (50.5, 50.0), (50.5, 50.5),
            (50.0, 50.5), (50.0, 50.0),
        ]

        cleaned = _simplify_and_filter_paths(
            [main_square, corner_noise, tiny_noise, fine_detail, dot], tip_mm=0.8,
        )

        self.assertEqual(len(cleaned), 3)
        self.assertTrue(any(max(x for x, _ in p) - min(x for x, _ in p) > 60 for p in cleaned))
        self.assertTrue(any(1.0 <= max(x for x, _ in p) - min(x for x, _ in p) <= 1.3 for p in cleaned))
        self.assertTrue(any(0.45 <= max(x for x, _ in p) - min(x for x, _ in p) <= 0.55 for p in cleaned))

    def test_path_cleanup_removes_short_diagonal_speck_but_keeps_long_fine_stroke(self):
        from image_processing.vectorize_masks import _simplify_and_filter_paths

        # This matches the isolated ~0.62 mm diagonal fragment in the latest trace.
        tiny_fragment = [(115.688, 137.156), (116.125, 137.594)]
        fine_stroke = [(30.0, 30.0), (31.2, 30.0)]

        cleaned = _simplify_and_filter_paths(
            [tiny_fragment, fine_stroke], tip_mm=0.6,
        )

        self.assertEqual(len(cleaned), 1)
        self.assertAlmostEqual(cleaned[0][0][0], 30.0, places=3)
        self.assertAlmostEqual(cleaned[0][-1][0], 31.2, places=2)

    def test_path_cleanup_removes_raster_chamfer_from_square_corner(self):
        from image_processing.vectorize_masks import _simplify_and_filter_paths

        # The diagonal 0.31 mm segment is a raster stair-step between two
        # long axis-aligned edges, not an intentional rounded/chamfered corner.
        square = [
            (115.688, 71.969),
            (115.688, 137.375),
            (115.906, 137.594),
            (181.312, 137.594),
            (181.312, 71.969),
            (115.688, 71.969),
        ]

        cleaned = _simplify_and_filter_paths([square], tip_mm=0.6)

        self.assertEqual(len(cleaned), 1)
        path = cleaned[0]
        self.assertEqual(len(path), 5)
        self.assertAlmostEqual(path[1][0], 115.688, places=2)
        self.assertAlmostEqual(path[1][1], 137.594, places=2)
        self.assertAlmostEqual(path[2][0], 181.312, places=2)
        self.assertAlmostEqual(path[2][1], 137.594, places=2)

    def test_path_optimizer_keeps_closed_contours_separate_and_joins_open_strokes(self):
        from motion_planning.plan import optimize_layer_paths

        closed = [(0, 0), (10, 0), (10, 10), (0, 10), (0, 0)]
        open_a = [(20, 0), (25, 0)]
        open_b = [(25.1, 0), (30, 0)]
        result = optimize_layer_paths([closed, open_a, open_b], start=(20, 0), join_tol_mm=0.25)

        self.assertEqual(len(result), 2)
        joined = next(path for path in result if max(x for x, _ in path) >= 30)
        self.assertEqual(joined[0], (20, 0))
        self.assertEqual(joined[-1], (30, 0))
        self.assertEqual(joined[1], (25, 0))

    def test_raster_image_creates_multiple_physical_marker_layers(self):
        from PIL import Image, ImageDraw
        import tempfile

        image = Image.new('RGB', (128, 96), 'white')
        draw = ImageDraw.Draw(image)
        draw.rectangle((10, 10, 55, 70), fill='#dc2626')
        draw.ellipse((70, 20, 115, 65), fill='#2563eb')
        markers = [
            MarkerColor('Red', '#dc2626', True, 0.8),
            MarkerColor('Blue', '#2563eb', True, 0.8),
            MarkerColor('Black', '#18181b', True, 0.6),
        ]
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / 'two-colors.png'
            image.save(path)
            _source, layers, _extent = convert(
                str(path), markers=markers, width=80, detail=256,
                background=True, fill_regions=False,
            )

        layer_names = {layer.name for layer in layers}
        self.assertIn('Red', layer_names)
        self.assertIn('Blue', layer_names)
        self.assertGreaterEqual(len(layers), 2)

    def test_image_conversion_requires_an_enabled_physical_marker(self):
        from PIL import Image
        import tempfile

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / 'plain.png'
            Image.new('RGB', (32, 32), 'red').save(path)
            with self.assertRaisesRegex(ValueError, 'at least one marker'):
                convert(str(path), markers=[MarkerColor('Red', '#dc2626', False)])

    def test_student_edition_does_not_offer_advanced_import_tools(self):
        from motion_planning import gcode
        from app._ui_shared import NAV_ITEMS

        self.assertFalse(hasattr(gcode, 'parse_gcode'))
        self.assertFalse(hasattr(gcode, 'export_gcode'))
        self.assertEqual([item[0] for item in NAV_ITEMS], [
            'Vectorize', 'Palette', 'Preview', 'Plotter', 'Settings',
        ])
        firmware_tabs = sorted(Path(ROOT / 'ChromaPlotGRBL').glob('*.ino'))
        self.assertEqual(len(firmware_tabs), 6)
        self.assertFalse(list(Path(ROOT / 'ChromaPlotGRBL').glob('*.cpp')))
        self.assertFalse(list(Path(ROOT / 'ChromaPlotGRBL').glob('*.h')))


if __name__ == '__main__':
    unittest.main()
