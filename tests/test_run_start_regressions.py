"""Regressions for a Run that failed before any machine movement.

Two defects combined in v6:
1. Firmware ``GCodeParser::fail`` called itself recursively, so any
   rejected command crashed/reset the board instead of replying
   ``error:N``.
2. The Black & White layer name contains an em dash, which the G-code
   comment sanitiser mapped to ``?`` -- a GRBL real-time character the
   host validator rejects anywhere in a line.  Every B&W job therefore
   died on its layer-header comment, after G21/G90/M5 and before the
   first move.
"""

import re
import time
import unittest
from pathlib import Path

from communication.controller import GrblController
from communication.transports import validate_command_line
from motion_planning.gcode import build_layer_gcode
from motion_planning.plan import Action, Layer, plan

ROOT = Path(__file__).resolve().parents[1]


class FirmwareFailTests(unittest.TestCase):
    def test_fail_sends_error_instead_of_recursing(self):
        source = (ROOT / 'ChromaPlotGRBL' / 'D_GCode.ino').read_text(
            encoding='utf-8')
        match = re.search(
            r'ExecResult GCodeParser::fail\(int code\) \{([^}]*)\}', source)
        self.assertIsNotNone(match, 'GCodeParser::fail definition not found')
        body = match.group(1)
        self.assertIn('sendError(code);', body)
        self.assertIn('return EXEC_ERROR;', body)
        self.assertNotIn('fail(', body.replace('sendError', ''))


class CommentValidationTests(unittest.TestCase):
    def test_comment_only_line_with_realtime_chars_is_skipped(self):
        self.assertEqual(
            validate_command_line('; === LAYER 1: Black & White ? Black ==='),
            '')
        self.assertEqual(validate_command_line('; done! ~ok?'), '')

    def test_trailing_comment_is_stripped_not_rejected(self):
        self.assertEqual(
            validate_command_line('G1 X10 Y10 F250 ; really? yes!'),
            'G1 X10 Y10 F250')

    def test_realtime_char_in_executable_part_still_rejected(self):
        for line in ('G1 X10 ?', '!', '~', 'G1 X10 Y10 !'):
            with self.assertRaises(ValueError, msg=line):
                validate_command_line(line)

    def test_bw_layer_header_passes_validation(self):
        layer = Layer(
            name='Black & White (edges) — Black',
            color='#18181b',
            paths=[[(0.0, 0.0), (10.0, 0.0), (10.0, 10.0)]],
            tip_mm=0.6,
        )
        actions = [
            Action('TRAVEL', (0.0, 0.0), layer=0, feed=250.0),
            Action('PEN_DOWN', None, layer=0),
            Action('DRAW', (10.0, 0.0), layer=0, feed=250.0),
            Action('DRAW', (10.0, 10.0), layer=0, feed=250.0),
            Action('PEN_UP', None, layer=0),
        ]
        lines = build_layer_gcode(layer, 0, {}, actions)
        self.assertTrue(lines[0].startswith('; === LAYER 1:'))
        self.assertNotIn('?', lines[0])
        for line in lines:
            validate_command_line(line)  # must not raise


class SimulatorRunStartTests(unittest.TestCase):
    def test_bw_named_layer_job_runs_to_completion(self):
        profile = {
            'width': 297.0, 'height': 210.0, 'sx': 5.0, 'sy': 5.0,
            'max_rate': 250.0, 'acceleration': 5.0,
            'travel_feed': 250.0, 'draw_feed': 250.0,
            'park_on_swap': True, 'park_x': 148.5, 'park_y': 15.0,
            'pen_up_s': 80, 'pen_down_s': 40, 'settle_ms': 500,
            'servo_hold_at_up': True, 'invert_x': False, 'invert_y': False,
        }
        layer = Layer(
            name='Black & White (edges) — Black',
            color='#18181b',
            paths=[[(0.0, 0.0), (20.0, 0.0), (20.0, 20.0), (0.0, 20.0)]],
            tip_mm=0.6,
        )
        actions = plan([layer], (0.0, 0.0), (297.0, 210.0), 15.0, profile)
        controller = GrblController(profile)
        controller.connect('Simulation')
        try:
            controller.start_job([layer], actions)
            deadline = time.monotonic() + 60.0
            while controller.job_running and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertFalse(controller.job_running)
            self.assertTrue(
                controller.job_finished,
                f'job did not finish: state={controller.state} '
                f'error={controller.last_error}')
            self.assertEqual(controller.last_error, '')
        finally:
            controller.disconnect()


if __name__ == '__main__':
    unittest.main()
