"""CoreXY direction-convention tests, checked against the firmware source.

The agreed convention is A = X - Y, B = X + Y (see README.md). Rather than
redefining that formula in isolation -- which would keep passing even if
the firmware flipped a sign -- these tests parse the actual assignments in
``ChromaPlotGRBL/C_Motors.ino`` (``logicalToMotors`` / ``motorsToLogical``)
and evaluate the parsed coefficients.
"""

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MOTORS_SOURCE = ROOT / 'ChromaPlotGRBL' / 'C_Motors.ino'


def _sign(char):
    return 1 if char == '+' else -1


def parse_firmware_kinematics():
    """Extract (a_y_sign, b_y_sign, inv_x_sign, inv_y_sign) from C_Motors.ino.

    Forward:  motorA = xSteps <a_y_sign> ySteps
              motorB = xSteps <b_y_sign> ySteps
    Inverse:  xSteps = (motorA <inv_x_sign> motorB) * 0.5
              ySteps = (motorB <inv_y_sign> motorA) * 0.5
    """
    source = MOTORS_SOURCE.read_text(encoding='utf-8')

    forward_a = re.search(r'motorA\s*=\s*xSteps\s*([+-])\s*ySteps\s*;', source)
    forward_b = re.search(r'motorB\s*=\s*xSteps\s*([+-])\s*ySteps\s*;', source)
    inverse_x = re.search(
        r'xSteps\s*=\s*\(\s*\(float\)motorA\s*([+-])\s*\(float\)motorB\s*\)', source)
    inverse_y = re.search(
        r'ySteps\s*=\s*\(\s*\(float\)motorB\s*([+-])\s*\(float\)motorA\s*\)', source)

    for name, match in (
        ('motorA forward assignment', forward_a),
        ('motorB forward assignment', forward_b),
        ('xSteps inverse assignment', inverse_x),
        ('ySteps inverse assignment', inverse_y),
    ):
        if match is None:
            raise AssertionError(
                f'Could not find {name} in {MOTORS_SOURCE}; '
                'update this parser if the firmware kinematics moved.')

    return (
        _sign(forward_a.group(1)),
        _sign(forward_b.group(1)),
        _sign(inverse_x.group(1)),
        _sign(inverse_y.group(1)),
    )


class CoreXYKinematicsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a_y_sign, cls.b_y_sign, cls.inv_x_sign, cls.inv_y_sign = (
            parse_firmware_kinematics())

    def corexy_steps(self, x_steps, y_steps):
        """Evaluate the firmware's parsed forward kinematics."""
        return (x_steps + self.a_y_sign * y_steps,
                x_steps + self.b_y_sign * y_steps)

    def test_firmware_uses_agreed_convention_a_x_minus_y_b_x_plus_y(self):
        # A = X - Y, B = X + Y. If the physical machine turns out mirrored,
        # fix wiring / $3 / firmware deliberately (see README) and update
        # this expectation in the same change -- do not let it drift.
        self.assertEqual((self.a_y_sign, self.b_y_sign), (-1, 1))

    def test_right_and_left_motor_directions(self):
        self.assertEqual(self.corexy_steps(100, 0), (100, 100))
        self.assertEqual(self.corexy_steps(-100, 0), (-100, -100))

    def test_forward_and_backward_motor_directions(self):
        # +Y: motor A reverse, motor B forward. -Y: the opposite.
        self.assertEqual(self.corexy_steps(0, 100), (-100, 100))
        self.assertEqual(self.corexy_steps(0, -100), (100, -100))

    def test_diagonal_motion_uses_one_motor_for_45_degree_moves(self):
        self.assertEqual(self.corexy_steps(100, 100), (0, 200))
        self.assertEqual(self.corexy_steps(100, -100), (200, 0))

    def test_inverse_kinematics_round_trip(self):
        for x_steps, y_steps in [(0, 0), (100, 0), (0, 100), (-25, 70), (250, -90)]:
            motor_a, motor_b = self.corexy_steps(x_steps, y_steps)
            # Evaluate the firmware's parsed inverse kinematics.
            recovered_x = (motor_a + self.inv_x_sign * motor_b) / 2
            recovered_y = (motor_b + self.inv_y_sign * motor_a) / 2
            self.assertEqual(recovered_x, x_steps)
            self.assertEqual(recovered_y, y_steps)


if __name__ == '__main__':
    unittest.main()
