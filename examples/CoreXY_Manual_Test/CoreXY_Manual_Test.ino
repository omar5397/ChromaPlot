/*
 * CoreXY manual direction test.
 *
 * Requires the AccelStepper library, which is NOT bundled with this
 * project or with the Arduino IDE: install it via
 * Sketch > Include Library > Manage Libraries... > "AccelStepper"
 * (by Mike McCauley) before compiling.
 *
 * Kinematics convention -- identical to the ChromaPlotGRBL firmware:
 *   Motor A = X - Y,  Motor B = X + Y
 * So +X drives A and B positive together, and +Y drives A negative
 * and B positive.  If a direction comes out reversed on the real
 * machine, fix the motor wiring or the INVERT flags below; do not
 * change the sign table here alone, or this test will disagree with
 * the firmware.
 *
 * Safety: every direction command runs for at most JOG_TIMEOUT_MS
 * and then stops by itself.  There are no limit switches in this
 * test, so keep a hand near the power switch and use short jogs
 * away from the ends of travel.  Send the direction again to jog
 * further, S to stop immediately, O to also disable the drivers.
 */

#include <AccelStepper.h>

const byte MOTOR_A_STEP = 2;
const byte MOTOR_A_DIR  = 5;
const byte MOTOR_B_STEP = 3;
const byte MOTOR_B_DIR  = 6;
const byte ENABLE_PIN   = 8;

// Adjust these only if a motor's physical mounting reverses its direction.
const bool INVERT_MOTOR_A_DIRECTION = false;
const bool INVERT_MOTOR_B_DIRECTION = false;

const float JOG_SPEED = 100.0f;  // Start slowly: steps per second.

// A direction command never runs longer than this without being
// re-sent, so a forgotten jog cannot drive into the frame forever.
const unsigned long JOG_TIMEOUT_MS = 2000UL;

AccelStepper motorA(AccelStepper::DRIVER, MOTOR_A_STEP, MOTOR_A_DIR);
AccelStepper motorB(AccelStepper::DRIVER, MOTOR_B_STEP, MOTOR_B_DIR);

bool driversEnabled = false;
bool moving = false;
unsigned long motionDeadlineMs = 0;

void setDrivers(bool enabled) {
  // A4988 ENABLE is active LOW.
  digitalWrite(ENABLE_PIN, enabled ? LOW : HIGH);
  driversEnabled = enabled;
  if (enabled) {
    // Let the drivers energise before the first STEP pulse.
    delay(2);
  }
}

void stopMotors() {
  moving = false;
  motorA.setSpeed(0);
  motorB.setSpeed(0);
  Serial.println(F("STOP: motors hold position."));
}

void setCoreXYMotion(float motorASpeed, float motorBSpeed) {
  if (!driversEnabled) {
    setDrivers(true);
  }

  if (INVERT_MOTOR_A_DIRECTION) motorASpeed = -motorASpeed;
  if (INVERT_MOTOR_B_DIRECTION) motorBSpeed = -motorBSpeed;

  motorA.setSpeed(motorASpeed);
  motorB.setSpeed(motorBSpeed);
  moving = true;
  motionDeadlineMs = millis() + JOG_TIMEOUT_MS;
}

void processCommand(char command) {
  switch (command) {
    case 'R':
    case 'r':
      // RIGHT (+X): A positive, B positive.  (A = X - Y, B = X + Y)
      setCoreXYMotion(+JOG_SPEED, +JOG_SPEED);
      Serial.println(F("RIGHT"));
      break;

    case 'L':
    case 'l':
      // LEFT (-X): A negative, B negative.
      setCoreXYMotion(-JOG_SPEED, -JOG_SPEED);
      Serial.println(F("LEFT"));
      break;

    case 'B':
    case 'b':
      // FORWARD (+Y): A negative, B positive.
      setCoreXYMotion(-JOG_SPEED, +JOG_SPEED);
      Serial.println(F("FORWARD"));
      break;

    case 'F':
    case 'f':
      // BACKWARD (-Y): A positive, B negative.
      setCoreXYMotion(+JOG_SPEED, -JOG_SPEED);
      Serial.println(F("BACKWARD"));
      break;

    case 'S':
    case 's':
      stopMotors();
      break;

    case 'O':
    case 'o':
      stopMotors();
      setDrivers(false);
      Serial.println(F("DRIVERS OFF"));
      break;

    default:
      // Ignore line-ending characters and unknown input.
      break;
  }
}

void setup() {
  Serial.begin(115200);

  // ENABLE is active LOW: latch the disabled level before the pin
  // becomes an output so the drivers are not energised at boot.
  digitalWrite(ENABLE_PIN, HIGH);
  pinMode(ENABLE_PIN, OUTPUT);
  setDrivers(false);

  motorA.setMaxSpeed(400);
  motorB.setMaxSpeed(400);
  motorA.setMinPulseWidth(5);
  motorB.setMinPulseWidth(5);

  Serial.println(F("=== COREXY MANUAL TEST ==="));
  Serial.println(F("R=RIGHT, L=LEFT, B=FORWARD, F=BACKWARD"));
  Serial.println(F("Each jog stops automatically after 2 seconds."));
  Serial.println(F("S=STOP, O=DRIVERS OFF"));
}

void loop() {
  while (Serial.available() > 0) {
    processCommand((char)Serial.read());
  }

  if (moving && (long)(millis() - motionDeadlineMs) >= 0) {
    Serial.println(F("Jog timeout."));
    stopMotors();
  }

  if (moving && driversEnabled) {
    motorA.runSpeed();
    motorB.runSpeed();
  }
}
