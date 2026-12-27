#ifndef CHROMAPLOT_STUDENT_FIRMWARE_H
#define CHROMAPLOT_STUDENT_FIRMWARE_H

/*
 * ChromaPlot Student Edition - Arduino Firmware
 * ------------------------------------------------
 * This sketch is organized into six Arduino IDE tabs:
 *   ChromaPlotGRBL.ino  - setup() and loop()
 *   A_Settings.ino      - machine settings stored in EEPROM
 *   B_Pen.ino           - servo pen lift
 *   C_Motors.ino        - CoreXY motor A/B movement
 *   D_GCode.ino         - G-code commands and status reports
 *   E_Serial.ino        - USB serial communication
 *   src/StudentFirmware.h - shared types and function declarations
 *
 * Keep the tabs in this folder. Arduino IDE compiles them as one sketch.
 */

#include <Arduino.h>
#include <EEPROM.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stddef.h>
#include <avr/interrupt.h>
#include <util/atomic.h>

/*
 * Timer2 step timing below is derived for a 16 MHz ATmega328P
 * (16 MHz / 8 / 80 = 25 kHz tick).  On an 8 MHz board every step rate
 * would silently be half the planned rate, so refuse to build instead
 * of producing wrong motion timing.
 */
#if !defined(F_CPU) || (F_CPU != 16000000L)
#error "ChromaPlotGRBL requires a 16 MHz ATmega328P board (F_CPU=16000000L)"
#endif

// -----------------------------------------------------------------------------
// 1. Hardware pins and firmware constants
// -----------------------------------------------------------------------------
#define CHROMAPLOT_FW_NAME "ChromaPlot GRBL"
#define CHROMAPLOT_FW_VERSION "1.3-ARC-FIT"

/*
 * Hardware mapping
 * ----------------
 * This CoreXY build uses:
 *   Motor A STEP/DIR on the CNC Shield X driver socket (D2/D5).
 *   Motor B STEP/DIR on the CNC Shield Y driver socket (D3/D6).
 *   Both drivers share ENABLE on D8; the pen servo remains on D11.
 *
 * Those are compile-time constants here.  The defaults below match a
 * CNC Shield V3 (enable on D8, active low).  Change them to suit your
 * actual board; the original runtime PINS command is intentionally gone
 * because GRBL-style firmware uses fixed, compile-time pin maps.
 */
#define PIN_MOTOR_A_STEP  2   // CNC Shield X socket
#define PIN_MOTOR_A_DIR   5
#define PIN_MOTOR_B_STEP  3   // CNC Shield Y socket
#define PIN_MOTOR_B_DIR   6
#define PIN_ENABLE        8
#define PIN_SERVO    11    // Existing machine profile uses Arduino D11 for the servo signal

/*
 * Optional CNC Shield V3 X/Y limit inputs: D9 and D10.  Leave disabled
 * unless switches are actually wired.  Inputs are active LOW with pull-ups.
 * Homing ($H) is not implemented; only hard-limit alarms are supported.
 * D11 is reserved here for the pen servo, so do not use the Z-limit input.
 */

/*
 * Direct port writes for the fixed pin map above.  Arduino's
 * digitalWrite()/pinMode() pull in pin-mapping tables and generic
 * code (~400 bytes of flash) that this firmware, already close to
 * the Uno's 32 KB limit, cannot afford.  Writing PORTx before DDRx
 * preserves the latch-before-output behaviour described in
 * Planner::begin().  If you move a signal to a different pin, add
 * its port/bit here too.
 */
template <uint8_t PIN>
static inline void pinWrite(bool high) {
  switch (PIN) {
    case 2:  if (high) PORTD |= _BV(PD2); else PORTD &= (uint8_t)~_BV(PD2); break;
    case 3:  if (high) PORTD |= _BV(PD3); else PORTD &= (uint8_t)~_BV(PD3); break;
    case 5:  if (high) PORTD |= _BV(PD5); else PORTD &= (uint8_t)~_BV(PD5); break;
    case 6:  if (high) PORTD |= _BV(PD6); else PORTD &= (uint8_t)~_BV(PD6); break;
    case 8:  if (high) PORTB |= _BV(PB0); else PORTB &= (uint8_t)~_BV(PB0); break;
    case 11: if (high) PORTB |= _BV(PB3); else PORTB &= (uint8_t)~_BV(PB3); break;
    default: digitalWrite(PIN, high ? HIGH : LOW); break;
  }
}
template <uint8_t PIN>
static inline void pinOutput() {
  switch (PIN) {
    case 2:  DDRD |= _BV(PD2); break;
    case 3:  DDRD |= _BV(PD3); break;
    case 5:  DDRD |= _BV(PD5); break;
    case 6:  DDRD |= _BV(PD6); break;
    case 8:  DDRB |= _BV(PB0); break;
    case 11: DDRB |= _BV(PB3); break;
    default: pinMode(PIN, OUTPUT); break;
  }
}

#define USE_LIMIT_SWITCHES 0
#define PIN_X_LIMIT  9
#define PIN_Y_LIMIT  10

/* Planner and serial buffers.  12 blocks is about 450 bytes of RAM. */
#define MAX_PLANNER_BLOCKS 12
/*
 * One input line may contain at most 127 characters (excluding the
 * newline).  Longer lines, and lines containing control characters
 * other than Tab/CR/LF, are discarded whole and answered with
 * error:1 once the terminating newline arrives.
 */
#define LINE_BUFFER_SIZE   128
/*
 * RX ring between the UART and the line parser.  There is no hardware
 * or software flow control: the host must respect the GRBL ok protocol
 * and not stream more than the ring plus the UART buffer can hold
 * while a line is waiting for planner space.  If the ring fills with
 * bytes still waiting in the UART, firmware emits an [MSG:...] warning
 * (once per episode) because further host bytes may be dropped by the
 * UART; such loss cannot be detected or recovered after the fact.
 */
#define RX_RING_SIZE       128

/*
 * Maximum dominant-motor step rate for the Timer2 interrupt engine.
 * Timer2 runs at 25 kHz, so 8,000 steps/second leaves enough timing margin.
 */
#define MAX_STEP_RATE 8000.0f
#define MAX_STEP_PULSE_US 8

/* EEPROM layout. */
#define EEPROM_SETTINGS_ADDR 0
#define SETTINGS_MAGIC       0x4350u   // 'CP'
#define SETTINGS_VERSION     2

// -----------------------------------------------------------------------------
// 2. Machine settings shared by all tabs
// -----------------------------------------------------------------------------
/*
 * EEPROM-backed ChromaPlot settings exposed by the compact 328P firmware:
 *   $0-$4   step pulse, idle, step invert, direction invert, driver enable
 *   $11     junction deviation, mm
 *   $12     arc chord tolerance, mm
 *   $13     report inches (0/1)
 *   $20     soft limits (0/1)
 *   $100/$101 logical X/Y steps per mm
 *   $110/$111 logical X/Y maximum rate, mm/min
 *   $120/$121 logical X/Y acceleration, mm/s^2
 *   $130/$131 X/Y maximum travel, mm
 *   $140/$141 pen-up/pen-down servo angle
 *   $142     pen settle time, ms
 *   $143     detach servo after pen-up settles (0/1)
 *   $144     enable Z-axis pen control (0/1)
 *   $145/$146 Z positions for pen up/down
 *
 * Cross-setting rules enforced by settingsSet() and on EEPROM load:
 *   - $100 and $101 are one value: writing either sets both, because
 *     unequal X/Y steps-per-mm would distort CoreXY geometry.
 *   - $140 and $141 must differ by at least 1 degree; a write that
 *     would make them (nearly) equal is rejected, so move the other
 *     angle first (or via an intermediate value) when swapping them.
 *   - $146 (Z down) must stay below $145 (Z up); likewise move the
 *     other value first when swapping the pair.
 *   - $1 = 255 means "never disable the drivers when idle".
 *
 * Unused legacy GRBL fields remain in the EEPROM structure to preserve its
 * layout, but are not exposed by this small plotter firmware.
 */

enum SettingType : uint8_t {
  ST_U8 = 0,
  ST_U16,
  ST_F32
};

struct SettingMap {
  uint16_t number;
  uint16_t offset;
  uint8_t type;
  float lo;  // Inclusive range enforced on $ writes and EEPROM load.
  float hi;
};

struct Settings {
  uint16_t magic;
  uint8_t  version;

  uint8_t  stepPulseUs;      // $0
  uint8_t  stepIdleMs;       // $1
  uint8_t  stepInvertMask;   // $2
  uint8_t  dirInvertMask;    // $3
  uint8_t  enableInvert;     // $4
  uint8_t  limitInvert;      // $5
  uint8_t  probeInvert;      // $6
  uint8_t  statusMask;       // $10
  float    junctionDev;      // $11
  float    arcTolerance;     // $12
  uint8_t  reportInches;     // $13
  uint8_t  softLimits;       // $20
  uint8_t  hardLimits;       // $21
  uint8_t  homingEnable;     // $22
  uint8_t  homingDirMask;    // $23
  float    homingFeed;       // $24
  float    homingSeek;       // $25
  uint16_t homingDebounce;   // $26
  float    homingPulloff;    // $27
  float    maxSpindle;       // $30
  float    minSpindle;       // $31
  uint8_t  laserMode;        // $32

  float    stepsPerMM[2];    // $100, $101
  float    maxRate[2];       // $110, $111
  float    accel[2];         // $120, $121
  float    maxTravel[2];     // $130, $131

  float    penUpAngle;       // $140
  float    penDownAngle;     // $141
  uint16_t penSettleMs;      // $142
  uint8_t  detachOnUp;       // $143
  uint8_t  zPenEnable;       // $144
  float    zUp;              // $145
  float    zDown;            // $146
};

extern Settings settings;

void  settingsInit();
void  settingsSave();
void  settingsDefaults();
bool  settingsSet(int number, float value);
float settingsGet(int number);
bool  settingsExists(int number);
bool  settingsIsFloat(int number);
void  settingsDump();
bool  settingsPrintOne(int number);

// -----------------------------------------------------------------------------
// 3. Servo pen declarations
// -----------------------------------------------------------------------------
/*
 * Servo pen lift.  The original firmware attached the servo only when it
 * needed to move, waited for the settle time, then detached after a pen-up
 * to stop servo jitter.  That behaviour is preserved and controlled by
 * $142 (settle ms) and $143 (detach after pen-up).
 */
class Pen {
public:
  void begin();
  void configure();

  void set(bool down);
  void setAngle(float angle);

  void update();
  bool busy() const {
    return busy_;
  }
  bool isDown() const {
    return down_;
  }
  float angle() const {
    return angle_;
  }

private:
  void moveTo(float angle);

  bool attached_ = false;
  bool busy_ = false;
  bool down_ = false;
  bool detachPending_ = false;
  float angle_ = 0.0f;
  unsigned long settleAt_ = 0;
};

extern Pen pen;

// -----------------------------------------------------------------------------
// 4. CoreXY motor planner declarations
// -----------------------------------------------------------------------------
enum PlannerState : uint8_t {
  STATE_IDLE = 0,
  STATE_RUN,
  STATE_HOLD,
  STATE_ALARM
};

enum BlockType : uint8_t {
  BLOCK_MOTION = 0,
  BLOCK_PEN,
  BLOCK_DWELL
};

/*
 * CoreXY look-ahead planner. Distances and speeds are planned in logical
 * Cartesian X/Y millimetres; queued step targets are absolute Motor A/B steps.
 *
 * Kinematics (the single convention used by the firmware, this header,
 * and examples/CoreXY_Manual_Test -- do not flip one without the others):
 *   Motor A = X - Y        Motor B = X + Y
 *   X = (A + B) / 2        Y = (B - A) / 2
 * So +X drives A and B positive together, while +Y drives A negative
 * and B positive.
 */
class Planner {
public:
  void begin();
  void resetPosition(float xMM, float yMM);

  bool addLine(float targetXMM, float targetYMM, float feedMMMin, bool rapid);
  bool addPen(bool down);
  bool addDwell(uint32_t ms);

  void service();
  // Wait until at least `needed` planner slots are free, servicing
  // motion and realtime characters meanwhile.  Returns false only
  // when a soft reset was requested while waiting.  Note this means
  // the ok for a line can be delayed until earlier queued motion has
  // executed far enough to free a slot (standard GRBL behaviour);
  // the host's per-line timeout must allow for queued motion and
  // for feed hold, during which no slot frees until resume.
  bool waitForSpace(uint8_t needed = 1);

  // Called only by the Timer2 compare interrupt.
  void timerTickISR();

  bool hasSpace() const { return count_ < MAX_PLANNER_BLOCKS; }
  bool idle() const { return count_ == 0 && !active_; }
  uint8_t lastError() const { return lastError_; }

  float plannedX() const { return plannedMM_[0]; }
  float plannedY() const { return plannedMM_[1]; }
  float executedX() const;
  float executedY() const;
  // Consistent X/Y snapshot: both motor counters are read inside one
  // atomic section, unlike calling executedX() then executedY().
  void executedPosition(float &xMM, float &yMM) const;
  // Actual current feed in mm/min (0 when no motion block is active),
  // derived from the active block's planned feed and live step rate.
  float currentFeedMMMin() const;
  bool holdRequested() const { return holdRequested_; }
  bool activeMotion() const { return active_ && activeType_ == BLOCK_MOTION; }

  PlannerState state() const { return state_; }
  void setState(PlannerState s) { state_ = s; }
  bool isEnabled() const { return enabled_; }

  void feedHold();
  void resume();
  void abort();
  void clearAlarm();

  void recomputeStepPositions();
  void refreshEnable();
  void enableMotors(bool en) { enableDrivers(en); }

  bool limitTriggered() const;

private:
  struct Block {
    long target[2];
    float entry;
    float exit;
    float nominal;
    float accel;
    float feedMMMin;  // planned feed after axis limits; for FS report
    uint32_t totalSteps;
    uint8_t type;
    uint8_t penDown;
    uint16_t dwellMs;
  };

  Block queue_[MAX_PLANNER_BLOCKS];
  uint8_t head_ = 0;
  uint8_t tail_ = 0;
  uint8_t count_ = 0;

  bool active_ = false;
  uint8_t activeType_ = 0;

  // Index 0 stores Motor A steps; index 1 stores Motor B steps.
  volatile long execStepPos_[2] = {0, 0};
  long plannedStepPos_[2] = {0, 0};
  float execMM_[2] = {0.0f, 0.0f};
  float plannedMM_[2] = {0.0f, 0.0f};

  volatile uint32_t doneSteps_ = 0;
  volatile uint32_t totalSteps_ = 0;
  int32_t deltaSteps_[2] = {0, 0};
  int8_t dirSign_[2] = {1, 1};
  int32_t error_[2] = {0, 0};

  float rate_ = 0.0f;
  float v2_ = 0.0f;          // current speed squared, steps^2/s^2
  float nominal2_ = 0.0f;
  float allowed2_ = 0.0f;    // deceleration envelope, speed squared
  uint32_t lastRateStep_ = 0;
  volatile uint16_t stepRateIncrement_ = 0;
  volatile uint16_t phaseAccumulator_ = 0;
  volatile bool stepperRunning_ = false;
  volatile bool motionDone_ = false;
  unsigned long lastStepMs_ = 0;
  unsigned long dwellUntil_ = 0;

  bool holdRequested_ = false;
  bool enabled_ = false;
  uint8_t lastError_ = 0;

  float lastUnit_[2] = {1.0f, 0.0f};
  bool haveLastUnit_ = false;

  PlannerState state_ = STATE_IDLE;

  Block &at(uint8_t i) { return queue_[(head_ + i) % MAX_PLANNER_BLOCKS]; }

  bool addStopBlock(uint8_t type, bool penDown, uint16_t dwellMs);
  void reversePlan();
  // Re-derive the active block's deceleration envelope from its
  // (possibly just lowered) exit speed.  Must run after any replan
  // that can change at(0).exit, or the active block would enter the
  // next block / pen stop faster than planned.
  void refreshActiveExit();
  void applyStepIdleLevels();
  void startBlock();
  void finishBlock();
  void serviceMotion();

  void enableDrivers(bool en);
  void setDirectionPins(long motorADelta, long motorBDelta);
  void setStepRate(float stepsPerSecond);

  static float junctionSpeed(float ux1, float uy1, float ux2, float uy2,
                             float vmax, float accelSteps, float jdSteps);
};

extern Planner planner;

// -----------------------------------------------------------------------------
// 5. G-code parser declarations
// -----------------------------------------------------------------------------
enum ExecResult : uint8_t {
  EXEC_OK = 0,
  EXEC_ERROR,
  EXEC_RESET
};

class GCodeParser {
public:
  void begin();
  void reset(bool clearWorkOffset = true);

  ExecResult executeLine(char *line);

  void reportStatus();
  void reportBuildInfo();

  float feedRate() const {
    return feed_;
  }
  bool absolute() const {
    return absolute_;
  }
  bool inches() const {
    return inches_;
  }
  uint8_t motionMode() const {
    return motion_;
  }
  bool penDownTarget() const {
    return penTargetDown_;
  }

private:
  struct Words {
    float x = 0, y = 0, z = 0;
    float i = 0, j = 0;
    float f = 0, p = 0;

    bool hasX = false, hasY = false, hasZ = false;
    bool hasI = false, hasJ = false;
    bool hasF = false, hasP = false;

    int8_t motion = -1;    // 0..3 = G0/G1/G2/G3
    int8_t units = -1;     // 20 or 21
    int8_t distance = -1;  // 90 or 91
    int8_t mCode = -1;

    bool hasG4 = false;
    bool hasG92 = false;
  };

  int8_t motion_ = 0;  // modal G0
  bool absolute_ = true;
  bool inches_ = false;
  float feed_ = 0.0f;  // mm/min

  float g92Offset_[2];

  float z_ = 0.0f;  // virtual Z, work coordinates
  bool penTargetDown_ = false;

  int parseLine(const char *line, Words &w);
  ExecResult executeSystem(char *line);
  ExecResult executeParsed(Words &w);

  bool ensureSpace(uint8_t needed = 1);
  // Commit modal units/distance/feed from a line only after the whole
  // line has been validated (and queued, when it queues anything), so
  // a rejected line never changes modal state.
  void commitModal(const Words &w, bool inches, bool absolute, float feed);

  float workX() const;
  float workY() const;
  float machineXFromWork(float x) const;
  float machineYFromWork(float y) const;

  void sendOk();
  void sendError(int code);
  ExecResult fail(int code);
};

extern GCodeParser gcode;

// -----------------------------------------------------------------------------
// 6. Serial and formatting helper declarations
// -----------------------------------------------------------------------------
/*
 * Serial input layer.
 *
 * Realtime GRBL characters ('?', '!', '~') are removed from the stream
 * immediately, even if they arrive in the middle of a G-code line or
 * while the planner is busy -- but not from inside a comment: inside
 * ';' (to end of line) or '(...)' they are ordinary comment text.
 * Ctrl-X is always realtime, even inside a comment, so a reset can
 * never be masked by comment state.  Everything else goes into a
 * small ring buffer and is handed to the line parser one complete
 * line at a time.  Tab is accepted as whitespace, like the parser.
 */
extern volatile bool softResetRequested;

void serialBegin();
// Discard everything already queued (ring + partial line) and drain
// the UART.  Used only where dropping host input is intended.
void serialClear();
// Discard only input queued before this call (ring + partial line),
// leaving bytes still in the UART -- i.e. sent after a Ctrl-X -- to
// be received normally.  Soft reset uses this so a command the host
// sends immediately after Ctrl-X (e.g. M5) is not swallowed.
void serialDiscardQueued();
void pollRealtime();
// Number of RX-ring-full episodes since boot (see RX_RING_SIZE note).
uint16_t serialRxWarnings();

// Returns true when a complete line was assembled into out[].
bool serialProcessLine(char *out, uint8_t maxLen, bool &overflow);

// Compact replacement for Serial.print(float, digits).  The AVR
// Print::printFloat implementation is relatively large and this firmware
// only needs fixed decimal output for status and settings reports.
void printFixed(float value, uint8_t digits);

// Small helpers shared by the motor planner and G-code parser.
// Small absolute-value helpers used by the queue and step-generation code.
static inline long absLong(long value) { return value < 0 ? -value : value; }
static inline int32_t abs32(int32_t value) { return value < 0 ? -value : value; }
static inline long roundToLong(float value) {
  // Clamp before the float->long conversion: converting an out-of-range
  // or NaN float to long is undefined behaviour on AVR.  Callers that
  // need tighter bounds (planner step positions) validate separately.
  if (!(value >= -2000000000.0f)) value = -2000000000.0f;  // also catches NaN
  if (value > 2000000000.0f) value = 2000000000.0f;
  return (long)(value >= 0.0f ? value + 0.5f : value - 0.5f);
}

// Shared constants for unit conversion and compact XY arc interpolation.
static const float CP_TWO_PI = 6.28318530718f;
static const float INCH_MM = 25.4f;

// Skip spaces and tabs before reading the next G-code word.
static inline const char *skipSpaces(const char *text) {
  while (*text == ' ' || *text == '\t') ++text;
  return text;
}

// Parse a decimal number (with optional exponent, e.g. X1e2 or F2.5E1)
// without pulling the large strtod() into AVR flash.  An 'e'/'E' that
// is not followed by exponent digits is not consumed, so the caller
// rejects it as an unexpected word/character instead of guessing.
// Overflow yields +/-inf, which callers reject via isfinite() checks.
static inline const char *parseNumber(const char *text, float &out) {
  bool negative = false;
  if (*text == '+' || *text == '-') {
    negative = (*text == '-');
    ++text;
  }

  bool hasDigit = false;
  float value = 0.0f;

  while (*text >= '0' && *text <= '9') {
    value = value * 10.0f + (float)(*text - '0');
    hasDigit = true;
    ++text;
  }

  if (*text == '.') {
    ++text;
    float fraction = 0.1f;
    while (*text >= '0' && *text <= '9') {
      value += (float)(*text - '0') * fraction;
      fraction *= 0.1f;
      hasDigit = true;
      ++text;
    }
  }

  if (!hasDigit) return nullptr;

  if (*text == 'e' || *text == 'E') {
    const char *p = text + 1;
    bool expNegative = false;
    if (*p == '+' || *p == '-') {
      expNegative = (*p == '-');
      ++p;
    }
    if (*p >= '0' && *p <= '9') {
      int exponent = 0;
      while (*p >= '0' && *p <= '9') {
        if (exponent < 100) exponent = exponent * 10 + (*p - '0');
        ++p;
      }
      // Scale by repeated multiplication; clamp the loop so a huge
      // exponent terminates quickly at inf (or 0 when negative).
      if (exponent > 50) exponent = 50;
      for (int i = 0; i < exponent; ++i) {
        value = expNegative ? value * 0.1f : value * 10.0f;
      }
      text = p;
    }
  }

  out = negative ? -value : value;
  return text;
}

// Convert a $ setting number to an integer, or return -1 when it is
// invalid.  Strict: digits only, the whole string (apart from
// surrounding spaces) must be the number -- "$140junk" and "$1e2"
// are rejected rather than partially parsed.
static inline int parseSettingNumber(const char *text) {
  text = skipSpaces(text);
  if (*text < '0' || *text > '9') return -1;
  long value = 0;
  while (*text >= '0' && *text <= '9') {
    value = value * 10 + (*text - '0');
    if (value > 9999L) return -1;
    ++text;
  }
  text = skipSpaces(text);
  if (*text != '\0') return -1;
  return (int)value;
}

// Check a machine-coordinate target against the configured soft travel limits.
static inline bool softLimitOk(float machineX, float machineY) {
  if (!settings.softLimits) return true;
  return machineX >= 0.0f && machineX <= settings.maxTravel[0] &&
         machineY >= 0.0f && machineY <= settings.maxTravel[1];
}


#endif  // CHROMAPLOT_STUDENT_FIRMWARE_H
