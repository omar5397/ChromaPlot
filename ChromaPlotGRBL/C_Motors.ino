// CoreXY motion planner and interrupt-driven step pulse engine.
// Motor A uses the CNC Shield X driver socket; Motor B uses the Y socket.
// Timer2 handles step timing; Timer1 generates the pen servo pulses.

#include <avr/interrupt.h>
#include <util/atomic.h>

Planner planner;

// Timer2 runs at 25 kHz: 16 MHz / 8 / (79 + 1).
static const uint32_t STEPPER_TICK_HZ = 25000UL;
static const uint8_t STEPPER_TIMER_COMPARE = 79;

// CNC Shield V3 outputs: Motor A uses D2/D5 (X socket), Motor B uses D3/D6 (Y socket).
static const uint8_t MOTOR_A_STEP_PORT_MASK = _BV(PD2);
static const uint8_t MOTOR_B_STEP_PORT_MASK = _BV(PD3);


/*
 * Bound on |coordinate_mm * stepsPerMM| per logical axis.  With both
 * axes inside this bound, Motor A/B targets (X-Y, X+Y) stay within
 * +/-800M steps and any delta between two valid targets within
 * +/-1.6G, so 32-bit long arithmetic on AVR can never overflow.
 */
static const float MAX_AXIS_STEPS = 400000000.0f;

// Convert logical X/Y coordinates into CoreXY motor coordinates.
// Convention (firmware, header docs, and manual example agree):
//   Motor A = X - Y,  Motor B = X + Y.
static void logicalToMotors(long xSteps, long ySteps,
                            long &motorA, long &motorB) {

  motorA = xSteps - ySteps;
  motorB = xSteps + ySteps;
}

// Convert CoreXY motor coordinates back into logical X/Y coordinates.
static void motorsToLogical(long motorA, long motorB,
                            float &xSteps, float &ySteps) {

  xSteps = ((float)motorA + (float)motorB) * 0.5f;
  ySteps = ((float)motorB - (float)motorA) * 0.5f;
}


// Configure Timer2 in CTC mode. Timer1 is the pen servo timer.
static void configureStepperTimer() {
  ATOMIC_BLOCK(ATOMIC_RESTORESTATE) {
    TCCR2A = _BV(WGM21);       // CTC mode, hardware outputs disconnected.
    TCCR2B = 0;                // Stop Timer2 until a move starts.
    TCNT2 = 0;
    OCR2A = STEPPER_TIMER_COMPARE;
    TIMSK2 &= ~_BV(OCIE2A);    // Keep compare interrupt disabled while idle.
    TIFR2 = _BV(OCF2A);        // Clear any pending compare flag.
  }
}

// Start the 25 kHz step timing interrupt.
static void startStepperTimer() {
  ATOMIC_BLOCK(ATOMIC_RESTORESTATE) {
    TCNT2 = 0;
    TIFR2 = _BV(OCF2A);
    TIMSK2 |= _BV(OCIE2A);
    TCCR2B = _BV(CS21);        // Prescaler = 8.
  }
}

// Stop Timer2 without touching the Timer1 servo configuration.
static void stopStepperTimer() {
  ATOMIC_BLOCK(ATOMIC_RESTORESTATE) {
    TIMSK2 &= ~_BV(OCIE2A);
    TCCR2B = 0;
    TIFR2 = _BV(OCF2A);
  }
}

// Timer2 compare interrupt: schedule one coordinated CoreXY motor event.
ISR(TIMER2_COMPA_vect) {
  planner.timerTickISR();
}

// Calculate the safe speed through a junction between two line segments.
float Planner::junctionSpeed(float ux1, float uy1, float ux2, float uy2,
                             float vmax, float accelSteps, float jdSteps) {
  float cosTheta = -(ux1 * ux2 + uy1 * uy2);
  if (cosTheta < -0.999999f) return vmax;
  if (cosTheta > 0.999999f) return 0.0f;

  float sinHalf = sqrtf(0.5f * (1.0f - cosTheta));
  float denom = 1.0f - sinHalf;
  if (denom < 1.0e-6f) return vmax;

  float speed = sqrtf(jdSteps * accelSteps * sinHalf / denom);
  return speed < vmax ? speed : vmax;
}

// Convert steps per second into the Timer2 phase-accumulator increment.
void Planner::setStepRate(float stepsPerSecond) {
  uint16_t increment = 0;

  if (stepsPerSecond > 0.0f) {
    float scaled = stepsPerSecond * 65536.0f / (float)STEPPER_TICK_HZ;
    if (scaled < 1.0f) scaled = 1.0f;
    if (scaled > 65535.0f) scaled = 65535.0f;
    increment = (uint16_t)(scaled + 0.5f);
  }

  ATOMIC_BLOCK(ATOMIC_RESTORESTATE) {
    stepRateIncrement_ = increment;
  }
}

// Drive STEP pins to their idle level for the $2 invert mask.
// Bit 0 = Motor A, bit 1 = Motor B; an inverted axis idles HIGH and
// pulses LOW, matching timerTickISR().
void Planner::applyStepIdleLevels() {
  pinWrite<PIN_MOTOR_A_STEP>((settings.stepInvertMask & 0x01) ? HIGH : LOW);
  pinWrite<PIN_MOTOR_B_STEP>((settings.stepInvertMask & 0x02) ? HIGH : LOW);
}

// Configure the Motor A/B pins and reset the motion queue.
void Planner::begin() {
  /*
   * Write the safe level into each pin's output latch BEFORE making
   * it an output.  On AVR, pinWrite() on an input pin sets the
   * latch (and pull-up); pinMode(OUTPUT) then drives that level
   * immediately.  In particular ENABLE (active low on a CNC Shield)
   * must already be at its disabled level when it becomes an output,
   * or the drivers are energised momentarily at boot.
   */
  pinWrite<PIN_ENABLE>(settings.enableInvert ? HIGH : LOW);
  applyStepIdleLevels();
  pinWrite<PIN_MOTOR_A_DIR>(LOW);
  pinWrite<PIN_MOTOR_B_DIR>(LOW);

  pinOutput<PIN_MOTOR_A_STEP>();
  pinOutput<PIN_MOTOR_B_STEP>();
  pinOutput<PIN_MOTOR_A_DIR>();
  pinOutput<PIN_MOTOR_B_DIR>();
  pinOutput<PIN_ENABLE>();

#if USE_LIMIT_SWITCHES
  pinMode(PIN_X_LIMIT, INPUT_PULLUP);
  pinMode(PIN_Y_LIMIT, INPUT_PULLUP);
#endif

  configureStepperTimer();

  execStepPos_[0] = execStepPos_[1] = 0;
  plannedStepPos_[0] = plannedStepPos_[1] = 0;
  execMM_[0] = execMM_[1] = 0.0f;
  plannedMM_[0] = plannedMM_[1] = 0.0f;

  head_ = tail_ = count_ = 0;
  active_ = false;
  activeType_ = BLOCK_MOTION;
  rate_ = 0.0f;
  v2_ = 0.0f;
  nominal2_ = 0.0f;
  allowed2_ = 0.0f;
  doneSteps_ = totalSteps_ = 0;
  lastRateStep_ = 0;
  stepRateIncrement_ = 0;
  phaseAccumulator_ = 0;
  stepperRunning_ = false;
  motionDone_ = false;
  holdRequested_ = false;
  haveLastUnit_ = false;
  lastError_ = 0;
  state_ = STATE_IDLE;

  enableDrivers(false);
  lastStepMs_ = millis();
}

// Enable or disable the stepper drivers.
void Planner::enableDrivers(bool en) {
  bool level = en;
  if (settings.enableInvert) level = !level;
  pinWrite<PIN_ENABLE>(level ? HIGH : LOW);
  if (en && !enabled_) {
    // Give the drivers time to energise the windings before the
    // first STEP pulse; stepping immediately after enable can lose
    // the first steps.  Only on the off->on transition, so queueing
    // further blocks while already enabled does not stall.
    delay(2);
  }
  enabled_ = en;
  if (en) lastStepMs_ = millis();
}

// Reapply enable polarity and STEP idle levels after a settings change.
// Settings changes require an idle planner, so no step pulse can be
// in flight while the idle levels move.
void Planner::refreshEnable() {
  applyStepIdleLevels();
  bool en = enabled_;
  enabled_ = !en;  // Force enableDrivers() to rewrite the pin level
  enableDrivers(en);  // even when the enabled state itself is unchanged.
}

// Read the executed logical X position from the two CoreXY motor counters.
float Planner::executedX() const {
  long motorA;
  long motorB;
  ATOMIC_BLOCK(ATOMIC_RESTORESTATE) {
    motorA = execStepPos_[0];
    motorB = execStepPos_[1];
  }
  float xSteps, ySteps;
  motorsToLogical(motorA, motorB, xSteps, ySteps);
  return settings.stepsPerMM[0] > 0.0f ? xSteps / settings.stepsPerMM[0] : 0.0f;
}

// Read the executed logical Y position from the two CoreXY motor counters.
float Planner::executedY() const {
  long motorA;
  long motorB;
  ATOMIC_BLOCK(ATOMIC_RESTORESTATE) {
    motorA = execStepPos_[0];
    motorB = execStepPos_[1];
  }
  float xSteps, ySteps;
  motorsToLogical(motorA, motorB, xSteps, ySteps);
  return settings.stepsPerMM[1] > 0.0f ? ySteps / settings.stepsPerMM[1] : 0.0f;
}

// Read executed X and Y from one atomic snapshot of both counters.
void Planner::executedPosition(float &xMM, float &yMM) const {
  long motorA;
  long motorB;
  ATOMIC_BLOCK(ATOMIC_RESTORESTATE) {
    motorA = execStepPos_[0];
    motorB = execStepPos_[1];
  }
  float xSteps, ySteps;
  motorsToLogical(motorA, motorB, xSteps, ySteps);
  xMM = settings.stepsPerMM[0] > 0.0f ? xSteps / settings.stepsPerMM[0] : 0.0f;
  yMM = settings.stepsPerMM[1] > 0.0f ? ySteps / settings.stepsPerMM[1] : 0.0f;
}

// Actual current feed in mm/min for the FS status field.
float Planner::currentFeedMMMin() const {
  if (!active_ || activeType_ != BLOCK_MOTION || count_ == 0) return 0.0f;
  const Block &b = queue_[head_];
  if (b.nominal <= 0.0f || rate_ <= 0.0f) return 0.0f;
  float feed = b.feedMMMin * rate_ / b.nominal;
  return feed > 0.0f ? feed : 0.0f;
}

// Recalculate Motor A/B step positions from logical X/Y machine coordinates.
void Planner::recomputeStepPositions() {
  // Clamp each axis to the planner step bound before converting, so
  // raising steps/mm while parked far from origin cannot overflow
  // 32-bit step arithmetic (see MAX_AXIS_STEPS).
  long steps[2][2];  // [exec/planned][X/Y]
  for (uint8_t i = 0; i < 2; ++i) {
    for (uint8_t a = 0; a < 2; ++a) {
      float v = (i ? plannedMM_[a] : execMM_[a]) * settings.stepsPerMM[a];
      if (!(v >= -MAX_AXIS_STEPS)) v = -MAX_AXIS_STEPS;
      if (v > MAX_AXIS_STEPS) v = MAX_AXIS_STEPS;
      steps[i][a] = roundToLong(v);
    }
  }
  long execA, execB, plannedA, plannedB;
  logicalToMotors(steps[0][0], steps[0][1], execA, execB);
  logicalToMotors(steps[1][0], steps[1][1], plannedA, plannedB);

  plannedStepPos_[0] = plannedA;
  plannedStepPos_[1] = plannedB;

  ATOMIC_BLOCK(ATOMIC_RESTORESTATE) {
    execStepPos_[0] = execA;
    execStepPos_[1] = execB;
  }
}

// Set the executed and planned machine position.
void Planner::resetPosition(float xMM, float yMM) {
  stopStepperTimer();
  stepperRunning_ = false;
  motionDone_ = false;
  stepRateIncrement_ = 0;

  execMM_[0] = plannedMM_[0] = xMM;
  execMM_[1] = plannedMM_[1] = yMM;
  recomputeStepPositions();

  head_ = tail_ = count_ = 0;
  active_ = false;
  rate_ = 0.0f;
  v2_ = nominal2_ = allowed2_ = 0.0f;
  doneSteps_ = totalSteps_ = 0;
  lastRateStep_ = 0;
  holdRequested_ = false;
  haveLastUnit_ = false;
  lastError_ = 0;
  state_ = STATE_IDLE;
}

// Stop queued motion and preserve the current executed position.
void Planner::abort() {
  stopStepperTimer();
  stepperRunning_ = false;
  motionDone_ = false;
  stepRateIncrement_ = 0;

  long currentA;
  long currentB;
  ATOMIC_BLOCK(ATOMIC_RESTORESTATE) {
    currentA = execStepPos_[0];
    currentB = execStepPos_[1];
  }

  float logicalXSteps, logicalYSteps;
  motorsToLogical(currentA, currentB, logicalXSteps, logicalYSteps);
  if (settings.stepsPerMM[0] > 0.0f) execMM_[0] = logicalXSteps / settings.stepsPerMM[0];
  if (settings.stepsPerMM[1] > 0.0f) execMM_[1] = logicalYSteps / settings.stepsPerMM[1];
  plannedMM_[0] = execMM_[0];
  plannedMM_[1] = execMM_[1];
  plannedStepPos_[0] = currentA;
  plannedStepPos_[1] = currentB;

  head_ = tail_ = count_ = 0;
  active_ = false;
  activeType_ = BLOCK_MOTION;
  rate_ = 0.0f;
  v2_ = nominal2_ = allowed2_ = 0.0f;
  doneSteps_ = totalSteps_ = 0;
  lastRateStep_ = 0;
  holdRequested_ = false;
  haveLastUnit_ = false;
  lastError_ = 0;
  state_ = STATE_IDLE;
}

// Clear the planner alarm when no limit input is active.
void Planner::clearAlarm() {
  if (state_ == STATE_ALARM) state_ = STATE_IDLE;
}

// Convert a target move into a queued stepper-motion block.
bool Planner::addLine(float targetXMM, float targetYMM, float feedMMMin, bool rapid) {
  lastError_ = 0;

  if (state_ == STATE_ALARM) {
    lastError_ = 9;
    return false;
  }
  if (!hasSpace()) return false;

  if (!isfinite(targetXMM) || !isfinite(targetYMM) ||
      fabsf(targetXMM) > 100000.0f || fabsf(targetYMM) > 100000.0f ||
      fabsf(targetXMM * settings.stepsPerMM[0]) > MAX_AXIS_STEPS ||
      fabsf(targetYMM * settings.stepsPerMM[1]) > MAX_AXIS_STEPS) {
    // Also keeps Motor A/B targets and deltas inside 32-bit range
    // for extreme steps/mm combinations (see MAX_AXIS_STEPS).
    lastError_ = 15;
    return false;
  }
  if (!rapid && (!isfinite(feedMMMin) || feedMMMin <= 0.0f)) {
    lastError_ = 22;
    return false;
  }

  // Convert the logical XY target into Motor A/B absolute step targets.
  long logicalXSteps = roundToLong(targetXMM * settings.stepsPerMM[0]);
  long logicalYSteps = roundToLong(targetYMM * settings.stepsPerMM[1]);
  long targetA, targetB;
  logicalToMotors(logicalXSteps, logicalYSteps, targetA, targetB);

  // Planner step positions store Motor A/B coordinates, not Cartesian X/Y.
  long daSteps = targetA - plannedStepPos_[0];
  long dbSteps = targetB - plannedStepPos_[1];
  long logicalDXSteps = logicalXSteps - roundToLong(plannedMM_[0] * settings.stepsPerMM[0]);
  long logicalDYSteps = logicalYSteps - roundToLong(plannedMM_[1] * settings.stepsPerMM[1]);

  if (daSteps == 0 && dbSteps == 0) {
    plannedMM_[0] = targetXMM;
    plannedMM_[1] = targetYMM;
    return true;
  }

  if (settings.softLimits) {
    if (targetXMM < 0.0f || targetXMM > settings.maxTravel[0] ||
        targetYMM < 0.0f || targetYMM > settings.maxTravel[1]) {
      lastError_ = 15;
      return false;
    }
  }

  float dxMM = targetXMM - plannedMM_[0];
  float dyMM = targetYMM - plannedMM_[1];
  float path = sqrtf(dxMM * dxMM + dyMM * dyMM);

  if (path < 1.0e-6f) {
    dxMM = (float)logicalDXSteps / settings.stepsPerMM[0];
    dyMM = (float)logicalDYSteps / settings.stepsPerMM[1];
    path = sqrtf(dxMM * dxMM + dyMM * dyMM);
  }
  if (path < 1.0e-6f) {
    plannedMM_[0] = targetXMM;
    plannedMM_[1] = targetYMM;
    plannedStepPos_[0] = targetA;
    plannedStepPos_[1] = targetB;
    return true;
  }

  float feed = rapid ? 1.0e9f : feedMMMin;
  for (uint8_t i = 0; i < 2; ++i) {
    float d = (i == 0) ? dxMM : dyMM;
    float ad = fabsf(d);
    if (ad > 1.0e-9f) {
      // $110/$111 and the incoming F word are both in mm/min.
      float axisLimit = settings.maxRate[i] * path / ad;
      if (axisLimit < feed) feed = axisLimit;
    }
  }
  if (feed < 0.1f) feed = 0.1f;

  uint32_t total = (uint32_t)max(absLong(daSteps), absLong(dbSteps));
  if (total == 0) {
    plannedMM_[0] = targetXMM;
    plannedMM_[1] = targetYMM;
    plannedStepPos_[0] = targetA;
    plannedStepPos_[1] = targetB;
    return true;
  }

  float rateSteps = (feed / 60.0f) * (float)total / path;
  if (rateSteps > MAX_STEP_RATE) rateSteps = MAX_STEP_RATE;
  if (rateSteps < 1.0f) rateSteps = 1.0f;

  float accelPath = 1.0e9f;
  for (uint8_t i = 0; i < 2; ++i) {
    float d = fabsf((i == 0) ? dxMM : dyMM);
    if (d > 1.0e-9f) {
      float axisAccel = settings.accel[i] * path / d;
      if (axisAccel < accelPath) accelPath = axisAccel;
    }
  }
  if (accelPath > 1.0e8f) accelPath = settings.accel[0];

  float accelSteps = accelPath * (float)total / path;
  if (accelSteps < 1.0f) accelSteps = 1.0f;

  Block &b = at(count_);
  b.target[0] = targetA;
  b.target[1] = targetB;
  b.totalSteps = total;
  b.nominal = rateSteps;
  b.accel = accelSteps;
  b.feedMMMin = feed;
  b.entry = 0.0f;
  b.exit = 0.0f;
  b.type = BLOCK_MOTION;
  b.penDown = 0;
  b.dwellMs = 0;

  if (count_ > 0) {
    Block &prev = at(count_ - 1);
    if (prev.type == BLOCK_MOTION && haveLastUnit_) {
      float ux = dxMM / path;
      float uy = dyMM / path;
      float perMM = (float)total / path;
      float jdSteps = settings.junctionDev * perMM;
      float vmax = prev.nominal < b.nominal ? prev.nominal : b.nominal;
      b.entry = junctionSpeed(lastUnit_[0], lastUnit_[1], ux, uy,
                              vmax, b.accel, jdSteps);
      if (b.entry > prev.nominal) b.entry = prev.nominal;
      if (b.entry > b.nominal) b.entry = b.nominal;
      prev.exit = b.entry;
      // If prev is the active block, reversePlan() below refreshes
      // its deceleration envelope via refreshActiveExit().
    }
  }

  tail_ = (uint8_t)((tail_ + 1) % MAX_PLANNER_BLOCKS);
  count_++;

  plannedMM_[0] = targetXMM;
  plannedMM_[1] = targetYMM;
  plannedStepPos_[0] = targetA;
  plannedStepPos_[1] = targetB;

  lastUnit_[0] = dxMM / path;
  lastUnit_[1] = dyMM / path;
  haveLastUnit_ = true;

  reversePlan();
  enableDrivers(true);
  return true;
}

// Add a pen or dwell action to the planner queue.  Both are
// zero-motion blocks that force the previous move to stop first.
bool Planner::addStopBlock(uint8_t type, bool penDown, uint16_t dwellMs) {
  lastError_ = 0;
  if (state_ == STATE_ALARM) {
    lastError_ = 9;
    return false;
  }
  if (!hasSpace()) return false;

  Block &b = at(count_);
  b.target[0] = plannedStepPos_[0];
  b.target[1] = plannedStepPos_[1];
  b.entry = b.exit = b.nominal = b.accel = b.feedMMMin = 0.0f;
  b.totalSteps = 0;
  b.type = type;
  b.penDown = penDown ? 1 : 0;
  b.dwellMs = dwellMs;

  if (count_ > 0) {
    Block &prev = at(count_ - 1);
    if (prev.type == BLOCK_MOTION) prev.exit = 0.0f;
  }

  tail_ = (uint8_t)((tail_ + 1) % MAX_PLANNER_BLOCKS);
  count_++;
  haveLastUnit_ = false;

  reversePlan();
  if (type == BLOCK_PEN) enableDrivers(true);
  return true;
}

bool Planner::addPen(bool down) {
  return addStopBlock(BLOCK_PEN, down, 0);
}

bool Planner::addDwell(uint32_t ms) {
  return addStopBlock(BLOCK_DWELL, false,
                      (ms > 65535UL) ? 65535 : (uint16_t)ms);
}

// Re-derive the active block's deceleration envelope from its exit speed.
void Planner::refreshActiveExit() {
  if (!active_ || activeType_ != BLOCK_MOTION || count_ == 0) return;
  Block &active = at(0);
  /*
   * serviceMotion() decrements allowed2_ once per step it accounts
   * for (lastRateStep_), so express the envelope in the same terms:
   * exit^2 + 2*a*(steps not yet accounted for).  Using doneSteps_
   * here would double-count the steps serviceMotion() has yet to
   * process and brake too early; not refreshing at all (the old
   * addPen/addDwell path) left the active block entering a pen stop
   * or a sharper junction faster than the replanned exit speed.
   */
  uint32_t total;
  ATOMIC_BLOCK(ATOMIC_RESTORESTATE) {
    total = totalSteps_;
  }
  uint32_t remaining = (total > lastRateStep_) ? (total - lastRateStep_) : 0;
  allowed2_ = active.exit * active.exit +
              2.0f * active.accel * (float)remaining;
}

// Calculate look-ahead entry and exit speeds for queued moves.
void Planner::reversePlan() {
  if (count_ < 2) {
    refreshActiveExit();
    return;
  }

  for (int i = (int)count_ - 1; i >= 1; --i) {
    Block &cur = at((uint8_t)i);
    Block &prev = at((uint8_t)(i - 1));

    if (cur.type != BLOCK_MOTION) {
      if (prev.type == BLOCK_MOTION) prev.exit = 0.0f;
      continue;
    }

    float maxEntry = sqrtf(cur.exit * cur.exit +
                           2.0f * cur.accel * (float)cur.totalSteps);
    if (cur.entry > maxEntry) cur.entry = maxEntry;
    if (cur.entry > cur.nominal) cur.entry = cur.nominal;

    if (prev.type == BLOCK_MOTION) {
      if (prev.exit > cur.entry) prev.exit = cur.entry;
      if (prev.exit > prev.nominal) prev.exit = prev.nominal;
    }
  }

  for (uint8_t i = 1; i < count_; ++i) {
    Block &prev = at((uint8_t)(i - 1));
    Block &cur = at(i);
    if (prev.type != BLOCK_MOTION || cur.type != BLOCK_MOTION) continue;

    float maxExit = sqrtf(prev.entry * prev.entry +
                          2.0f * prev.accel * (float)prev.totalSteps);
    if (prev.exit > maxExit) prev.exit = maxExit;
    if (cur.entry > prev.exit) cur.entry = prev.exit;
  }

  // The passes above may have lowered the active block's exit speed
  // (sharper junction, pen/dwell stop); apply it to the live
  // deceleration envelope now, not at the next block boundary.
  refreshActiveExit();
}

// Set direction pins for Motor A and Motor B.
void Planner::setDirectionPins(long motorADelta, long motorBDelta) {
  bool motorAPositive = (motorADelta >= 0);
  bool motorBPositive = (motorBDelta >= 0);

  // $3 bit 0 reverses Motor A; bit 1 reverses Motor B.
  if (settings.dirInvertMask & 0x01) motorAPositive = !motorAPositive;
  if (settings.dirInvertMask & 0x02) motorBPositive = !motorBPositive;

  pinWrite<PIN_MOTOR_A_DIR>(motorAPositive ? HIGH : LOW);
  pinWrite<PIN_MOTOR_B_DIR>(motorBPositive ? HIGH : LOW);
}

// Called by Timer2 at a fixed rate. Keep this function short and deterministic.
void Planner::timerTickISR() {
  if (!stepperRunning_) return;

  uint16_t increment = stepRateIncrement_;
  if (increment == 0) return;

  uint16_t oldPhase = phaseAccumulator_;
  uint16_t newPhase = (uint16_t)(oldPhase + increment);
  phaseAccumulator_ = newPhase;
  if (newPhase >= oldPhase) return;  // No 16-bit wrap: no step on this timer tick.

  // Bresenham stepping keeps CoreXY Motor A and Motor B synchronized.
  bool stepA = false;
  bool stepB = false;
  uint32_t total = totalSteps_;

  if (deltaSteps_[0] > 0) {
    error_[0] += deltaSteps_[0];
    if (error_[0] >= (int32_t)total) {
      error_[0] -= (int32_t)total;
      stepA = true;
    }
  }
  if (deltaSteps_[1] > 0) {
    error_[1] += deltaSteps_[1];
    if (error_[1] >= (int32_t)total) {
      error_[1] -= (int32_t)total;
      stepB = true;
    }
  }

  if (!stepA && !stepB) return;

  // Drive only the Motor A/B step bits. Other PORTD pins stay unchanged.
  uint8_t activeSet = 0;
  uint8_t activeClear = 0;
  bool aActiveHigh = !(settings.stepInvertMask & 0x01);
  bool bActiveHigh = !(settings.stepInvertMask & 0x02);

  if (stepA) {
    if (aActiveHigh) activeSet |= MOTOR_A_STEP_PORT_MASK;
    else activeClear |= MOTOR_A_STEP_PORT_MASK;
  }
  if (stepB) {
    if (bActiveHigh) activeSet |= MOTOR_B_STEP_PORT_MASK;
    else activeClear |= MOTOR_B_STEP_PORT_MASK;
  }
  PORTD = (PORTD & (uint8_t)~activeClear) | activeSet;

  // A4988 needs a short pulse. Clamp it so the ISR always finishes in time.
  uint8_t pulseUs = settings.stepPulseUs;
  if (pulseUs < 1) pulseUs = 1;
  if (pulseUs > MAX_STEP_PULSE_US) pulseUs = MAX_STEP_PULSE_US;
  delayMicroseconds(pulseUs);

  uint8_t idleSet = 0;
  uint8_t idleClear = 0;
  if (stepA) {
    if (aActiveHigh) idleClear |= MOTOR_A_STEP_PORT_MASK;
    else idleSet |= MOTOR_A_STEP_PORT_MASK;
  }
  if (stepB) {
    if (bActiveHigh) idleClear |= MOTOR_B_STEP_PORT_MASK;
    else idleSet |= MOTOR_B_STEP_PORT_MASK;
  }
  PORTD = (PORTD & (uint8_t)~idleClear) | idleSet;

  if (stepA) execStepPos_[0] += dirSign_[0];
  if (stepB) execStepPos_[1] += dirSign_[1];
  doneSteps_++;

  if (doneSteps_ >= totalSteps_) {
    stepperRunning_ = false;
    motionDone_ = true;
    stepRateIncrement_ = 0;
    TIMSK2 &= (uint8_t)~_BV(OCIE2A);
    TCCR2B = 0;
  }
}

// Load the next queued block and initialize its step counters.
void Planner::startBlock() {
  if (count_ == 0) return;

  Block &b = at(0);
  active_ = true;
  activeType_ = b.type;
  state_ = STATE_RUN;

  if (b.type == BLOCK_MOTION) {
    stopStepperTimer();
    stepperRunning_ = false;

    long motorADelta = b.target[0] - execStepPos_[0];
    long motorBDelta = b.target[1] - execStepPos_[1];

    deltaSteps_[0] = abs32((int32_t)motorADelta);
    deltaSteps_[1] = abs32((int32_t)motorBDelta);
    totalSteps_ = (uint32_t)max(absLong(motorADelta), absLong(motorBDelta));

    if (totalSteps_ == 0) {
      finishBlock();
      return;
    }

    dirSign_[0] = (motorADelta >= 0) ? 1 : -1;
    dirSign_[1] = (motorBDelta >= 0) ? 1 : -1;
    error_[0] = (int32_t)(totalSteps_ / 2);
    error_[1] = (int32_t)(totalSteps_ / 2);
    doneSteps_ = 0;
    lastRateStep_ = 0;

    nominal2_ = b.nominal * b.nominal;
    v2_ = b.entry * b.entry + 2.0f * b.accel;
    allowed2_ = b.exit * b.exit + 2.0f * b.accel * (float)totalSteps_;
    if (v2_ > nominal2_) v2_ = nominal2_;
    if (v2_ > allowed2_) v2_ = allowed2_;
    if (allowed2_ < 0.0f) allowed2_ = 0.0f;

    enableDrivers(true);
    setDirectionPins(motorADelta, motorBDelta);
    delayMicroseconds(5);  // Direction setup time before the first step.

    rate_ = sqrtf(v2_ > 1.0f ? v2_ : 1.0f);
    phaseAccumulator_ = 0;
    motionDone_ = false;
    stepperRunning_ = true;
    setStepRate(rate_);
    startStepperTimer();
    lastStepMs_ = millis();
  } else if (b.type == BLOCK_PEN) {
    pen.set(b.penDown != 0);
  } else if (b.type == BLOCK_DWELL) {
    dwellUntil_ = millis() + (unsigned long)b.dwellMs;
  }
}

// Finish the active block after the ISR has completed all step pulses.
void Planner::finishBlock() {
  stopStepperTimer();
  stepperRunning_ = false;
  stepRateIncrement_ = 0;

  Block &b = at(0);
  if (b.type == BLOCK_MOTION) {
    execStepPos_[0] = b.target[0];
    execStepPos_[1] = b.target[1];

    float logicalXSteps, logicalYSteps;
    motorsToLogical(b.target[0], b.target[1], logicalXSteps, logicalYSteps);
    if (settings.stepsPerMM[0] > 0.0f) execMM_[0] = logicalXSteps / settings.stepsPerMM[0];
    if (settings.stepsPerMM[1] > 0.0f) execMM_[1] = logicalYSteps / settings.stepsPerMM[1];
    lastStepMs_ = millis();
  }

  head_ = (uint8_t)((head_ + 1) % MAX_PLANNER_BLOCKS);
  count_--;
  active_ = false;
  rate_ = 0.0f;
  v2_ = nominal2_ = allowed2_ = 0.0f;
  doneSteps_ = totalSteps_ = 0;
  lastRateStep_ = 0;
  motionDone_ = false;

  if (count_ == 0) {
    haveLastUnit_ = false;
    state_ = holdRequested_ ? STATE_HOLD : STATE_IDLE;
    lastStepMs_ = millis();
  }
}

// Update the acceleration profile and the Timer2 step rate.
void Planner::serviceMotion() {
  uint32_t completedSteps;
  bool finished;
  ATOMIC_BLOCK(ATOMIC_RESTORESTATE) {
    completedSteps = doneSteps_;
    finished = motionDone_;
  }

  if (finished || completedSteps >= totalSteps_) {
    finishBlock();
    return;
  }

  float acceleration = at(0).accel;
  float deltaV2 = 2.0f * acceleration;

  // Catch up if more than one timer-generated step happened between loop calls.
  uint32_t previousRateStep = lastRateStep_;
  while (lastRateStep_ < completedSteps) {
    if (holdRequested_) {
      // Reduce speed during Feed Hold.
      v2_ -= deltaV2;
      if (v2_ < 0.0f) v2_ = 0.0f;
    } else {
      // Accelerate, but never exceed the block's maximum speed.
      v2_ += deltaV2;
      if (v2_ > nominal2_) v2_ = nominal2_;
    }

    allowed2_ -= deltaV2;
    if (allowed2_ < 0.0f) allowed2_ = 0.0f;
    lastRateStep_++;
  }

  if (holdRequested_ && v2_ < 1.0f) {
    // Stop the timer completely while held; do not leave a 25 kHz idle ISR.
    rate_ = 0.0f;
    setStepRate(0.0f);
    stepperRunning_ = false;
    stopStepperTimer();
    state_ = STATE_HOLD;
    return;
  }

  float target2 = v2_;
  if (target2 > nominal2_) target2 = nominal2_;
  if (target2 > allowed2_) target2 = allowed2_;
  if (target2 < 1.0f) target2 = 1.0f;

  rate_ = sqrtf(target2);
  setStepRate(rate_);
  if (completedSteps != previousRateStep) lastStepMs_ = millis();
}

// Return whether an enabled X or Y limit input is active.
bool Planner::limitTriggered() const {
#if USE_LIMIT_SWITCHES
  bool xActive = (digitalRead(PIN_X_LIMIT) == LOW);
  bool yActive = (digitalRead(PIN_Y_LIMIT) == LOW);
  if (settings.limitInvert) {
    xActive = !xActive;
    yActive = !yActive;
  }
  return xActive || yActive;
#else
  return false;
#endif
}

// Service pen actions, dwell blocks, and stepper motion from the main loop.
void Planner::service() {
  pen.update();

  if (state_ == STATE_ALARM) return;

#if USE_LIMIT_SWITCHES
  if (settings.hardLimits && limitTriggered()) {
    abort();
    state_ = STATE_ALARM;
    pen.set(false);
    Serial.println(F("ALARM:1"));
    return;
  }
#endif

  if (!active_ && count_ > 0 && !holdRequested_) {
    /*
     * A pen move started outside the queue (soft-reset raise,
     * settings configure) must finish before XY motion starts, or
     * the pen would drag across the paper.  Queued pen blocks are
     * unaffected: they only finish once the pen has settled, and a
     * pen/dwell block may start while the pen is busy.
     */
    if (!(at(0).type == BLOCK_MOTION && pen.busy())) {
      startBlock();
    }
  }

  if (!active_) {
    if (holdRequested_) {
      state_ = STATE_HOLD;
    } else if (state_ != STATE_HOLD) {
      state_ = STATE_IDLE;
    }

    if (settings.stepIdleMs != 255 && enabled_ &&
        (millis() - lastStepMs_) > settings.stepIdleMs) {
      enableDrivers(false);
    }
    return;
  }

  if (activeType_ == BLOCK_MOTION) {
    serviceMotion();
  } else if (activeType_ == BLOCK_PEN) {
    if (!pen.busy()) finishBlock();
  } else if (activeType_ == BLOCK_DWELL) {
    if ((long)(millis() - dwellUntil_) >= 0) finishBlock();
  }
}

// Wait until the queue has room while continuing to service motion.
bool Planner::waitForSpace(uint8_t needed) {
  if (needed > MAX_PLANNER_BLOCKS) needed = MAX_PLANNER_BLOCKS;
  while (count_ > (uint8_t)(MAX_PLANNER_BLOCKS - needed)) {
    pollRealtime();
    if (softResetRequested) return false;
    service();
  }
  return true;
}

// Request a controlled feed hold.
void Planner::feedHold() {
  if (state_ == STATE_ALARM) return;
  // holdRequested_ is the source of truth, not state_: while a motion
  // block is still decelerating the state remains RUN (reported as
  // Hold:1), and a '~' arriving in that window must still resume.
  holdRequested_ = true;
  if (!active_) state_ = STATE_HOLD;
}

// Resume motion from a feed hold.
void Planner::resume() {
  // Keyed on holdRequested_, so '~' sent while the machine is still
  // decelerating into the hold (state not yet HOLD) is honoured
  // instead of being silently dropped.
  if (!holdRequested_) return;
  holdRequested_ = false;
  if (state_ == STATE_HOLD) {
    state_ = (count_ > 0) ? STATE_RUN : STATE_IDLE;
  }

  if (!active_ || activeType_ != BLOCK_MOTION) return;

  uint32_t completedSteps;
  uint32_t totalSteps;
  bool finished;

  // Read ISR-updated counters together so 32-bit values cannot be torn.
  ATOMIC_BLOCK(ATOMIC_RESTORESTATE) {
    completedSteps = doneSteps_;
    totalSteps = totalSteps_;
    finished = motionDone_;
  }

  // The move may have completed just as Feed Hold was requested.
  // Let serviceMotion() finish the block instead of restarting the timer.
  if (finished || completedSteps >= totalSteps) return;

  if (stepperRunning_) {
    /*
     * Still decelerating (or cruising) under the timer: simply
     * clearing holdRequested_ above lets serviceMotion() accelerate
     * again from the current speed.  Resync its step accounting so
     * steps taken during the hold are not re-applied as acceleration,
     * and re-derive the exit envelope for the remaining distance.
     */
    lastRateStep_ = completedSteps;
    float acceleration = at(0).accel;
    uint32_t remaining = totalSteps - completedSteps;
    allowed2_ = at(0).exit * at(0).exit +
                2.0f * acceleration * (float)remaining;
    return;
  }

  // Fully stopped in hold: restart with a fresh acceleration ramp.
  lastRateStep_ = completedSteps;
  float acceleration = at(0).accel;
  v2_ = 2.0f * acceleration;

  uint32_t remaining = totalSteps - completedSteps;
  allowed2_ = at(0).exit * at(0).exit +
              2.0f * acceleration * (float)remaining;

  // Start at a safe ramp speed, limited by both nominal and exit speeds.
  float target2 = v2_;
  if (target2 > nominal2_) target2 = nominal2_;
  if (target2 > allowed2_) target2 = allowed2_;
  if (target2 < 1.0f) target2 = 1.0f;

  rate_ = sqrtf(target2);
  phaseAccumulator_ = 0;
  setStepRate(rate_);
  stepperRunning_ = true;
  startStepperTimer();
}
