// Servo pen control: M5 raises the pen and M3 lowers it.
//
// The pulse train is generated here on Timer1 instead of with the
// Servo library: the library plus the digitalWrite()/pinMode()
// pin-mapping tables it pulls in cost roughly a kilobyte of flash,
// which pushed this sketch past the Uno's 32 KB limit.  Timing
// matches Servo's defaults exactly -- 50 Hz refresh, 544 us pulse
// at 0 degrees to 2400 us at 180 degrees -- for the single pen
// servo on D11.  Timer2 remains the stepper engine, Timer0 keeps
// millis().  Detaching stops the pulses and drives the pin low,
// as Servo::detach() plus the explicit pinWrite(LOW) did before.

static volatile uint16_t servoPulseTicks = 3000;  // 1500 us
static volatile bool servoHighPhase = false;
#define SERVO_REFRESH_TICKS 40000u  // 20000 us at 0.5 us/tick

ISR(TIMER1_COMPA_vect) {
  if (servoHighPhase) {
    PORTB &= (uint8_t)~_BV(PB3);  // D11 low: end of pulse.
    OCR1A = (uint16_t)(SERVO_REFRESH_TICKS - servoPulseTicks);
    servoHighPhase = false;
  } else {
    PORTB |= _BV(PB3);            // D11 high: start of pulse.
    OCR1A = servoPulseTicks;
    servoHighPhase = true;
  }
}

// Set the pulse width for an angle in whole degrees (0..180),
// starting the timer first when attaching.
static void servoWriteAngle(int angle, bool attach) {
  if (angle < 0) angle = 0;
  if (angle > 180) angle = 180;
  // Servo::write() maps 0..180 to 544..2400 us; ticks are 0.5 us.
  uint16_t ticks = (uint16_t)((544L + (long)angle * (2400L - 544L) / 180L) * 2L);
  ATOMIC_BLOCK(ATOMIC_RESTORESTATE) {
    servoPulseTicks = ticks;
    if (attach) {
      pinOutput<PIN_SERVO>();
      servoHighPhase = false;
      TCCR1A = 0;
      TCNT1 = 0;
      OCR1A = 2;  // First pulse starts almost immediately.
      TIFR1 = _BV(OCF1A);
      TIMSK1 = _BV(OCIE1A);
      TCCR1B = _BV(WGM12) | _BV(CS11);  // CTC, prescaler 8.
    }
  }
}

static void servoDetach() {
  ATOMIC_BLOCK(ATOMIC_RESTORESTATE) {
    TIMSK1 &= (uint8_t)~_BV(OCIE1A);
    TCCR1B = 0;
  }
  pinWrite<PIN_SERVO>(LOW);
}


Pen pen;

// Initialize the servo output and move the pen to its UP position.
void Pen::begin() {
  // Drive the signal line low before it becomes an output so the
  // servo never sees a spurious pulse at boot.
  pinWrite<PIN_SERVO>(LOW);
  pinOutput<PIN_SERVO>();
  attached_ = false;
  busy_ = false;
  down_ = false;
  detachPending_ = false;
  // Force the first command: without this sentinel, moveTo() would think
  // the servo is already at the target and would never attach at boot.
  angle_ = -1.0f;
  moveTo(settings.penUpAngle);
}

// Reapply the configured servo angle after settings change.
void Pen::configure() {
  // Re-attach if a previous configuration detached the servo while raised.
  // If $143 (detach on up) was just enabled while the pen is already up
  // at the right angle, moveTo() still schedules the detach.
  moveTo(down_ ? settings.penDownAngle : settings.penUpAngle);
}

// Request the pen DOWN or UP position.
void Pen::set(bool down) {
  down_ = down;
  moveTo(down ? settings.penDownAngle : settings.penUpAngle);
}

// Move the servo to a specific angle within its safe range.
void Pen::setAngle(float angle) {
  if (!isfinite(angle)) return;
  if (angle < 0.0f) angle = 0.0f;
  if (angle > 180.0f) angle = 180.0f;
  moveTo(angle);
}

// Attach the servo and start a timed movement to the requested angle.
void Pen::moveTo(float angle) {
  if (!isfinite(angle)) return;
  if (angle < 0.0f) angle = 0.0f;
  if (angle > 180.0f) angle = 180.0f;

  bool atTarget = attached_ && fabsf(angle - angle_) < 0.01f;
  // Only relax the servo when the target is the pen-up position.
  bool wantDetach = settings.detachOnUp &&
                    fabsf(angle - settings.penUpAngle) < 0.01f;

  if (atTarget && busy_) {
    // Already travelling to this angle (e.g. M5 repeated during a
    // soft-reset pen raise): do not restart the settle timer, just
    // refresh whether to detach when it finishes.
    detachPending_ = wantDetach;
    return;
  }

  if (atTarget && !busy_) {
    if (!wantDetach) return;  // Already holding this position.
    // Holding pen-up but detach was enabled after the move finished:
    // run a short settle so update() performs the detach.
    detachPending_ = true;
    settleAt_ = millis() + 20UL;
    busy_ = true;
    return;
  }

  bool first = !attached_;

  /*
   * Settle time scales with how far the servo actually has to travel:
   * $142 is the time for the full configured up<->down travel, a
   * partial move (small settings change, setAngle) waits
   * proportionally less, and a move larger than the configured
   * travel waits proportionally more (capped at 2x).  A minimum of
   * 100 ms (or $142 itself when smaller) always applies so the pen
   * mechanism has time to stop bouncing.  When the previous angle is
   * unknown (boot sentinel / detached), assume the full travel.
   */
  float travel = fabsf(settings.penUpAngle - settings.penDownAngle);
  float delta = (first || angle_ < 0.0f) ? travel
                                         : fabsf(angle - angle_);
  float ratio = (travel > 0.01f) ? delta / travel : 1.0f;
  if (ratio > 2.0f) ratio = 2.0f;
  unsigned long settle = (unsigned long)((float)settings.penSettleMs * ratio);
  unsigned long minSettle = settings.penSettleMs < 100 ? settings.penSettleMs : 100;
  if (settle < minSettle) settle = minSettle;

  servoWriteAngle((int)(angle + 0.5f), first);
  if (first) {
    attached_ = true;
    settle += 50UL;  // First pulses after attach.
  }
  angle_ = angle;
  settleAt_ = millis() + settle;
  busy_ = true;
  detachPending_ = wantDetach;
}

// Finish servo settling and detach it when the settings allow.
void Pen::update() {
  if (!busy_) return;
  if ((long)(millis() - settleAt_) < 0) return;

  busy_ = false;
  if (detachPending_) {
    servoDetach();
    attached_ = false;
    detachPending_ = false;
  }
}
