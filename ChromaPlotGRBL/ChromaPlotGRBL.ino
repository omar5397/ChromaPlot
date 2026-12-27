
#include "src/StudentFirmware.h"

// -----------------------------------------------------------------------------
// Main Arduino program
// -----------------------------------------------------------------------------

static void banner() {
  Serial.println();
  Serial.println(F("Grbl 1.1h [ChromaPlot Student Edition] ['$' for help]"));
  Serial.print(F("[MSG:"));
  Serial.print(F(CHROMAPLOT_FW_NAME));
  Serial.print(' ');
  Serial.print(F(CHROMAPLOT_FW_VERSION));
  Serial.println(']');
}

// Wait for the pen servo to settle, pumping serial input meanwhile so
// bytes the host sends during the wait are queued (and realtime
// characters honoured) instead of sitting in the UART to be dropped
// or blindly cleared afterwards.
static void waitForPen() {
  unsigned long start = millis();
  while (pen.busy() && (millis() - start) < 1500UL) {
    pollRealtime();
    pen.update();
    delay(1);
  }
}

static void performSoftReset() {
  /*
   * A second Ctrl-X can arrive while waiting for the pen; loop so it
   * also discards anything queued between the two resets, and only
   * print the banner once the input stream is settled.
   *
   * Input queued before the Ctrl-X is discarded, but bytes still in
   * the UART were sent after it and are preserved -- in particular
   * the M5 the host sends ~200 ms after Ctrl-X, which the previous
   * blind serialClear() after the pen wait used to swallow.
   */
  do {
    softResetRequested = false;
    planner.abort();
    // Keep the current position because this machine has no homing switches.
    gcode.reset(false);
    serialDiscardQueued();
    pen.set(false);
    waitForPen();
  } while (softResetRequested);
  banner();
}

void setup() {
  serialBegin();
  settingsInit();
  planner.begin();
  pen.begin();
  gcode.begin();
  waitForPen();
  delay(10);
  banner();
}

void loop() {
  pollRealtime();
  if (softResetRequested) {
    performSoftReset();
    return;
  }

  planner.service();

  char line[LINE_BUFFER_SIZE];
  bool overflow = false;
  if (serialProcessLine(line, sizeof(line), overflow)) {
    if (overflow) {
      Serial.println(F("error:1"));
    } else {
      ExecResult result = gcode.executeLine(line);
      if (result == EXEC_RESET) {
        performSoftReset();
        return;
      }
    }
  }
}
