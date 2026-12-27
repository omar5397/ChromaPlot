// USB serial input and real-time pause, resume, status, and reset commands.



volatile bool softResetRequested = false;

static char rxRing[RX_RING_SIZE];
static uint8_t rxHead = 0;
static uint8_t rxTail = 0;
static uint8_t rxCount = 0;
static uint16_t rxWarnings = 0;
static bool rxFullWarned = false;

static char lineBuf[LINE_BUFFER_SIZE];
static uint8_t lineLen = 0;
static bool lineOverflow = false;

/*
 * Comment tracking for realtime-character extraction.  '?'/'!'/'~'
 * inside a ';' comment (to end of line) or a '(...)' comment are
 * comment text, not commands -- a comment containing '!' must not
 * pause the machine.  Ctrl-X stays realtime even inside a comment.
 * The state follows the byte stream as it is read from the UART and
 * resets at every newline, matching the line parser.
 */
enum CommentState : uint8_t {
  COMMENT_NONE = 0,
  COMMENT_SEMICOLON,
  COMMENT_PAREN
};
static CommentState commentState = COMMENT_NONE;

// Add one character to the serial receive ring buffer.
static void rxPush(char c) {
  if (rxCount >= RX_RING_SIZE) return;
  rxRing[rxHead] = c;
  rxHead = (uint8_t)((rxHead + 1) % RX_RING_SIZE);
  rxCount++;
}

// Remove and return the next character from the receive ring buffer.
static char rxPop() {
  char c = rxRing[rxTail];
  rxTail = (uint8_t)((rxTail + 1) % RX_RING_SIZE);
  rxCount--;
  return c;
}

// Handle immediate status, pause, resume, and reset characters.
static void handleRealtime(int c) {
  switch (c) {
    case '?':
      gcode.reportStatus();
      break;
    case '!':
      planner.feedHold();
      break;
    case '~':
      planner.resume();
      break;
    case 0x18:  // Ctrl-X soft reset
      softResetRequested = true;
      break;
    default:
      break;
  }
}

// Read available serial bytes and separate realtime controls from G-code.
static void pumpSerial() {
  while (Serial.available() && rxCount < RX_RING_SIZE) {
    int c = Serial.read();

    if (c == 0x18) {  // Ctrl-X: always realtime, even in a comment.
      handleRealtime(c);
      break;
    }
    if (commentState == COMMENT_NONE &&
        (c == '?' || c == '!' || c == '~')) {
      handleRealtime(c);
      continue;
    }

    rxPush((char)c);

    if (c == '\n') {
      commentState = COMMENT_NONE;
    } else if (commentState == COMMENT_NONE) {
      if (c == ';') commentState = COMMENT_SEMICOLON;
      else if (c == '(') commentState = COMMENT_PAREN;
    } else if (commentState == COMMENT_PAREN && c == ')') {
      commentState = COMMENT_NONE;
    }
  }

  if (rxCount < RX_RING_SIZE / 2) rxFullWarned = false;

  /*
   * No flow control exists on this link.  If the ring is full and
   * bytes are still waiting in the UART, the host is streaming faster
   * than the ok protocol allows and further bytes may be dropped by
   * the UART hardware without any way to detect the loss.  Warn once
   * per episode instead of losing data silently; the warning count
   * is also reported by $I.
   */
  if (rxCount >= RX_RING_SIZE && Serial.available() > 0 && !rxFullWarned) {
    rxFullWarned = true;
    if (rxWarnings < 0xFFFFu) rxWarnings++;
    Serial.println(F("[MSG:RX buffer full; wait for ok, input may be lost]"));
  }
}

// Start USB serial and reset all receive-buffer state.
void serialBegin() {
  Serial.begin(115200);
  rxHead = rxTail = rxCount = 0;
  rxWarnings = 0;
  rxFullWarned = false;
  lineLen = 0;
  lineOverflow = false;
  commentState = COMMENT_NONE;
  softResetRequested = false;
}

// Clear buffered serial input and reset the line parser.
void serialClear() {
  rxHead = rxTail = rxCount = 0;
  rxFullWarned = false;
  lineLen = 0;
  lineOverflow = false;
  commentState = COMMENT_NONE;
  while (Serial.available()) Serial.read();
}

// Discard input queued before now, keep bytes still in the UART.
void serialDiscardQueued() {
  // Bytes already moved into the ring / partial line predate the
  // reset and are dropped.  Bytes still in the UART were sent after
  // the Ctrl-X that pumpSerial() stopped at (it breaks on Ctrl-X),
  // so they belong to the post-reset session and must be kept --
  // e.g. the M5 the host sends ~200 ms after Ctrl-X.
  rxHead = rxTail = rxCount = 0;
  rxFullWarned = false;
  lineLen = 0;
  lineOverflow = false;
  commentState = COMMENT_NONE;
}

// Poll the USB serial input for realtime commands.
void pollRealtime() {
  pumpSerial();
}

// Number of RX-ring-full episodes since boot.
uint16_t serialRxWarnings() {
  return rxWarnings;
}

// Return one complete input line and report buffer overflow.
bool serialProcessLine(char *out, uint8_t maxLen, bool &overflow) {
  overflow = false;
  if (maxLen == 0) return false;

  while (rxCount > 0) {
    char c = rxPop();

    if (c == '\n') {
      lineBuf[lineLen] = '\0';
      strncpy(out, lineBuf, (size_t)maxLen);
      out[maxLen - 1] = '\0';
      overflow = lineOverflow;
      lineLen = 0;
      lineOverflow = false;
      return true;
    }

    if (c == '\r') continue;
    if (lineOverflow) continue;

    /*
     * Printable ASCII plus Tab (the parser treats Tab as whitespace)
     * is accepted, up to 127 characters per line.  Anything else --
     * control characters, bytes above 126, or an over-long line --
     * marks the whole line bad: it is discarded and answered with
     * error:1 at the newline rather than being partially executed.
     */
    if (((uint8_t)c < 32 && c != '\t') || (uint8_t)c > 126 ||
        lineLen >= LINE_BUFFER_SIZE - 1) {
      lineOverflow = true;
    } else {
      lineBuf[lineLen++] = c;
    }
  }

  return false;
}
