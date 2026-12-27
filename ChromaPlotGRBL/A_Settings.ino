// Machine settings and EEPROM storage. Change defaults only after measuring the machine.



Settings settings;

// enum SettingType : uint8_t {
//   ST_U8 = 0,
//   ST_U16,
//   ST_F32
// };

// typedef struct SettingMap {
//   uint16_t number;
//   uint16_t offset;
//   uint8_t type;
// } SettingMap;

#define OFF(field) ((uint16_t)offsetof(Settings, field))
#define OFF_ARRAY(field, index) ((uint16_t)(offsetof(Settings, field) + sizeof(float) * (index)))

// One PROGMEM table drives $ lookup, range validation (both on $
// writes and on EEPROM load), and the $$ dump, so the three can
// never disagree about which settings exist or what values are legal.
// (Keeping it in flash also frees ~300 bytes of RAM.)
static const SettingMap SETTING_MAP[] PROGMEM = {
  {0,   OFF(stepPulseUs),         ST_U8,  1,      MAX_STEP_PULSE_US},
  {1,   OFF(stepIdleMs),          ST_U8,  0,      255},
  {2,   OFF(stepInvertMask),      ST_U8,  0,      3},
  {3,   OFF(dirInvertMask),       ST_U8,  0,      3},
  {4,   OFF(enableInvert),        ST_U8,  0,      1},
  {11,  OFF(junctionDev),         ST_F32, 0.001f, 1.0f},
  {12,  OFF(arcTolerance),        ST_F32, 0.001f, 1.0f},
  {13,  OFF(reportInches),        ST_U8,  0,      1},
  {20,  OFF(softLimits),          ST_U8,  0,      1},
  // Caps on steps/rate/accel/travel keep every combination the
  // planner can be given inside 32-bit step arithmetic (the planner
  // additionally bounds |coordinate * stepsPerMM|).  2000 steps/mm
  // already covers a 200-step motor at 16x microstepping on a
  // 2 mm-pitch drive.
  {100, OFF_ARRAY(stepsPerMM, 0), ST_F32, 1.0f,   2000.0f},
  {101, OFF_ARRAY(stepsPerMM, 1), ST_F32, 1.0f,   2000.0f},
  {110, OFF_ARRAY(maxRate, 0),    ST_F32, 1.0f,   20000.0f},
  {111, OFF_ARRAY(maxRate, 1),    ST_F32, 1.0f,   20000.0f},
  {120, OFF_ARRAY(accel, 0),      ST_F32, 1.0f,   20000.0f},
  {121, OFF_ARRAY(accel, 1),      ST_F32, 1.0f,   20000.0f},
  {130, OFF_ARRAY(maxTravel, 0),  ST_F32, 0.0f,   10000.0f},
  {131, OFF_ARRAY(maxTravel, 1),  ST_F32, 0.0f,   10000.0f},
  {140, OFF(penUpAngle),          ST_F32, 0.0f,   180.0f},
  {141, OFF(penDownAngle),        ST_F32, 0.0f,   180.0f},
  {142, OFF(penSettleMs),         ST_U16, 20,     5000},
  {143, OFF(detachOnUp),          ST_U8,  0,      1},
  {144, OFF(zPenEnable),          ST_U8,  0,      1},
  {145, OFF(zUp),                 ST_F32, -100.0f, 100.0f},
  {146, OFF(zDown),               ST_F32, -100.0f, 100.0f}
};
#define SETTING_COUNT (sizeof(SETTING_MAP) / sizeof(SETTING_MAP[0]))


// Check whether a setting value is an exact integer.
static bool isWholeNumber(float v) {
  return isfinite(v) && v >= -32768.0f && v <= 32767.0f && v == (float)(long)v;
}

// Load the default machine, motion, and pen settings.
void settingsDefaults() {
  memset(&settings, 0, sizeof(settings));
  settings.magic = SETTINGS_MAGIC;
  settings.version = SETTINGS_VERSION;

  settings.stepPulseUs = 3;
  settings.stepIdleMs = 25;          // disable drivers 25 ms after motion stops
  settings.stepInvertMask = 0;
  settings.dirInvertMask = 0;
  settings.enableInvert = 1;          // CNC Shield V3 enable is active low
  settings.junctionDev = 0.010f;
  settings.arcTolerance = 0.002f;
  settings.reportInches = 0;
  settings.softLimits = 0;

  /*
   * Motion defaults match the desktop config profile (steps/mm 5,
   * max rate 250 mm/min, acceleration 5 mm/s^2) so that running this
   * firmware from another G-code sender, or after $RST=$, does not
   * suddenly move ~16x farther / far more violently than the profile
   * the machine was calibrated with.
   *
   * NOTE: changing these defaults does not rewrite settings already
   * stored in EEPROM.  A board flashed over an older build keeps its
   * stored values until the host reapplies the profile, the user
   * sends $RST=$, or EEPROM is erased.
   */
  for (uint8_t i = 0; i < 2; ++i) {
    settings.stepsPerMM[i] = 5.0f;
    settings.maxRate[i] = 250.0f;
    settings.accel[i] = 5.0f;
    settings.maxTravel[i] = 200.0f;
  }

  // 1/3 travel range: 10-degree delta (was 90 degrees in old defaults)
  settings.penUpAngle = 80.0f;
  settings.penDownAngle = 40.0f;
  settings.penSettleMs = 500;
  // Keep sending the servo signal while raised. Some pen mechanisms fall
  // when the servo stops receiving pulses, even though its supply is on.
  settings.detachOnUp = 0;
  settings.zPenEnable = 1;
  settings.zUp = 1.0f;
  settings.zDown = 0.0f;
}

/*
 * EEPROM integrity: a small record stored immediately after the
 * Settings struct holds a CRC-16 of the struct bytes.  settingsSave()
 * writes the struct first and the CRC record second, so a power loss
 * mid-save leaves a CRC mismatch and the next boot falls back to the
 * (gentle) defaults instead of trusting half-written values.
 *
 * Boards written by older firmware have no CRC record.  Their stored
 * settings are accepted once -- after the full range/NaN validation
 * in settingsValid() -- and a CRC record is written for them
 * (migration).  Corruption that predates the CRC and still passes
 * range validation therefore cannot be detected on that first boot;
 * $RST=$ or reapplying the profile removes any doubt.
 */
#define EEPROM_CRC_ADDR (EEPROM_SETTINGS_ADDR + (int)sizeof(Settings))
#define SETTINGS_CRC_MAGIC 0x434Bu  // 'CK'

struct SettingsCrcRecord {
  uint16_t magic;
  uint16_t crc;
};

static uint16_t settingsCrc() {
  const uint8_t *bytes = (const uint8_t *)&settings;
  uint16_t crc = 0xFFFFu;
  for (size_t i = 0; i < sizeof(Settings); ++i) {
    crc ^= (uint16_t)bytes[i] << 8;
    for (uint8_t bit = 0; bit < 8; ++bit) {
      crc = (crc & 0x8000u) ? (uint16_t)((crc << 1) ^ 0x1021u)
                            : (uint16_t)(crc << 1);
    }
  }
  return crc;
}

// Full range/NaN/cross-setting validation of the in-RAM settings.
// Uses the same table ranges settingsSet() enforces, so anything
// that could not have been written through $ commands is treated
// as corruption.
static bool settingsValid() {
  if (settings.magic != SETTINGS_MAGIC ||
      settings.version != SETTINGS_VERSION) return false;

  for (uint8_t i = 0; i < SETTING_COUNT; ++i) {
    SettingMap m;
    memcpy_P(&m, &SETTING_MAP[i], sizeof(m));
    float v = settingsGet(m.number);
    if (!isfinite(v) || v < m.lo || v > m.hi) return false;
  }
  // CoreXY geometry requires one shared steps-per-mm value.
  if (settings.stepsPerMM[0] != settings.stepsPerMM[1]) return false;
  if (fabsf(settings.penUpAngle - settings.penDownAngle) < 1.0f) return false;
  if (!(settings.zDown < settings.zUp - 0.001f)) return false;
  return true;
}

// Load valid settings from EEPROM or write defaults.
void settingsInit() {
  EEPROM.get(EEPROM_SETTINGS_ADDR, settings);

  SettingsCrcRecord record;
  EEPROM.get(EEPROM_CRC_ADDR, record);
  bool haveCrc = (record.magic == SETTINGS_CRC_MAGIC);

  if (!settingsValid() || (haveCrc && record.crc != settingsCrc())) {
    settingsDefaults();
    settingsSave();
  } else if (!haveCrc) {
    // Legacy EEPROM without a CRC record: values passed validation,
    // so keep them and write the CRC record for future boots.
    settingsSave();
  }
}

// Store the current settings in EEPROM.
void settingsSave() {
  settings.magic = SETTINGS_MAGIC;
  settings.version = SETTINGS_VERSION;
  EEPROM.put(EEPROM_SETTINGS_ADDR, settings);
  SettingsCrcRecord record;
  record.magic = SETTINGS_CRC_MAGIC;
  record.crc = settingsCrc();
  EEPROM.put(EEPROM_CRC_ADDR, record);
}

// Find the table entry for a GRBL setting number (copied to RAM).
static bool findSetting(int number, SettingMap &out) {
  for (uint8_t i = 0; i < SETTING_COUNT; ++i) {
    if ((int)pgm_read_word(&SETTING_MAP[i].number) == number) {
      memcpy_P(&out, &SETTING_MAP[i], sizeof(out));
      return true;
    }
  }
  return false;
}

// Check whether a setting number is supported.
bool settingsExists(int number) {
  SettingMap m;
  return findSetting(number, m);
}

// Check whether a setting is stored as a floating-point value.
bool settingsIsFloat(int number) {
  SettingMap m;
  return findSetting(number, m) && m.type == ST_F32;
}

// Return the current value of a setting.
float settingsGet(int number) {
  SettingMap m;
  if (!findSetting(number, m)) return 0.0f;
  const uint8_t *ptr = (const uint8_t *)&settings + m.offset;
  if (m.type == ST_U8) return (float)ptr[0];
  if (m.type == ST_U16) return (float)((uint16_t)ptr[0] | ((uint16_t)ptr[1] << 8));
  return *(const float *)ptr;
}

// Validate and apply one setting value.
bool settingsSet(int number, float value) {
  SettingMap m;
  if (!isfinite(value) || !findSetting(number, m)) return false;
  if (value < m.lo || value > m.hi) return false;
  if (m.type != ST_F32 && !isWholeNumber(value)) return false;

  // Cross-setting rules the table cannot express.  Rejecting here
  // means an interrupted host update can never leave the pen angles
  // (nearly) equal or the Z ordering inverted; to swap a pair, move
  // one value via an intermediate step.
  if (number == 140 && fabsf(value - settings.penDownAngle) < 1.0f) return false;
  if (number == 141 && fabsf(value - settings.penUpAngle) < 1.0f) return false;
  if (number == 145 && !(value > settings.zDown + 0.001f)) return false;
  if (number == 146 && !(value < settings.zUp - 0.001f)) return false;

  uint8_t *ptr = (uint8_t *)&settings + m.offset;
  if (m.type == ST_U8) ptr[0] = (uint8_t)value;
  else if (m.type == ST_U16) *(uint16_t *)ptr = (uint16_t)value;
  else *(float *)ptr = value;

  // $100/$101 are a single CoreXY value: writing either sets both.
  // (Rejecting a write that differs from the other axis would make
  // the value impossible to change at all, since the host writes
  // the pair one at a time; the last write wins for both axes.)
  if (number == 100 || number == 101)
    settings.stepsPerMM[0] = settings.stepsPerMM[1] = value;

  settingsSave();
  return true;
}

// Print one setting as "$n=value" (no trailing newline).
static void printSetting(const SettingMap &m) {
  Serial.print('$');
  Serial.print(m.number);
  Serial.print('=');
  if (m.type == ST_F32) printFixed(settingsGet(m.number), 3);
  else Serial.print((long)settingsGet(m.number));
}

// Print all supported settings in GRBL format.
void settingsDump() {
  for (uint8_t i = 0; i < SETTING_COUNT; ++i) {
    // $$ may be requested during motion.  Service the planner between
    // lines so step-rate updates and block transitions are not
    // starved for the whole dump (~24 lines); realtime characters
    // are still handled by the caller right after the dump.
    planner.service();
    SettingMap m;
    memcpy_P(&m, &SETTING_MAP[i], sizeof(m));
    printSetting(m);
    Serial.println();
  }
}

// Print a single setting by number; false when unsupported.
bool settingsPrintOne(int number) {
  SettingMap m;
  if (!findSetting(number, m)) return false;
  printSetting(m);
  Serial.println();
  return true;
}

// Compact float output used by the GRBL status reports.

// Print a floating-point value with a fixed number of decimal places.
void printFixed(float value, uint8_t digits) {
  if (digits > 4) digits = 4;

  uint32_t p10 = 1;
  for (uint8_t i = 0; i < digits; ++i) p10 *= 10;

  // Never print nan/inf into a report the host parses as numbers.
  if (!isfinite(value)) value = 0.0f;

  bool negative = (value < 0.0f);
  if (negative) value = -value;

  // Clamp so value * p10 cannot overflow the 32-bit scaled integer.
  float maxValue = 4000000000.0f / (float)p10;
  if (value > maxValue) value = maxValue;

  uint32_t scaled = (uint32_t)(value * (float)p10 + 0.5f);
  // A tiny negative that rounds to zero prints as 0.000, not -0.000.
  if (negative && scaled != 0) Serial.print('-');
  uint32_t whole = scaled / p10;
  uint32_t frac = scaled - whole * p10;

  Serial.print(whole);

  if (digits > 0) {
    Serial.print('.');
    uint32_t div = p10 / 10;
    while (div > 1 && frac < div) {
      Serial.print('0');
      div /= 10;
    }
    Serial.print(frac);
  }
}
