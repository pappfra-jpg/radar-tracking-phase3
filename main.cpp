// main.cpp - PONTE SERIALE: Waveshare A121 (firmware i2c_distance_detector) <-> ESP32 <-> PC (Python)
//
// Collegamenti (connettore a 10 pin della Waveshare):
//   pin 5 SCL -> GPIO22    pin 6 SDA -> GPIO21    pin 3 WAKE_UP <- GPIO26 (uscita)
//   pin 4 MCU_INT -> GPIO27 (ingresso)            pin 9 GND     pin 10 5V <- 5V dell'ESP32

#include <Arduino.h>
#include <Wire.h>
#include "esp_timer.h"

#ifndef PIN_SDA
#define PIN_SDA 21
#endif
#ifndef PIN_SCL
#define PIN_SCL 22
#endif
#ifndef PIN_WAKE
#define PIN_WAKE 26
#endif
#ifndef PIN_INT
#define PIN_INT 27
#endif
#ifndef I2C_ADDR
#define I2C_ADDR 0x52
#endif
#ifndef RANGE_START_MM
#define RANGE_START_MM 200
#endif
#ifndef RANGE_END_MM
#define RANGE_END_MM 1500
#endif

// Baudrate seriale verso il PC (deve coincidere con lo script Python)
#ifndef SERIAL_BAUD
#define SERIAL_BAUD 115200
#endif

// ---------------------------------------------------------------- registri e comandi
static const uint16_t REG_VERSION        = 0x0000;
static const uint16_t REG_PROTO_STATUS   = 0x0001;
static const uint16_t REG_MEAS_COUNTER   = 0x0002;
static const uint16_t REG_DET_STATUS     = 0x0003;
static const uint16_t REG_RESULT         = 0x0010;
static const uint16_t REG_PEAK0_DIST     = 0x0011; // fino a 10 picchi, in mm
static const uint16_t REG_PEAK0_STRENGTH = 0x001b; // fino a 10 picchi, valore x1000
static const uint16_t REG_START          = 0x0040; // mm
static const uint16_t REG_END            = 0x0041; // mm
static const uint16_t REG_COMMAND        = 0x0100;

static const uint32_t CMD_APPLY_CONFIG_AND_CALIBRATE = 1;
static const uint32_t CMD_MEASURE_DISTANCE           = 2;
static const uint32_t CMD_RECALIBRATE                = 5;
static const uint32_t CMD_RESET_MODULE               = 1381192737; // 0x52535421 ("RST!")

static const uint32_t STATUS_BUSY     = 0x80000000u;
static const uint32_t STATUS_OK_MASK  = 0x000003FFu; // bit 0..9: tutto creato/calibrato
static const uint32_t STATUS_ERR_MASK = 0x13FF0000u; // bit 16..25 e bit 28

static const uint32_t RESULT_NUM_MASK   = 0x0000000Fu;
static const uint32_t RESULT_NEAR_START = 0x00000100u;
static const uint32_t RESULT_CAL_NEEDED = 0x00000200u;
static const uint32_t RESULT_MEAS_ERROR = 0x00000400u;

// ---------------------------------------------------------------- stato globale
static bool g_sensor_ready = false;

// ---------------------------------------------------------------- accesso I2C
static bool read_regs(uint16_t addr, uint8_t n, uint32_t* out) {
  uint8_t a[2] = {static_cast<uint8_t>(addr >> 8), static_cast<uint8_t>(addr & 0xFF)};
  Wire.beginTransmission(static_cast<uint8_t>(I2C_ADDR));
  Wire.write(a, 2);
  if (Wire.endTransmission(true) != 0) return false;
  const uint8_t want = static_cast<uint8_t>(4 * n);
  if (Wire.requestFrom(static_cast<uint8_t>(I2C_ADDR), want) != want) return false;
  for (uint8_t i = 0; i < n; i++) {
    uint32_t v = 0;
    for (int k = 0; k < 4; k++) v = (v << 8) | static_cast<uint32_t>(Wire.read() & 0xFF);
    out[i] = v;
  }
  return true;
}

static bool write_reg(uint16_t addr, uint32_t val) {
  uint8_t b[6] = {static_cast<uint8_t>(addr >> 8), static_cast<uint8_t>(addr & 0xFF),
                  static_cast<uint8_t>(val >> 24), static_cast<uint8_t>(val >> 16),
                  static_cast<uint8_t>(val >> 8), static_cast<uint8_t>(val)};
  Wire.beginTransmission(static_cast<uint8_t>(I2C_ADDR));
  Wire.write(b, 6);
  if (Wire.endTransmission(true) != 0) return false;
  return true;
}

// Aspetta che il bit Busy si azzeri. Ritorna false per errore I2C o timeout.
static bool wait_not_busy(uint32_t timeout_ms, uint32_t* status_out) {
  const int64_t t0 = esp_timer_get_time();
  uint32_t st = 0;
  for (;;) {
    if (!read_regs(REG_DET_STATUS, 1, &st)) return false;
    if ((st & STATUS_BUSY) == 0) break;
    if (esp_timer_get_time() - t0 > static_cast<int64_t>(timeout_ms) * 1000) return false;
  }
  if (status_out) *status_out = st;
  return true;
}

// ---------------------------------------------------------------- inizializzazione e calibrazione radar
static bool init_radar() {
  Wire.setClock(100000); // Partenza prudente a 100 kHz per la configurazione

  Wire.beginTransmission(static_cast<uint8_t>(I2C_ADDR));
  if (Wire.endTransmission() != 0) {
    Serial.println("# ERRORE: nessun dispositivo risponde a 0x52.");
    return false;
  }

  uint32_t ver = 0, proto = 0, st = 0;
  if (!read_regs(REG_VERSION, 1, &ver) || !read_regs(REG_PROTO_STATUS, 1, &proto) || !read_regs(REG_DET_STATUS, 1, &st)) {
    Serial.println("# ERRORE: lettura registri base fallita.");
    return false;
  }

  Serial.printf("# A121 RSS %lu.%lu.%lu | proto 0x%08lX | status 0x%08lX\n",
                static_cast<unsigned long>(ver >> 16),
                static_cast<unsigned long>((ver >> 8) & 0xFF),
                static_cast<unsigned long>(ver & 0xFF),
                static_cast<unsigned long>(proto),
                static_cast<unsigned long>(st));

  // Imposta il range di lavoro originale (default: Profilo 5, CFAR, sensibilita' 0.5)
  if (!write_reg(REG_START, RANGE_START_MM) || !write_reg(REG_END, RANGE_END_MM)) {
    Serial.println("# ERRORE: scrittura range fallita.");
    return false;
  }

  if (!write_reg(REG_COMMAND, CMD_APPLY_CONFIG_AND_CALIBRATE) || !wait_not_busy(10000, &st)) {
    Serial.println("# ERRORE: APPLY_CONFIG_AND_CALIBRATE non completato.");
    return false;
  }

  if ((st & STATUS_OK_MASK) != STATUS_OK_MASK || (st & STATUS_ERR_MASK) != 0) {
    Serial.printf("# ERRORE: stato NON ok dopo calibrazione (0x%08lX).\n", static_cast<unsigned long>(st));
    return false;
  }

  // Passa a 400 kHz per lo streaming continuo alla massima velocita'
  Wire.setClock(400000);
  Serial.printf("# Ponte attivo: range %d-%d mm @ 400 kHz I2C\n", RANGE_START_MM, RANGE_END_MM);
  return true;
}

// ---------------------------------------------------------------- setup e loop continuo
void setup() {
  Serial.begin(SERIAL_BAUD);
  delay(300);
  Serial.println("# === Ponte Seriale Waveshare A121 <-> ESP32 ===");

  pinMode(PIN_WAKE, OUTPUT);
  digitalWrite(PIN_WAKE, HIGH);
  pinMode(PIN_INT, INPUT);

  const unsigned long t0 = millis();
  while (millis() - t0 < 2000) {
    if (digitalRead(PIN_INT) == HIGH) break;
    delay(5);
  }

  Wire.begin(PIN_SDA, PIN_SCL);
  Wire.setTimeOut(100);

  g_sensor_ready = init_radar();
}

void loop() {
  // Se il sensore non e' pronto o ha avuto un errore grave, riprova a reinizializzarlo
  if (!g_sensor_ready) {
    delay(1000);
    g_sensor_ready = init_radar();
    return;
  }

  // 1. Avvia la misura
  if (!write_reg(REG_COMMAND, CMD_MEASURE_DISTANCE)) {
    return;
  }

  // 2. Attendi il completamento
  uint32_t st = 0;
  if (!wait_not_busy(200, &st)) {
    return;
  }

  // Controllo errori hardware del detector (richiede reset modulo e riconfigurazione)
  if (st & STATUS_ERR_MASK) {
    Serial.printf("# ERRORE detector 0x%08lX: riavvio sensore...\n", static_cast<unsigned long>(st));
    write_reg(REG_COMMAND, CMD_RESET_MODULE);
    delay(100);
    g_sensor_ready = false;
    return;
  }

  const int64_t t_us = esp_timer_get_time();

  // 3. Leggi il risultato
  uint32_t res = 0;
  if (!read_regs(REG_RESULT, 1, &res)) {
    return;
  }

  // Ricalibrazione automatica se richiesta dal sensore (es. deriva termica)
  if (res & RESULT_CAL_NEEDED) {
    write_reg(REG_COMMAND, CMD_RECALIBRATE);
    wait_not_busy(5000, nullptr);
  }

  const uint32_t nd = res & RESULT_NUM_MASK;
  uint32_t dist[10] = {0};
  uint32_t strength[10] = {0};

  if (nd > 0 && nd <= 10) {
    if (!read_regs(REG_PEAK0_DIST, static_cast<uint8_t>(nd), dist) ||
        !read_regs(REG_PEAK0_STRENGTH, static_cast<uint8_t>(nd), strength)) {
      return;
    }
  }

  // 4. Stampa su seriale nel formato esatto per parse_line di Python
  Serial.printf("%lu detected distances:", static_cast<unsigned long>(nd));
  for (uint32_t k = 0; k < nd; k++) {
    Serial.printf(" %.6f m", dist[k] / 1000.0);
  }
  Serial.printf(" t=%lld", static_cast<long long>(t_us));
  if (nd > 0) {
    Serial.print(" s=");
    for (uint32_t k = 0; k < nd; k++) {
      Serial.printf("%s%.3f", k > 0 ? "," : "", static_cast<int32_t>(strength[k]) / 1000.0);
    }
  }
  Serial.println();
}
