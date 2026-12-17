/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * The BMP3xx barometer at I2C3 0x77, as sensors_bmi088_bmp3xx.c and
 * Bosch's bmp3.c drive it. Register figures are the BMP388 datasheet's as the driver uses them,
 * unless marked.
 *
 * - Chip ID 0x50, a BMP388: the 2.1+ carries one (Bitcraze's Crazyflie 2.1+ datasheet, Rev 1, 2024-06-19). The
 *   driver takes a BMP390 (0x60) too.
 * - Soft reset (CMD 0x7E = 0xB6, after STATUS's cmd_rdy) restores the power-on registers; ERR stays 0.
 * - Writes are (register, data) pairs, Bosch's burst write: bmp3_set_regs sends index, data, index, data ... and one
 *   uninitialised byte after the last data byte, which only sets the index.
 * - Trim (0x31, 21 bytes): one fixed set (assumed: a plausible set, not one real chip's; see TRIM below).
 * - Conversions: in normal mode (PWR_CTRL 0x1B bits 5:4 = 3) with pressure and temperature enabled, one per ODR
 *   period (ODR 0x1D: 5 ms << odr_sel; the driver sets 50 Hz), at the first tick boundary the period has elapsed, of
 *   GO's pressure and temperature then. Forced mode is not modelled (the driver never uses it); it ends the run.
 * - Encoding: the chip inverts the firmware's own float compensation (bmp3.c with FLOATING_POINT_COMPENSATION, as
 *   built) for its trim, by bisection over the 24-bit ADC values, temperature first and then pressure at that
 *   temperature, so the firmware's compensation returns the world's reading to within one ADC step; beyond the
 *   ADC's span it saturates (GO's all-zero readings when the firmware runs alone). The arithmetic below repeats
 *   bmp3.c's operation by operation in float, as the host builds compile both (-ffp-contract=off).
 * - Not modelled (declared): oversampling's noise and conversion time, and the IIR filter the driver configures
 *   (CONFIG 0x1F): the world's barometer model owns the reading's noise and dynamics. */
#include <string.h>

#include "models.h"
#include "regchip.h"
#include "rtb.h"
#include "rtb_clock.h"

enum {
    CHIP_ID = 0x00,
    REV_ID = 0x01,
    ERR_REG = 0x02,
    STATUS = 0x03,
    DATA_0 = 0x04, /* pressure xlsb, lsb, msb, then temperature xlsb, lsb, msb */
    INT_CTRL = 0x19,
    PWR_CTRL = 0x1B,
    OSR = 0x1C,
    ODR = 0x1D,
    CALIB_0 = 0x31,
    CMD = 0x7E,
};
#define CALIB_LEN 21
#define STATUS_CMD_RDY 0x10
#define SOFT_RESET 0xB6
#define ODR_BASE_NS (5ull * RTB_NS_PER_MS) /* odr_sel 0: 200 Hz */

/* The trim set (assumed): par_t1..t3, par_p1..p11 as bmp3.c's parse_calib_data reads them. Each lies in its field's
 * range and gives a compensation that is monotonic over the chip's range (300-1250 hPa, -40-85 C); which real chip's
 * set to use is a question for web research. */
static const struct {
    uint16_t t1, t2;
    int8_t t3;
    int16_t p1, p2;
    int8_t p3, p4;
    uint16_t p5, p6;
    int8_t p7, p8;
    int16_t p9;
    int8_t p10, p11;
} TRIM = {27839, 19307, -7, -3077, -2850, 35, 0, 25397, 30547, -11, -14, 15681, 21, -60};

/* bmp3.c's quantized calibration, computed as it computes it */
typedef struct {
    float t1, t2, t3, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11;
} quantized;

static struct {
    rtb_regchip i2c;
    uint8_t r[0x80];
    quantized q;
    rtb_ns next_conversion; /* while converting in normal mode */
    int normal;
} baro;

static void quantize_trim(quantized *q)
{
    q->t1 = ((float)TRIM.t1 / 0.00390625f);
    q->t2 = ((float)TRIM.t2 / 1073741824.0f);
    q->t3 = ((float)TRIM.t3 / 281474976710656.0f);
    q->p1 = ((float)(TRIM.p1 - (16384)) / 1048576.0f);
    q->p2 = ((float)(TRIM.p2 - (16384)) / 536870912.0f);
    q->p3 = ((float)TRIM.p3 / 4294967296.0f);
    q->p4 = ((float)TRIM.p4 / 137438953472.0f);
    q->p5 = ((float)TRIM.p5 / 0.125f);
    q->p6 = ((float)TRIM.p6 / 64.0f);
    q->p7 = ((float)TRIM.p7 / 256.0f);
    q->p8 = ((float)TRIM.p8 / 32768.0f);
    q->p9 = ((float)TRIM.p9 / 281474976710656.0f);
    q->p10 = ((float)TRIM.p10 / 281474976710656.0f);
    q->p11 = ((float)TRIM.p11 / 36893488147419103232.0f);
}

static float bmp3_pow(float base, uint8_t power)
{
    float pow_output = 1;
    while (power != 0) {
        pow_output = base * pow_output;
        power--;
    }
    return pow_output;
}

/* bmp3.c's compensate_temperature: returns t_lin, the temperature in C */
static float compensate_temperature(uint32_t uncomp_temp, const quantized *q)
{
    float partial_data1 = (float)(uncomp_temp - q->t1);
    float partial_data2 = (float)(partial_data1 * q->t2);
    return partial_data2 + (partial_data1 * partial_data1) * q->t3;
}

/* bmp3.c's compensate_pressure, in Pa */
static float compensate_pressure(uint32_t uncomp_pressure, float t_lin, const quantized *q)
{
    float partial_data1 = q->p6 * t_lin;
    float partial_data2 = q->p7 * bmp3_pow(t_lin, 2);
    float partial_data3 = q->p8 * bmp3_pow(t_lin, 3);
    float partial_out1 = q->p5 + partial_data1 + partial_data2 + partial_data3;
    partial_data1 = q->p2 * t_lin;
    partial_data2 = q->p3 * bmp3_pow(t_lin, 2);
    partial_data3 = q->p4 * bmp3_pow(t_lin, 3);
    float partial_out2 = uncomp_pressure * (q->p1 + partial_data1 + partial_data2 + partial_data3);
    partial_data1 = bmp3_pow((float)uncomp_pressure, 2);
    partial_data2 = q->p9 + q->p10 * t_lin;
    partial_data3 = partial_data1 * partial_data2;
    float partial_data4 = partial_data3 + bmp3_pow((float)uncomp_pressure, 3) * q->p11;
    return partial_out1 + partial_out2 + partial_data4;
}

/* The 24-bit ADC value whose compensation is nearest `target`, for a compensation monotonic in it (either way). A
 * target beyond what the ADC spans saturates, as the ADC does. */
typedef float (*compensation)(uint32_t raw, float t_lin);
static float temperature_of(uint32_t raw, float unused)
{
    (void)unused;
    return compensate_temperature(raw, &baro.q);
}
static float pressure_of(uint32_t raw, float t_lin) { return compensate_pressure(raw, t_lin, &baro.q); }

static float distance(float a, float b) { return a > b ? a - b : b - a; }

static uint32_t invert(compensation f, float t_lin, float target)
{
    uint32_t lo = 0, hi = 0xFFFFFF;
    int rising = f(hi, t_lin) > f(lo, t_lin);
    while (hi - lo > 1) {
        uint32_t mid = lo + (hi - lo) / 2;
        if ((f(mid, t_lin) < target) == rising)
            lo = mid;
        else
            hi = mid;
    }
    return distance(f(lo, t_lin), target) <= distance(f(hi, t_lin), target) ? lo : hi;
}

/* The trim set must invert across the chip's range: the firmware then reads back the world's value to within one ADC
 * step. Checked at power-on, so a bad TRIM ends the first run. */
static void check_trim(void)
{
    static const float temperatures[] = {-40.0f, 25.0f, 85.0f};
    static const float pressures[] = {30000.0f, 101325.0f, 125000.0f};
    for (unsigned i = 0; i < sizeof(temperatures) / sizeof(temperatures[0]); i++) {
        uint32_t raw_t = invert(temperature_of, 0.0f, temperatures[i]);
        float t_lin = compensate_temperature(raw_t, &baro.q);
        if (distance(t_lin, temperatures[i]) > distance(temperature_of(raw_t + 1, 0.0f), t_lin))
            rtb_fatal("BMP3xx: the trim set does not invert at %g C", (double)temperatures[i]);
        for (unsigned j = 0; j < sizeof(pressures) / sizeof(pressures[0]); j++) {
            uint32_t raw_p = invert(pressure_of, t_lin, pressures[j]);
            float p = pressure_of(raw_p, t_lin);
            if (distance(p, pressures[j]) > distance(pressure_of(raw_p + 1, t_lin), p))
                rtb_fatal("BMP3xx: the trim set does not invert at %g Pa, %g C", (double)pressures[j],
                          (double)temperatures[i]);
        }
    }
}

static void defaults(void)
{
    memset(baro.r, 0, sizeof(baro.r));
    baro.r[CHIP_ID] = 0x50;
    baro.r[REV_ID] = 0x01; /* (unconfirmed) */
    baro.r[STATUS] = STATUS_CMD_RDY;
    baro.r[DATA_0 + 2] = 0x80; /* (unconfirmed) the data registers' power-on value, 0x800000 */
    baro.r[DATA_0 + 5] = 0x80;
    baro.r[INT_CTRL] = 0x02;
    baro.r[OSR] = 0x02;
    const uint8_t calib[CALIB_LEN] = {
        (uint8_t)TRIM.t1, (uint8_t)(TRIM.t1 >> 8), (uint8_t)TRIM.t2, (uint8_t)(TRIM.t2 >> 8), (uint8_t)TRIM.t3,
        (uint8_t)TRIM.p1, (uint8_t)((uint16_t)TRIM.p1 >> 8), (uint8_t)TRIM.p2, (uint8_t)((uint16_t)TRIM.p2 >> 8),
        (uint8_t)TRIM.p3, (uint8_t)TRIM.p4, (uint8_t)TRIM.p5, (uint8_t)(TRIM.p5 >> 8), (uint8_t)TRIM.p6,
        (uint8_t)(TRIM.p6 >> 8), (uint8_t)TRIM.p7, (uint8_t)TRIM.p8, (uint8_t)TRIM.p9,
        (uint8_t)((uint16_t)TRIM.p9 >> 8), (uint8_t)TRIM.p10, (uint8_t)TRIM.p11};
    memcpy(&baro.r[CALIB_0], calib, CALIB_LEN);
    baro.normal = 0;
}

static rtb_ns odr_period(void)
{
    unsigned sel = baro.r[ODR] & 0x1F;
    if (sel > 17)
        rtb_fatal("BMP3xx: ODR setting %u is reserved", sel);
    return ODR_BASE_NS << sel;
}

static void mode_changed(void)
{
    unsigned mode = (baro.r[PWR_CTRL] >> 4) & 0x03;
    if (mode == 1 || mode == 2)
        rtb_fatal("BMP3xx: forced mode is not modelled");
    int normal = mode == 3;
    if (normal && !baro.normal)
        baro.next_conversion = rtb_now() + odr_period();
    baro.normal = normal;
}

static uint8_t baro_read(rtb_regchip *c, uint32_t index)
{
    (void)c;
    if (index >= sizeof(baro.r))
        rtb_fatal("BMP3xx: register 0x%02X is outside the model", (unsigned)index);
    return baro.r[index];
}

static void baro_write(rtb_regchip *c, uint32_t index, uint8_t value)
{
    (void)c;
    if (index >= sizeof(baro.r))
        rtb_fatal("BMP3xx: register 0x%02X is outside the model", (unsigned)index);
    switch (index) {
    case CMD:
        if (value != SOFT_RESET)
            rtb_fatal("BMP3xx: command 0x%02X is not modelled", value);
        defaults();
        return;
    case PWR_CTRL:
        baro.r[index] = value & 0x33;
        mode_changed();
        return;
    case CHIP_ID:
    case REV_ID:
    case ERR_REG:
    case STATUS:
        return; /* read-only */
    default:
        if ((index >= DATA_0 && index < DATA_0 + 6) || (index >= CALIB_0 && index < CALIB_0 + CALIB_LEN))
            return; /* read-only */
        baro.r[index] = value;
    }
}

static const rtb_regchip_ops baro_ops = {
    .index_bytes = 1, .index_mask = 0xFF, .increment = 1, .pairs = 1, .read = baro_read, .write = baro_write};

void rtb_bmp3xx_power_on(void)
{
    memset(&baro, 0, sizeof(baro));
    quantize_trim(&baro.q);
    check_trim();
    defaults();
    rtb_regchip_attach(&baro.i2c, "BMP3xx", RTB_I2C3, 0x77, &baro_ops, NULL);
}

static void put_u24(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
    p[2] = (uint8_t)(v >> 16);
}

void rtb_bmp3xx_tick(const rtb_go *go)
{
    if (!baro.normal || rtb_now() < baro.next_conversion)
        return;
    baro.next_conversion += odr_period();
    if ((baro.r[PWR_CTRL] & 0x03) != 0x03)
        rtb_fatal("BMP3xx: normal mode with pressure or temperature disabled is not modelled");
    uint32_t raw_t = invert(temperature_of, 0.0f, go->temperature_c);
    float t_lin = compensate_temperature(raw_t, &baro.q);
    uint32_t raw_p = invert(pressure_of, t_lin, go->pressure_pa);
    put_u24(&baro.r[DATA_0], raw_p);
    put_u24(&baro.r[DATA_0 + 3], raw_t);
}
