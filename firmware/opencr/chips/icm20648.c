/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * The OpenCR's IMU, an ICM-20648 on SPI1 with its chip select on pin 28, at
 * register level: what ROBOTIS's libraries/IMU drivers read and write (ICM20648.cpp; MPU9250.cpp's probe first).
 *
 * - Four banks of 128 registers, chosen by REG_BANK_SEL (0x7F in every bank, the bank in bits 5:4). A transaction is
 *   one chip select: the first byte is the address, bit 7 set for a read; then each byte reads or writes one register,
 *   the address counting up.
 * - WHO_AM_I (bank 0, 0x00) is 0xE0. MPU9250's probe reads its own WHO_AM_I at 0x75, which on this part is reserved
 *   and reads 0, so cMPU9250::begin fails as it does on an ICM-20648 board and the firmware picks this part.
 * - PWR_MGMT_1's H_RESET restores the reset values (asleep, PWR_MGMT_1 0x41) and clears itself. The data registers
 *   hold the last reading while the chip sleeps or a sensor is in standby (PWR_MGMT_2).
 * - Readings: GO's specific force and angular rate at each tick boundary, in the chip's axes, which are the board's as
 *   the driver maps them (ACC_ORIENTATION and GYRO_ORIENTATION are the identity; the mounting is assumed to match),
 *   quantised to the full scales GYRO_CONFIG_1 and ACCEL_CONFIG set, big-endian, saturating at 16 bits. The noise and
 *   the per-seed offsets are the world's IMU model's (in GO); the chip adds none. The temperature reads 25 °C
 *   (assumed); the magnetometer is absent, as on ICM-20648 boards.
 * - The filters and the data rate. With FCHOICE set the
 *   chip samples at 1125 Hz, each sample on the reading of the tick it falls in, through a first-order low-pass per
 *   axis at the 3 dB corner of the setting OpenCR writes, DLPFCFG 3 (GYRO_3DB_HZ, ACCEL_3DB_HZ), and its data
 *   registers take every (1 + divider)th sample: ODR = 1125 Hz / (1 + GYRO_SMPLRT_DIV), and the accelerometer's by
 *   ACCEL_SMPLRT_DIV_1/2 (stated). A data read under any other DLPF setting, or with FCHOICE clear (the filter
 *   bypassed, 9 kHz), ends the program by name: no other setting is modelled. The filters keep running while a read
 *   waits; asleep, the chip takes no samples and the registers hold; a reset clears the filters.
 * - Counted, for the run's record (the stop line, bsp/exchange.c): reads of WHO_AM_I and reads of the data registers
 *   (bank 0, ACCEL_XOUT_H through TEMP_OUT_L), one a transaction, and the tick of the last data read. */
#include <math.h>
#include <stdint.h>
#include <string.h>

#include "exchange.h"
#include "rtb_fatal.h"
#include "rtb_models.h"

#define BANK_SEL 0x7F
#define WHO_AM_I 0x00
#define DEVICE_ID 0xE0
#define PWR_MGMT_1 0x06
#define PWR_MGMT_2 0x07
#define ACCEL_XOUT_H 0x2D
#define GYRO_XOUT_H 0x33
#define TEMP_OUT_H 0x39
#define GYRO_SMPLRT_DIV 0x00    /* bank 2 */
#define GYRO_CONFIG_1 0x01      /* bank 2 */
#define ACCEL_SMPLRT_DIV_1 0x10 /* bank 2: the divider's bits 11:8 */
#define ACCEL_SMPLRT_DIV_2 0x11 /* bank 2: bits 7:0 */
#define ACCEL_CONFIG 0x14       /* bank 2 */
#define H_RESET 0x80
#define SLEEP 0x40
#define TEMP_25C 1335 /* (25 - 21) * 333.87 LSB/°C */
#define G 9.80665f
#define RAD_TO_DEG 57.29577951308232f
#define INTERNAL_HZ 1125ull /* the filters' sample rate with FCHOICE set (stated) */
#define DLPFCFG 3           /* the one setting modelled: OpenCR's, for both sensors */
#define GYRO_3DB_HZ 51.2f   /* GYRO_DLPFCFG 3 (stated) */
#define ACCEL_3DB_HZ 50.4f  /* ACCEL_DLPFCFG 3 (stated) */

static uint8_t regs[4][128];
static int selected, first, reading, counted;
static uint8_t addr;
static float force[3], rate[3];      /* the tick's readings */
static float gyro_lp[3], accel_lp[3]; /* the filters' state */
static float gyro_a, accel_a;        /* their coefficients at INTERNAL_HZ */
static uint64_t next_k;              /* the next internal sample, counted from power-on */
static uint32_t gyro_since, accel_since; /* samples since each output's registers last took one */
static rtb_icm20648_counts counts;

rtb_icm20648_counts rtb_icm20648_read_counts(void) { return counts; }

static void reset(void)
{
    memset(regs, 0, sizeof(regs));
    regs[0][WHO_AM_I] = DEVICE_ID;
    regs[0][PWR_MGMT_1] = 0x41;
    regs[0][TEMP_OUT_H] = (uint8_t)(TEMP_25C >> 8);
    regs[0][TEMP_OUT_H + 1] = (uint8_t)TEMP_25C;
    memset(gyro_lp, 0, sizeof(gyro_lp));
    memset(accel_lp, 0, sizeof(accel_lp));
    gyro_since = accel_since = 0;
}

static int bank(void) { return (regs[0][BANK_SEL] >> 4) & 3; }

static rtb_ns instant(uint64_t k) { return k * 1000000000ull / INTERNAL_HZ; }

static void put16(uint8_t *p, float value)
{
    float v = roundf(value);
    int32_t q = v > 32767.0f ? 32767 : v < -32768.0f ? -32768 : (int32_t)v;
    p[0] = (uint8_t)((uint16_t)q >> 8);
    p[1] = (uint8_t)q;
}

/* One internal sample: each awake axis's filter steps on the tick's reading, and the data registers take it when the
 * output's divider has come round, by the full scales now set */
static void sample(void)
{
    if (regs[0][PWR_MGMT_1] & SLEEP)
        return;
    float gyro_lsb = 131.0f / (float)(1 << ((regs[2][GYRO_CONFIG_1] >> 1) & 3)); /* 250 dps: 131 LSB/(°/s) */
    float accel_lsb = 16384.0f / (float)(1 << ((regs[2][ACCEL_CONFIG] >> 1) & 3)); /* 2 g: 16384 LSB/g */
    uint32_t accel_div = (uint32_t)(regs[2][ACCEL_SMPLRT_DIV_1] & 0x0F) << 8 | regs[2][ACCEL_SMPLRT_DIV_2];
    int gyro_out = ++gyro_since > regs[2][GYRO_SMPLRT_DIV], accel_out = ++accel_since > accel_div;
    if (gyro_out)
        gyro_since = 0;
    if (accel_out)
        accel_since = 0;
    for (int i = 0; i < 3; i++) {
        if (!(regs[0][PWR_MGMT_2] & (0x20 >> i))) {
            accel_lp[i] += accel_a * (force[i] - accel_lp[i]);
            if (accel_out)
                put16(&regs[0][ACCEL_XOUT_H + 2 * i], accel_lp[i] / G * accel_lsb);
        }
        if (!(regs[0][PWR_MGMT_2] & (0x04 >> i))) {
            gyro_lp[i] += gyro_a * (rate[i] - gyro_lp[i]);
            if (gyro_out)
                put16(&regs[0][GYRO_XOUT_H + 2 * i], gyro_lp[i] * RAD_TO_DEG * gyro_lsb);
        }
    }
}

/* Every internal sample before `until` (inclusive: at a read; exclusive: at a tick boundary, before its reading) */
static void run_to(rtb_ns until, int inclusive)
{
    while (instant(next_k) < until || (inclusive && instant(next_k) == until)) {
        sample();
        next_k++;
    }
}

/* A data read under a setting the model does not have ends the program by name */
static void check_filters(void)
{
    uint8_t g = regs[2][GYRO_CONFIG_1], a = regs[2][ACCEL_CONFIG];
    if (!(g & 1) || ((g >> 3) & 7) != DLPFCFG || !(a & 1) || ((a >> 3) & 7) != DLPFCFG)
        rtb_fatal("ICM-20648: a data read with GYRO_CONFIG_1 0x%02X and ACCEL_CONFIG 0x%02X; only FCHOICE set with "
                  "DLPFCFG %d (OpenCR's 0x1F and 0x19) is modelled", (unsigned)g, (unsigned)a, DLPFCFG);
}

void rtb_icm20648_tick(const rtb_go *go)
{
    static int powered;
    if (!powered) {
        reset();
        gyro_a = 1.0f - expf(-2.0f * 3.14159265f * GYRO_3DB_HZ / (float)INTERNAL_HZ);
        accel_a = 1.0f - expf(-2.0f * 3.14159265f * ACCEL_3DB_HZ / (float)INTERNAL_HZ);
        powered = 1;
    }
    run_to(rtb_now(), 0); /* the samples of the tick that ended, on its readings */
    memcpy(force, go->specific_force, sizeof(force));
    memcpy(rate, go->angular_rate, sizeof(rate));
}

void rtb_icm20648_select(int on)
{
    selected = on;
    first = 1;
}

static void write_reg(uint8_t a, uint8_t value)
{
    if (a == BANK_SEL) {
        regs[0][BANK_SEL] = value & 0x30;
        return;
    }
    if (bank() == 0 && a == PWR_MGMT_1 && (value & H_RESET)) {
        reset();
        return;
    }
    run_to(rtb_now(), 1); /* the samples up to the write, under the settings before it */
    regs[bank()][a] = value;
}

uint8_t rtb_icm20648_transfer(uint8_t mosi)
{
    if (!selected)
        return 0xFF; /* the line floats high (assumed) */
    if (first) {
        first = 0;
        reading = (mosi & 0x80) != 0;
        addr = mosi & 0x7F;
        counted = 0;
        return 0x00;
    }
    uint8_t a = addr;
    addr = (uint8_t)((addr + 1u) & 0x7Fu);
    if (reading && !counted && bank() == 0) {
        counted = 1;
        if (a == WHO_AM_I) {
            counts.who_am_i++;
        } else if (a >= ACCEL_XOUT_H && a <= TEMP_OUT_H + 1) {
            check_filters();
            run_to(rtb_now(), 1); /* the registers as the chip holds them now */
            counts.data++;
            counts.last_data_tick = rtb_tick();
        }
    }
    if (reading)
        return a == BANK_SEL ? regs[0][BANK_SEL] : regs[bank()][a];
    write_reg(a, mosi);
    return 0x00;
}
