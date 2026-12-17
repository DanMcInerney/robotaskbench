/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * The BMI088 IMU: its gyro at I2C3 0x69 and its accelerometer at
 * 0x18, as Bitcraze's sensors_bmi088_bmp3xx.c and Bosch's bmi088_gyro.c / bmi088_accel.c drive them. Register figures are the BMI088 datasheet's as the drivers use them, unless marked.
 *
 * - Readings: each tick is one sample of each, GO(n)'s angular rate and specific force in the body frame. The chip's
 *   axes are the body's (sensors_bmi088_bmp3xx.c turns them by IMU_PHI/THETA/PSI, all 0 on the CF2), so the mounting
 *   matrix is the identity. The world's IMU model carries the errors, its seeded zero-rate offset included; the chip
 *   only quantises and saturates.
 * - Gyro data ready: with data-ready enabled (0x15 bit 7) and mapped to INT3 (0x18 bit 0), each sample pulses INT3,
 *   wired to PC14, towards its active level (0x16 bit 0). The pulse comes at the tick's instant, after its SysTick
 *   (rtb_chips.h); its width is not modelled (assumed: the EXTI latches the edge). The gyro samples at 1000 Hz, the
 *   ODR the driver sets (0x10 = 0x02); data ready at any other ODR ends the run, as it is not modelled.
 * - The accelerometer answers its latest sample. Its 1600 Hz ODR against the tick's 1000 Hz is not modelled (§2).
 * - Gyro self-test (0x3C, gyroSelftest at every boot): writing bit 0 starts it; bit 1 (ready) sets 10 ms later
 *   (assumed) with bit 2 (fail) clear, and bit 0 clears.
 * - Suspend modes stop the samples. Soft resets (0x14, 0x7E = 0xB6) restore the power-on registers at once (assumed:
 *   the datasheet's 30 ms and 1 ms start-up, which the drivers wait out, are not modelled).
 * - A fault on the INT3 line (GO's RTB_FAULT_INT3_CHATTER, while the world sets it): the line chatters, a pulse every
 *   250 ns, whatever the chip's registers say, as a broken or noisy line would. That is one pulse per run of the
 *   firmware's EXTI14 interrupt as RTB times it (its usecTimestamp read, the only time an interrupt takes here), so
 *   the interrupt runs back to back and nothing of lower priority runs, the idle task that feeds the IWDG included.
 *   On the drone the interrupt takes longer (about 1 us at 168 MHz, assumed), so a line chattering at that rate or
 *   faster starves it the same way. When the fault clears, the line is the chip's again.
 * - The INT3 line's state, `int3`: RELEASED (the chip does not drive it), DRIVEN (at its inactive level, data ready
 *   mapped to it) or CHATTER (the fault drives it, whatever the registers say). A write to INT_CTRL, INT3_INT4_IO_CONF
 *   or INT3_INT4_IO_MAP, and a soft reset, move RELEASED or DRIVEN to the one the registers name (DRIVEN again, to
 *   drive a changed level); while CHATTER they wait for the fault to clear, which moves to the one the registers name
 *   then. The fault's event enters CHATTER from any state, each edge a move to CHATTER again. An edge's interrupt can
 *   run the tick where the fault clears from inside the edge's own drive, and the event it then re-arms comes late,
 *   to a line settled already: it moves nothing (main drove such a line to the level it already had). int3_to makes
 *   every move and drives the pin for the state entered; a data-ready pulse drives it within DRIVEN and is no move. */
#include <string.h>

#include "models.h"
#include "regchip.h"
#include "rtb.h"
#include "rtb_clock.h"
#include "rtb_gpio.h"
#include "rtb_port.h"

#define STANDARD_GRAVITY 9.80665 /* m/s^2 per g */
#define DEG_PER_RAD 57.29577951308232

#define INT3_PORT RTB_PC
#define INT3_PIN 14
#define CHATTER_NS RTB_CLOCK_READ_NS /* the INT3 fault's pulse period: one interrupt's time (see the fault) */

/* the gyro's registers */
enum {
    G_CHIP_ID = 0x00,
    G_RATE_X_LSB = 0x02,
    G_RANGE = 0x0F,
    G_BANDWIDTH = 0x10,
    G_LPM1 = 0x11,
    G_SOFTRESET = 0x14,
    G_INT_CTRL = 0x15,
    G_INT3_INT4_IO_CONF = 0x16,
    G_INT3_INT4_IO_MAP = 0x18,
    G_SELF_TEST = 0x3C,
};
#define G_SELF_TEST_TRIG 0x01
#define G_SELF_TEST_RDY 0x02
#define G_SELF_TEST_FAIL 0x04
/* (assumed) the BMI088 datasheet (Rev 1.3) gives none; Bosch's and Bitcraze's drivers poll bist_rdy unbounded */
#define G_SELF_TEST_NS (10ull * RTB_NS_PER_MS)
#define G_ODR_1000HZ_116HZ 0x02

/* the accelerometer's registers */
enum {
    A_CHIP_ID = 0x00,
    A_ACC_X_LSB = 0x12,
    A_CONF = 0x40,
    A_RANGE = 0x41,
    A_PWR_CONF = 0x7C,
    A_PWR_CTRL = 0x7D,
    A_SOFTRESET = 0x7E,
};

#define SOFT_RESET 0xB6

enum bmi088_int3 { BMI088_INT3_RELEASED, BMI088_INT3_DRIVEN, BMI088_INT3_CHATTER };

static const char *const INT3_NAMES[] = {"RELEASED", "DRIVEN", "CHATTER"}; /* for the refusals (rtb_fatal.h) */

static struct {
    rtb_regchip gyro_i2c, accel_i2c;
    uint8_t g[0x40], a[0x80];
    rtb_ns self_test_done; /* 0: no self-test running */
    enum bmi088_int3 int3;
    rtb_event int3_pulse;
    int chatter;           /* GO's INT3 fault is set */
    rtb_event int3_chatter;
} imu;

static void gyro_defaults(void)
{
    memset(imu.g, 0, sizeof(imu.g));
    imu.g[G_CHIP_ID] = 0x0F;
    imu.g[G_BANDWIDTH] = 0x80; /* bit 7 reads 1; ODR 2000 Hz, filter 532 Hz */
    /* (unconfirmed) the power-on value: Rev 1.3's register map reads 0x0F, its bit table 0x00; the driver writes
     * bits 0-1 */
    imu.g[G_INT3_INT4_IO_CONF] = 0x0F;
    imu.self_test_done = 0;
}

static void accel_defaults(void)
{
    memset(imu.a, 0, sizeof(imu.a));
    imu.a[A_CHIP_ID] = 0x1E;
    imu.a[A_CONF] = 0xA8;     /* ODR 100 Hz, normal filter */
    imu.a[A_RANGE] = 0x01;    /* +-6 g */
    imu.a[A_PWR_CONF] = 0x03; /* suspend */
    imu.a[A_PWR_CTRL] = 0x00; /* off */
}

/* INT3 as the chip drives it: at its inactive level while data ready is mapped to it, else not at all */
static int int3_active_level(void) { return imu.g[G_INT3_INT4_IO_CONF] & 0x01; }
static int drdy_on_int3(void) { return (imu.g[G_INT_CTRL] & 0x80) && (imu.g[G_INT3_INT4_IO_MAP] & 0x01); }

/* Each state and the states it is entered from (the module's text), the pin driven for the state entered; any other
 * move ends the program */
static void int3_to(enum bmi088_int3 next)
{
    enum bmi088_int3 from = imu.int3;
    switch (next) {
    case BMI088_INT3_RELEASED:
        if (from != BMI088_INT3_DRIVEN && from != BMI088_INT3_CHATTER)
            break;
        imu.int3 = next;
        rtb_gpio_drive(INT3_PORT, INT3_PIN, -1);
        return;
    case BMI088_INT3_DRIVEN:
        imu.int3 = next;
        rtb_gpio_drive(INT3_PORT, INT3_PIN, !int3_active_level());
        return;
    case BMI088_INT3_CHATTER: /* a rising edge, the EXTI line's trigger (sensors_bmi088_bmp3xx.c) */
        imu.int3 = next;
        rtb_gpio_drive(INT3_PORT, INT3_PIN, 0);
        rtb_gpio_drive(INT3_PORT, INT3_PIN, 1);
        return;
    default:
        break;
    }
    rtb_no_move("BMI088 INT3", RTB_NAMES(INT3_NAMES), (int)from, (int)next);
}

/* The registers changed: the line as they name it, unless the fault holds it */
static void int3_settle(void)
{
    if (imu.int3 == BMI088_INT3_CHATTER)
        return; /* the fault's clearing settles it */
    if (drdy_on_int3())
        int3_to(BMI088_INT3_DRIVEN);
    else if (imu.int3 == BMI088_INT3_DRIVEN)
        int3_to(BMI088_INT3_RELEASED);
}

static void int3_pulse(void *arg)
{
    (void)arg;
    if (imu.int3 != BMI088_INT3_DRIVEN)
        return;
    rtb_gpio_drive(INT3_PORT, INT3_PIN, int3_active_level());
    rtb_gpio_drive(INT3_PORT, INT3_PIN, !int3_active_level());
}

/* The INT3 fault: an edge every CHATTER_NS while it lasts; when it clears, the line is the chip's again */
static void int3_chatter(void *arg)
{
    (void)arg;
    if (!imu.chatter) {
        if (imu.int3 == BMI088_INT3_CHATTER) /* a late event finds the line settled already: nothing to move */
            int3_to(drdy_on_int3() ? BMI088_INT3_DRIVEN : BMI088_INT3_RELEASED);
        return;
    }
    int3_to(BMI088_INT3_CHATTER);
    rtb_event_after(&imu.int3_chatter, CHATTER_NS, RTB_EVENT_NO_IRQ, int3_chatter, NULL);
}

/* Traffic outside a register map is not something the drivers make: it ends the run rather than read a guess */
static void in_map(const char *chip, uint32_t index, uint32_t size)
{
    if (index >= size)
        rtb_fatal("BMI088 %s: register 0x%02X is outside the model", chip, (unsigned)index);
}

static uint8_t gyro_read(rtb_regchip *c, uint32_t index)
{
    (void)c;
    in_map("gyro", index, sizeof(imu.g));
    if (index == G_SELF_TEST && imu.self_test_done != 0 && rtb_now() >= imu.self_test_done) {
        imu.g[G_SELF_TEST] = (uint8_t)((imu.g[G_SELF_TEST] & ~(G_SELF_TEST_TRIG | G_SELF_TEST_FAIL)) |
                                       G_SELF_TEST_RDY);
        imu.self_test_done = 0;
    }
    return imu.g[index];
}

static void gyro_write(rtb_regchip *c, uint32_t index, uint8_t value)
{
    (void)c;
    in_map("gyro", index, sizeof(imu.g));
    switch (index) {
    case G_SOFTRESET:
        if (value == SOFT_RESET) {
            gyro_defaults();
            int3_settle();
        }
        return;
    case G_BANDWIDTH:
        imu.g[index] = (uint8_t)(0x80 | (value & 0x0F));
        return;
    case G_INT_CTRL:
    case G_INT3_INT4_IO_CONF:
    case G_INT3_INT4_IO_MAP:
        imu.g[index] = value;
        if (drdy_on_int3() && (imu.g[G_BANDWIDTH] & 0x0F) != G_ODR_1000HZ_116HZ)
            rtb_fatal("BMI088 gyro: data ready at ODR setting 0x%02X; only 1000 Hz (0x02) is modelled",
                      imu.g[G_BANDWIDTH] & 0x0F);
        int3_settle();
        return;
    case G_SELF_TEST:
        imu.g[index] = (uint8_t)((imu.g[index] & ~G_SELF_TEST_TRIG) | (value & G_SELF_TEST_TRIG));
        if (value & G_SELF_TEST_TRIG) {
            imu.g[index] &= (uint8_t)~(G_SELF_TEST_RDY | G_SELF_TEST_FAIL);
            imu.self_test_done = rtb_now() + G_SELF_TEST_NS;
        }
        return;
    case G_CHIP_ID:
    case G_RATE_X_LSB:
    case G_RATE_X_LSB + 1:
    case G_RATE_X_LSB + 2:
    case G_RATE_X_LSB + 3:
    case G_RATE_X_LSB + 4:
    case G_RATE_X_LSB + 5:
        return; /* read-only */
    default:
        imu.g[index] = value;
    }
}

static uint8_t accel_read(rtb_regchip *c, uint32_t index)
{
    (void)c;
    in_map("accelerometer", index, sizeof(imu.a));
    return imu.a[index];
}

static void accel_write(rtb_regchip *c, uint32_t index, uint8_t value)
{
    (void)c;
    in_map("accelerometer", index, sizeof(imu.a));
    if (index == A_SOFTRESET) {
        if (value == SOFT_RESET)
            accel_defaults();
        return;
    }
    if (index == A_CHIP_ID || (index >= A_ACC_X_LSB && index < A_ACC_X_LSB + 6))
        return; /* read-only */
    imu.a[index] = value;
}

static const rtb_regchip_ops gyro_ops = {
    .index_bytes = 1, .index_mask = 0xFF, .increment = 1, .read = gyro_read, .write = gyro_write};
static const rtb_regchip_ops accel_ops = {
    .index_bytes = 1, .index_mask = 0xFF, .increment = 1, .read = accel_read, .write = accel_write};

void rtb_bmi088_power_on(void)
{
    memset(&imu, 0, sizeof(imu));
    gyro_defaults();
    accel_defaults();
    rtb_regchip_attach(&imu.gyro_i2c, "BMI088 gyro", RTB_I2C3, 0x69, &gyro_ops, NULL);
    rtb_regchip_attach(&imu.accel_i2c, "BMI088 accelerometer", RTB_I2C3, 0x18, &accel_ops, NULL);
}

static void put_axes(uint8_t *p, const float v[3], double lsb_per_unit)
{
    for (int i = 0; i < 3; i++)
        rtb_put_le16(p + 2 * i, (uint16_t)(int16_t)rtb_quantize((double)v[i] * lsb_per_unit, -32768, 32767));
}

void rtb_bmi088_tick(const rtb_go *go)
{
    int chatter = (go->faults & RTB_FAULT_INT3_CHATTER) != 0;
    if (chatter != imu.chatter) {
        imu.chatter = chatter;
        rtb_event_at(&imu.int3_chatter, rtb_now(), RTB_EVENT_NO_IRQ, int3_chatter, NULL);
    }
    if (imu.g[G_LPM1] == 0x00) { /* normal mode */
        double full_scale_dps = 2000.0 / (double)(1 << (imu.g[G_RANGE] & 0x07)); /* 0: 2000 ... 4: 125 dps */
        if ((imu.g[G_RANGE] & 0x07) > 4)
            rtb_fatal("BMI088 gyro: range setting %u is reserved", imu.g[G_RANGE] & 0x07);
        put_axes(&imu.g[G_RATE_X_LSB], go->angular_rate, DEG_PER_RAD * 32768.0 / full_scale_dps);
        if (drdy_on_int3())
            rtb_event_at(&imu.int3_pulse, rtb_now(), RTB_EVENT_NO_IRQ, int3_pulse, NULL);
    }
    if (imu.a[A_PWR_CONF] == 0x00 && imu.a[A_PWR_CTRL] == 0x04) { /* active and on */
        double full_scale_g = 1.5 * (double)(2 << (imu.a[A_RANGE] & 0x03)); /* 0: 3 ... 3: 24 g */
        put_axes(&imu.a[A_ACC_X_LSB], go->specific_force, 32768.0 / (full_scale_g * STANDARD_GRAVITY));
    }
}
