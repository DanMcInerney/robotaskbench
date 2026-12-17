/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * The VL53L1x time-of-flight ranger on I2C1: one under the Flow v2
 * (zranger2.c) and five on the Multi-ranger (multiranger.c), as ST's VL53L1 API 2.2.1 drives them through Bitcraze's
 * vl53l1x.c. Register indexes and encodings are ST's (vl53l1_register_map.h, vl53l1_core.c,
 * vl53l1_api.c) unless marked.
 *
 * - The chip's state, `phase`, named as ST's vl53l1_ll_device.h names the device's states (VL53L1_DEVICESTATE_*,
 *   lines 69-77): HW_STANDBY while XSHUT is low; SW_STANDBY once it is high; RANGING (ST's five RANGING_* in one)
 *   from a timed start until the measurement is aborted, answered or let lapse (below), back to SW_STANDBY, or XSHUT
 *   goes low. ST's FW_COLDBOOT, the boot after XSHUT goes high, is not a phase of its own: it is held inside
 *   SW_STANDBY by booted_at, the chip silent on the bus until then. `to` makes every move.
 * - Address: 0x29 at power-on; a write to 0x0001 moves the chip (the bus reads the address at each START, so every
 *   chip at the old address moves, as the Flow deck's init does to the Multi-ranger's five while their XSHUTs are
 *   high). XSHUT low holds the chip in reset: no answer on the bus, registers and address back to power-on. XSHUT
 *   high boots it in 1.2 ms before it answers (ST's API waits VL53L1_FIRMWARE_BOOT_TIME_US, 1200, while the chip
 *   copies its NVM; the datasheet's tBOOT is unread).
 * - Registers 0x0000-0x01FF, 16-bit index MSB first, auto-increment. Init reads only copies of the NVM: 0x0001 x11,
 *   0x000D x23, 0x010F x49, OSC_CALIBRATE_VAL 0x00DE (non-zero) and the fast oscillator 0x0006-0x0007 (>= 0x1000).
 *   The NVM contents below are assumed: plausible values, not one real part's.
 * - Ranging: 0x0087 (SYSTEM__MODE_START) = 0x40 starts a timed measurement; 0x80 aborts. Both drivers stop and
 *   restart the chip around every measurement, inside the inter-measurement period (1 s), so a timed measurement's
 *   repeat after that period is not modelled (declared). Single-shot and back-to-back are not used and end the run.
 * - The measurement's duration is derived from what the API programmed: the range timeouts A and B (0x005E, 0x0061)
 *   at their VCSEL periods (0x0060, 0x0063), the MM timeouts (0x005A, 0x005C) if SYSTEM__SEQUENCE_CONFIG enables MM1
 *   or MM2, through the fast oscillator's macro period, decoded as vl53l1_core.c decodes them, plus the API's fixed
 *   4528 us guard for the low-power preset (1448 + 2100 + 245 x (1 + 3 VHV loops), vl53l1_api.c). The chip logs it
 *   each time it changes.
 * - Completion goes through the world (exchange.h): a measurement ending in (n, n + 1] ms sets the chip's bit in
 *   DONE(n).vl53_due; GO(n + 1) answers it, and the chip latches the answer into its result registers and asserts
 *   data ready at that boundary. A due measurement the world leaves unanswered never completes: the chip never
 *   readies, as a part whose range never comes (the drivers' poll loops are unbounded, so only the polling task
 *   stalls). When the firmware runs alone, no answer ever comes.
 * - Data ready: GPIO__TIO_HV_STATUS (0x0031) bit 0 is the interrupt line's level, active low or high as
 *   GPIO_HV_MUX__CTRL (0x0030) bit 4 says (set: low), computed by the chip; writes to it are ignored. 0x0086 bit 0
 *   clears it.
 * - Results (0x0088 on): range status (0x0089) from the answer's RangeStatus by the inverse of the API's
 *   ConvertStatusLite (0 valid -> 9 range complete); the stream count (0x008B) counts ranges from 0, wrapping 255 ->
 *   128 as ST's driver mirrors it (vl53l1_core.c, VL53L1_update_ll_driver_rd_state), since power-on rather than
 *   since each start (assumed: the driver checks it only back to back, and a count of 0 at each restart would make
 *   every Multi-ranger range "no wrap check", which its filterMask drops), so only the first range after power-on
 *   reads as "no wrap check"; the range
 *   (0x0096) is ceil((2048 d - 1024) / 2011) mm, which the API's gain 2011 turns back into d (with no target,
 *   exchange.h's RTB_VL53_NO_TARGET_RAW of the device status, whatever d); signal and ambient
 *   rates in 9.7 Mcps, sigma in 14.2 mm, effective SPADs 100 in 8.8 (assumed). */
#include <string.h>

#include "models.h"
#include "regchip.h"
#include "rtb.h"
#include "rtb_clock.h"

#define REGISTERS 0x0200u /* (assumed) every index the API uses lies below */
#define DEFAULT_ADDRESS 0x29
#define BOOT_NS (1200ull * RTB_NS_PER_US) /* vl53l1_ll_device.h's VL53L1_FIRMWARE_BOOT_TIME_US */
#define GUARD_US (1448u + 2100u + 245u * (1u + 3u))
#define GAIN 2011                          /* VL53L1_TUNINGPARM_LITE_RANGING_GAIN_FACTOR_DEFAULT */
#define EFFECTIVE_SPADS (100u << 8)        /* (assumed) */

enum {
    I2C_SLAVE__DEVICE_ADDRESS = 0x0001,
    OSC_MEASURED__FAST_OSC__FREQUENCY = 0x0006,
    GPIO_HV_MUX__CTRL = 0x0030,
    GPIO__TIO_HV_STATUS = 0x0031,
    MM_CONFIG__TIMEOUT_MACROP_A_HI = 0x005A,
    MM_CONFIG__TIMEOUT_MACROP_B_HI = 0x005C,
    RANGE_CONFIG__TIMEOUT_MACROP_A_HI = 0x005E,
    RANGE_CONFIG__VCSEL_PERIOD_A = 0x0060,
    RANGE_CONFIG__TIMEOUT_MACROP_B_HI = 0x0061,
    RANGE_CONFIG__VCSEL_PERIOD_B = 0x0063,
    SYSTEM__SEQUENCE_CONFIG = 0x0081,
    SYSTEM__INTERRUPT_CLEAR = 0x0086,
    SYSTEM__MODE_START = 0x0087,
    RESULT__INTERRUPT_STATUS = 0x0088,
    RESULT__RANGE_STATUS = 0x0089,
    RESULT__STREAM_COUNT = 0x008B,
    RESULT__DSS_ACTUAL_EFFECTIVE_SPADS_SD0 = 0x008C,
    RESULT__AMBIENT_COUNT_RATE_MCPS_SD0 = 0x0090,
    RESULT__SIGMA_SD0 = 0x0092,
    RESULT__FINAL_CROSSTALK_CORRECTED_RANGE_MM_SD0 = 0x0096,
    RESULT__PEAK_SIGNAL_COUNT_RATE_CROSSTALK_CORRECTED_MCPS_SD0 = 0x0098,
    RESULT__OSC_CALIBRATE_VAL = 0x00DE,
    FIRMWARE__SYSTEM_STATUS = 0x00E5,
    IDENTIFICATION__MODEL_ID = 0x010F,
    ROI_CONFIG__MODE_ROI_CENTRE_SPAD = 0x013E,
};
#define SEQUENCE_MM1_EN 0x20
#define SEQUENCE_MM2_EN 0x40
#define MODE_SINGLESHOT 0x10
#define MODE_BACKTOBACK 0x20
#define MODE_TIMED 0x40
#define MODE_ABORT 0x80
#define DEVICEERROR_RANGECOMPLETE 9

static const char *const PLACE[RTB_VL53_COUNT] = {"flow", "front", "back", "up", "left", "right"};
static const char *const NAME[RTB_VL53_COUNT] = {"VL53L1x flow",  "VL53L1x front", "VL53L1x back",
                                                 "VL53L1x up",    "VL53L1x left",  "VL53L1x right"};

enum vl53_phase { VL53_HW_STANDBY, VL53_SW_STANDBY, VL53_RANGING };

static const char *const PHASE_NAMES[] = {"HW_STANDBY", "SW_STANDBY", "RANGING"}; /* for the refusals (rtb_fatal.h) */

struct rtb_vl53l1x {
    rtb_regchip i2c;
    int which;
    uint8_t r[REGISTERS];
    enum vl53_phase phase;
    rtb_ns booted_at;       /* SW_STANDBY, RANGING: when it answers from */
    /* ranging */
    rtb_ns ends_at;         /* RANGING: when the measurement ends */
    uint32_t measurement;   /* counts starts and aborts: an answer belongs to the measurement it was due for */
    int due;                /* this boundary's GO answers measurement `due_for` */
    uint32_t due_for;
    int ready;              /* the interrupt is asserted */
    uint32_t ranges;        /* completed since power-on */
    uint32_t logged_us;     /* the last duration logged */
};

static rtb_vl53l1x chips[RTB_VL53_COUNT];

/* Each phase and the phases it is entered from; any other move ends the program. XSHUT low enters HW_STANDBY from
 * SW_STANDBY or RANGING. SW_STANDBY is entered from HW_STANDBY (XSHUT high), from SW_STANDBY (an abort, which leaves
 * it as it is) and from RANGING (an abort, or the measurement answered). A timed start enters RANGING from SW_STANDBY
 * or from RANGING (ranging again). */
static void to(rtb_vl53l1x *v, enum vl53_phase next)
{
    enum vl53_phase from = v->phase;
    switch (next) {
    case VL53_HW_STANDBY:
        if (from != VL53_SW_STANDBY && from != VL53_RANGING)
            break;
        v->phase = next;
        return;
    case VL53_SW_STANDBY:
        if (from != VL53_HW_STANDBY && from != VL53_SW_STANDBY && from != VL53_RANGING)
            break;
        v->phase = next;
        return;
    case VL53_RANGING:
        if (from != VL53_SW_STANDBY && from != VL53_RANGING)
            break;
        v->phase = next;
        return;
    default:
        break;
    }
    rtb_no_move(NAME[v->which], RTB_NAMES(PHASE_NAMES), (int)from, (int)next);
}

/* The power-on registers: the NVM's copies and the reset values the API reads before it writes them (assumed) */
static void power_on_registers(rtb_vl53l1x *v)
{
    memset(v->r, 0, sizeof(v->r));
    static const uint8_t static_nvm[11] = {
        DEFAULT_ADDRESS, /* 0x0001 I2C_SLAVE__DEVICE_ADDRESS */
        0x02, 0x10, 0x01, 0x04,  /* 0x0002-0x0005 analogue trims (assumed) */
        0xBC, 0xCC,              /* 0x0006-0x0007 fast oscillator, MHz in 4.12: 11.8 (assumed; ST's API puts this
                                  * 0xBCCC in place of an NVM value below 0x1000) */
        0x81, 0x80, 0x07, 0x20}; /* 0x0008-0x000B VHV loop bound, count threshold, offset, init (assumed) */
    memcpy(&v->r[I2C_SLAVE__DEVICE_ADDRESS], static_nvm, sizeof(static_nvm));
    memset(&v->r[0x000D], 0xFF, 6); /* GLOBAL_CONFIG__SPAD_ENABLES_REF_0..5 (assumed: every reference SPAD) */
    v->r[0x0015] = 0x0C;            /* REF_SPAD_MAN__NUM_REQUESTED_REF_SPADS (assumed) */
    rtb_put_be16(&v->r[0x001A], 0x0A00); /* REF_SPAD_CHAR__TOTAL_RATE_TARGET_MCPS, 20 Mcps in 9.7 (assumed) */
    v->r[GPIO_HV_MUX__CTRL] = 0x11;      /* (assumed) active low, range and error interrupts */
    v->r[GPIO__TIO_HV_STATUS] = 0x02;
    rtb_put_be16(&v->r[RESULT__OSC_CALIBRATE_VAL], 0x01F0); /* (assumed) non-zero */
    v->r[FIRMWARE__SYSTEM_STATUS] = 0x01;                    /* booted */
    v->r[IDENTIFICATION__MODEL_ID] = 0xEA;                   /* VL53L1X: model 0xEA, module type 0xCC */
    v->r[IDENTIFICATION__MODEL_ID + 1] = 0xCC;
    v->r[IDENTIFICATION__MODEL_ID + 2] = 0x10; /* revision (assumed) */
    v->r[ROI_CONFIG__MODE_ROI_CENTRE_SPAD] = 0xC7;     /* (assumed) the array's centre */
    v->r[ROI_CONFIG__MODE_ROI_CENTRE_SPAD + 1] = 0xFF; /* 16 x 16 */
    v->i2c.i2c.address = DEFAULT_ADDRESS;
    v->measurement++;
    v->ready = 0;
    v->ranges = 0;
}

static int interrupt_active_level(const rtb_vl53l1x *v) { return (v->r[GPIO_HV_MUX__CTRL] & 0x10) ? 0 : 1; }

/* vl53l1_core.c's decode: the macro period (12.12 us) for a VCSEL period register, and a timeout register in us */
static uint32_t macro_period_us(const rtb_vl53l1x *v, uint8_t vcsel_period)
{
    uint32_t fast_osc = rtb_get_be16(&v->r[OSC_MEASURED__FAST_OSC__FREQUENCY]);
    if (fast_osc == 0)
        rtb_fatal("VL53L1x %s: the fast oscillator frequency is 0", PLACE[v->which]);
    uint32_t pll_period_us = (1u << 30) / fast_osc;
    uint32_t vcsel_period_pclks = ((uint32_t)vcsel_period + 1u) << 1;
    uint32_t macro = (2304u * pll_period_us) >> 6;
    return (macro * vcsel_period_pclks) >> 6;
}

static uint32_t timeout_us(const rtb_vl53l1x *v, uint32_t index, uint8_t vcsel_period)
{
    uint16_t encoded = rtb_get_be16(&v->r[index]);
    uint32_t mclks = ((uint32_t)(encoded & 0x00FF) << ((encoded & 0xFF00) >> 8)) + 1u;
    uint64_t t = (uint64_t)mclks * macro_period_us(v, vcsel_period);
    return (uint32_t)((t + 0x800u) >> 12);
}

static uint32_t duration_us(rtb_vl53l1x *v)
{
    uint8_t va = v->r[RANGE_CONFIG__VCSEL_PERIOD_A], vb = v->r[RANGE_CONFIG__VCSEL_PERIOD_B];
    uint32_t a = timeout_us(v, RANGE_CONFIG__TIMEOUT_MACROP_A_HI, va);
    uint32_t b = timeout_us(v, RANGE_CONFIG__TIMEOUT_MACROP_B_HI, vb);
    uint32_t mm = 0;
    if (v->r[SYSTEM__SEQUENCE_CONFIG] & (SEQUENCE_MM1_EN | SEQUENCE_MM2_EN))
        mm = timeout_us(v, MM_CONFIG__TIMEOUT_MACROP_A_HI, va) + timeout_us(v, MM_CONFIG__TIMEOUT_MACROP_B_HI, vb);
    uint32_t total = a + b + mm + GUARD_US;
    if (total != v->logged_us) {
        rtb_log("VL53L1x %s at 0x%02X: a measurement takes %u.%03u ms (range A %u us, B %u us, MM %u us, guard %u us)",
                PLACE[v->which], v->i2c.i2c.address, total / 1000u, total % 1000u, a, b, mm, GUARD_US);
        v->logged_us = total;
    }
    return total;
}

static void start(rtb_vl53l1x *v, uint8_t mode)
{
    if (mode & MODE_ABORT) {
        to(v, VL53_SW_STANDBY);
        v->measurement++;
        return;
    }
    switch (mode & 0xF0) {
    case 0:
        return;
    case MODE_TIMED:
        to(v, VL53_RANGING);
        v->measurement++;
        v->ends_at = rtb_now() + (rtb_ns)duration_us(v) * RTB_NS_PER_US;
        return;
    case MODE_SINGLESHOT:
    case MODE_BACKTOBACK:
    default:
        rtb_fatal("VL53L1x %s: measurement mode 0x%02X is not modelled", PLACE[v->which], mode);
    }
}

static int vl_answers(rtb_regchip *c)
{
    rtb_vl53l1x *v = c->model;
    return v->phase != VL53_HW_STANDBY && rtb_now() >= v->booted_at;
}

static void in_map(const rtb_vl53l1x *v, uint32_t index)
{
    if (index >= REGISTERS)
        rtb_fatal("VL53L1x %s: register 0x%04X is outside the model", PLACE[v->which], (unsigned)index);
}

static uint8_t vl_read(rtb_regchip *c, uint32_t index)
{
    rtb_vl53l1x *v = c->model;
    in_map(v, index);
    if (index == GPIO__TIO_HV_STATUS) {
        int level = v->ready ? interrupt_active_level(v) : !interrupt_active_level(v);
        return (uint8_t)((v->r[index] & ~0x01) | level);
    }
    if (index == I2C_SLAVE__DEVICE_ADDRESS)
        return v->i2c.i2c.address;
    return v->r[index];
}

static void vl_write(rtb_regchip *c, uint32_t index, uint8_t value)
{
    rtb_vl53l1x *v = c->model;
    in_map(v, index);
    switch (index) {
    case I2C_SLAVE__DEVICE_ADDRESS:
        v->r[index] = value & 0x7F;
        v->i2c.i2c.address = value & 0x7F;
        return;
    case GPIO__TIO_HV_STATUS:
        return; /* computed by the chip */
    case SYSTEM__INTERRUPT_CLEAR:
        v->r[index] = value;
        if (value & 0x01)
            v->ready = 0;
        return;
    case SYSTEM__MODE_START:
        v->r[index] = value;
        start(v, value);
        return;
    default:
        if (index >= RESULT__INTERRUPT_STATUS && index < IDENTIFICATION__MODEL_ID)
            return; /* results and the debug block are the chip's */
        v->r[index] = value;
    }
}

static const rtb_regchip_ops vl_ops = {.index_bytes = 2,
                                       .index_mask = 0xFFFF,
                                       .increment = 1,
                                       .answers = vl_answers,
                                       .read = vl_read,
                                       .write = vl_write};

rtb_vl53l1x *rtb_vl53l1x_power_on(int which, int xshut)
{
    if (which < 0 || which >= RTB_VL53_COUNT)
        rtb_fatal("VL53L1x: no place %d", which);
    rtb_vl53l1x *v = &chips[which];
    memset(v, 0, sizeof(*v));
    v->which = which;
    v->phase = xshut ? VL53_SW_STANDBY : VL53_HW_STANDBY;
    v->booted_at = 0; /* powered with the board */
    rtb_regchip_attach(&v->i2c, NAME[which], RTB_I2C1, DEFAULT_ADDRESS, &vl_ops, v);
    power_on_registers(v);
    return v;
}

void rtb_vl53l1x_xshut(void *chip, int level)
{
    rtb_vl53l1x *v = chip;
    if (!level == (v->phase == VL53_HW_STANDBY))
        return;
    if (!level) {
        to(v, VL53_HW_STANDBY);
        power_on_registers(v); /* held in reset */
    } else {
        to(v, VL53_SW_STANDBY);
        v->booted_at = rtb_now() + BOOT_NS;
    }
}

/* The answer's RangeStatus as the device status the API turns into it (vl53l1_api.c's ConvertStatusLite, inverted) */
static uint8_t device_status(const rtb_vl53l1x *v, uint32_t range_status)
{
    switch (range_status) {
    case 0: return DEVICEERROR_RANGECOMPLETE;
    case 1: return 6;  /* SIGMATHRESHOLDCHECK -> SIGMA_FAIL */
    case 2: return 4;  /* MSRCNOTARGET -> SIGNAL_FAIL */
    case 3: return 8;  /* MINCLIP -> RANGE_VALID_MIN_RANGE_CLIPPED */
    case 4: return 5;  /* RANGEPHASECHECK -> OUTOFBOUNDS_FAIL */
    case 6: return 19; /* RANGECOMPLETE_NO_WRAP_CHECK -> RANGE_VALID_NO_WRAP_CHECK_FAIL */
    case 7: return 7;  /* PHASECONSISTENCY -> WRAP_TARGET_FAIL */
    case 9: return 12; /* RANGEIGNORETHRESHOLD -> XTALK_SIGNAL_FAIL */
    default:
        rtb_fatal("VL53L1x %s: GO's range status %u is not one the chip reports", PLACE[v->which],
                  (unsigned)range_status);
    }
}

static void latch(rtb_vl53l1x *v, const rtb_vl53_answer *a)
{
    uint8_t *r = v->r;
    uint8_t status = device_status(v, a->status);
    int32_t raw;
    if (a->status == RTB_VL53_NO_TARGET) {
        raw = (int32_t)RTB_VL53_NO_TARGET_RAW(status); /* exchange.h's rule, whatever the answer's distance */
    } else {
        int32_t d = rtb_quantize((double)a->distance_m * 1000.0, 0, 32767);
        raw = d == 0 ? 0 : (2048 * d - 1024 + GAIN - 1) / GAIN; /* ceil */
    }
    r[RESULT__RANGE_STATUS] = status;
    r[RESULT__STREAM_COUNT] = (uint8_t)(v->ranges < 256 ? v->ranges : 128 + (v->ranges - 256) % 128);
    rtb_put_be16(&r[RESULT__DSS_ACTUAL_EFFECTIVE_SPADS_SD0], EFFECTIVE_SPADS);
    rtb_put_be16(&r[RESULT__AMBIENT_COUNT_RATE_MCPS_SD0],
                 (uint16_t)rtb_quantize((double)a->ambient_mcps * 128.0, 0, 0xFFFF));
    rtb_put_be16(&r[RESULT__SIGMA_SD0], (uint16_t)rtb_quantize((double)a->sigma_mm * 4.0, 0, 0xFFFF));
    rtb_put_be16(&r[RESULT__FINAL_CROSSTALK_CORRECTED_RANGE_MM_SD0], (uint16_t)rtb_quantize(raw, 0, 0xFFFF));
    rtb_put_be16(&r[RESULT__PEAK_SIGNAL_COUNT_RATE_CROSSTALK_CORRECTED_MCPS_SD0],
                 (uint16_t)rtb_quantize((double)a->signal_mcps * 128.0, 0, 0xFFFF));
    v->ranges++;
    v->ready = 1;
}

int rtb_vl53l1x_tick(rtb_vl53l1x *v, const rtb_vl53_answer *answer)
{
    rtb_ns now = rtb_now();
    if (answer != NULL && !v->due)
        rtb_fatal("VL53L1x %s: GO answers a measurement DONE did not say was due", PLACE[v->which]);
    if (v->due) {
        v->due = 0;
        if (v->phase == VL53_RANGING && v->measurement == v->due_for) {
            to(v, VL53_SW_STANDBY); /* answered: it completes; unanswered: it never does */
            if (answer != NULL)
                latch(v, answer);
        }
    }
    if (v->phase != VL53_RANGING)
        return 0;
    if (v->ends_at <= now)
        rtb_fatal("VL53L1x %s: a measurement ended between boundaries unreported", PLACE[v->which]);
    if (v->ends_at <= now + RTB_TICK_NS) {
        v->due = 1;
        v->due_for = v->measurement;
        return 1;
    }
    return 0;
}
