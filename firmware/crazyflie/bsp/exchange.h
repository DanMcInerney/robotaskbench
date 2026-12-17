/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * The world <-> firmware exchange, once per 1 ms tick.
 *
 * This header is the contract between the firmware process (bsp/exchange.c, the port that calls it, the chips that
 * read GO and fill DONE) and the world (rtb/robots/crazyflie/firmware.py). The records are fixed, simple records of
 * physical readings, PWM and radio bytes. Every field is little-endian, 4-byte aligned, with no implicit padding: the
 * _Static_asserts at the bottom pin each offset, and the Python side mirrors them with struct formats (below).
 * Change a layout and its Python mirror together.
 *
 * Transport (firmware/common/rtb_transport.h, which knows nothing of these records): one shared memory region
 * (rtb_exchange) and two wake-ups.
 * - Linux: the world passes three inherited descriptors: a memfd holding the region and two eventfds (Python 3.12's
 *   os.memfd_create and os.eventfd):  cf2-rtb --exchange-fd M --go-fd G --done-fd D [--drone N]
 * - Windows: named objects in the session's Local\ namespace, created by the world before it starts the firmware:
 *   a file mapping NAME, and auto-reset events NAME.go and NAME.done:  cf2-rtb.exe --exchange NAME [--drone N]
 * The region's header names the drone; --drone, if given, must say the same (a mismatch ends the process).
 * If prebuilt world images are ever distributed externally, the transport (common/rtb_transport.c and its Python side)
 * can switch to a pipe; the records stay as they are.
 * Standalone, with no transport named: cf2-rtb [--drone N] [--ticks N]. GO stays all zero and DONE goes nowhere;
 * with --ticks the firmware stops cleanly at tick boundary N (after DONE(N - 1)), exit code 0, and prints one line on
 * stdout: the tick, a hash of every DONE it wrote, and the task switches made (the firmware's e2e test reads it).
 *
 * A tick, n = 0, 1, 2, ... (simulated time n ms since power-on):
 * 1. The world writes GO(n): every field, then go.seq = n + 1 last (a release store), and signals the go wake-up.
 * 2. The firmware, blocked on that wake-up, reads GO(n) at its tick boundary: the port runs the exchange, then the
 *    chips take their readings (rtb_chips_tick), then xTaskIncrementTick, then the gyro's INT3 edge, then any nRF51
 *    packets due (§3).
 * 3. The firmware runs until its next tick boundary (every task blocked, the clock at (n + 1) ms), writes DONE(n):
 *    every field, then done.seq = n + 1 last, signals the done wake-up and blocks on the go wake-up at once.
 * 4. The world, which spins adaptively and then blocks on the done wake-up, with a 2 s wall deadline and the process
 *    watched (§3: `hung`, `crashed`), applies DONE(n)'s PWM for physics step [n, n + 1).
 * GO(n)'s readings are sampled at n. GO(0) is read at power-on, before any firmware code runs. A firmware that ends
 * (status != RUNNING) writes its last DONE with that status and exits with the status's exit code. After BOOTLOADER
 * or OFF the drone is off for the rest of the episode: the world starts nothing more, its motors are off and its
 * radio silent. After any other status the world restarts the program from power-on at the next tick (its tick 0 is
 * the world's n + 1), keeping `persist`; the program reads persist to come up as the board is (bsp/main.c): the STM32
 * running the firmware after the reset that status names, or after a power-on, or not running at all, the program
 * then being the nRF51 alone (DONE's `power` clear). A DONE that ends the program says no VL53L1x is due: the chips
 * end with it.
 * The world ends a run cleanly by writing go.seq = RTB_GO_STOP in place of GO(n) and signalling: the firmware exits at
 * once with code 0, writing nothing more. Any other exit, or none within the wall deadline, is the world's `crashed`
 * or `hung` (§3).
 *
 * Python mirror (struct, little-endian, no padding: "<" formats):
 *   header  "<16I"                     magic size_region size_go size_done size_persist drone boots decks reserved[8]
 *   go      "<2I 3f 3f 3f 2f 2I I" + 6 * "<4fI" + "<2I 32s 2I"
 *   done    "<2I Q" + 4 * "<4I" + "<I 2I 32s 2I 120s 3I"
 */
#ifndef RTB_EXCHANGE_H
#define RTB_EXCHANGE_H

#include <stddef.h>
#include <stdint.h>

#define RTB_EXCHANGE_MAGIC 0x46434252u /* "RBCF" */

#define RTB_ESB_MAX 32       /* ESB payload bytes (nRF51 ESB, 32 at most) */
#define RTB_VL53_COUNT 6
#define RTB_MOTOR_COUNT 4
#define RTB_MESSAGE_MAX 120

/* The six VL53L1x chips, by their place on the drone: one under the Flow v2, five on the Multi-ranger. */
enum rtb_vl53 {
    RTB_VL53_FLOW = 0, /* zranger2, pointing down */
    RTB_VL53_FRONT = 1,
    RTB_VL53_BACK = 2,
    RTB_VL53_UP = 3,
    RTB_VL53_LEFT = 4,
    RTB_VL53_RIGHT = 5,
};

/* What the world's ranger model saw for one chip's measurement. The chip (chips/vl53l1x.c) turns it into its result
 * registers (range, status, rates, SPADs). */
typedef struct {
    float distance_m;   /* to the target along the beam, the model's noise included; unused with no target, whose
                         * range the chip reports itself (RTB_VL53_NO_TARGET_RAW) */
    float signal_mcps;  /* return signal rate, mega counts per second */
    float ambient_mcps; /* ambient rate, mega counts per second */
    float sigma_mm;     /* the model's range sigma */
    uint32_t status;    /* the model's verdict, as the API's RangeStatus: RTB_VL53_VALID, or RTB_VL53_NO_TARGET */
} rtb_vl53_answer;

/* The answer's statuses, and what a VL53L1x's range register holds when it found no target: the one home of that rule.
 * - No target is RangeStatus 2, SIGNAL_FAIL, which the API's ConvertStatusLite makes of device status 4, MSRCNOTARGET
 *   (vl53l1_api.c; read): "device status 4".
 * - ST's API copies the chip's range register through its gain into RangeMilliMeter whatever the status, and writes
 *   no sentinel (vl53l1_api.c's SetSimpleData; read), so the register is what the drivers see.
 * - What it holds then: ST's staff, "when there is no target, we have to return something ... we chose 8192 minus the
 *   status register" (community.st.com, thread 126982; assumed for this chip, mode and API, which the thread does not
 *   name). With device status 4 that is 8188, which the API's gain makes 8040 mm: over zranger2.c's 5000 mm limit,
 *   so its filter never takes it, as the research has it ("raw range >= 5092", 5000 mm through the gain), and it is
 *   range.zrange's no-target reading. multiranger.c logs any status but valid as 32767 mm.
 * - Not 0 mm, which the chip model gave before 3 November 2026: zranger2.c feeds the filter a range of 0 m, and the
 *   height estimate falls through the floor in flight. */
#define RTB_VL53_VALID 0u
#define RTB_VL53_NO_TARGET 2u
#define RTB_VL53_NO_TARGET_RAW(device_status) (8192u - (device_status))

/* GO(n): world to firmware. Readings are physical, in the body frame (x forward, y left, z up), sampled at tick n. */
typedef struct {
    uint32_t seq;               /* n + 1; written last */
    uint32_t tick;              /* n */
    float specific_force[3];    /* m/s^2: what an ideal accelerometer reads (1 g up at rest), the IMU model's errors in */
    float angular_rate[3];      /* rad/s, the IMU model's errors in (always a seeded non-zero offset, §2) */
    float pressure_pa;          /* barometer */
    float temperature_c;        /* barometer die temperature */
    float vbat_v;               /* battery terminal voltage, as the nRF51's divider sees it */
    float flow_counts[2];       /* PMW3901 motion over this ms, in its counts, along its own x and y */
    uint32_t squal;             /* PMW3901 surface quality, 0..255 */
    uint32_t shutter;           /* PMW3901 shutter, 0..0xFFFF */
    uint32_t vl53_valid;        /* bit i: vl53[i] answers chip i, which DONE(n - 1) said finishes now */
    rtb_vl53_answer vl53[RTB_VL53_COUNT];
    uint32_t esb_len;           /* 0: no uplink this tick; else the uplink's payload length, 1..32 */
    uint32_t esb_flags;         /* reserved, 0 */
    uint8_t esb[RTB_ESB_MAX];   /* at most one ESB uplink per tick (the world plays the Crazyradio, §6) */
    uint32_t faults;            /* RTB_FAULT_* bits: hardware faults the world injects, held while set */
    uint32_t launcher;          /* RTB_LAUNCHER_* bits: the launcher deck's two switches (chips/launcher.c); 0 unless
                                 * the header's decks has RTB_DECK_LAUNCHER */
} rtb_go;
/* GO's faults. A fault on a part the board has not powered (the STM32's rail off) has no effect. */
#define RTB_FAULT_INT3_CHATTER 1u /* the BMI088 gyro's INT3 line (PC14) chatters: chips/bmi088.c */
/* GO's launcher: each bit a switch on the launcher deck that is closed, so its pin reads high */
#define RTB_LAUNCHER_COCKED 1u    /* the hammer is cocked: IO2 (PB5) */
#define RTB_LAUNCHER_CHAMBERED 2u /* a BB is in the chamber: IO4 (PC12) */

/* One timer channel as the firmware left it (bsp/stdperiph.c records TIM_TimeBaseInit, TIM_OCxInit,
 * TIM_SetCompareN, TIM_Cmd, TIM_CtrlPWMOutputs). Duty is ccr / (arr + 1) while all three enable bits are set. */
typedef struct {
    uint32_t ccr;
    uint32_t arr;
    uint32_t psc;
    uint32_t enable; /* RTB_TIM_COUNTING | RTB_TIM_OUTPUT | RTB_TIM_MAIN_OUTPUT */
} rtb_motor_channel;
#define RTB_TIM_COUNTING 1u    /* TIM_Cmd(ENABLE) */
#define RTB_TIM_OUTPUT 2u      /* TIM_OCxInit with TIM_OutputState_Enable */
#define RTB_TIM_MAIN_OUTPUT 4u /* TIM_CtrlPWMOutputs(ENABLE), or always set on a general-purpose timer */

/* The firmware's status. Anything but RUNNING ends the process with the matching exit code. */
enum rtb_status {
    RTB_STATUS_RUNNING = 0,
    RTB_STATUS_ASSERT = 1,     /* cfassert's assertFail, then its NVIC_SystemReset; message: "file:line" or text */
    RTB_STATUS_WATCHDOG = 2,   /* the IWDG expired in simulated time */
    RTB_STATUS_RESET = 3,      /* NVIC_SystemReset with no assert recorded */
    RTB_STATUS_BOOTLOADER = 4, /* the firmware entered the bootloader (USB DFU) or the nRF51 rebooted it there */
    RTB_STATUS_POWER = 5,      /* the nRF51 switched the STM32's power (SYSOFF, PM_ONOFF_STM_OFF, SYSON, its own reset) */
    RTB_STATUS_OFF = 6,        /* the nRF51 turned the whole drone off (ALLOFF, PM_ONOFF_SWITCHOFF) */
    RTB_STATUS_RELEASED = 7,   /* RTB's hold after failed starts ended (chips/nrf51.c): the STM32 starts; no fault */
};
#define RTB_EXIT_CODE(status) (40 + (status)) /* the process's exit code for a status; any other exit is `crashed` */
#define RTB_EXIT_STOPPED 0                    /* the world (or --ticks) ended the run: go.seq = RTB_GO_STOP */
#define RTB_GO_STOP 0xFFFFFFFFu               /* go.seq: end the run (rtb_transport.h's RTB_TRANSPORT_STOP) */

/* The four motor channels, by motors_def.c's map for the CF2's brushed motors. */
enum rtb_motor { RTB_M1 = 0 /* TIM2 CH2 */, RTB_M2 = 1 /* TIM2 CH4 */, RTB_M3 = 2 /* TIM2 CH1 */, RTB_M4 = 3 /* TIM4 CH4 */ };

/* LED pins, as led.c drives them (bit set: the pin is driven high; led.c's polarity applies). */
enum rtb_led_bit {
    RTB_LED_BLUE_L = 1u << 0,  /* PD2 */
    RTB_LED_GREEN_L = 1u << 1, /* PC1 */
    RTB_LED_RED_L = 1u << 2,   /* PC0 */
    RTB_LED_GREEN_R = 1u << 3, /* PC2 */
    RTB_LED_RED_R = 1u << 4,   /* PC3 */
};

/* DONE(n): firmware to world, at the end of tick n. */
typedef struct {
    uint32_t seq;                 /* = the GO's seq it answers; written last */
    uint32_t tick;                /* n */
    uint64_t now_ns;              /* the firmware's simulated clock when DONE was written (diagnostic) */
    rtb_motor_channel motor[RTB_MOTOR_COUNT];
    uint32_t leds;                /* rtb_led_bit */
    uint32_t ack_present;         /* 1: this tick's uplink was answered (an ESB ACK); 0: no uplink, no ACK */
    uint32_t ack_len;             /* the ACK's payload length, 0..32 (an empty ACK is 0) */
    uint8_t ack[RTB_ESB_MAX];     /* the ACK's payload: the head of the nRF51's TX queue when the uplink arrived */
    uint32_t vl53_due;            /* bit i: chip i finishes a measurement at n + 1, so GO(n + 1) carries its answer */
    uint32_t status;              /* enum rtb_status */
    char message[RTB_MESSAGE_MAX];/* NUL-terminated; for RTB_STATUS_ASSERT, cfassert's file and line or text */
    uint32_t power;               /* RTB_POWER_* bits */
    uint32_t launcher;            /* 1: the launcher's cam motor ran during tick n (IO1, PB8, driven high at any time
                                   * in it); 0 always without the launcher deck */
    uint32_t reserved1;           /* 0: keeps the size a multiple of now_ns's 8-byte alignment (-malign-double) */
} rtb_done;
#define RTB_POWER_STM32 1u /* the STM32 runs the firmware; clear while the program is the nRF51 alone */

/* The header's decks: a deck fitted besides the two every case has. Its 1-wire memory is on the bus (chips/ds28e05.c)
 * and its chips on the board (chips/chips.c). A firmware without its driver finds it and leaves it alone, as
 * Bitcraze's does a deck it has no driver for. */
#define RTB_DECK_LAUNCHER 1u /* RTB's launcher deck (chips/launcher.c; launcher/ holds its owner's driver) */

/* What survives a firmware restart within an episode, as on the drone: the EEPROM, the .nzds RAM section (cfassert's
 * snapshot, which a reset leaves in place and a power-on loses) and the nRF51, which keeps running while the STM32
 * resets or is unpowered, with its power state and pending deadlines. The world sets it up once per episode (eeprom
 * all 0xFF, the rest 0) and never interprets it. */
#define RTB_PERSIST_EEPROM 8192 /* 24AA64: 8 KB */
#define RTB_PERSIST_NZDS 256
#define RTB_PERSIST_NRF51 4096
typedef struct {
    uint32_t valid;                        /* RTB_PERSIST_* bits: which parts a previous boot left */
    uint32_t reset_cause;                  /* enum rtb_status the STM32's last run ended with (0: it has not run) */
    uint32_t reserved[14];
    uint8_t eeprom[RTB_PERSIST_EEPROM];    /* chips/eeprom_24aa64.c's memory */
    uint8_t nzds[RTB_PERSIST_NZDS];        /* the .nzds section, restored at boot by bsp/main.c, saved at each end */
    uint8_t nrf51[RTB_PERSIST_NRF51];      /* chips/nrf51.c's state, opaque to everything else */
} rtb_persist;
#define RTB_PERSIST_NZDS_VALID 1u
#define RTB_PERSIST_NRF51_VALID 2u

/* The whole region. The world fills the header before it starts the firmware; the firmware checks the magic
 * and all sizes, and ends with a clear error on a mismatch. go and done sit on their own cache lines. */
typedef struct {
    uint32_t magic;          /* RTB_EXCHANGE_MAGIC */
    uint32_t size_region;    /* sizeof(rtb_exchange) */
    uint32_t size_go;        /* sizeof(rtb_go) */
    uint32_t size_done;      /* sizeof(rtb_done) */
    uint32_t size_persist;   /* sizeof(rtb_persist) */
    uint32_t drone;          /* which drone of the episode: sets the unique ID in system memory (bsp/main.c) */
    uint32_t boots;          /* how many times the world has started the firmware this episode, this one included */
    uint32_t decks;          /* RTB_DECK_* bits: the decks fitted besides the Flow v2 and the Multi-ranger */
    uint32_t reserved0[8];
    rtb_go go;
    uint8_t pad_go[320 - 64 - sizeof(rtb_go)];
    rtb_done done;
    rtb_persist persist;
} rtb_exchange;

_Static_assert(sizeof(rtb_vl53_answer) == 20, "rtb_vl53_answer");
_Static_assert(sizeof(rtb_go) == 232, "rtb_go");
_Static_assert(offsetof(rtb_go, vl53) == 64, "rtb_go.vl53");
_Static_assert(offsetof(rtb_go, esb) == 192, "rtb_go.esb");
_Static_assert(offsetof(rtb_go, faults) == 224, "rtb_go.faults");
_Static_assert(offsetof(rtb_go, launcher) == 228, "rtb_go.launcher");
_Static_assert(sizeof(rtb_motor_channel) == 16, "rtb_motor_channel");
_Static_assert(sizeof(rtb_done) == 264, "rtb_done");
_Static_assert(offsetof(rtb_done, motor) == 16, "rtb_done.motor");
_Static_assert(offsetof(rtb_done, ack) == 92, "rtb_done.ack");
_Static_assert(offsetof(rtb_done, message) == 132, "rtb_done.message");
_Static_assert(offsetof(rtb_done, power) == 252, "rtb_done.power");
_Static_assert(offsetof(rtb_done, launcher) == 256, "rtb_done.launcher");
_Static_assert(sizeof(rtb_persist) == 64 + 8192 + 256 + 4096, "rtb_persist");
_Static_assert(offsetof(rtb_exchange, go) == 64, "rtb_exchange.go");
_Static_assert(offsetof(rtb_exchange, done) == 320, "rtb_exchange.done");
_Static_assert(offsetof(rtb_exchange, persist) == 584, "rtb_exchange.persist");

/* The firmware's side (bsp/exchange.c) */

/* Opens the region from the command line (above); returns 0, or ends the process with a clear error. Without a
 * transport the firmware runs alone ("bench without a world"): GO stays all zero and DONE goes nowhere. */
int rtb_exchange_open(int argc, char **argv);
/* The region, for main.c (header, persist) and the chips (GO's readings, DONE's fields). */
rtb_exchange *rtb_exchange_region(void);
/* At tick boundary n: writes DONE(n - 1) (for n > 0), waits for GO(n), and hands it to the chips (rtb_chips_tick).
 * The port calls it, nothing else; a STOP (or standalone --ticks reaching n) ends the process with code 0 here. */
void rtb_exchange_tick(uint32_t n);
/* The firmware is ending with `status` (not RUNNING): writes the last DONE with it and the message, then exits with
 * RTB_EXIT_CODE(status). Never returns. */
__attribute__((noreturn)) void rtb_exchange_end(enum rtb_status status, const char *message);

#endif
