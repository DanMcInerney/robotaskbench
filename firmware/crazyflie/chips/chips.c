/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * The board: every chip the drone carries, powered on in a fixed order and wired together, and GO's readings checked
 * once at the boundary before any chip takes them (chips/rtb_chips.h). Each chip is its own file
 * (chips/models.h).
 *
 * Power-on order (it fixes the attach order on each bus, so a run is the same every time):
 * - always: the decks' 1-wire memories, then the nRF51, which scans them at its own power-on; the nRF51 says whether
 *   the STM32 runs, and only then is the rest powered, on the STM32's supply (rtb_chips.h):
 * - the BMI088 and BMP3xx on I2C3, the 24AA64 on I2C1;
 * - the Flow v2: its VL53L1x (XSHUT held high on the deck, assumed) and its PMW3901;
 * - the Multi-ranger: the PCA9534, then its five VL53L1x, each XSHUT wired to its pin (multiranger.c: front P4,
 *   back P1, up P0, left P6, right P2) and starting at that pin's power-on level;
 * - the launcher deck's pins, which do nothing unless the header's decks has RTB_DECK_LAUNCHER. */
#include <math.h>
#include <string.h>

#include "models.h"
#include "rtb.h"
#include "rtb_bus.h"
#include "rtb_chips.h"

static const struct {
    int which; /* exchange.h's rtb_vl53 */
    int pin;   /* PCA9534 pin */
} multiranger[] = {
    {RTB_VL53_FRONT, 4}, {RTB_VL53_BACK, 1}, {RTB_VL53_UP, 0}, {RTB_VL53_LEFT, 6}, {RTB_VL53_RIGHT, 2},
};

static rtb_vl53l1x *rangers[RTB_VL53_COUNT];
/* The program and its rail, the one copy: NRF51_ALONE (the nRF51's answer at its power-on was RTB_STM32_OFF, and so
 * before it), or the STM32's program, its rail first OFF and then ON. rtb_chips_power_on makes it from the nRF51's
 * answer; rtb_chips_rail_on makes the one move, RAIL_OFF to RAIL_ON, before the clock starts. Only RAIL_ON ticks and
 * saves the chips on the STM32's supply. */
enum chips_program { CHIPS_NRF51_ALONE, CHIPS_RAIL_OFF, CHIPS_RAIL_ON };
static enum chips_program program;

static const char *const PROGRAM_NAMES[] = {"NRF51_ALONE", "RAIL_OFF", "RAIL_ON"}; /* for the refusals */

static int launcher_fitted(void) { return (rtb_exchange_region()->decks & RTB_DECK_LAUNCHER) != 0; }

enum rtb_stm32 rtb_chips_power_on(rtb_persist *persist)
{
    uint32_t decks = rtb_exchange_region()->decks;
    if (decks & ~RTB_DECK_LAUNCHER)
        rtb_fatal("chips: the header's decks 0x%x names decks that are not modelled", (unsigned)decks);
    rtb_ds28e05_power_on();
    enum rtb_stm32 stm32 = rtb_nrf51_power_on(persist);
    program = stm32 == RTB_STM32_OFF ? CHIPS_NRF51_ALONE : CHIPS_RAIL_OFF;
    return stm32;
}

int rtb_chips_stm32_runs(void) { return program != CHIPS_NRF51_ALONE; }

void rtb_chips_rail_on(rtb_persist *persist)
{
    if (program != CHIPS_RAIL_OFF)
        rtb_no_move("chips", RTB_NAMES(PROGRAM_NAMES), (int)program, CHIPS_RAIL_ON);
    rtb_bmi088_power_on();
    rtb_bmp3xx_power_on();
    rtb_eeprom_power_on(persist);
    rangers[RTB_VL53_FLOW] = rtb_vl53l1x_power_on(RTB_VL53_FLOW, 1);
    rtb_pmw3901_power_on();
    rtb_pca9534_power_on();
    for (size_t i = 0; i < sizeof(multiranger) / sizeof(multiranger[0]); i++) {
        int which = multiranger[i].which;
        rangers[which] = rtb_vl53l1x_power_on(which, 1 /* the pin's power-on level: an input, pulled up */);
        rtb_pca9534_wire(multiranger[i].pin, rtb_vl53l1x_xshut, rangers[which]);
    }
    rtb_launcher_power_on(launcher_fitted());
    program = CHIPS_RAIL_ON;
}

/* GO comes from another process: every reading is checked here, once, so the chips can take them as they are */
static void check_finite(const char *field, const float *v, int n)
{
    for (int i = 0; i < n; i++)
        if (!isfinite(v[i]))
            rtb_fatal("chips: GO(%s[%d]) is not finite", field, i);
}

static void check_go(const rtb_go *go)
{
    check_finite("specific_force", go->specific_force, 3);
    check_finite("angular_rate", go->angular_rate, 3);
    check_finite("pressure_pa", &go->pressure_pa, 1);
    check_finite("temperature_c", &go->temperature_c, 1);
    check_finite("vbat_v", &go->vbat_v, 1);
    check_finite("flow_counts", go->flow_counts, 2);
    if (go->vl53_valid >> RTB_VL53_COUNT)
        rtb_fatal("chips: GO's vl53_valid 0x%x names chips that do not exist", (unsigned)go->vl53_valid);
    for (int i = 0; i < RTB_VL53_COUNT; i++)
        if (go->vl53_valid & (1u << i)) {
            const rtb_vl53_answer *a = &go->vl53[i];
            const float v[4] = {a->distance_m, a->signal_mcps, a->ambient_mcps, a->sigma_mm};
            check_finite("vl53", v, 4);
        }
    if (go->esb_len > RTB_ESB_MAX)
        rtb_fatal("chips: GO's ESB uplink is %u bytes, over %u", (unsigned)go->esb_len, (unsigned)RTB_ESB_MAX);
    if (go->esb_flags != 0)
        rtb_fatal("chips: GO's esb_flags 0x%x (reserved, 0)", (unsigned)go->esb_flags);
    if (go->faults & ~RTB_FAULT_INT3_CHATTER)
        rtb_fatal("chips: GO's faults 0x%x name faults that are not modelled", (unsigned)go->faults);
    if (go->launcher & ~(RTB_LAUNCHER_COCKED | RTB_LAUNCHER_CHAMBERED))
        rtb_fatal("chips: GO's launcher 0x%x names switches the deck does not have", (unsigned)go->launcher);
    if (go->launcher && !launcher_fitted())
        rtb_fatal("chips: GO's launcher 0x%x, but no launcher deck is fitted", (unsigned)go->launcher);
    if (program != CHIPS_RAIL_ON && go->vl53_valid)
        rtb_fatal("chips: GO answers VL53L1x measurements while the STM32's supply is off");
}

void rtb_chips_tick(const rtb_go *go, rtb_done *done)
{
    check_go(go);
    if (program == CHIPS_RAIL_ON) {
        done->power = RTB_POWER_STM32;
        rtb_bmi088_tick(go);
        rtb_bmp3xx_tick(go);
        rtb_pmw3901_tick(go);
        for (int i = 0; i < RTB_VL53_COUNT; i++)
            if (rtb_vl53l1x_tick(rangers[i], (go->vl53_valid & (1u << i)) ? &go->vl53[i] : NULL))
                done->vl53_due |= 1u << i;
        rtb_launcher_tick(go, done);
    }
    rtb_nrf51_tick(go, done); /* last: its main loop may switch the STM32's power, which ends the program */
}

void rtb_chips_save(rtb_persist *persist, rtb_ns restart)
{
    if (program == CHIPS_RAIL_ON)
        rtb_eeprom_save(persist);
    rtb_nrf51_save(persist, restart);
}
