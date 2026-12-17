/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * The chip models as a whole: BMI088 (I2C3 0x69 gyro, 0x18 accelerometer), BMP3xx (I2C3 0x77), six
 * VL53L1x (I2C1, from 0x29), PCA9534 (I2C1 0x20), PMW3901 (SPI1, CS PB4), 24AA64 (I2C1 0x50) and the nRF51 (syslink
 * UART). Each lives in its own file under chips/ and attaches itself
 * to its bus (chips/rtb_bus.h). The firmware process calls only these.
 *
 * Power. The nRF51 and the decks' 1-wire memories are always powered while the drone is on. The rest sits on the
 * STM32's supply, which the nRF51's power management (chips/nrf51.c, pm.c) switches with the STM32's reset line: a
 * program powers it only while the STM32 runs the firmware. */
#ifndef RTB_CHIPS_H
#define RTB_CHIPS_H

#include "exchange.h"
#include "rtb_clock.h"

/* The STM32 at this power-on of the program, as the nRF51 holds its supply and reset line: the program's kind, the
 * STM32's or the nRF51 alone, for the whole program. chips.c holds it with its rail's state, made by
 * rtb_chips_power_on; the nRF51 and bsp/ ask rtb_chips_stm32_runs. */
enum rtb_stm32 {
    RTB_STM32_OFF,      /* unpowered, or held in reset (RTB's hold too): the program is the nRF51 alone */
    RTB_STM32_ON,       /* it runs the firmware, powered throughout since it last ran */
    RTB_STM32_POWER_ON, /* it runs the firmware, its supply having come up since it last ran: its RAM is lost */
};

/* Power-on, first: the parts always powered (the decks' 1-wire memories, then the nRF51, its state restored from the
 * persist area). Returns the STM32's state. bsp/main.c calls it before anything else of the board. */
enum rtb_stm32 rtb_chips_power_on(rtb_persist *persist);
/* Whether this program is the STM32's, its rail on yet or not */
int rtb_chips_stm32_runs(void);
/* Then, with the STM32 running: the chips on its supply, in a fixed order, the EEPROM's contents restored. A call in a
 * program that is the nRF51 alone, or a second call, ends the program. */
void rtb_chips_rail_on(rtb_persist *persist);

/* At each tick boundary n, after the exchange and before SysTick: the chips take GO(n)'s readings (in their own
 * formats and timing) and faults, the gyro schedules its INT3 edge, the VL53L1x chips due take their answers, and
 * the chips set DONE(n)'s vl53_due and power and the nRF51 its ACK. The port calls it. */
void rtb_chips_tick(const rtb_go *go, rtb_done *done);

/* The program is ending (any status): the chips save what persists, for a program that starts at `restart` on this
 * program's clock (the next tick boundary). */
void rtb_chips_save(rtb_persist *persist, rtb_ns restart);

#endif
