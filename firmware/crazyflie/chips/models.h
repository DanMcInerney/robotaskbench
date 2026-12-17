/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * The chip models as the board (chips/chips.c) sees them: each model's power-on, its share of a tick, and the wires
 * between chips. One file per part implements its block; nothing else calls them. */
#ifndef RTB_CHIP_MODELS_H
#define RTB_CHIP_MODELS_H

#include <stdint.h>

#include "exchange.h"
#include "rtb_chips.h"
#include "rtb_clock.h"

/* bmi088.c: the BMI088's gyro (I2C3 0x69) and accelerometer (0x18). A tick is a new sample of each; the gyro's
 * data-ready pulse on INT3 (PC14) follows at the same instant, after the tick's SysTick. GO's RTB_FAULT_INT3_CHATTER
 * makes INT3 chatter while it is set. */
void rtb_bmi088_power_on(void);
void rtb_bmi088_tick(const rtb_go *go);

/* bmp3xx.c: the barometer (I2C3 0x77). A tick may be a conversion, at the rate its ODR register sets. */
void rtb_bmp3xx_power_on(void);
void rtb_bmp3xx_tick(const rtb_go *go);

/* eeprom_24aa64.c: the configuration EEPROM (I2C1 0x50), its memory kept in the persist area. */
void rtb_eeprom_power_on(rtb_persist *persist);
void rtb_eeprom_save(rtb_persist *persist);

/* pca9534.c: the Multi-ranger's I/O expander (I2C1 0x20). A pin wired to a chip is told every change of its level:
 * an output's latch, or the board's pull-up (`pulled_up`) while the pin is an input. */
typedef void (*rtb_pin_fn)(void *arg, int level);
void rtb_pca9534_power_on(void);
void rtb_pca9534_wire(int pin, rtb_pin_fn fn, void *arg);

/* vl53l1x.c: one ToF ranger (I2C1, 0x29 at power-on), `which` its place (exchange.h's rtb_vl53). XSHUT low holds it
 * in reset. At each tick boundary n: `answer` is GO(n)'s answer for it (NULL if none); returns 1 if a measurement
 * ends in (n, n + 1] ms, for DONE(n)'s vl53_due. */
typedef struct rtb_vl53l1x rtb_vl53l1x;
rtb_vl53l1x *rtb_vl53l1x_power_on(int which, int xshut);
void rtb_vl53l1x_xshut(void *chip, int level); /* an rtb_pin_fn */
int rtb_vl53l1x_tick(rtb_vl53l1x *chip, const rtb_vl53_answer *answer);

/* pmw3901.c: the Flow v2's optical flow sensor (SPI1, CS on PB4). A tick adds the world's motion counts. */
void rtb_pmw3901_power_on(void);
void rtb_pmw3901_tick(const rtb_go *go);

/* launcher.c: the launcher deck's three pins (IO1 the cam motor, IO2 cocked, IO4 chambered), on the STM32's rail;
 * `fitted`: the header's decks has RTB_DECK_LAUNCHER, else it does nothing. A tick drives the two switches from GO and
 * starts DONE's launcher at the motor's level. */
void rtb_launcher_power_on(int fitted);
void rtb_launcher_tick(const rtb_go *go, rtb_done *done);

/* ds28e05.c: the decks' 1-wire memories, in the order the nRF51's 1-wire search finds them (Flow v2, Multi-ranger,
 * then the launcher deck's when it is fitted). Reads past the memory return 0xFF. */
#define RTB_DS28E05_MAX 3
#define RTB_DS28E05_SIZE 112
int rtb_ds28e05_count(void); /* the memories on the bus: 2, or 3 with the launcher deck */
void rtb_ds28e05_power_on(void);
void rtb_ds28e05_rom(int which, uint8_t rom[8]);
void rtb_ds28e05_read(int which, uint32_t address, uint8_t *out, uint32_t len);

/* nrf51.c: the radio and power-management MCU, at the syslink UART (chips/rtb_bus.h's rtb_nrf51_receive is its
 * other end) and at the radio (GO's uplink, DONE's ACK), with the decks' memories on its 1-wire bus (power them on
 * first). It keeps running while the STM32 resets or is unpowered, so its state persists; it switches the STM32's
 * supply and reset line (rtb_chips.h). Its power-on says what the STM32 is at this program's start. A tick: its radio
 * takes GO's uplink and answers into DONE, then its main loop passes, which may end the program (exchange.h's
 * RTB_STATUS_POWER, RTB_STATUS_OFF and RTB_STATUS_RELEASED). Its save is for a program starting at `restart` on this
 * program's clock. */
enum rtb_stm32 rtb_nrf51_power_on(rtb_persist *persist);
void rtb_nrf51_tick(const rtb_go *go, rtb_done *done);
void rtb_nrf51_save(rtb_persist *persist, rtb_ns restart);

#endif
