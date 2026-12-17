/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * What the board's models take from GO and give to DONE (bsp/exchange.h), at each turn: the exchange (bsp/exchange.c)
 * calls these two, and the IMU's counts for its stop line, and nothing else of the models. */
#ifndef RTB_MODELS_H
#define RTB_MODELS_H

#include "exchange.h"

/* GO(TICK, n), read at tick boundary n: the buttons (port/hal_gpio.c), the pack voltage (port/hal_adc.c), the IMU's
 * readings (chips/icm20648.c). A RESUME's readings are not read: a tick's readings are sampled at its start. */
void rtb_models_tick(const rtb_go *go);
/* Every DONE: the outputs as they stand (port/hal_gpio.c) */
void rtb_models_done(rtb_done *done);

/* The parts each model owns */
void rtb_gpio_tick(const rtb_go *go);
void rtb_gpio_done(rtb_done *done);
void rtb_adc_tick(const rtb_go *go);
void rtb_icm20648_tick(const rtb_go *go);
/* The USB device (port/usb_cdc.c): a TICK GO's rx, each segment an event at its stamp; the SOF at a tick boundary,
 * before DONE(TICK) is published, which puts the IN transfer it starts in that DONE's tx */
void rtb_usb_tick(const rtb_go *go);
void rtb_usb_sof(rtb_done *done);

/* The IMU on SPI1 (chips/icm20648.c): chip select falling and rising, and one byte each way while selected */
void rtb_icm20648_select(int selected);
uint8_t rtb_icm20648_transfer(uint8_t mosi);
/* What the firmware read of the IMU since power-on, one count a transaction: WHO_AM_I, the data registers, and the
 * tick of the last data read */
typedef struct {
    uint32_t who_am_i, data, last_data_tick;
} rtb_icm20648_counts;
rtb_icm20648_counts rtb_icm20648_read_counts(void);

/* The board's nets the GPIO model knows by name (port/hal_gpio.c) */
int rtb_gpio_dxl_power(void);

#endif
