/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * The GPIO pin table: the level on every pin of ports A to E, whoever drives it. Owned by bsp/gpio.c; the firmware side is ST's GPIO calls in
 * bsp/stdperiph.c, the other side is the chips.
 *
 * - The firmware drives its output pins (GPIO_SetBits, GPIO_WriteBit, ...): the Flow deck's CS on PB4 (IO3), the
 *   LEDs, the Multi-ranger's XSHUTs go through the PCA9534 instead. Chips read them with rtb_gpio_level, or watch them
 *   with rtb_gpio_watch to see edges (an SPI chip's CS).
 * - A chip drives an input pin with rtb_gpio_drive: the BMI088 gyro's INT3 to PC14. The EXTI model detects the edge
 *   (SYSCFG_EXTILineConfig routes the pin, EXTI_Init sets the line's trigger and mask), sets the line's pending bit
 *   and raises the NVIC line (EXTI14 -> EXTI15_10_IRQn); Bitcraze's exti.c (kept) then calls EXTI14_Callback,
 *   which sensors.c defines.
 * - A pin nobody drives reads its pull (GPIO_PuPd_UP high, DOWN and NOPULL low).
 * DONE's LED bits come from here (bsp/exchange.h, rtb_led_bit). */
#ifndef RTB_GPIO_H
#define RTB_GPIO_H

#include <stdint.h>

enum rtb_port_id { RTB_PA = 0, RTB_PB, RTB_PC, RTB_PD, RTB_PE, RTB_GPIO_PORTS };

/* The level on a pin now: the firmware's output if it drives the pin, else the chip's, else the pull. */
int rtb_gpio_level(int port, int pin);
/* 1 if the firmware has configured the pin as a push-pull or open-drain output. */
int rtb_gpio_is_output(int port, int pin);

/* A chip drives (level 0/1) or releases (level -1) an input pin. An edge runs the EXTI model at once: from task
 * context the interrupt is delivered before this returns, if it may be taken (port/rtb_port.h). */
void rtb_gpio_drive(int port, int pin, int level);

/* Called after every change the firmware makes to the pin's level (not for chip drives). One watcher per pin. */
typedef void (*rtb_gpio_watch_fn)(int port, int pin, int level, void *arg);
void rtb_gpio_watch(int port, int pin, rtb_gpio_watch_fn fn, void *arg);

/* For bsp/stdperiph.c: the GPIO calls' effect on the table, by port index. */
void rtb_gpio_configure(int port, uint16_t pins, int mode, int otype, int pupd);
void rtb_gpio_write(int port, uint16_t set, uint16_t reset);
uint16_t rtb_gpio_read_input(int port);
uint16_t rtb_gpio_read_output(int port);
/* The EXTI model's routing: line -> port (SYSCFG_EXTILineConfig) */
void rtb_gpio_exti_route(int line, int port);
/* DONE's LED bits */
uint32_t rtb_gpio_leds(void);

/* The EXTI model's input (bsp/stdperiph.c): the level on the pin routed to `line` changed to `level`. It sets the
 * line's pending bit if the line is unmasked and triggers on that edge, and raises the line's NVIC interrupt. */
void rtb_exti_edge(int line, int level);

#endif
