/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * The GPIO pin table (bsp/rtb_gpio.h).
 * STAGE: final in shape; the EXTI model it feeds is bsp/stdperiph.c's. */
#include <stddef.h>

#include "exchange.h"
#include "rtb.h"
#include "rtb_gpio.h"

/* ST's GPIOMode_TypeDef, GPIOOType_TypeDef and GPIOPuPd_TypeDef values */
enum { MODE_IN = 0, MODE_OUT = 1, MODE_AF = 2, MODE_AN = 3 };
enum { OTYPE_PP = 0, OTYPE_OD = 1 };
enum { PUPD_NOPULL = 0, PUPD_UP = 1, PUPD_DOWN = 2 };

typedef struct {
    uint8_t mode, otype, pupd;
    int8_t chip; /* the level a chip drives, or -1 */
    rtb_gpio_watch_fn watch;
    void *watch_arg;
} pin_state;

static pin_state pins[RTB_GPIO_PORTS][16];
static uint16_t odr[RTB_GPIO_PORTS];
static int8_t exti_route[16] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
static int initialised;

static void init_once(void)
{
    if (initialised)
        return;
    for (int p = 0; p < RTB_GPIO_PORTS; p++)
        for (int i = 0; i < 16; i++)
            pins[p][i].chip = -1;
    /* SYSCFG_EXTICR resets to port A on every line */
    for (int line = 0; line < 16; line++)
        exti_route[line] = RTB_PA;
    initialised = 1;
}

static int valid(int port, int pin) { return port >= 0 && port < RTB_GPIO_PORTS && pin >= 0 && pin < 16; }

int rtb_gpio_level(int port, int pin)
{
    init_once();
    if (!valid(port, pin))
        return 0;
    const pin_state *s = &pins[port][pin];
    int out = (odr[port] >> pin) & 1;
    if (s->mode == MODE_OUT && s->otype == OTYPE_PP)
        return out;
    if (s->mode == MODE_OUT && out == 0)
        return 0; /* open drain pulling low */
    if (s->chip >= 0)
        return s->chip;
    if (s->mode == MODE_OUT)
        return 1; /* open drain released: the board's pull-up */
    return s->pupd == PUPD_UP;
}

int rtb_gpio_is_output(int port, int pin)
{
    init_once();
    return valid(port, pin) && pins[port][pin].mode == MODE_OUT;
}

/* Level changes reach the EXTI model (bsp/stdperiph.c) when the pin's port is routed to its line */
static void level_changed(int port, int pin, int level)
{
    if (exti_route[pin] == port)
        rtb_exti_edge(pin, level);
}

void rtb_gpio_drive(int port, int pin, int level)
{
    init_once();
    if (!valid(port, pin))
        rtb_fatal("gpio: a chip drives P%c%d, which does not exist", 'A' + port, pin);
    int before = rtb_gpio_level(port, pin);
    pins[port][pin].chip = (int8_t)(level < 0 ? -1 : (level != 0));
    int after = rtb_gpio_level(port, pin);
    if (after != before)
        level_changed(port, pin, after);
}

void rtb_gpio_watch(int port, int pin, rtb_gpio_watch_fn fn, void *arg)
{
    init_once();
    if (!valid(port, pin))
        rtb_fatal("gpio: a watch on P%c%d, which does not exist", 'A' + port, pin);
    if (pins[port][pin].watch != NULL && fn != NULL)
        rtb_fatal("gpio: P%c%d already has a watcher", 'A' + port, pin);
    pins[port][pin].watch = fn;
    pins[port][pin].watch_arg = arg;
}

/* The firmware's side, through ST's GPIO calls (bsp/stdperiph.c) */
static void apply(int port, uint16_t new_odr, const pin_state *new_cfg, uint16_t cfg_pins)
{
    int before[16];
    for (int i = 0; i < 16; i++)
        before[i] = rtb_gpio_level(port, i);
    odr[port] = new_odr;
    for (int i = 0; i < 16; i++) {
        if (new_cfg != NULL && (cfg_pins >> i) & 1u) {
            pins[port][i].mode = new_cfg->mode;
            pins[port][i].otype = new_cfg->otype;
            pins[port][i].pupd = new_cfg->pupd;
        }
    }
    for (int i = 0; i < 16; i++) {
        int after = rtb_gpio_level(port, i);
        if (after == before[i])
            continue;
        if (pins[port][i].watch != NULL)
            pins[port][i].watch(port, i, after, pins[port][i].watch_arg);
        level_changed(port, i, after);
    }
}

void rtb_gpio_configure(int port, uint16_t pin_mask, int mode, int otype, int pupd)
{
    init_once();
    if (port < 0 || port >= RTB_GPIO_PORTS)
        return;
    pin_state cfg = {.mode = (uint8_t)mode, .otype = (uint8_t)otype, .pupd = (uint8_t)pupd};
    apply(port, odr[port], &cfg, pin_mask);
}

void rtb_gpio_write(int port, uint16_t set, uint16_t reset)
{
    init_once();
    if (port < 0 || port >= RTB_GPIO_PORTS)
        return;
    /* BSRR: a set bit wins over a reset bit of the same pin (RM0090 8.4.7) */
    apply(port, (uint16_t)((odr[port] & ~reset) | set), NULL, 0);
}

uint16_t rtb_gpio_read_input(int port)
{
    init_once();
    uint16_t idr = 0;
    if (port < 0 || port >= RTB_GPIO_PORTS)
        return 0;
    for (int i = 0; i < 16; i++)
        idr |= (uint16_t)(rtb_gpio_level(port, i) << i);
    return idr;
}

uint16_t rtb_gpio_read_output(int port)
{
    init_once();
    return (port >= 0 && port < RTB_GPIO_PORTS) ? odr[port] : 0;
}

void rtb_gpio_exti_route(int line, int port)
{
    init_once();
    if (line >= 0 && line < 16)
        exti_route[line] = (int8_t)port;
}

/* DONE's LED bits: an LED is lit when led.c drives its pin to the LED's active level (led.h: blue L active high, the
 * others active low); a pin not yet configured as an output lights nothing */
static int lit(int port, int pin, int active_level)
{
    return rtb_gpio_is_output(port, pin) && rtb_gpio_level(port, pin) == active_level;
}

uint32_t rtb_gpio_leds(void)
{
    uint32_t leds = 0;
    leds |= lit(RTB_PD, 2, 1) ? RTB_LED_BLUE_L : 0u;
    leds |= lit(RTB_PC, 1, 0) ? RTB_LED_GREEN_L : 0u;
    leds |= lit(RTB_PC, 0, 0) ? RTB_LED_RED_L : 0u;
    leds |= lit(RTB_PC, 2, 0) ? RTB_LED_GREEN_R : 0u;
    leds |= lit(RTB_PC, 3, 0) ? RTB_LED_RED_R : 0u;
    return leds;
}
