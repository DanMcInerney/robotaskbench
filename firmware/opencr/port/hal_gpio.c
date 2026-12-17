/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * The GPIO ports (ST HAL 1.2.6's stm32f7xx_hal_gpio.c contract) and the board's nets on them. A port's registers are ST's struct in the mapped memory: HAL_GPIO_Init writes MODER, OTYPER
 * and PUPDR as ST's does, HAL_GPIO_WritePin sets ODR's bit, and a read returns what the pin carries:
 * - an output, or a pin in an alternate function, its own driven level (so Dynamixel2Arduino's direction-pin spins end
 *   at once);
 * - an input the board drives: the push switches (pins 34 and 35, to 3.3 V when pressed, pulled down otherwise; GO's
 *   buttons);
 * - any other input, its pull: an INPUT_PULLUP with nothing attached reads high (OLLO's ports 3 and 4, review fix
 *   4), a floating one reads low (assumed: an unwired input's level is the board's noise; research question 6).
 * The nets the world sees (DONE): the user LEDs and the status LED (lit when an output driven low), the buzzer's
 * edges and level, the DXL power enable. The IMU's chip select (pin 28) goes to the chip (chips/icm20648.c). Pins
 * are found by ROBOTIS's own map (variant.cpp's g_Pin2PortMapArray). EXTI interrupts are not raised: no input the
 * Burger watches changes by interrupt (HAL_GPIO_EXTI_IRQHandler is reached only by an attachInterrupt the sketch
 * never makes). */
#include "stm32f7xx_hal.h"
#include "variant.h"

#include "exchange.h"
#include "rtb_fatal.h"
#include "rtb_models.h"
#include "rtb_port.h"

#define PORTS 11 /* GPIOA..GPIOK */

static uint16_t driven_high[PORTS], driven[PORTS]; /* inputs the board drives: their level, and which are driven */
static uint32_t buzzer_edges, buzzer_level;

static int port_index(const GPIO_TypeDef *port)
{
    uintptr_t a = (uintptr_t)port;
    if (a < GPIOA_BASE || a > GPIOK_BASE || (a - GPIOA_BASE) % 0x400u)
        rtb_fatal("GPIO: no port at %p", (const void *)port);
    return (int)((a - GPIOA_BASE) / 0x400u);
}

/* A board pin's port and bit, by ROBOTIS's map */
static void pin_of(int arduino_pin, GPIO_TypeDef **port, uint16_t *bit)
{
    *port = g_Pin2PortMapArray[arduino_pin].GPIOx_Port;
    *bit = (uint16_t)g_Pin2PortMapArray[arduino_pin].Pin_abstraction;
}

static int is_pin(int arduino_pin, const GPIO_TypeDef *port, uint16_t bits)
{
    GPIO_TypeDef *p;
    uint16_t b;
    pin_of(arduino_pin, &p, &b);
    return p == port && (bits & b);
}

static int level(GPIO_TypeDef *port, uint16_t bit)
{
    int i = port_index(port);
    int n = __builtin_ctz(bit);
    uint32_t mode = (port->MODER >> (2 * n)) & 3u;
    if (mode == 1u || mode == 2u) /* output, alternate function */
        return (port->ODR & bit) != 0;
    if (driven[i] & bit)
        return (driven_high[i] & bit) != 0;
    return ((port->PUPDR >> (2 * n)) & 3u) == 1u; /* pull-up */
}

static int pin_level(int arduino_pin)
{
    GPIO_TypeDef *p;
    uint16_t b;
    pin_of(arduino_pin, &p, &b);
    return level(p, b);
}

void HAL_GPIO_Init(GPIO_TypeDef *GPIOx, GPIO_InitTypeDef *GPIO_Init)
{
    rtb_port_io();
    port_index(GPIOx);
    for (uint32_t n = 0; n < 16; n++) {
        if (!(GPIO_Init->Pin & (1u << n)))
            continue;
        uint32_t mode = GPIO_Init->Mode & 3u; /* GPIO_MODE: input 0, output 1, AF 2, analog 3 */
        GPIOx->MODER = (GPIOx->MODER & ~(3u << (2 * n))) | (mode << (2 * n));
        GPIOx->OTYPER = (GPIOx->OTYPER & ~(1u << n)) | (((GPIO_Init->Mode >> 4) & 1u) << n);
        GPIOx->PUPDR = (GPIOx->PUPDR & ~(3u << (2 * n))) | ((GPIO_Init->Pull & 3u) << (2 * n));
        GPIOx->OSPEEDR = (GPIOx->OSPEEDR & ~(3u << (2 * n))) | ((GPIO_Init->Speed & 3u) << (2 * n));
    }
}

void HAL_GPIO_DeInit(GPIO_TypeDef *GPIOx, uint32_t GPIO_Pin)
{
    rtb_port_io();
    port_index(GPIOx);
    for (uint32_t n = 0; n < 16; n++) {
        if (!(GPIO_Pin & (1u << n)))
            continue;
        GPIOx->MODER &= ~(3u << (2 * n));
        GPIOx->OTYPER &= ~(1u << n);
        GPIOx->PUPDR &= ~(3u << (2 * n));
        GPIOx->OSPEEDR &= ~(3u << (2 * n));
    }
}

GPIO_PinState HAL_GPIO_ReadPin(GPIO_TypeDef *GPIOx, uint16_t GPIO_Pin)
{
    /* a read: not I/O (rtb_port.h) */
    return level(GPIOx, GPIO_Pin) ? GPIO_PIN_SET : GPIO_PIN_RESET;
}

void HAL_GPIO_WritePin(GPIO_TypeDef *GPIOx, uint16_t GPIO_Pin, GPIO_PinState PinState)
{
    rtb_port_io();
    int buzzer = is_pin(BDPIN_BUZZER, GPIOx, GPIO_Pin), was = buzzer ? pin_level(BDPIN_BUZZER) : 0;
    if (PinState != GPIO_PIN_RESET)
        GPIOx->ODR |= GPIO_Pin;
    else
        GPIOx->ODR &= ~(uint32_t)GPIO_Pin;
    if (buzzer && pin_level(BDPIN_BUZZER) != was)
        buzzer_edges++;
    if (is_pin(BDPIN_SPI_CS_IMU, GPIOx, GPIO_Pin))
        rtb_icm20648_select(!pin_level(BDPIN_SPI_CS_IMU));
}

void HAL_GPIO_EXTI_IRQHandler(uint16_t GPIO_Pin)
{
    (void)GPIO_Pin;
    rtb_fatal("an EXTI interrupt: the GPIO model raises none");
}

/* ---- the exchange's side */

static void drive(int arduino_pin, int high)
{
    GPIO_TypeDef *p;
    uint16_t b;
    pin_of(arduino_pin, &p, &b);
    int i = port_index(p);
    driven[i] |= b;
    if (high)
        driven_high[i] |= b;
    else
        driven_high[i] &= (uint16_t)~b;
}

void rtb_gpio_tick(const rtb_go *go)
{
    drive(BDPIN_PUSH_SW_1, (go->buttons & RTB_BUTTON_1) != 0);
    drive(BDPIN_PUSH_SW_2, (go->buttons & RTB_BUTTON_2) != 0);
}

int rtb_gpio_dxl_power(void) { return pin_level(BDPIN_DXL_PWR_EN); }

void rtb_gpio_done(rtb_done *done)
{
    static const int leds[] = {BDPIN_LED_USER_1, BDPIN_LED_USER_2, BDPIN_LED_USER_3, BDPIN_LED_USER_4,
                               BDPIN_LED_STATUS};
    done->leds = 0;
    for (unsigned i = 0; i < sizeof(leds) / sizeof(leds[0]); i++) {
        GPIO_TypeDef *p;
        uint16_t b;
        pin_of(leds[i], &p, &b);
        if (((p->MODER >> (2 * __builtin_ctz(b))) & 3u) == 1u && !(p->ODR & b)) /* an output driven low */
            done->leds |= 1u << i;
    }
    buzzer_level = (uint32_t)pin_level(BDPIN_BUZZER);
    done->buzzer_edges = buzzer_edges;
    done->buzzer_level = buzzer_level;
    buzzer_edges = 0;
    done->dxl_power = (uint32_t)rtb_gpio_dxl_power();
}

void rtb_models_tick(const rtb_go *go)
{
    rtb_gpio_tick(go);
    rtb_adc_tick(go);
    rtb_icm20648_tick(go);
    rtb_usb_tick(go);
}

void rtb_models_done(rtb_done *done) { rtb_gpio_done(done); }
