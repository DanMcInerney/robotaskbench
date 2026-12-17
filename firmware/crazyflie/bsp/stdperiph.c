/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * ST's standard peripheral library, as the host build's peripherals.
 * Written from RM0090 and the library's documented behaviour (decision 2: no ST file).
 *
 * The peripheral pointers (GPIOA, TIM2, EXTI, ...) keep their real addresses and are only compared, never
 * dereferenced: each model keeps its registers here. Every function kept 2026.08 code links against is defined
 * below (B0's symbol surface: 85 functions in 11 modules), plus the few RTB's replaced drivers call. How each is
 * handled, and why:
 *
 * - GPIO: the pin table (bsp/gpio.c). Modelled.
 * - TIM: channel CCR, ARR, PSC and enable, recorded for DONE's motor channels (motors_def.c's map). The counter does
 *   not count: update and capture flags read RESET. Preload (ARR, OCx) is not modelled: at 328 kHz an update event
 *   comes every 3 us, so a new value takes effect within the tick it is written in (declared). Input capture
 *   (cppm.c, rpm.c: decks and receivers RTB's drones do not carry) reads 0.
 * - EXTI and SYSCFG: lines, triggers, masks and pending bits; an edge on a routed pin (bsp/gpio.c) sets the pending
 *   bit and raises the line's NVIC interrupt. Modelled.
 * - NVIC_Init, NVIC_PriorityGroupConfig: misc.c's arithmetic on the core's NVIC registers (bsp/core.c).
 * - RCC: clock and reset control is configuration only. The reset flags tell how the STM32 came out of reset
 *   (rtb_stdperiph_power_on); oscillator-ready flags read SET.
 * - IWDG: armed in simulated time from prescaler and reload (40 kHz LSI ... 32 kHz nominal, RM0090 21.3.3; 32 kHz
 *   used); expiry ends the process with status `watchdog`.
 * - DBGMCU: freeze bits, configuration only.
 * - ADC, DMA, SPI, USART: kept code uses them only in deck and receiver drivers RTB's drones do not carry
 *   (deck_analog.c, deck_spi3.c, uart1.c, uart2.c, ws2812_cf2.c, sensors_bmi088_spi.c for the Bolt). Their
 *   configuration calls are no-ops; a call that would move data (a DMA stream enabled, a byte sent or received, a
 *   conversion started) ends the process as an RTB fault naming the call, rather than hang where the drone would
 *   have moved bytes. Status reads answer "idle". */
#include <stddef.h>
#include <string.h>

#include "stm32f4xx.h"

#include "exchange.h"
#include "rtb.h"
#include "rtb_clock.h"
#include "rtb_gpio.h"
#include "rtb_port.h"
#include "rtb_stdperiph.h"

__attribute__((noreturn)) static void unmodelled(const char *call)
{
    rtb_fatal("%s: this peripheral moves no data in RTB (deck and receiver drivers RTB's drones do not carry)", call);
}

/* ---- GPIO (RM0090 8) ---- */

static int gpio_port(GPIO_TypeDef *GPIOx)
{
    uintptr_t a = (uintptr_t)GPIOx;
    if (a < GPIOA_BASE || (a - GPIOA_BASE) % 0x400u != 0 || (a - GPIOA_BASE) / 0x400u >= RTB_GPIO_PORTS)
        rtb_fatal("GPIO: %p is not port A to E", (void *)GPIOx);
    return (int)((a - GPIOA_BASE) / 0x400u);
}

/* led.c drives the nRF51's blue LED through syslink and lists it as port 0, pin mask 0 (led_port[LED_BLUE_NRF]):
 * ledInit configures it and ledSet writes it before syslink is up. With an empty pin mask the library touches no
 * register (GPIO_Init visits only the mask's pins; BSRR gets 0), so on the drone these calls do nothing. Port 0 with
 * any pin is still fatal. */
static int gpio_nothing(GPIO_TypeDef *GPIOx, uint32_t pins) { return GPIOx == NULL && pins == 0; }

void GPIO_DeInit(GPIO_TypeDef *GPIOx)
{
    int port = gpio_port(GPIOx);
    rtb_gpio_configure(port, 0xFFFFu, GPIO_Mode_IN, GPIO_OType_PP, GPIO_PuPd_NOPULL);
    rtb_gpio_write(port, 0, 0xFFFFu);
}

void GPIO_Init(GPIO_TypeDef *GPIOx, GPIO_InitTypeDef *GPIO_InitStruct)
{
    if (gpio_nothing(GPIOx, GPIO_InitStruct->GPIO_Pin))
        return;
    rtb_gpio_configure(gpio_port(GPIOx), (uint16_t)GPIO_InitStruct->GPIO_Pin, GPIO_InitStruct->GPIO_Mode,
                       GPIO_InitStruct->GPIO_OType, GPIO_InitStruct->GPIO_PuPd);
}

void GPIO_StructInit(GPIO_InitTypeDef *GPIO_InitStruct)
{
    GPIO_InitStruct->GPIO_Pin = GPIO_Pin_All;
    GPIO_InitStruct->GPIO_Mode = GPIO_Mode_IN;
    GPIO_InitStruct->GPIO_Speed = GPIO_Speed_2MHz;
    GPIO_InitStruct->GPIO_OType = GPIO_OType_PP;
    GPIO_InitStruct->GPIO_PuPd = GPIO_PuPd_NOPULL;
}

/* Alternate functions route a pin to a peripheral the models already stand for (the motor timers, the buses) */
void GPIO_PinAFConfig(GPIO_TypeDef *GPIOx, uint16_t GPIO_PinSource, uint8_t GPIO_AF)
{
    (void)gpio_port(GPIOx);
    (void)GPIO_PinSource;
    (void)GPIO_AF;
}

uint8_t GPIO_ReadInputDataBit(GPIO_TypeDef *GPIOx, uint16_t GPIO_Pin)
{
    return (rtb_gpio_read_input(gpio_port(GPIOx)) & GPIO_Pin) ? (uint8_t)Bit_SET : (uint8_t)Bit_RESET;
}
uint16_t GPIO_ReadInputData(GPIO_TypeDef *GPIOx) { return rtb_gpio_read_input(gpio_port(GPIOx)); }
uint8_t GPIO_ReadOutputDataBit(GPIO_TypeDef *GPIOx, uint16_t GPIO_Pin)
{
    return (rtb_gpio_read_output(gpio_port(GPIOx)) & GPIO_Pin) ? (uint8_t)Bit_SET : (uint8_t)Bit_RESET;
}
uint16_t GPIO_ReadOutputData(GPIO_TypeDef *GPIOx) { return rtb_gpio_read_output(gpio_port(GPIOx)); }
void GPIO_SetBits(GPIO_TypeDef *GPIOx, uint16_t GPIO_Pin)
{
    if (!gpio_nothing(GPIOx, GPIO_Pin))
        rtb_gpio_write(gpio_port(GPIOx), GPIO_Pin, 0);
}
void GPIO_ResetBits(GPIO_TypeDef *GPIOx, uint16_t GPIO_Pin)
{
    if (!gpio_nothing(GPIOx, GPIO_Pin))
        rtb_gpio_write(gpio_port(GPIOx), 0, GPIO_Pin);
}
void GPIO_WriteBit(GPIO_TypeDef *GPIOx, uint16_t GPIO_Pin, BitAction BitVal)
{
    if (BitVal != Bit_RESET)
        GPIO_SetBits(GPIOx, GPIO_Pin);
    else
        GPIO_ResetBits(GPIOx, GPIO_Pin);
}
void GPIO_Write(GPIO_TypeDef *GPIOx, uint16_t PortVal)
{
    rtb_gpio_write(gpio_port(GPIOx), PortVal, (uint16_t)~PortVal);
}
void GPIO_ToggleBits(GPIO_TypeDef *GPIOx, uint16_t GPIO_Pin)
{
    int port = gpio_port(GPIOx);
    uint16_t odr = rtb_gpio_read_output(port);
    rtb_gpio_write(port, (uint16_t)(~odr & GPIO_Pin), (uint16_t)(odr & GPIO_Pin));
}

/* ---- TIM (RM0090 17, 18) ---- */

typedef struct {
    uint32_t arr, psc, cnt;
    uint32_t ccr[4];
    uint32_t cc_enable; /* bit c: channel c+1's output enabled (CCxE) */
    uint32_t counting;  /* CEN */
    uint32_t moe;       /* BDTR.MOE, advanced timers only */
    uint32_t dier, sr;
} tim_state;

static const uintptr_t tim_bases[15] = {0,         TIM1_BASE,  TIM2_BASE,  TIM3_BASE,  TIM4_BASE,
                                        TIM5_BASE, TIM6_BASE,  TIM7_BASE,  TIM8_BASE,  TIM9_BASE,
                                        TIM10_BASE, TIM11_BASE, TIM12_BASE, TIM13_BASE, TIM14_BASE};
static tim_state tims[15];

static tim_state *tim(TIM_TypeDef *TIMx)
{
    for (int i = 1; i < 15; i++)
        if (tim_bases[i] == (uintptr_t)TIMx)
            return &tims[i];
    rtb_fatal("TIM: %p is not a timer", (void *)TIMx);
}

static int tim_advanced(const tim_state *t) { return t == &tims[1] || t == &tims[8]; }

void TIM_DeInit(TIM_TypeDef *TIMx) { memset(tim(TIMx), 0, sizeof(tim_state)); }

void TIM_TimeBaseInit(TIM_TypeDef *TIMx, TIM_TimeBaseInitTypeDef *TIM_TimeBaseInitStruct)
{
    tim_state *t = tim(TIMx);
    t->arr = TIM_TimeBaseInitStruct->TIM_Period;
    t->psc = TIM_TimeBaseInitStruct->TIM_Prescaler;
}

void TIM_TimeBaseStructInit(TIM_TimeBaseInitTypeDef *TIM_TimeBaseInitStruct)
{
    TIM_TimeBaseInitStruct->TIM_Period = 0xFFFFFFFFu;
    TIM_TimeBaseInitStruct->TIM_Prescaler = 0x0000;
    TIM_TimeBaseInitStruct->TIM_ClockDivision = TIM_CKD_DIV1;
    TIM_TimeBaseInitStruct->TIM_CounterMode = TIM_CounterMode_Up;
    TIM_TimeBaseInitStruct->TIM_RepetitionCounter = 0x0000;
}

static void oc_init(TIM_TypeDef *TIMx, int channel, const TIM_OCInitTypeDef *oc)
{
    tim_state *t = tim(TIMx);
    t->ccr[channel] = oc->TIM_Pulse;
    if (oc->TIM_OutputState == TIM_OutputState_Enable)
        t->cc_enable |= 1u << channel;
    else
        t->cc_enable &= ~(1u << channel);
}
void TIM_OC1Init(TIM_TypeDef *TIMx, TIM_OCInitTypeDef *s) { oc_init(TIMx, 0, s); }
void TIM_OC2Init(TIM_TypeDef *TIMx, TIM_OCInitTypeDef *s) { oc_init(TIMx, 1, s); }
void TIM_OC3Init(TIM_TypeDef *TIMx, TIM_OCInitTypeDef *s) { oc_init(TIMx, 2, s); }
void TIM_OC4Init(TIM_TypeDef *TIMx, TIM_OCInitTypeDef *s) { oc_init(TIMx, 3, s); }

void TIM_OCStructInit(TIM_OCInitTypeDef *s)
{
    s->TIM_OCMode = TIM_OCMode_Timing;
    s->TIM_OutputState = TIM_OutputState_Disable;
    s->TIM_OutputNState = TIM_OutputNState_Disable;
    s->TIM_Pulse = 0x00000000u;
    s->TIM_OCPolarity = TIM_OCPolarity_High;
    s->TIM_OCNPolarity = TIM_OCPolarity_High;
    s->TIM_OCIdleState = TIM_OCIdleState_Reset;
    s->TIM_OCNIdleState = TIM_OCNIdleState_Reset;
}

/* Preload: not modelled (header comment) */
void TIM_OC1PreloadConfig(TIM_TypeDef *TIMx, uint16_t p) { (void)tim(TIMx); (void)p; }
void TIM_OC2PreloadConfig(TIM_TypeDef *TIMx, uint16_t p) { (void)tim(TIMx); (void)p; }
void TIM_OC3PreloadConfig(TIM_TypeDef *TIMx, uint16_t p) { (void)tim(TIMx); (void)p; }
void TIM_OC4PreloadConfig(TIM_TypeDef *TIMx, uint16_t p) { (void)tim(TIMx); (void)p; }
void TIM_ARRPreloadConfig(TIM_TypeDef *TIMx, FunctionalState s) { (void)tim(TIMx); (void)s; }

void TIM_SetCompare1(TIM_TypeDef *TIMx, uint32_t v) { tim(TIMx)->ccr[0] = v; }
void TIM_SetCompare2(TIM_TypeDef *TIMx, uint32_t v) { tim(TIMx)->ccr[1] = v; }
void TIM_SetCompare3(TIM_TypeDef *TIMx, uint32_t v) { tim(TIMx)->ccr[2] = v; }
void TIM_SetCompare4(TIM_TypeDef *TIMx, uint32_t v) { tim(TIMx)->ccr[3] = v; }
void TIM_SetAutoreload(TIM_TypeDef *TIMx, uint32_t v) { tim(TIMx)->arr = v; }
void TIM_PrescalerConfig(TIM_TypeDef *TIMx, uint16_t Prescaler, uint16_t mode)
{
    (void)mode;
    tim(TIMx)->psc = Prescaler;
}
void TIM_SetCounter(TIM_TypeDef *TIMx, uint32_t v) { tim(TIMx)->cnt = v; }
uint32_t TIM_GetCounter(TIM_TypeDef *TIMx) { return tim(TIMx)->cnt; }
void TIM_Cmd(TIM_TypeDef *TIMx, FunctionalState s) { tim(TIMx)->counting = (s != DISABLE); }
void TIM_CtrlPWMOutputs(TIM_TypeDef *TIMx, FunctionalState s) { tim(TIMx)->moe = (s != DISABLE); }
void TIM_ITConfig(TIM_TypeDef *TIMx, uint16_t it, FunctionalState s)
{
    tim_state *t = tim(TIMx);
    t->dier = s != DISABLE ? (t->dier | it) : (t->dier & ~(uint32_t)it);
}
void TIM_DMACmd(TIM_TypeDef *TIMx, uint16_t src, FunctionalState s)
{
    (void)tim(TIMx);
    (void)src;
    if (s != DISABLE)
        unmodelled("TIM_DMACmd"); /* DShot and the WS2812 ring, not on a brushed Crazyflie 2.1+ */
}
/* The counter does not count: no update or capture event ever sets a flag */
FlagStatus TIM_GetFlagStatus(TIM_TypeDef *TIMx, uint16_t f) { return (tim(TIMx)->sr & f) ? SET : RESET; }
ITStatus TIM_GetITStatus(TIM_TypeDef *TIMx, uint16_t it)
{
    tim_state *t = tim(TIMx);
    return ((t->sr & it) && (t->dier & it)) ? SET : RESET;
}
void TIM_ClearFlag(TIM_TypeDef *TIMx, uint16_t f) { tim(TIMx)->sr &= ~(uint32_t)f; }
void TIM_ClearITPendingBit(TIM_TypeDef *TIMx, uint16_t it) { tim(TIMx)->sr &= ~(uint32_t)it; }
void TIM_ICInit(TIM_TypeDef *TIMx, TIM_ICInitTypeDef *s) { (void)tim(TIMx); (void)s; }
void TIM_ICStructInit(TIM_ICInitTypeDef *s)
{
    s->TIM_Channel = TIM_Channel_1;
    s->TIM_ICPolarity = TIM_ICPolarity_Rising;
    s->TIM_ICSelection = TIM_ICSelection_DirectTI;
    s->TIM_ICPrescaler = TIM_ICPSC_DIV1;
    s->TIM_ICFilter = 0x00;
}
uint32_t TIM_GetCapture1(TIM_TypeDef *TIMx) { (void)tim(TIMx); return 0; }
uint32_t TIM_GetCapture2(TIM_TypeDef *TIMx) { (void)tim(TIMx); return 0; }
uint32_t TIM_GetCapture3(TIM_TypeDef *TIMx) { (void)tim(TIMx); return 0; }
uint32_t TIM_GetCapture4(TIM_TypeDef *TIMx) { (void)tim(TIMx); return 0; }

/* DONE's motor channels: motors_def.c's brushed map on a Crazyflie 2.x */
static void motor_channel(rtb_motor_channel *out, int timer, int channel)
{
    const tim_state *t = &tims[timer];
    out->ccr = t->ccr[channel];
    out->arr = t->arr;
    out->psc = t->psc;
    out->enable = (t->counting ? RTB_TIM_COUNTING : 0u) | ((t->cc_enable >> channel) & 1u ? RTB_TIM_OUTPUT : 0u) |
                  ((!tim_advanced(t) || t->moe) ? RTB_TIM_MAIN_OUTPUT : 0u);
}

void rtb_stdperiph_done(rtb_done *done)
{
    motor_channel(&done->motor[RTB_M1], 2, 1);
    motor_channel(&done->motor[RTB_M2], 2, 3);
    motor_channel(&done->motor[RTB_M3], 2, 0);
    motor_channel(&done->motor[RTB_M4], 4, 3);
    done->leds = rtb_gpio_leds();
}

/* ---- EXTI and SYSCFG (RM0090 12, 9) ---- */

static struct {
    uint32_t imr, emr, rtsr, ftsr, pr;
} exti;

static IRQn_Type exti_irq(int line)
{
    if (line <= 4)
        return (IRQn_Type)(EXTI0_IRQn + line);
    return line <= 9 ? EXTI9_5_IRQn : EXTI15_10_IRQn;
}

void EXTI_DeInit(void) { memset(&exti, 0, sizeof(exti)); }

void EXTI_Init(EXTI_InitTypeDef *s)
{
    uint32_t line = s->EXTI_Line & 0x7FFFFFu;
    uint32_t *mode = s->EXTI_Mode == EXTI_Mode_Event ? &exti.emr : &exti.imr;
    if (s->EXTI_LineCmd != DISABLE) {
        exti.imr &= ~line;
        exti.emr &= ~line;
        *mode |= line;
        exti.rtsr &= ~line;
        exti.ftsr &= ~line;
        if (s->EXTI_Trigger == EXTI_Trigger_Rising_Falling) {
            exti.rtsr |= line;
            exti.ftsr |= line;
        } else if (s->EXTI_Trigger == EXTI_Trigger_Rising) {
            exti.rtsr |= line;
        } else {
            exti.ftsr |= line;
        }
    } else {
        *mode &= ~line;
    }
}

void EXTI_StructInit(EXTI_InitTypeDef *s)
{
    s->EXTI_Line = 0;
    s->EXTI_Mode = EXTI_Mode_Interrupt;
    s->EXTI_Trigger = EXTI_Trigger_Falling;
    s->EXTI_LineCmd = DISABLE;
}

static void exti_pend(int line)
{
    exti.pr |= 1u << line;
    rtb_irq_raise(exti_irq(line));
    rtb_irq_deliver();
}

void rtb_exti_edge(int line, int level)
{
    uint32_t bit = 1u << line;
    if (!(exti.imr & bit))
        return;
    if ((level && (exti.rtsr & bit)) || (!level && (exti.ftsr & bit)))
        exti_pend(line);
}

void EXTI_GenerateSWInterrupt(uint32_t EXTI_Line)
{
    for (int line = 0; line < 16; line++)
        if ((EXTI_Line >> line) & 1u && (exti.imr >> line) & 1u)
            exti_pend(line);
}
FlagStatus EXTI_GetFlagStatus(uint32_t EXTI_Line) { return (exti.pr & EXTI_Line) ? SET : RESET; }
ITStatus EXTI_GetITStatus(uint32_t EXTI_Line) { return ((exti.pr & EXTI_Line) && (exti.imr & EXTI_Line)) ? SET : RESET; }
void EXTI_ClearFlag(uint32_t EXTI_Line) { exti.pr &= ~EXTI_Line; }
void EXTI_ClearITPendingBit(uint32_t EXTI_Line) { exti.pr &= ~EXTI_Line; }

void SYSCFG_DeInit(void)
{
    for (int line = 0; line < 16; line++)
        rtb_gpio_exti_route(line, RTB_PA);
}
void SYSCFG_EXTILineConfig(uint8_t EXTI_PortSourceGPIOx, uint8_t EXTI_PinSourcex)
{
    rtb_gpio_exti_route(EXTI_PinSourcex, EXTI_PortSourceGPIOx);
}

/* ---- NVIC configuration (misc.c's arithmetic, PM0214 4.2) ---- */

void NVIC_PriorityGroupConfig(uint32_t NVIC_PriorityGroup) { NVIC_SetPriorityGrouping(NVIC_PriorityGroup >> 8); }

void NVIC_Init(NVIC_InitTypeDef *s)
{
    IRQn_Type irqn = (IRQn_Type)s->NVIC_IRQChannel;
    if (s->NVIC_IRQChannelCmd == DISABLE) {
        NVIC_DisableIRQ(irqn);
        return;
    }
    uint32_t group_bits = (0x700u - (SCB->AIRCR & 0x700u)) >> 8; /* preemption bits */
    uint32_t pre_shift = 4u - group_bits;
    uint32_t sub_mask = 0x0Fu >> group_bits;
    uint32_t priority = ((uint32_t)s->NVIC_IRQChannelPreemptionPriority << pre_shift) |
                        ((uint32_t)s->NVIC_IRQChannelSubPriority & sub_mask);
    NVIC_SetPriority(irqn, priority & 0x0Fu);
    NVIC_EnableIRQ(irqn);
}

void NVIC_SetVectorTable(uint32_t NVIC_VectTab, uint32_t Offset)
{
    (void)NVIC_VectTab;
    (void)Offset;
}
void SysTick_CLKSourceConfig(uint32_t SysTick_CLKSource) { (void)SysTick_CLKSource; }

/* ---- RCC (RM0090 7) ---- */

static uint32_t rcc_csr; /* the reset flags, RCC_CSR bits 25-31 */
#define CSR_BORRST (1u << 25)
#define CSR_PINRST (1u << 26)
#define CSR_PORRST (1u << 27)
#define CSR_SFTRST (1u << 28)
#define CSR_IWDGRST (1u << 29)

void rtb_stdperiph_power_on(enum rtb_reset reset)
{
    switch (reset) {
    case RTB_RESET_WATCHDOG:
        rcc_csr = CSR_IWDGRST | CSR_PINRST;
        break;
    case RTB_RESET_SOFTWARE:
        rcc_csr = CSR_SFTRST | CSR_PINRST;
        break;
    case RTB_RESET_PIN:
        rcc_csr = CSR_PINRST;
        break;
    default: /* RTB_RESET_POWER_ON */
        rcc_csr = CSR_PORRST | CSR_PINRST | CSR_BORRST;
        break;
    }
}

void RCC_AHB1PeriphClockCmd(uint32_t p, FunctionalState s) { (void)p; (void)s; }
void RCC_AHB2PeriphClockCmd(uint32_t p, FunctionalState s) { (void)p; (void)s; }
void RCC_APB1PeriphClockCmd(uint32_t p, FunctionalState s) { (void)p; (void)s; }
void RCC_APB2PeriphClockCmd(uint32_t p, FunctionalState s) { (void)p; (void)s; }
void RCC_AHB1PeriphResetCmd(uint32_t p, FunctionalState s) { (void)p; (void)s; }
void RCC_APB1PeriphResetCmd(uint32_t p, FunctionalState s) { (void)p; (void)s; }
void RCC_APB2PeriphResetCmd(uint32_t p, FunctionalState s) { (void)p; (void)s; }

/* RCC_FLAG_x is (register << 5) | bit: 1 CR, 2 BDCR, 3 CSR (the library's encoding) */
FlagStatus RCC_GetFlagStatus(uint8_t RCC_FLAG)
{
    uint32_t reg = (uint32_t)RCC_FLAG >> 5, bit = 1u << (RCC_FLAG & 0x1Fu);
    if (reg == 3u && bit >= CSR_BORRST)
        return (rcc_csr & bit) ? SET : RESET;
    return SET; /* HSI, HSE, PLL, LSE and LSI are running */
}
void RCC_ClearFlag(void) { rcc_csr = 0; }

void RCC_GetClocksFreq(RCC_ClocksTypeDef *c)
{
    c->SYSCLK_Frequency = 168000000u;
    c->HCLK_Frequency = 168000000u;
    c->PCLK1_Frequency = 42000000u;
    c->PCLK2_Frequency = 84000000u;
}

/* ---- IWDG (RM0090 21) ---- */

static struct {
    uint32_t prescaler, reload, enabled;
    rtb_event expiry;
} iwdg = {.reload = 0xFFFu};

static void iwdg_expired(void *arg)
{
    (void)arg;
    rtb_exchange_end(RTB_STATUS_WATCHDOG, "IWDG expired");
}

static void iwdg_reload(void)
{
    uint32_t divider = 4u << (iwdg.prescaler < 6u ? iwdg.prescaler : 6u); /* PR 6 and 7 both divide by 256 */
    rtb_ns period = ((rtb_ns)divider * (iwdg.reload + 1u) * 1000000000ull) / 32000u;
    rtb_event_after(&iwdg.expiry, period, RTB_EVENT_NO_IRQ, iwdg_expired, NULL);
}

void IWDG_WriteAccessCmd(uint16_t IWDG_WriteAccess) { (void)IWDG_WriteAccess; }
void IWDG_SetPrescaler(uint8_t IWDG_Prescaler) { iwdg.prescaler = IWDG_Prescaler & 7u; }
void IWDG_SetReload(uint16_t Reload) { iwdg.reload = Reload & 0xFFFu; }
void IWDG_ReloadCounter(void)
{
    if (iwdg.enabled)
        iwdg_reload();
}
void IWDG_Enable(void)
{
    iwdg.enabled = 1;
    iwdg_reload();
}
FlagStatus IWDG_GetFlagStatus(uint16_t IWDG_FLAG)
{
    (void)IWDG_FLAG;
    return RESET; /* prescaler and reload updates complete at once */
}

/* ---- DBGMCU (RM0090 38.16) ---- */

void DBGMCU_Config(uint32_t p, FunctionalState s) { (void)p; (void)s; }
void DBGMCU_APB1PeriphConfig(uint32_t p, FunctionalState s) { (void)p; (void)s; }
void DBGMCU_APB2PeriphConfig(uint32_t p, FunctionalState s) { (void)p; (void)s; }
uint32_t DBGMCU_GetDEVID(void) { return 0x413u; } /* STM32F405/407 */
uint32_t DBGMCU_GetREVID(void) { return 0x1007u; } /* revision 1 (assumed) */

/* ---- ADC (RM0090 13): deck_analog.c only ---- */

void ADC_DeInit(void) {}
void ADC_Init(ADC_TypeDef *ADCx, ADC_InitTypeDef *s) { (void)ADCx; (void)s; }
void ADC_StructInit(ADC_InitTypeDef *s)
{
    s->ADC_Resolution = ADC_Resolution_12b;
    s->ADC_ScanConvMode = DISABLE;
    s->ADC_ContinuousConvMode = DISABLE;
    s->ADC_ExternalTrigConvEdge = ADC_ExternalTrigConvEdge_None;
    s->ADC_ExternalTrigConv = ADC_ExternalTrigConv_T1_CC1;
    s->ADC_DataAlign = ADC_DataAlign_Right;
    s->ADC_NbrOfConversion = 1;
}
void ADC_CommonInit(ADC_CommonInitTypeDef *s) { (void)s; }
void ADC_CommonStructInit(ADC_CommonInitTypeDef *s)
{
    s->ADC_Mode = ADC_Mode_Independent;
    s->ADC_Prescaler = ADC_Prescaler_Div2;
    s->ADC_DMAAccessMode = ADC_DMAAccessMode_Disabled;
    s->ADC_TwoSamplingDelay = ADC_TwoSamplingDelay_5Cycles;
}
void ADC_Cmd(ADC_TypeDef *ADCx, FunctionalState s) { (void)ADCx; (void)s; }
void ADC_RegularChannelConfig(ADC_TypeDef *ADCx, uint8_t ch, uint8_t rank, uint8_t t)
{
    (void)ADCx;
    (void)ch;
    (void)rank;
    (void)t;
}
void ADC_SoftwareStartConv(ADC_TypeDef *ADCx)
{
    (void)ADCx;
    unmodelled("ADC_SoftwareStartConv");
}
FlagStatus ADC_GetFlagStatus(ADC_TypeDef *ADCx, uint8_t f)
{
    (void)ADCx;
    (void)f;
    return RESET;
}
void ADC_ClearFlag(ADC_TypeDef *ADCx, uint8_t f) { (void)ADCx; (void)f; }
uint16_t ADC_GetConversionValue(ADC_TypeDef *ADCx) { (void)ADCx; return 0; }

/* ---- DMA (RM0090 10): deck and receiver drivers only (the replaced drivers move their bytes themselves) ---- */

void DMA_DeInit(DMA_Stream_TypeDef *st) { (void)st; }
void DMA_Init(DMA_Stream_TypeDef *st, DMA_InitTypeDef *s) { (void)st; (void)s; }
void DMA_StructInit(DMA_InitTypeDef *s) { memset(s, 0, sizeof(*s)); }
void DMA_Cmd(DMA_Stream_TypeDef *st, FunctionalState s)
{
    (void)st;
    if (s != DISABLE)
        unmodelled("DMA_Cmd");
}
FunctionalState DMA_GetCmdStatus(DMA_Stream_TypeDef *st) { (void)st; return DISABLE; }
void DMA_ITConfig(DMA_Stream_TypeDef *st, uint32_t it, FunctionalState s) { (void)st; (void)it; (void)s; }
FlagStatus DMA_GetFlagStatus(DMA_Stream_TypeDef *st, uint32_t f) { (void)st; (void)f; return RESET; }
ITStatus DMA_GetITStatus(DMA_Stream_TypeDef *st, uint32_t it) { (void)st; (void)it; return RESET; }
void DMA_ClearFlag(DMA_Stream_TypeDef *st, uint32_t f) { (void)st; (void)f; }
void DMA_ClearITPendingBit(DMA_Stream_TypeDef *st, uint32_t it) { (void)st; (void)it; }
uint16_t DMA_GetCurrDataCounter(DMA_Stream_TypeDef *st) { (void)st; return 0; }

/* ---- SPI (RM0090 28): deck_spi3.c and the Bolt's BMI088 on SPI only (deck_spi.c, SPI1, is replaced) ---- */

void SPI_I2S_DeInit(SPI_TypeDef *SPIx) { (void)SPIx; }
void SPI_Init(SPI_TypeDef *SPIx, SPI_InitTypeDef *s) { (void)SPIx; (void)s; }
void SPI_StructInit(SPI_InitTypeDef *s)
{
    s->SPI_Direction = SPI_Direction_2Lines_FullDuplex;
    s->SPI_Mode = SPI_Mode_Slave;
    s->SPI_DataSize = SPI_DataSize_8b;
    s->SPI_CPOL = SPI_CPOL_Low;
    s->SPI_CPHA = SPI_CPHA_1Edge;
    s->SPI_NSS = SPI_NSS_Hard;
    s->SPI_BaudRatePrescaler = SPI_BaudRatePrescaler_2;
    s->SPI_FirstBit = SPI_FirstBit_MSB;
    s->SPI_CRCPolynomial = 7;
}
void SPI_Cmd(SPI_TypeDef *SPIx, FunctionalState s) { (void)SPIx; (void)s; }
void SPI_BiDirectionalLineConfig(SPI_TypeDef *SPIx, uint16_t d) { (void)SPIx; (void)d; }
void SPI_I2S_DMACmd(SPI_TypeDef *SPIx, uint16_t r, FunctionalState s) { (void)SPIx; (void)r; (void)s; }
FlagStatus SPI_I2S_GetFlagStatus(SPI_TypeDef *SPIx, uint16_t f)
{
    (void)SPIx;
    return (f & SPI_I2S_FLAG_TXE) ? SET : RESET;
}
void SPI_I2S_SendData(SPI_TypeDef *SPIx, uint16_t Data)
{
    (void)SPIx;
    (void)Data;
    unmodelled("SPI_I2S_SendData");
}
uint16_t SPI_I2S_ReceiveData(SPI_TypeDef *SPIx)
{
    (void)SPIx;
    unmodelled("SPI_I2S_ReceiveData");
}

/* ---- USART (RM0090 30): uart1.c and uart2.c only (uart_syslink.c, USART6, is replaced) ---- */

void USART_DeInit(USART_TypeDef *U) { (void)U; }
void USART_Init(USART_TypeDef *U, USART_InitTypeDef *s) { (void)U; (void)s; }
void USART_StructInit(USART_InitTypeDef *s)
{
    s->USART_BaudRate = 9600;
    s->USART_WordLength = USART_WordLength_8b;
    s->USART_StopBits = USART_StopBits_1;
    s->USART_Parity = USART_Parity_No;
    s->USART_Mode = USART_Mode_Rx | USART_Mode_Tx;
    s->USART_HardwareFlowControl = USART_HardwareFlowControl_None;
}
void USART_Cmd(USART_TypeDef *U, FunctionalState s) { (void)U; (void)s; }
void USART_ITConfig(USART_TypeDef *U, uint16_t it, FunctionalState s) { (void)U; (void)it; (void)s; }
void USART_DMACmd(USART_TypeDef *U, uint16_t r, FunctionalState s) { (void)U; (void)r; (void)s; }
FlagStatus USART_GetFlagStatus(USART_TypeDef *U, uint16_t f)
{
    (void)U;
    return (f & (USART_FLAG_TXE | USART_FLAG_TC)) ? SET : RESET;
}
ITStatus USART_GetITStatus(USART_TypeDef *U, uint16_t it) { (void)U; (void)it; return RESET; }
void USART_ClearFlag(USART_TypeDef *U, uint16_t f) { (void)U; (void)f; }
void USART_ClearITPendingBit(USART_TypeDef *U, uint16_t it) { (void)U; (void)it; }
void USART_SendData(USART_TypeDef *U, uint16_t Data)
{
    (void)U;
    (void)Data;
    unmodelled("USART_SendData");
}
uint16_t USART_ReceiveData(USART_TypeDef *U)
{
    (void)U;
    unmodelled("USART_ReceiveData");
}
