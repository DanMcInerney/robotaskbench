/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * The basic timers drv_timer.c runs (ST HAL 1.2.6's stm32f7xx_hal_tim.c contract for the time base): a started
 * timer's update falls every (PSC + 1)(ARR + 1) ticks of its kernel clock, twice its bus clock (APB1's for TIM2-7
 * and 12-14, APB2's for TIM1 and 8-11, RM0385 §5.2), as an event that sets its update flag and raises its line;
 * HAL_TIM_IRQHandler takes the flag and calls HAL_TIM_PeriodElapsedCallback (ROBOTIS's: tone()'s buzzer toggle,
 * HardwareTimer's handlers). The period's remainder in ns is carried, so the updates do not drift. */
#include "stm32f7xx_hal.h"

#include "rtb_fatal.h"
#include "rtb_port.h"

#define TIMERS 8

static struct timer {
    TIM_HandleTypeDef *htim;
    rtb_event ev;
    uint64_t ticks;  /* kernel clock ticks a period */
    uint64_t clock;  /* the kernel clock, Hz */
    uint64_t carry;  /* the period's remainder so far, in ticks x 1e9 mod clock */
    int update;      /* UIF */
} timers[TIMERS];

static struct timer *timer_of(TIM_HandleTypeDef *htim)
{
    for (int i = 0; i < TIMERS; i++) {
        if (timers[i].htim == htim || timers[i].htim == NULL) {
            timers[i].htim = htim;
            return &timers[i];
        }
    }
    rtb_fatal("TIM: more than %d timers", TIMERS);
}

static int line_of(const TIM_TypeDef *t)
{
    if (t == TIM4) return TIM4_IRQn;
    if (t == TIM6) return TIM6_DAC_IRQn;
    if (t == TIM10) return TIM1_UP_TIM10_IRQn;
    if (t == TIM13) return TIM8_UP_TIM13_IRQn;
    if (t == TIM14) return TIM8_TRG_COM_TIM14_IRQn;
    if (t == TIM2) return TIM2_IRQn;
    if (t == TIM3) return TIM3_IRQn;
    if (t == TIM5) return TIM5_IRQn;
    if (t == TIM7) return TIM7_IRQn;
    rtb_fatal("TIM: no update line modelled for the timer at %p", (const void *)t);
}

static int on_apb2(const TIM_TypeDef *t) { return t == TIM1 || t == TIM8 || t == TIM9 || t == TIM10 || t == TIM11; }

static void schedule(struct timer *tm);

static void updates(void *arg)
{
    struct timer *tm = arg;
    tm->update = 1;
    schedule(tm);
    rtb_irq_raise(line_of(tm->htim->Instance));
}

static void schedule(struct timer *tm)
{
    uint64_t num = tm->ticks * 1000000000ull + tm->carry;
    tm->carry = num % tm->clock;
    rtb_event_after(&tm->ev, num / tm->clock, RTB_EVENT_NO_IRQ, updates, tm);
}

HAL_StatusTypeDef HAL_TIM_Base_Init(TIM_HandleTypeDef *htim)
{
    rtb_port_io();
    if (htim == NULL)
        return HAL_ERROR;
    if (htim->State == HAL_TIM_STATE_RESET) {
        htim->Lock = HAL_UNLOCKED;
        HAL_TIM_Base_MspInit(htim);
    }
    htim->Instance->PSC = htim->Init.Prescaler;
    htim->Instance->ARR = htim->Init.Period;
    htim->Instance->CNT = 0;
    htim->State = HAL_TIM_STATE_READY;
    return HAL_OK;
}

HAL_StatusTypeDef HAL_TIM_Base_DeInit(TIM_HandleTypeDef *htim)
{
    rtb_port_io();
    struct timer *tm = timer_of(htim);
    rtb_event_cancel(&tm->ev);
    tm->update = 0;
    htim->Instance->CR1 &= ~TIM_CR1_CEN;
    HAL_TIM_Base_MspDeInit(htim);
    htim->State = HAL_TIM_STATE_RESET;
    return HAL_OK;
}

__weak void HAL_TIM_Base_MspInit(TIM_HandleTypeDef *htim) { (void)htim; }
__weak void HAL_TIM_Base_MspDeInit(TIM_HandleTypeDef *htim) { (void)htim; }
__weak void HAL_TIM_PeriodElapsedCallback(TIM_HandleTypeDef *htim) { (void)htim; }

HAL_StatusTypeDef HAL_TIM_Base_Start_IT(TIM_HandleTypeDef *htim)
{
    rtb_port_io();
    struct timer *tm = timer_of(htim);
    TIM_TypeDef *t = htim->Instance;
    t->DIER |= TIM_IT_UPDATE;
    t->CR1 |= TIM_CR1_CEN;
    tm->ticks = ((uint64_t)t->PSC + 1u) * ((uint64_t)t->ARR + 1u);
    tm->clock = 2ull * (on_apb2(t) ? rtb_rcc_pclk2() : rtb_rcc_pclk1());
    tm->carry = 0;
    tm->update = 0;
    schedule(tm);
    return HAL_OK;
}

void HAL_TIM_IRQHandler(TIM_HandleTypeDef *htim)
{
    rtb_port_io();
    struct timer *tm = timer_of(htim);
    if (tm->update && (htim->Instance->DIER & TIM_IT_UPDATE)) {
        tm->update = 0;
        HAL_TIM_PeriodElapsedCallback(htim);
    }
}
