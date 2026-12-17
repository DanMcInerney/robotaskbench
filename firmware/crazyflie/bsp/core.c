/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * The Cortex-M4 core's registers and CMSIS's NVIC and system functions (include/core_cm4.h).
 *
 * - SCB->ICSR's VECTACTIVE is the port's (rtb_isr_enter/rtb_isr_leave); nothing here writes it.
 * - CoreDebug->DHCSR stays 0: no debugger, so cfassert.c:89 resets after an assert.
 * - The NVIC's enable and priority registers are kept as the hardware keeps them; pending lines are the port's
 *   (rtb_irq_raise), mirrored into ISPR when read.
 * - NVIC_SystemReset ends the process with status `assert`, worded from cfassert's snapshot: in kept code only
 *   assertFail calls it (cfassert.c:92), always after storing one (2026.08's bootloader.c, the other caller, is
 *   replaced). With no snapshot registered it ends with status `reset`. */
#include <stdio.h>

#include "stm32f4xx.h"

#include "exchange.h"
#include "rtb.h"
#include "rtb_port.h"

SCB_Type rtb_scb = {.CPUID = 0x410FC241u /* Cortex-M4 r0p1, as the STM32F405 reports */};
CoreDebug_Type rtb_core_debug;
NVIC_Type rtb_nvic;
SysTick_Type rtb_systick;

static int line_ok(IRQn_Type IRQn) { return (int)IRQn >= 0 && (int)IRQn < RTB_IRQ_LINES; }

void NVIC_SetPriorityGrouping(uint32_t PriorityGroup)
{
    uint32_t group = PriorityGroup & 7u;
    rtb_scb.AIRCR = (0x05FAu << SCB_AIRCR_VECTKEY_Pos) | (group << SCB_AIRCR_PRIGROUP_Pos);
}

uint32_t NVIC_GetPriorityGrouping(void) { return (rtb_scb.AIRCR & SCB_AIRCR_PRIGROUP_Msk) >> SCB_AIRCR_PRIGROUP_Pos; }

void NVIC_EnableIRQ(IRQn_Type IRQn)
{
    if (line_ok(IRQn))
        rtb_nvic.ISER[IRQn >> 5] |= 1u << (IRQn & 31);
}

uint32_t NVIC_GetEnableIRQ(IRQn_Type IRQn) { return line_ok(IRQn) ? (rtb_nvic.ISER[IRQn >> 5] >> (IRQn & 31)) & 1u : 0u; }

void NVIC_DisableIRQ(IRQn_Type IRQn)
{
    if (line_ok(IRQn))
        rtb_nvic.ISER[IRQn >> 5] &= ~(1u << (IRQn & 31));
}

uint32_t NVIC_GetPendingIRQ(IRQn_Type IRQn) { return line_ok(IRQn) ? (uint32_t)rtb_irq_is_pending(IRQn) : 0u; }
void NVIC_SetPendingIRQ(IRQn_Type IRQn) { rtb_irq_raise(IRQn); }
void NVIC_ClearPendingIRQ(IRQn_Type IRQn) { rtb_irq_clear(IRQn); }
uint32_t NVIC_GetActive(IRQn_Type IRQn) { return (uint32_t)(rtb_isr_active() == (int)IRQn + 16); }

/* Priorities as the hardware stores them: the top __NVIC_PRIO_BITS bits of a byte */
void NVIC_SetPriority(IRQn_Type IRQn, uint32_t priority)
{
    uint8_t value = (uint8_t)((priority << (8U - __NVIC_PRIO_BITS)) & 0xFFu);
    if ((int)IRQn >= 0) {
        if (line_ok(IRQn))
            rtb_nvic.IP[IRQn] = value;
    } else if ((int)IRQn >= -12) {
        rtb_scb.SHP[((uint32_t)IRQn & 0xFu) - 4u] = value;
    }
}

uint32_t NVIC_GetPriority(IRQn_Type IRQn)
{
    if ((int)IRQn >= 0)
        return line_ok(IRQn) ? (uint32_t)rtb_nvic.IP[IRQn] >> (8U - __NVIC_PRIO_BITS) : 0u;
    if ((int)IRQn >= -12)
        return (uint32_t)rtb_scb.SHP[((uint32_t)IRQn & 0xFu) - 4u] >> (8U - __NVIC_PRIO_BITS);
    return 0u;
}

uint32_t NVIC_EncodePriority(uint32_t PriorityGroup, uint32_t PreemptPriority, uint32_t SubPriority)
{
    uint32_t group = PriorityGroup & 7u;
    uint32_t preempt_bits = (7u - group) > __NVIC_PRIO_BITS ? __NVIC_PRIO_BITS : 7u - group;
    uint32_t sub_bits = (group + __NVIC_PRIO_BITS) < 7u ? 0u : group - 7u + __NVIC_PRIO_BITS;
    return ((PreemptPriority & ((1u << preempt_bits) - 1u)) << sub_bits) | (SubPriority & ((1u << sub_bits) - 1u));
}

/* cfassert.c's snapshot (cfassert.c:46-75), mirrored: the magic, the type, then the file's name and line, or the
 * text. Only read here, after the firmware wrote it, to word the `assert` status. */
#define RTB_CFASSERT_MAGIC 0x2f8a001fu /* cfassert.c:36 */
struct rtb_cfassert_snapshot {
    uint32_t magic;
    uint32_t type; /* 1 file, 2 hard fault, 3 text */
    union {
        struct {
            const char *file;
            int line;
        } file;
        const char *text;
    } u;
};
extern struct rtb_cfassert_snapshot snapshot; /* cfassert.c:72, in .nzds */

void NVIC_SystemReset(void)
{
    if (snapshot.magic != RTB_CFASSERT_MAGIC || snapshot.type == 0u)
        rtb_exchange_end(RTB_STATUS_RESET, "NVIC_SystemReset");
    char message[RTB_MESSAGE_MAX];
    if (snapshot.type == 1u && snapshot.u.file.file != NULL)
        snprintf(message, sizeof(message), "%s:%d", snapshot.u.file.file, snapshot.u.file.line);
    else if (snapshot.type == 3u && snapshot.u.text != NULL)
        snprintf(message, sizeof(message), "%s", snapshot.u.text);
    else
        snprintf(message, sizeof(message), "assert (snapshot type %u)", (unsigned)snapshot.type);
    rtb_exchange_end(RTB_STATUS_ASSERT, message);
}

/* SysTick is not counted: the port's tick is the simulated clock's (§3). Kept for the library's interface. */
uint32_t SysTick_Config(uint32_t ticks)
{
    rtb_systick.LOAD = ticks - 1u;
    rtb_systick.CTRL = SysTick_CTRL_CLKSOURCE_Msk | SysTick_CTRL_TICKINT_Msk | SysTick_CTRL_ENABLE_Msk;
    return 0u;
}

/* No ITM: the console reaches the world through syslink, as on the drone */
uint32_t ITM_SendChar(uint32_t ch) { return ch; }
