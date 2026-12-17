/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * RTB's Cortex-M4 core header, in place of CMSIS's core_cm4.h in the host build. Written from ARM's Cortex-M4 documentation (the System Control Space's register maps)
 * with CMSIS's names.
 *
 * The core registers kept code reads are host structs, not memory at 0xE000E000:
 * - SCB->ICSR: VECTACTIVE is the active exception's number while the port runs a simulated interrupt, nested ones
 *   included, and 0 in task context (console.c:94, estimator/estimator.c:180 test it). The port owns the value
 *   (port/rtb_irq.h, rtb_isr_enter/rtb_isr_leave).
 * - CoreDebug->DHCSR reads 0: no debugger attached, so cfassert.c:89 resets after an assert, as a drone in the field
 *   does.
 * - NVIC: the enable, pending and priority registers, which the NVIC functions below keep and the port reads when it
 *   delivers a line.
 * The NVIC and system functions are bsp/core.c's, not inline register writes. */
#ifndef RTB_CORE_CM4_H
#define RTB_CORE_CM4_H

#include <stdint.h>
#include "cmsis_compiler.h"

#define __CORTEX_M 4U
#define __CM4_CMSIS_VERSION_MAIN 5U
#define __CM4_CMSIS_VERSION_SUB 4U

#ifdef __cplusplus
#define __I volatile
#else
#define __I volatile const
#endif
#define __O volatile
#define __IO volatile
#define __IM volatile const
#define __OM volatile
#define __IOM volatile

/* System Control Block (Cortex-M4 Devices Generic User Guide, 4.3) */
typedef struct {
    __IM uint32_t CPUID;
    __IOM uint32_t ICSR;
    __IOM uint32_t VTOR;
    __IOM uint32_t AIRCR;
    __IOM uint32_t SCR;
    __IOM uint32_t CCR;
    __IOM uint8_t SHP[12U];
    __IOM uint32_t SHCSR;
    __IOM uint32_t CFSR;
    __IOM uint32_t HFSR;
    __IOM uint32_t DFSR;
    __IOM uint32_t MMFAR;
    __IOM uint32_t BFAR;
    __IOM uint32_t AFSR;
    __IM uint32_t PFR[2U];
    __IM uint32_t DFR;
    __IM uint32_t ADR;
    __IM uint32_t MMFR[4U];
    __IM uint32_t ISAR[5U];
    uint32_t RESERVED0[5U];
    __IOM uint32_t CPACR;
} SCB_Type;

#define SCB_ICSR_VECTACTIVE_Pos 0U
#define SCB_ICSR_VECTACTIVE_Msk (0x1FFUL << SCB_ICSR_VECTACTIVE_Pos)
#define SCB_ICSR_RETTOBASE_Pos 11U
#define SCB_ICSR_RETTOBASE_Msk (1UL << SCB_ICSR_RETTOBASE_Pos)
#define SCB_ICSR_VECTPENDING_Pos 12U
#define SCB_ICSR_VECTPENDING_Msk (0x1FFUL << SCB_ICSR_VECTPENDING_Pos)
#define SCB_ICSR_PENDSVSET_Pos 28U
#define SCB_ICSR_PENDSVSET_Msk (1UL << SCB_ICSR_PENDSVSET_Pos)
#define SCB_AIRCR_VECTKEY_Pos 16U
#define SCB_AIRCR_VECTKEY_Msk (0xFFFFUL << SCB_AIRCR_VECTKEY_Pos)
#define SCB_AIRCR_PRIGROUP_Pos 8U
#define SCB_AIRCR_PRIGROUP_Msk (7UL << SCB_AIRCR_PRIGROUP_Pos)
#define SCB_AIRCR_SYSRESETREQ_Pos 2U
#define SCB_AIRCR_SYSRESETREQ_Msk (1UL << SCB_AIRCR_SYSRESETREQ_Pos)

/* Core debug registers (ARMv7-M Architecture Reference Manual, C1.6) */
typedef struct {
    __IOM uint32_t DHCSR;
    __OM uint32_t DCRSR;
    __IOM uint32_t DCRDR;
    __IOM uint32_t DEMCR;
} CoreDebug_Type;

#define CoreDebug_DHCSR_C_DEBUGEN_Pos 0U
#define CoreDebug_DHCSR_C_DEBUGEN_Msk (1UL << CoreDebug_DHCSR_C_DEBUGEN_Pos)
#define CoreDebug_DEMCR_TRCENA_Pos 24U
#define CoreDebug_DEMCR_TRCENA_Msk (1UL << CoreDebug_DEMCR_TRCENA_Pos)

/* Nested Vectored Interrupt Controller (Cortex-M4 Devices Generic User Guide, 4.2) */
typedef struct {
    __IOM uint32_t ISER[8U];
    uint32_t RESERVED0[24U];
    __IOM uint32_t ICER[8U];
    uint32_t RESERVED1[24U];
    __IOM uint32_t ISPR[8U];
    uint32_t RESERVED2[24U];
    __IOM uint32_t ICPR[8U];
    uint32_t RESERVED3[24U];
    __IOM uint32_t IABR[8U];
    uint32_t RESERVED4[56U];
    __IOM uint8_t IP[240U];
    uint32_t RESERVED5[644U];
    __OM uint32_t STIR;
} NVIC_Type;

/* SysTick (Cortex-M4 Devices Generic User Guide, 4.4): declared for the library's types; nothing in the host build
 * counts with it (the port's tick is the simulated clock's). */
typedef struct {
    __IOM uint32_t CTRL;
    __IOM uint32_t LOAD;
    __IOM uint32_t VAL;
    __IM uint32_t CALIB;
} SysTick_Type;

#define SysTick_CTRL_CLKSOURCE_Msk (1UL << 2U)
#define SysTick_CTRL_TICKINT_Msk (1UL << 1U)
#define SysTick_CTRL_ENABLE_Msk (1UL)

/* The host's core registers (bsp/core.c). The addresses the drone has are kept for reference. */
#define SCS_BASE (0xE000E000UL)
#define SysTick_BASE (SCS_BASE + 0x0010UL)
#define NVIC_BASE (SCS_BASE + 0x0100UL)
#define SCB_BASE (SCS_BASE + 0x0D00UL)
#define CoreDebug_BASE (0xE000EDF0UL)
extern SCB_Type rtb_scb;
extern CoreDebug_Type rtb_core_debug;
extern NVIC_Type rtb_nvic;
extern SysTick_Type rtb_systick;
#define SCB (&rtb_scb)
#define CoreDebug (&rtb_core_debug)
#define NVIC (&rtb_nvic)
#define SysTick (&rtb_systick)

/* NVIC and system functions (bsp/core.c). Priorities are the NVIC's 4 implemented bits. */
#define NVIC_USER_IRQ_OFFSET 16
void NVIC_SetPriorityGrouping(uint32_t PriorityGroup);
uint32_t NVIC_GetPriorityGrouping(void);
void NVIC_EnableIRQ(IRQn_Type IRQn);
uint32_t NVIC_GetEnableIRQ(IRQn_Type IRQn);
void NVIC_DisableIRQ(IRQn_Type IRQn);
uint32_t NVIC_GetPendingIRQ(IRQn_Type IRQn);
void NVIC_SetPendingIRQ(IRQn_Type IRQn);
void NVIC_ClearPendingIRQ(IRQn_Type IRQn);
uint32_t NVIC_GetActive(IRQn_Type IRQn);
void NVIC_SetPriority(IRQn_Type IRQn, uint32_t priority);
uint32_t NVIC_GetPriority(IRQn_Type IRQn);
uint32_t NVIC_EncodePriority(uint32_t PriorityGroup, uint32_t PreemptPriority, uint32_t SubPriority);
/* Ends the firmware process with status `reset` (§2): the world restarts it from power-on. */
__NO_RETURN void NVIC_SystemReset(void);
uint32_t SysTick_Config(uint32_t ticks);
/* ITM stimulus port 0: no trace probe is attached, so nothing is sent; returns ch as CMSIS's does. */
uint32_t ITM_SendChar(uint32_t ch);

#endif
