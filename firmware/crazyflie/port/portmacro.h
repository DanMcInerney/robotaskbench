/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * FreeRTOS's port header for RTB's single-threaded lockstep port, in
 * place of portable/GCC/ARM_CM4F/portmacro.h. The types are the Cortex-M4 port's (a 32-bit program, ILP32), so
 * 2026.08's FreeRTOSConfig.h, heap_4 and every task's stack size stay as they are.
 *
 * FreeRTOS's stack buffer for a task holds only the pointer to the task's own context (port.c), so a deleted task's
 * context is freed through portCLEAN_UP_TCB, which tasks.c expands where TCB_t is known. */
#ifndef PORTMACRO_H
#define PORTMACRO_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define portCHAR char
#define portFLOAT float
#define portDOUBLE double
#define portLONG long
#define portSHORT short
#define portSTACK_TYPE uint32_t
#define portBASE_TYPE long

typedef portSTACK_TYPE StackType_t;
typedef long BaseType_t;
typedef unsigned long UBaseType_t;

#if (configUSE_16_BIT_TICKS == 1)
typedef uint16_t TickType_t;
#define portMAX_DELAY (TickType_t)0xffff
#else
typedef uint32_t TickType_t;
#define portMAX_DELAY (TickType_t)0xffffffffUL
#define portTICK_TYPE_IS_ATOMIC 1
#endif

#define portSTACK_GROWTH (-1)
#define portTICK_PERIOD_MS ((TickType_t)1000 / configTICK_RATE_HZ)
#define portBYTE_ALIGNMENT 8
#define portDONT_DISCARD __attribute__((used))

/* Yields: deferred while an interrupt, a critical section or a masked region is active (port/rtb_port.h) */
void vPortYield(void);
void vPortYieldFromISR(void);
#define portYIELD() vPortYield()
#define portEND_SWITCHING_ISR(xSwitchRequired) \
    do {                                       \
        if ((xSwitchRequired) != pdFALSE)      \
            vPortYieldFromISR();               \
    } while (0)
#define portYIELD_FROM_ISR(x) portEND_SWITCHING_ISR(x)

/* Critical sections and masking: BASEPRI at configMAX_SYSCALL_INTERRUPT_PRIORITY, as the Cortex-M4 port does */
void vPortEnterCritical(void);
void vPortExitCritical(void);
uint32_t ulPortRaiseBASEPRI(void);
void vPortSetBASEPRI(uint32_t ulNewMaskValue);
void vPortDisableInterrupts(void);
void vPortEnableInterrupts(void);
#define portSET_INTERRUPT_MASK_FROM_ISR() ulPortRaiseBASEPRI()
#define portCLEAR_INTERRUPT_MASK_FROM_ISR(x) vPortSetBASEPRI(x)
#define portDISABLE_INTERRUPTS() vPortDisableInterrupts()
#define portENABLE_INTERRUPTS() vPortEnableInterrupts()
#define portENTER_CRITICAL() vPortEnterCritical()
#define portEXIT_CRITICAL() vPortExitCritical()

/* Tickless idle is not used (configUSE_TICKLESS_IDLE is 0); declared for FreeRTOS's default */
#ifndef portSUPPRESS_TICKS_AND_SLEEP
extern void vPortSuppressTicksAndSleep(TickType_t xExpectedIdleTime);
#define portSUPPRESS_TICKS_AND_SLEEP(xExpectedIdleTime) vPortSuppressTicksAndSleep(xExpectedIdleTime)
#endif

/* Optimised task selection, as on the Cortex-M4 (CLZ) */
#ifndef configUSE_PORT_OPTIMISED_TASK_SELECTION
#define configUSE_PORT_OPTIMISED_TASK_SELECTION 1
#endif
#if configUSE_PORT_OPTIMISED_TASK_SELECTION == 1
#if (configMAX_PRIORITIES > 32)
#error configUSE_PORT_OPTIMISED_TASK_SELECTION can only be set to 1 when configMAX_PRIORITIES is less than or equal to 32.
#endif
#define portRECORD_READY_PRIORITY(uxPriority, uxReadyPriorities) (uxReadyPriorities) |= (1UL << (uxPriority))
#define portRESET_READY_PRIORITY(uxPriority, uxReadyPriorities) (uxReadyPriorities) &= ~(1UL << (uxPriority))
#define portGET_HIGHEST_PRIORITY(uxTopPriority, uxReadyPriorities) \
    uxTopPriority = (31UL - (uint32_t)__builtin_clz((uxReadyPriorities)))
#endif

#define portTASK_FUNCTION_PROTO(vFunction, pvParameters) void vFunction(void *pvParameters)
#define portTASK_FUNCTION(vFunction, pvParameters) void vFunction(void *pvParameters)

#ifdef configASSERT
void vPortValidateInterruptPriority(void);
#define portASSERT_IF_INTERRUPT_PRIORITY_INVALID() vPortValidateInterruptPriority()
#endif

#define portNOP()
#define portINLINE __inline
#ifndef portFORCE_INLINE
#define portFORCE_INLINE inline __attribute__((always_inline))
#endif
#define portMEMORY_BARRIER() __asm volatile("" ::: "memory")

/* 1 inside a simulated interrupt (the ARM port reads IPSR) */
BaseType_t xPortIsInsideInterrupt(void);

/* A deleted task's context (its fiber or ucontext and stack), freed when FreeRTOS frees its TCB */
void rtb_port_task_free(StackType_t *pxTopOfStack);
#define portCLEAN_UP_TCB(pxTCB) rtb_port_task_free((StackType_t *)(pxTCB)->pxTopOfStack)

#ifdef __cplusplus
}
#endif

#endif
