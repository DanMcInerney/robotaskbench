/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * CMSIS's core intrinsics for the PC's program, in place of ARM's cmsis_gcc.h V4.30 (the variant's
 * bsp/opencr/include/, which core_cm7.h includes from its own directory: tools/hostbuild.py copies those headers and
 * puts this file among them).
 *
 * Only what something kept requires (T4a's repair: no intrinsic without a caller). What touches the core's state is
 * RTB's, defined by the port (port/core.c): PRIMASK, which the port's own models mask with (port/hal.c, port/core.c),
 * and the barriers and the hint core_cm7.h's inline functions name (__DSB and __ISB, which kept code calls, and
 * __NOP). Bit reversal and leading zeros, which stm32f7xx.h's POSITION_VAL takes, are written here in C. Anything
 * else ARM's file defines (the other waits and hints, BASEPRI and FAULTMASK, the exception number, the byte reversals
 * and rotation, the SIMD instructions, the exclusive and unprivileged loads, the stack pointers, the FPU's status
 * register) kept code does not reach; it is declared and defined nowhere, so a caller fails to compile. core_cm7.h
 * has defined __ASM, __INLINE and __STATIC_INLINE before it includes this file. */
#ifndef __CMSIS_GCC_H
#define __CMSIS_GCC_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* PRIMASK: the port's model of it */
void __enable_irq(void);
void __disable_irq(void);
uint32_t __get_PRIMASK(void);
void __set_PRIMASK(uint32_t priMask);

/* A hint and two barriers: a barrier orders nothing in a program with one thread and no other bus master */
void __NOP(void);
void __ISB(void);
void __DSB(void);

static inline uint32_t __RBIT(uint32_t value)
{
    uint32_t result = 0;
    for (int i = 0; i < 32; i++) {
        result = (result << 1) | (value & 1u);
        value >>= 1;
    }
    return result;
}
/* ARM's CLZ gives 32 for 0, where __builtin_clz is undefined */
static inline uint8_t __CLZ(uint32_t value) { return value == 0u ? 32u : (uint8_t)__builtin_clz(value); }

#ifdef __cplusplus
}
#endif

#endif
