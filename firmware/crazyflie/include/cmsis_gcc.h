/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * RTB's cmsis_gcc.h: CMSIS's compiler macros and core intrinsics for a 32-bit x86 host.
 * - Interrupt masking goes through the lockstep port (port/rtb_irq.h): PRIMASK is __disable_irq/__enable_irq,
 *   BASEPRI is FreeRTOS's mask.
 * - Barriers are compiler barriers: one thread runs.
 * - The integer and SIMD intrinsics CMSIS-DSP uses with ARM_MATH_CM4 are C, written from the instructions'
 *   pseudocode in the ARMv7-M Architecture Reference Manual (A7.7). The Q flag they set on the chip is not kept;
 *   nothing reads it. */
#ifndef RTB_CMSIS_GCC_H
#define RTB_CMSIS_GCC_H

#include <stdint.h>

#ifndef __ASM
#define __ASM __asm
#endif
#ifndef __INLINE
#define __INLINE inline
#endif
#ifndef __STATIC_INLINE
#define __STATIC_INLINE static inline
#endif
#ifndef __STATIC_FORCEINLINE
#define __STATIC_FORCEINLINE __attribute__((always_inline)) static inline
#endif
#ifndef __NO_RETURN
#define __NO_RETURN __attribute__((__noreturn__))
#endif
#ifndef __USED
#define __USED __attribute__((used))
#endif
#ifndef __WEAK
#define __WEAK __attribute__((weak))
#endif
#ifndef __PACKED
#define __PACKED __attribute__((packed, aligned(1)))
#endif
#ifndef __PACKED_STRUCT
#define __PACKED_STRUCT struct __attribute__((packed, aligned(1)))
#endif
#ifndef __PACKED_UNION
#define __PACKED_UNION union __attribute__((packed, aligned(1)))
#endif
#ifndef __ALIGNED
#define __ALIGNED(x) __attribute__((aligned(x)))
#endif
#ifndef __RESTRICT
#define __RESTRICT __restrict
#endif
#ifndef __COMPILER_BARRIER
#define __COMPILER_BARRIER() __asm volatile("" ::: "memory")
#endif

#ifndef __UNALIGNED_UINT16_READ
__PACKED_STRUCT rtb_u16_unaligned { uint16_t v; };
#define __UNALIGNED_UINT16_READ(addr) (((const struct rtb_u16_unaligned *)(const void *)(addr))->v)
#define __UNALIGNED_UINT16_WRITE(addr, val) (void)((((struct rtb_u16_unaligned *)(void *)(addr))->v) = (val))
#endif
#ifndef __UNALIGNED_UINT32_READ
__PACKED_STRUCT rtb_u32_unaligned { uint32_t v; };
#define __UNALIGNED_UINT32_READ(addr) (((const struct rtb_u32_unaligned *)(const void *)(addr))->v)
#define __UNALIGNED_UINT32_WRITE(addr, val) (void)((((struct rtb_u32_unaligned *)(void *)(addr))->v) = (val))
#define __UNALIGNED_UINT32(x) (((struct rtb_u32_unaligned *)(x))->v)
#endif

/* Interrupt masking and the core's special registers: the port's (port/rtb_irq.h). */
void rtb_irq_disable(void);
void rtb_irq_enable(void);
uint32_t rtb_irq_primask(void);
uint32_t rtb_irq_basepri(void);
void rtb_irq_set_basepri(uint32_t value);
void rtb_port_wfi(void);

__STATIC_FORCEINLINE void __enable_irq(void) { rtb_irq_enable(); }
__STATIC_FORCEINLINE void __disable_irq(void) { rtb_irq_disable(); }
__STATIC_FORCEINLINE uint32_t __get_PRIMASK(void) { return rtb_irq_primask(); }
__STATIC_FORCEINLINE void __set_PRIMASK(uint32_t priMask) { if (priMask & 1U) rtb_irq_disable(); else rtb_irq_enable(); }
__STATIC_FORCEINLINE uint32_t __get_BASEPRI(void) { return rtb_irq_basepri(); }
__STATIC_FORCEINLINE void __set_BASEPRI(uint32_t basePri) { rtb_irq_set_basepri(basePri); }

__STATIC_FORCEINLINE void __NOP(void) {}
__STATIC_FORCEINLINE void __WFI(void) { rtb_port_wfi(); }
__STATIC_FORCEINLINE void __WFE(void) { rtb_port_wfi(); }
__STATIC_FORCEINLINE void __SEV(void) {}
__STATIC_FORCEINLINE void __ISB(void) { __COMPILER_BARRIER(); }
__STATIC_FORCEINLINE void __DSB(void) { __COMPILER_BARRIER(); }
__STATIC_FORCEINLINE void __DMB(void) { __COMPILER_BARRIER(); }

/* Bit manipulation */
__STATIC_FORCEINLINE uint32_t __REV(uint32_t value) { return __builtin_bswap32(value); }
__STATIC_FORCEINLINE uint32_t __REV16(uint32_t value)
{
    return ((value & 0x00FF00FFUL) << 8) | ((value & 0xFF00FF00UL) >> 8);
}
__STATIC_FORCEINLINE int16_t __REVSH(int16_t value) { return (int16_t)__builtin_bswap16((uint16_t)value); }
__STATIC_FORCEINLINE uint32_t __ROR(uint32_t op1, uint32_t op2)
{
    op2 %= 32U;
    return op2 == 0U ? op1 : (op1 >> op2) | (op1 << (32U - op2));
}
__STATIC_FORCEINLINE uint32_t __RBIT(uint32_t value)
{
    uint32_t r = 0;
    for (int i = 0; i < 32; i++) r |= ((value >> i) & 1U) << (31 - i);
    return r;
}
__STATIC_FORCEINLINE uint8_t __CLZ(uint32_t value) { return value == 0U ? 32U : (uint8_t)__builtin_clz(value); }

/* Saturation (SSAT, USAT): to a signed or unsigned range of `sat` bits */
__STATIC_FORCEINLINE int32_t rtb_ssat(int32_t val, uint32_t sat)
{
    if (sat >= 1U && sat <= 32U) {
        const int32_t max = (int32_t)((1ULL << (sat - 1U)) - 1U);
        const int32_t min = -1 - max;
        if (val > max) return max;
        if (val < min) return min;
    }
    return val;
}
__STATIC_FORCEINLINE uint32_t rtb_usat(int32_t val, uint32_t sat)
{
    if (sat <= 31U) {
        const uint32_t max = (1UL << sat) - 1U;
        if (val > (int32_t)max) return max;
        if (val < 0) return 0U;
    }
    return (uint32_t)val;
}
#define __SSAT(ARG1, ARG2) rtb_ssat((int32_t)(ARG1), (uint32_t)(ARG2))
#define __USAT(ARG1, ARG2) rtb_usat((int32_t)(ARG1), (uint32_t)(ARG2))

/* DSP extension (A7.7): lanes are signed 8- or 16-bit fields of a 32-bit word */
#define RTB_LO16(x) ((int32_t)(int16_t)((uint32_t)(x) & 0xFFFFU))
#define RTB_HI16(x) ((int32_t)(int16_t)((uint32_t)(x) >> 16))
#define RTB_PACK16(hi, lo) ((((uint32_t)(hi) & 0xFFFFU) << 16) | ((uint32_t)(lo) & 0xFFFFU))

__STATIC_FORCEINLINE int32_t rtb_sat16(int32_t v) { return v > 32767 ? 32767 : v < -32768 ? -32768 : v; }
__STATIC_FORCEINLINE int32_t rtb_sat8(int32_t v) { return v > 127 ? 127 : v < -128 ? -128 : v; }

__STATIC_FORCEINLINE int32_t __QADD(int32_t op1, int32_t op2)
{
    int64_t r = (int64_t)op1 + op2;
    return r > INT32_MAX ? INT32_MAX : r < INT32_MIN ? INT32_MIN : (int32_t)r;
}
__STATIC_FORCEINLINE int32_t __QSUB(int32_t op1, int32_t op2)
{
    int64_t r = (int64_t)op1 - op2;
    return r > INT32_MAX ? INT32_MAX : r < INT32_MIN ? INT32_MIN : (int32_t)r;
}
__STATIC_FORCEINLINE uint32_t __QADD8(uint32_t op1, uint32_t op2)
{
    uint32_t r = 0;
    for (int i = 0; i < 32; i += 8)
        r |= ((uint32_t)rtb_sat8((int8_t)(op1 >> i) + (int8_t)(op2 >> i)) & 0xFFU) << i;
    return r;
}
__STATIC_FORCEINLINE uint32_t __QSUB8(uint32_t op1, uint32_t op2)
{
    uint32_t r = 0;
    for (int i = 0; i < 32; i += 8)
        r |= ((uint32_t)rtb_sat8((int8_t)(op1 >> i) - (int8_t)(op2 >> i)) & 0xFFU) << i;
    return r;
}
__STATIC_FORCEINLINE uint32_t __QADD16(uint32_t op1, uint32_t op2)
{
    return RTB_PACK16(rtb_sat16(RTB_HI16(op1) + RTB_HI16(op2)), rtb_sat16(RTB_LO16(op1) + RTB_LO16(op2)));
}
__STATIC_FORCEINLINE uint32_t __QSUB16(uint32_t op1, uint32_t op2)
{
    return RTB_PACK16(rtb_sat16(RTB_HI16(op1) - RTB_HI16(op2)), rtb_sat16(RTB_LO16(op1) - RTB_LO16(op2)));
}
__STATIC_FORCEINLINE uint32_t __SHADD16(uint32_t op1, uint32_t op2)
{
    return RTB_PACK16((RTB_HI16(op1) + RTB_HI16(op2)) >> 1, (RTB_LO16(op1) + RTB_LO16(op2)) >> 1);
}
__STATIC_FORCEINLINE uint32_t __SHSUB16(uint32_t op1, uint32_t op2)
{
    return RTB_PACK16((RTB_HI16(op1) - RTB_HI16(op2)) >> 1, (RTB_LO16(op1) - RTB_LO16(op2)) >> 1);
}
/* QASX: hi = sat(a.hi + b.lo), lo = sat(a.lo - b.hi); QSAX: hi = sat(a.hi - b.lo), lo = sat(a.lo + b.hi) */
__STATIC_FORCEINLINE uint32_t __QASX(uint32_t op1, uint32_t op2)
{
    return RTB_PACK16(rtb_sat16(RTB_HI16(op1) + RTB_LO16(op2)), rtb_sat16(RTB_LO16(op1) - RTB_HI16(op2)));
}
__STATIC_FORCEINLINE uint32_t __QSAX(uint32_t op1, uint32_t op2)
{
    return RTB_PACK16(rtb_sat16(RTB_HI16(op1) - RTB_LO16(op2)), rtb_sat16(RTB_LO16(op1) + RTB_HI16(op2)));
}
__STATIC_FORCEINLINE uint32_t __SHASX(uint32_t op1, uint32_t op2)
{
    return RTB_PACK16((RTB_HI16(op1) + RTB_LO16(op2)) >> 1, (RTB_LO16(op1) - RTB_HI16(op2)) >> 1);
}
__STATIC_FORCEINLINE uint32_t __SHSAX(uint32_t op1, uint32_t op2)
{
    return RTB_PACK16((RTB_HI16(op1) - RTB_LO16(op2)) >> 1, (RTB_LO16(op1) + RTB_HI16(op2)) >> 1);
}
/* Dual 16-bit multiplies: X exchanges op2's halves first */
__STATIC_FORCEINLINE uint32_t __SMUAD(uint32_t op1, uint32_t op2)
{
    return (uint32_t)(RTB_LO16(op1) * RTB_LO16(op2) + RTB_HI16(op1) * RTB_HI16(op2));
}
__STATIC_FORCEINLINE uint32_t __SMUADX(uint32_t op1, uint32_t op2)
{
    return (uint32_t)(RTB_LO16(op1) * RTB_HI16(op2) + RTB_HI16(op1) * RTB_LO16(op2));
}
__STATIC_FORCEINLINE uint32_t __SMUSD(uint32_t op1, uint32_t op2)
{
    return (uint32_t)(RTB_LO16(op1) * RTB_LO16(op2) - RTB_HI16(op1) * RTB_HI16(op2));
}
__STATIC_FORCEINLINE uint32_t __SMUSDX(uint32_t op1, uint32_t op2)
{
    return (uint32_t)(RTB_LO16(op1) * RTB_HI16(op2) - RTB_HI16(op1) * RTB_LO16(op2));
}
__STATIC_FORCEINLINE uint32_t __SMLAD(uint32_t op1, uint32_t op2, uint32_t op3)
{
    return op3 + (uint32_t)(RTB_LO16(op1) * RTB_LO16(op2)) + (uint32_t)(RTB_HI16(op1) * RTB_HI16(op2));
}
__STATIC_FORCEINLINE uint32_t __SMLADX(uint32_t op1, uint32_t op2, uint32_t op3)
{
    return op3 + (uint32_t)(RTB_LO16(op1) * RTB_HI16(op2)) + (uint32_t)(RTB_HI16(op1) * RTB_LO16(op2));
}
__STATIC_FORCEINLINE uint32_t __SMLSDX(uint32_t op1, uint32_t op2, uint32_t op3)
{
    return op3 + (uint32_t)(RTB_LO16(op1) * RTB_HI16(op2)) - (uint32_t)(RTB_HI16(op1) * RTB_LO16(op2));
}
__STATIC_FORCEINLINE uint64_t __SMLALD(uint32_t op1, uint32_t op2, uint64_t acc)
{
    return (uint64_t)((int64_t)acc + (int64_t)RTB_LO16(op1) * RTB_LO16(op2) + (int64_t)RTB_HI16(op1) * RTB_HI16(op2));
}
__STATIC_FORCEINLINE uint64_t __SMLALDX(uint32_t op1, uint32_t op2, uint64_t acc)
{
    return (uint64_t)((int64_t)acc + (int64_t)RTB_LO16(op1) * RTB_HI16(op2) + (int64_t)RTB_HI16(op1) * RTB_LO16(op2));
}
/* SMMLA: the most significant word of (op3 << 32) + op1 * op2, truncated */
__STATIC_FORCEINLINE int32_t __SMMLA(int32_t op1, int32_t op2, int32_t op3)
{
    return (int32_t)((((uint64_t)(uint32_t)op3 << 32) + (uint64_t)((int64_t)op1 * op2)) >> 32);
}
/* SXTB16: bytes 0 and 2, sign-extended into the two halfwords */
__STATIC_FORCEINLINE uint32_t __SXTB16(uint32_t op1)
{
    return RTB_PACK16((int8_t)(op1 >> 16), (int8_t)op1);
}
#define __PKHBT(ARG1, ARG2, ARG3) ((((uint32_t)(ARG1)) & 0x0000FFFFUL) | ((((uint32_t)(ARG2)) << (ARG3)) & 0xFFFF0000UL))
#define __PKHTB(ARG1, ARG2, ARG3) ((((uint32_t)(ARG1)) & 0xFFFF0000UL) | ((((uint32_t)(ARG2)) >> (ARG3)) & 0x0000FFFFUL))

#endif
