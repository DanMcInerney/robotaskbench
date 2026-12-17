/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * <stdint.h> as the OpenCR board's C library gives it, for the PC's program. The host build forces this file into every compile (-include) and puts its directory first on the
 * include path, so ROBOTIS's code, the ST headers it includes and RTB's own files all see the board's types.
 *
 * Why: ARM's GCC 5-2016-q2 for arm-none-eabi with newlib types uint32_t as `unsigned long` and int32_t as `long`
 * (__UINT32_TYPE__, newlib's machine/_default_types.h); glibc on i686 types them as `unsigned int` and `int`. The
 * widths are equal, but C++ tells the types apart, so on i686 UARTClass::begin(uint32_t) would not override
 * HardwareSerial::begin(unsigned long) and Serial1..4 would be abstract. The fast types differ in width too
 * (int_fast8_t is `int` on the board). Every type below is the board's, from `arm-none-eabi-gcc -mcpu=cortex-m7
 * -mthumb -dM -E` (5.4.1) and newlib 2.4.0's stdint.h.
 *
 * glibc's own <stdint.h> and the parts of it other glibc headers include (<sys/types.h> takes bits/stdint-intn.h) are
 * kept out by their guard macros, defined here, so no glibc header typedefs these names differently. C has no name
 * mangling and the widths are the same, so glibc's functions are called correctly with these types; nothing the
 * firmware calls in libstdc++ takes them. abi/check.cpp asserts every identity. */
#ifndef RTB_ABI_STDINT_H
#define RTB_ABI_STDINT_H

#define _STDINT_H 1
#define _BITS_STDINT_INTN_H 1
#define _BITS_STDINT_UINTN_H 1
#define _BITS_STDINT_LEAST_H 1

typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef short int16_t;
typedef unsigned short uint16_t;
typedef long int32_t;
typedef unsigned long uint32_t;
typedef long long int64_t;
typedef unsigned long long uint64_t;

typedef signed char int_least8_t;
typedef unsigned char uint_least8_t;
typedef short int_least16_t;
typedef unsigned short uint_least16_t;
typedef long int_least32_t;
typedef unsigned long uint_least32_t;
typedef long long int_least64_t;
typedef unsigned long long uint_least64_t;

typedef int int_fast8_t;
typedef unsigned int uint_fast8_t;
typedef int int_fast16_t;
typedef unsigned int uint_fast16_t;
typedef int int_fast32_t;
typedef unsigned int uint_fast32_t;
typedef long long int_fast64_t;
typedef unsigned long long uint_fast64_t;

typedef int intptr_t;
typedef unsigned int uintptr_t;
typedef long long intmax_t;
typedef unsigned long long uintmax_t;

#define INT8_MIN (-128)
#define INT8_MAX 127
#define UINT8_MAX 255
#define INT16_MIN (-32767 - 1)
#define INT16_MAX 32767
#define UINT16_MAX 65535
#define INT32_MIN (-2147483647L - 1)
#define INT32_MAX 2147483647L
#define UINT32_MAX 4294967295UL
#define INT64_MIN (-9223372036854775807LL - 1)
#define INT64_MAX 9223372036854775807LL
#define UINT64_MAX 18446744073709551615ULL

#define INT_LEAST8_MIN INT8_MIN
#define INT_LEAST8_MAX INT8_MAX
#define UINT_LEAST8_MAX UINT8_MAX
#define INT_LEAST16_MIN INT16_MIN
#define INT_LEAST16_MAX INT16_MAX
#define UINT_LEAST16_MAX UINT16_MAX
#define INT_LEAST32_MIN INT32_MIN
#define INT_LEAST32_MAX INT32_MAX
#define UINT_LEAST32_MAX UINT32_MAX
#define INT_LEAST64_MIN INT64_MIN
#define INT_LEAST64_MAX INT64_MAX
#define UINT_LEAST64_MAX UINT64_MAX

#define INT_FAST8_MIN (-2147483647 - 1)
#define INT_FAST8_MAX 2147483647
#define UINT_FAST8_MAX 4294967295U
#define INT_FAST16_MIN (-2147483647 - 1)
#define INT_FAST16_MAX 2147483647
#define UINT_FAST16_MAX 4294967295U
#define INT_FAST32_MIN (-2147483647 - 1)
#define INT_FAST32_MAX 2147483647
#define UINT_FAST32_MAX 4294967295U
#define INT_FAST64_MIN INT64_MIN
#define INT_FAST64_MAX INT64_MAX
#define UINT_FAST64_MAX UINT64_MAX

#define INTPTR_MIN (-2147483647 - 1)
#define INTPTR_MAX 2147483647
#define UINTPTR_MAX 4294967295U
#define INTMAX_MIN INT64_MIN
#define INTMAX_MAX INT64_MAX
#define UINTMAX_MAX UINT64_MAX
#define PTRDIFF_MIN (-2147483647 - 1)
#define PTRDIFF_MAX 2147483647
#define SIZE_MAX 4294967295U
#define SIG_ATOMIC_MIN (-2147483647 - 1)
#define SIG_ATOMIC_MAX 2147483647
/* WCHAR_MIN, WCHAR_MAX: glibc's <wchar.h> gives the host's (wchar_t is the compiler's, and kept code uses none) */

#define INT8_C(x) x
#define UINT8_C(x) x
#define INT16_C(x) x
#define UINT16_C(x) x
#define INT32_C(x) x##L
#define UINT32_C(x) x##UL
#define INT64_C(x) x##LL
#define UINT64_C(x) x##ULL
#define INTMAX_C(x) x##LL
#define UINTMAX_C(x) x##ULL

#endif
