// SPDX-License-Identifier: GPL-3.0-or-later
//
// The board's type identities in the PC's program (abi/stdint.h): compiled
// by the host build with the host program's own flags and include path, after glibc's and libstdc++'s headers that
// the firmware's files include, so a header that typedefs these names its own way fails here first. The values are
// arm-none-eabi-gcc 5.4.1's for -mcpu=cortex-m7 -mthumb (newlib 2.4.0); abi/stdint.h says why each matters.
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#include <inttypes.h>
#include <math.h>
#include <cstdint>
#include <new>
#include <type_traits>

#ifndef RTB_ABI_STDINT_H
#error "abi/stdint.h is not the <stdint.h> this compile sees"
#endif

#define SAME(a, b) static_assert(std::is_same<a, b>::value, #a " is " #b " on the board")
SAME(int8_t, signed char);
SAME(uint8_t, unsigned char);
SAME(int16_t, short);
SAME(uint16_t, unsigned short);
SAME(int32_t, long);
SAME(uint32_t, unsigned long);
SAME(int64_t, long long);
SAME(uint64_t, unsigned long long);
SAME(int_least32_t, long);
SAME(uint_least32_t, unsigned long);
SAME(int_fast8_t, int);
SAME(uint_fast8_t, unsigned int);
SAME(int_fast16_t, int);
SAME(uint_fast32_t, unsigned int);
SAME(intptr_t, int);
SAME(uintptr_t, unsigned int);
SAME(size_t, unsigned int);
SAME(ptrdiff_t, int);
SAME(std::uint32_t, unsigned long);
SAME(std::int32_t, long);
SAME(decltype(UINT32_C(1)), unsigned long);
SAME(decltype(INT32_C(1)), long);

// What the board's ABI flags give (-funsigned-char -fshort-enums -malign-double): plain char unsigned, an enum the
// smallest type that holds it, 64-bit members aligned to 8 in structs
static_assert(static_cast<char>(-1) > 0, "plain char is unsigned on the board");
enum small_enum { SMALL_A = 1 };
static_assert(sizeof(small_enum) == 1, "an enum is the smallest type that holds it on the board");
struct aligned64 { char c; double d; long long ll; };
static_assert(offsetof(aligned64, d) == 8 && offsetof(aligned64, ll) == 16, "64-bit members align to 8");
static_assert(sizeof(long) == 4 && sizeof(void *) == 4 && sizeof(float) == 4 && sizeof(double) == 8, "ILP32");

int main() { return 0; }
