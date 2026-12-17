/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * RTB's cmsis_compiler.h for the host build. CMSIS-DSP's arm_math.h includes it (through cf_math.h), and CMSIS's own
 * pulls in cmsis_gcc.h, whose intrinsics are ARM assembly. RTB's include/ comes first on the include path, so this
 * file and RTB's cmsis_gcc.h are the ones compiled. */
#ifndef RTB_CMSIS_COMPILER_H
#define RTB_CMSIS_COMPILER_H

#include <stdint.h>

#if !defined(__GNUC__)
#error "RTB's host build is GCC only"
#endif

#include "cmsis_gcc.h"

#endif
