/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Forced into every object of the Windows host build (tools/hostbuild.py, TARGETS["windows"]["math"]), so that the
 * firmware's expf and powf calls reach newlib's, the drone's.
 *
 * mingw-w64's <math.h> defines expf and powf as inline functions computing (float)exp((double)x) and
 * (float)pow((double)x, (double)y), which GCC inlines at -O2 (a noinline redeclaration does not stop it), so the calls
 * would never leave the object. Here <math.h> comes in once with those two names taken by its own inline definitions,
 * which nothing then calls, and the real names are declared as plain functions: GCC treats them as the builtins they
 * are (constants fold as on the drone) and calls the rest, which libnewlibm.a answers. tools/libm.py's proof checks it.
 *
 * __CRT__NO_INLINE, which removes all of mingw-w64's inline definitions, would also do this, but it turns isnan and
 * fpclassify into calls to __isnanf and __fpclassifyf, and libnewlibm.a's __fpclassifyf (newlib's, which newlib's own
 * fmaxf and fminf call) returns newlib's FP_ values where mingw-w64's isinf and isfinite expect its own. Its other
 * inline definitions stay: isnan, fpclassify and the others are tests of the bits, as exact as newlib's builtins. */
#ifndef RTB_MINGW_MATH_H
#define RTB_MINGW_MATH_H

#define expf rtb_mingw_inline_expf
#define powf rtb_mingw_inline_powf
#include <math.h>
#undef expf
#undef powf

float expf(float);
float powf(float, float);

#endif
