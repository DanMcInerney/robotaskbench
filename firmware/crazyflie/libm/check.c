/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * libm's contract test: every math function the firmware links,
 * run over the same inputs by the drone's own libm and by the host programs' copy of it, whose outputs must agree bit
 * for bit. tools/libmcheck.py builds it three ways and compares what each writes:
 *   - for the drone: arm-none-eabi-gcc for the Cortex-M4F against newlib's thumb/v7e-m+fp/hard libm.a, the archive
 *     Bitcraze's ARM build links, run on QEMU's Cortex-M4 (m4.c, m4.ld);
 *   - for Linux and Windows: the host compilers against libnewlibm.a, the archive tools/libm.py builds from the same
 *     newlib sources and links into cf2-rtb and cf2-rtb.exe.
 *
 * Which functions: the generated header libm_funcs.h (tools/libmcheck.py, from the ARM build's link map) lists them
 * as RTB_LIBM(name); a name with no SPEC_name below fails the compile, so a function the firmware starts linking is
 * never left untested.
 *
 * Inputs: built from integers only (bit patterns, a seeded xorshift, exact int-to-float conversions and power-of-two
 * steps), so all three builds generate the same inputs whatever their compilers do with floating point. Each function
 * draws from:
 *   - edge cases: the format's (signed zeros, subnormals, extremes, infinities, NaNs) and every 32-bit constant in the
 *     newlib sources compiled (RTB_LIBM_SRC_EDGES: the thresholds fdlibm's code branches on), each with its sign
 *     flipped and one and two ulps either side;
 *   - a stride over every bit pattern;
 *   - its own intervals, spaced evenly in bit pattern (so evenly over each binade) and on an even grid;
 *   - seeded random patterns over the whole range and over its intervals.
 * Two-argument functions take pairs of the format's edges, edges against random patterns, random pairs, and random
 * pairs within their boxes; powf adds whole-number exponents, atan2f and fmodf small whole numbers. The list also holds
 * the calls only the hosts' compiler makes (tools/libm.py HOST_ONLY: sincosf, which GCC makes of sinf(x) and cosf(x)
 * on the hosts), so that the newlib member answering them is tested too: on the drone it is linked here only.
 *
 * Output, little-endian: "RTBLIBM1", the family size N (u32), the number of functions (u32); then per function its
 * name (16 bytes, NUL-padded), its kind (u32: 1 float(float), 2 float(float, float), 3 double(double, double),
 * 4 void(float, float *, float *), sincosf's: one argument, two results), its record count (u32), and its records,
 * each the arguments' bits then the results'. */

#include <math.h>
#include <stdint.h>

#include "libm_funcs.h" /* RTB_LIBM_N, RTB_LIBM_FUNCS, RTB_LIBM_SRC_EDGES */

/* The platform's side: m4.c on the drone, main() below on the hosts */
void rtb_out(const void *p, unsigned n);
int rtb_check(void);

/* GNU's, declared by newlib's, glibc's and mingw-w64's math.h only for _GNU_SOURCE or not at all */
void sincosf(float x, float *sin_x, float *cos_x);

enum kind { F_F = 1, F_FF = 2, D_DD = 3, F_SINCOS = 4 };
enum extra { X_NONE = 0, X_TRIG = 1, X_POWINT = 2, X_GRID = 4 };

/* An interval of x, and of y for two arguments, that the function's code cares about */
struct box {
    float xlo, xhi, ylo, yhi;
};

struct spec {
    const char *name;
    int kind;
    void (*fn)(void);
    const struct box *box;
    int nbox;
    int extra;
};

static const struct box BOX_trig[] = {{-64.0f, 64.0f, 0, 0}, {-1.0e4f, 1.0e4f, 0, 0}, {-1.0e-3f, 1.0e-3f, 0, 0}};
static const struct box BOX_unit[] = {{-1.0f, 1.0f, 0, 0}, {-1.25f, 1.25f, 0, 0}, {0.5f, 1.0f, 0, 0}};
static const struct box BOX_atan[] = {{-16.0f, 16.0f, 0, 0}, {-1.0e6f, 1.0e6f, 0, 0}};
static const struct box BOX_atan2[] = {{-10.0f, 10.0f, -10.0f, 10.0f}, {-1.0e-3f, 1.0e-3f, -1.0f, 1.0f}};
static const struct box BOX_exp[] = {{-110.0f, 95.0f, 0, 0}, {-1.0f, 1.0f, 0, 0}};
static const struct box BOX_pow[] = {{0.0f, 64.0f, -40.0f, 40.0f}, {0.5f, 2.0f, -200.0f, 200.0f},
                                     {-8.0f, 8.0f, -12.0f, 12.0f}};
static const struct box BOX_log[] = {{0.0f, 1.0e6f, 0, 0}, {0.5f, 2.0f, 0, 0}, {-1.0f, 1.0f, 0, 0}};
static const struct box BOX_cbrt[] = {{-8.0f, 8.0f, 0, 0}, {-1.0e30f, 1.0e30f, 0, 0}};
static const struct box BOX_fmod[] = {{-1.0e4f, 1.0e4f, -10.0f, 10.0f}, {-1.0e30f, 1.0e30f, -1.0e-3f, 1.0e-3f}};
static const struct box BOX_floor[] = {{-1.6777216e7f, 1.6777216e7f, 0, 0}, {-4.0f, 4.0f, 0, 0}};
static const struct box BOX_minmax[] = {{-4.0f, 4.0f, -4.0f, 4.0f}};

#define SPEC(n, k, b, x) {#n, k, (void (*)(void))n, b, (int)(sizeof b / sizeof b[0]), x}
#define SPEC_sinf SPEC(sinf, F_F, BOX_trig, X_TRIG)
#define SPEC_cosf SPEC(cosf, F_F, BOX_trig, X_TRIG)
#define SPEC_tanf SPEC(tanf, F_F, BOX_trig, X_TRIG)
#define SPEC_asinf SPEC(asinf, F_F, BOX_unit, X_NONE)
#define SPEC_acosf SPEC(acosf, F_F, BOX_unit, X_NONE)
#define SPEC_atanf SPEC(atanf, F_F, BOX_atan, X_NONE)
#define SPEC_atan2f SPEC(atan2f, F_FF, BOX_atan2, X_GRID)
#define SPEC_expf SPEC(expf, F_F, BOX_exp, X_NONE)
#define SPEC_powf SPEC(powf, F_FF, BOX_pow, X_POWINT)
#define SPEC_log10f SPEC(log10f, F_F, BOX_log, X_NONE)
#define SPEC_cbrtf SPEC(cbrtf, F_F, BOX_cbrt, X_NONE)
#define SPEC_fmodf SPEC(fmodf, F_FF, BOX_fmod, X_GRID)
#define SPEC_floorf SPEC(floorf, F_F, BOX_floor, X_NONE)
#define SPEC_fminf SPEC(fminf, F_FF, BOX_minmax, X_NONE)
#define SPEC_fmaxf SPEC(fmaxf, F_FF, BOX_minmax, X_NONE)
#define SPEC_fmin SPEC(fmin, D_DD, BOX_minmax, X_NONE)
#define SPEC_fmax SPEC(fmax, D_DD, BOX_minmax, X_NONE)
#define SPEC_sincosf SPEC(sincosf, F_SINCOS, BOX_trig, X_TRIG)

#define RTB_LIBM(n) SPEC_##n,
static const struct spec SPECS[] = {RTB_LIBM_FUNCS};
#undef RTB_LIBM

/* The format's edges and a few common values (the sources' constants follow in SRC_EDGE) */
static const uint32_t EDGE[] = {
    0x00000000, 0x00000001, 0x00000002, 0x007fffff, 0x00800000, 0x00400000, 0x7f7fffff, 0x7f800000, 0x7fc00000,
    0x7fa00000, 0x7fffffff, 0x3f800000, 0x3f000000, 0x40000000, 0x40400000, 0x41200000, 0x3dcccccd, 0x3e800000,
    0x3f400000, 0x3f3504f3, 0x40490fdb, 0x3fc90fdb, 0x3f490fdb, 0x40c90fdb, 0x4b000000, 0x4b800000, 0x4f000000,
    0x5f800000, 0x34000000, 0x0d800000, 0x71800000,
};
#define NEDGE ((uint32_t)(sizeof EDGE / sizeof EDGE[0]))
static const uint32_t SRC_EDGE[] = {RTB_LIBM_SRC_EDGES};
#define NSRC ((uint32_t)(sizeof SRC_EDGE / sizeof SRC_EDGE[0]))
#define NVARIANT 10 /* both signs, and 0, +1, -1, +2, -2 ulps */
#define NEDGES ((NEDGE + NSRC) * NVARIANT)

static const uint64_t EDGE_D[] = {
    0x0000000000000000ull, 0x0000000000000001ull, 0x000fffffffffffffull, 0x0010000000000000ull,
    0x7fefffffffffffffull, 0x7ff0000000000000ull, 0x7ff8000000000000ull, 0x7ff4000000000000ull,
    0x7fffffffffffffffull, 0x3ff0000000000000ull, 0x3fe0000000000000ull, 0x4000000000000000ull,
    0x3ff0000000000001ull, 0x3fefffffffffffffull, 0x47efffffe0000000ull, 0x3810000000000000ull,
};
#define NEDGE_D ((uint32_t)(sizeof EDGE_D / sizeof EDGE_D[0]))

static uint32_t rng;

static uint32_t next(void)
{
    rng ^= rng << 13;
    rng ^= rng >> 17;
    rng ^= rng << 5;
    return rng;
}

static uint32_t seed_of(const char *s)
{
    uint32_t h = 2166136261u;
    while (*s) h = (h ^ (unsigned char)*s++) * 16777619u;
    return h ? h : 1;
}

static uint32_t bits_f(float f)
{
    union { float f; uint32_t u; } v = {.f = f};
    return v.u;
}

static float f_bits(uint32_t u)
{
    union { uint32_t u; float f; } v = {.u = u};
    return v.f;
}

static double d_bits(uint64_t u)
{
    union { uint64_t u; double d; } v = {.u = u};
    return v.d;
}

/* Edge i: edge i/10, with its sign flipped when i is odd and moved (i/2)%5 steps of 0, +1, -1, +2, -2 ulps */
static uint32_t edge_at(uint32_t i)
{
    static const int32_t off[] = {0, 1, -1, 2, -2};
    uint32_t e = i / NVARIANT % (NEDGE + NSRC);
    uint32_t b = (e < NEDGE ? EDGE[e] : SRC_EDGE[e - NEDGE]) ^ ((i & 1) ? 0x80000000u : 0);
    return b + (uint32_t)off[i / 2 % 5];
}

/* A float interval as bit patterns: sign, and the magnitudes' patterns, smaller first; one that spans zero is taken
 * as its two halves */
struct span {
    uint32_t sign, a, b;
};

static struct span half(float lo, float hi, int negative)
{
    struct span s;
    uint32_t l = bits_f(lo) & 0x7fffffffu, h = bits_f(hi) & 0x7fffffffu;
    if (negative) {
        s.sign = 0x80000000u;
        s.a = (lo < 0 && hi < 0) ? h : 0;
        s.b = l;
    } else {
        s.sign = 0;
        s.a = (lo > 0) ? l : 0;
        s.b = h;
    }
    return s;
}

static uint32_t at(struct span s, uint64_t i, uint64_t n)
{
    return s.sign | (s.a + (uint32_t)((uint64_t)(s.b - s.a) * i / (n > 1 ? n - 1 : 1)));
}

/* Pattern i of n, evenly spaced over [lo, hi] */
static uint32_t interp(float lo, float hi, uint32_t i, uint32_t n)
{
    if (hi <= 0) return at(half(lo, hi, 1), i, n);
    if (lo >= 0) return at(half(lo, hi, 0), i, n);
    if (i < n / 2) return at(half(lo, hi, 1), i, n / 2);
    return at(half(lo, hi, 0), i - n / 2, n - n / 2);
}

/* A random pattern within [lo, hi] */
static uint32_t rand_in(float lo, float hi)
{
    uint32_t r = next();
    int negative = hi <= 0 || (lo < 0 && (next() & 1));
    return at(half(lo, hi, negative), r, 0x100000000ull);
}

/* An even grid over [lo, hi] (and somewhat past it) with a power-of-two step: k * 2^e for whole numbers k, exactly */
struct grid {
    float step;
    int32_t k0;
};

static struct grid grid_of(float lo, float hi, uint32_t n)
{
    struct grid g = {1.0f, 0};
    while ((hi - lo) / g.step > (float)n) g.step *= 2.0f;
    while ((hi - lo) / g.step <= (float)n / 2 && g.step > 0x1p-60f) g.step *= 0.5f;
    g.k0 = (int32_t)(lo / g.step);
    return g;
}

static uint32_t grid_at(struct grid g, uint32_t i)
{
    return bits_f((float)(g.k0 + (int32_t)i) * g.step);
}

/* The record writer */
static unsigned char buf[8192];
static unsigned fill;

static void put32(uint32_t v)
{
    if (fill + 4 > sizeof buf) {
        rtb_out(buf, fill);
        fill = 0;
    }
    buf[fill] = (unsigned char)v;
    buf[fill + 1] = (unsigned char)(v >> 8);
    buf[fill + 2] = (unsigned char)(v >> 16);
    buf[fill + 3] = (unsigned char)(v >> 24);
    fill += 4;
}

static void put64(uint64_t v)
{
    put32((uint32_t)v);
    put32((uint32_t)(v >> 32));
}

static void rec_f(const struct spec *s, uint32_t x)
{
    put32(x);
    if (s->kind == F_SINCOS) {
        float sin_x, cos_x;
        ((void (*)(float, float *, float *))s->fn)(f_bits(x), &sin_x, &cos_x);
        put32(bits_f(sin_x));
        put32(bits_f(cos_x));
    } else {
        put32(bits_f(((float (*)(float))s->fn)(f_bits(x))));
    }
}

static void rec_ff(const struct spec *s, uint32_t x, uint32_t y)
{
    put32(x);
    put32(y);
    put32(bits_f(((float (*)(float, float))s->fn)(f_bits(x), f_bits(y))));
}

static void rec_dd(const struct spec *s, uint64_t x, uint64_t y)
{
    union { double d; uint64_t u; } v;
    v.d = ((double (*)(double, double))s->fn)(d_bits(x), d_bits(y));
    put64(x);
    put64(y);
    put64(v.u);
}

static uint32_t count_f(const struct spec *s)
{
    uint32_t N = RTB_LIBM_N;
    return NEDGES + 2 * N + (uint32_t)s->nbox * 3 * N + ((s->extra & X_TRIG) ? N : 0);
}

static void run_f(const struct spec *s)
{
    const uint32_t N = RTB_LIBM_N;
    for (uint32_t i = 0; i < NEDGES; i++) rec_f(s, edge_at(i));
    for (uint32_t i = 0; i < N; i++) rec_f(s, i * (uint32_t)(0x100000000ull / N) + 0x9e37u);
    for (uint32_t i = 0; i < N; i++) rec_f(s, next());
    for (int b = 0; b < s->nbox; b++) {
        const struct box *x = &s->box[b];
        struct grid g = grid_of(x->xlo, x->xhi, N);
        for (uint32_t i = 0; i < N; i++) rec_f(s, interp(x->xlo, x->xhi, i, N));
        for (uint32_t i = 0; i < N; i++) rec_f(s, grid_at(g, i));
        for (uint32_t i = 0; i < N; i++) rec_f(s, rand_in(x->xlo, x->xhi));
    }
    if (s->extra & X_TRIG) {
        /* k * pi/2 (as a float), where the argument reduction changes quadrant, and 8 ulps either side */
        for (uint32_t i = 0; i < N; i++) {
            int32_t k = (int32_t)(i / 17) - (int32_t)(N / 34);
            rec_f(s, bits_f((float)k * 1.57079637f) + (uint32_t)((int32_t)(i % 17) - 8));
        }
    }
}

#define NPAIR (NEDGE * 2)

static uint32_t count_ff(const struct spec *s)
{
    uint32_t N = RTB_LIBM_N;
    return NPAIR * NPAIR + 2 * N + (uint32_t)s->nbox * 2 * N + ((s->extra & X_POWINT) ? N : 0) +
           ((s->extra & X_GRID) ? N : 0);
}

static void run_ff(const struct spec *s)
{
    const uint32_t N = RTB_LIBM_N;
    for (uint32_t i = 0; i < NPAIR; i++)
        for (uint32_t j = 0; j < NPAIR; j++)
            rec_ff(s, EDGE[i / 2] ^ ((i & 1) ? 0x80000000u : 0), EDGE[j / 2] ^ ((j & 1) ? 0x80000000u : 0));
    for (uint32_t i = 0; i < N; i++) {
        uint32_t e = edge_at(i % NEDGES), r = next();
        if (i & 1) rec_ff(s, e, r);
        else rec_ff(s, r, e);
    }
    for (uint32_t i = 0; i < N; i++) {
        uint32_t x = next();
        rec_ff(s, x, next());
    }
    for (int b = 0; b < s->nbox; b++) {
        const struct box *x = &s->box[b];
        struct grid gx = grid_of(x->xlo, x->xhi, N), gy = grid_of(x->ylo, x->yhi, N);
        for (uint32_t i = 0; i < N; i++) {
            uint32_t u = rand_in(x->xlo, x->xhi);
            rec_ff(s, u, rand_in(x->ylo, x->yhi));
        }
        for (uint32_t i = 0; i < N; i++) {
            uint32_t u = grid_at(gx, next() % N);
            rec_ff(s, u, grid_at(gy, next() % N));
        }
    }
    if (s->extra & X_POWINT) {
        /* negative and near-one bases with whole-number exponents, where powf's sign and exactness branch */
        for (uint32_t i = 0; i < N; i++) {
            uint32_t x = (i & 1) ? rand_in(-10.0f, -0.1f) : rand_in(0.9f, 1.1f);
            rec_ff(s, x, bits_f((float)((int32_t)(next() % 161) - 80)));
        }
    }
    if (s->extra & X_GRID) {
        /* small whole numbers against each other: atan2f's octants and axes, fmodf's exact multiples */
        for (uint32_t i = 0; i < N; i++) {
            int32_t a = (int32_t)(next() % 129) - 64, b = (int32_t)(next() % 129) - 64;
            rec_ff(s, bits_f((float)a), bits_f((float)b));
        }
    }
}

#define NPAIR_D (NEDGE_D * 2)

static uint32_t count_dd(void)
{
    return NPAIR_D * NPAIR_D + RTB_LIBM_N;
}

static void run_dd(const struct spec *s)
{
    const uint32_t N = RTB_LIBM_N;
    for (uint32_t i = 0; i < NPAIR_D; i++)
        for (uint32_t j = 0; j < NPAIR_D; j++)
            rec_dd(s, EDGE_D[i / 2] ^ ((i & 1) ? 0x8000000000000000ull : 0),
                   EDGE_D[j / 2] ^ ((j & 1) ? 0x8000000000000000ull : 0));
    for (uint32_t i = 0; i < N; i++) {
        uint64_t x = ((uint64_t)next() << 32) | next();
        uint64_t y = (i & 3) ? ((uint64_t)next() << 32) | next() : x ^ 0x8000000000000000ull;
        rec_dd(s, x, y);
    }
}

int rtb_check(void)
{
    const uint32_t nf = (uint32_t)(sizeof SPECS / sizeof SPECS[0]);
    put32(0x4c425452); /* "RTBL" */
    put32(0x314d4249); /* "IBM1" */
    put32(RTB_LIBM_N);
    put32(nf);
    for (uint32_t f = 0; f < nf; f++) {
        const struct spec *s = &SPECS[f];
        uint32_t name[4] = {0};
        for (int i = 0; s->name[i] && i < 15; i++) name[i / 4] |= (uint32_t)(unsigned char)s->name[i] << (8 * (i % 4));
        for (int i = 0; i < 4; i++) put32(name[i]);
        put32((uint32_t)s->kind);
        rng = seed_of(s->name);
        if (s->kind == F_F || s->kind == F_SINCOS) {
            put32(count_f(s));
            run_f(s);
        } else if (s->kind == F_FF) {
            put32(count_ff(s));
            run_ff(s);
        } else {
            put32(count_dd());
            run_dd(s);
        }
    }
    if (fill) rtb_out(buf, fill);
    fill = 0;
    return 0;
}

#ifndef __arm__
#include <stdio.h>
#include <stdlib.h>

/* The hosts' glue (host.c) checks the CPU before main; this program states that it did */
extern int rtb_newlib_host_checked;
static FILE *out;

void rtb_out(const void *p, unsigned n)
{
    if (fwrite(p, 1, n, out) != n) {
        perror("libm-check: write");
        exit(1);
    }
}

int main(int argc, char **argv)
{
    if (argc != 2) {
        fprintf(stderr, "usage: libm-check OUT\n");
        return 2;
    }
    if (!rtb_newlib_host_checked) {
        fprintf(stderr, "libm-check: host.c's CPU check did not run before main\n");
        return 1;
    }
    out = fopen(argv[1], "wb");
    if (!out) {
        perror(argv[1]);
        return 1;
    }
    rtb_check();
    return fclose(out) ? 1 : 0;
}
#endif
