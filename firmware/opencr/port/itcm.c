/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * The STM32F746's ITCM RAM: 16 KB at 0x00000000 (RM0385 §2.2.2), which the board reads and writes like any RAM. The
 * Burger's code reaches it through a null handle: serialEventRun (variant.cpp) polls available() on every UART after
 * each loop(), and drv_uart_available reads hdma_rx[n].Instance->NDTR for a UART never begun, whose handle is still
 * the zeros .bss left, so the board reads ITCM at 0x00000004. Linux maps nothing below vm.mmap_min_addr (65536 on the
 * common kernels, a system setting), so here that read faults, and this handler performs it on the model instead: it
 * decodes the faulting instruction (the moves GCC emits for a load or a store), moves the bytes between the register
 * and `itcm`, and steps over the instruction. No simulated time passes, as for any memory access.
 *
 * ITCM holds zeros at power-on (assumed: the linker script places nothing there, and what the bootloader leaves is
 * unknown). With zeros an un-begun UART reports nothing available; with other contents it would report a count, and
 * serialEventRun would call serialEvent1-4, ROBOTIS's empty defaults, so the Burger behaves the same either way.
 *
 * The decoder knows mov, movzx and movsx (8B 89 8A 88 C7 C6, 0F B6/B7/BE/BF, with 0x66): what the host compiler
 * emits for these accesses at the host build's flags. That compiler is the build's record (report.json's `compiler`,
 * `gcc --version` in the stage), so a change of it shows there, and in this decoder only if it emits another
 * instruction for an ITCM access, which then fails loudly as below.
 * Any other fault, or an instruction the decoder does not know, is reported with its address and bytes and then
 * taken as the fault it is (the default action: the process dies of SIGSEGV, which the world sees as a crash). The
 * cost is a signal an access, a few host µs; the standalone run counts them. Under gdb, `handle SIGSEGV nostop
 * noprint pass` lets the handler see them. */
#define _GNU_SOURCE
#include <signal.h>
#include <stdint.h>
#include <string.h>
#include <ucontext.h>

#include "rtb_fatal.h"
#include "rtb_port.h"

static uint8_t itcm[RTB_ITCM_SIZE];
static uint32_t accesses;

uint32_t rtb_itcm_accesses(void) { return accesses; }

/* x86's register numbers in ModRM order, as the signal frame holds them */
static const int gpr[8] = {REG_EAX, REG_ECX, REG_EDX, REG_EBX, REG_ESP, REG_EBP, REG_ESI, REG_EDI};

/* The bytes of a memory operand from its ModRM byte on (ModRM, SIB, displacement); 0 for a register operand */
static int operand_length(const uint8_t *p)
{
    int mod = p[0] >> 6, rm = p[0] & 7, n = 1;
    if (mod == 3)
        return 0;
    if (rm == 4) {
        n++;
        if (mod == 0 && (p[1] & 7) == 5)
            n += 4;
    } else if (mod == 0 && rm == 5) {
        n += 4;
    }
    return n + (mod == 1 ? 1 : mod == 2 ? 4 : 0);
}

static uint32_t get_reg(const greg_t *g, int reg, int width)
{
    if (width == 1)
        return reg < 4 ? (uint32_t)g[gpr[reg]] & 0xFFu : ((uint32_t)g[gpr[reg - 4]] >> 8) & 0xFFu;
    return width == 2 ? (uint32_t)g[gpr[reg]] & 0xFFFFu : (uint32_t)g[gpr[reg]];
}

static void set_reg(greg_t *g, int reg, int width, uint32_t v)
{
    if (width == 1 && reg >= 4)
        g[gpr[reg - 4]] = (greg_t)(((uint32_t)g[gpr[reg - 4]] & ~0xFF00u) | ((v & 0xFFu) << 8));
    else if (width == 1)
        g[gpr[reg]] = (greg_t)(((uint32_t)g[gpr[reg]] & ~0xFFu) | (v & 0xFFu));
    else if (width == 2)
        g[gpr[reg]] = (greg_t)(((uint32_t)g[gpr[reg]] & ~0xFFFFu) | (v & 0xFFFFu));
    else
        g[gpr[reg]] = (greg_t)v;
}

static void fault(int sig, siginfo_t *si, void *context)
{
    (void)sig;
    greg_t *g = ((ucontext_t *)context)->uc_mcontext.gregs;
    const uint8_t *ip = (const uint8_t *)(uintptr_t)(uint32_t)g[REG_EIP];
    uintptr_t addr = (uintptr_t)si->si_addr;
    const uint8_t *p = ip;
    int opsize = 4;
    if (*p == 0x66) {
        opsize = 2;
        p++;
    }
    int two = *p == 0x0F;
    int op = p[two];
    p += 1 + two;
    int reg = (p[0] >> 3) & 7, length = operand_length(p);
    int size = 0, width = 0, load = 0, sign = 0, imm = 0;
    if (length == 0 || si->si_code != SEGV_MAPERR) {
    } else if (!two && (op == 0x8B || op == 0x89)) { /* mov r, r/m and mov r/m, r */
        size = width = opsize;
        load = op == 0x8B;
    } else if (!two && (op == 0x8A || op == 0x88)) { /* the same, a byte */
        size = width = 1;
        load = op == 0x8A;
    } else if (!two && (op == 0xC7 || op == 0xC6) && reg == 0) { /* mov r/m, imm */
        size = imm = op == 0xC7 ? opsize : 1;
    } else if (two && (op == 0xB6 || op == 0xB7 || op == 0xBE || op == 0xBF)) { /* movzx, movsx */
        size = op & 1 ? 2 : 1;
        width = opsize;
        load = 1;
        sign = op >= 0xBE;
    }
    if (size == 0 || addr >= RTB_ITCM_SIZE || addr + (uintptr_t)size > RTB_ITCM_SIZE) {
        rtb_log("a fault at 0x%08X by the instruction at %p (%02x %02x %02x %02x %02x %02x): not a move into or out of "
                "ITCM RAM; taking it", (unsigned)addr, (const void *)ip, ip[0], ip[1], ip[2], ip[3], ip[4], ip[5]);
        signal(SIGSEGV, SIG_DFL);
        return;
    }
    if (load) {
        uint32_t v = 0;
        memcpy(&v, itcm + addr, (size_t)size);
        if (sign)
            v = size == 1 ? (uint32_t)(int32_t)(int8_t)v : (uint32_t)(int32_t)(int16_t)v;
        set_reg(g, reg, width, v);
    } else {
        uint32_t v = 0;
        if (imm)
            memcpy(&v, p + length, (size_t)imm);
        else
            v = get_reg(g, reg, width);
        memcpy(itcm + addr, &v, (size_t)size);
    }
    g[REG_EIP] = (greg_t)(uint32_t)(uintptr_t)(p + length + imm);
    accesses++;
}

void rtb_itcm_install(void)
{
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_sigaction = fault;
    sa.sa_flags = SA_SIGINFO;
    sigemptyset(&sa.sa_mask);
    if (sigaction(SIGSEGV, &sa, NULL) != 0)
        rtb_fatal("ITCM: the fault handler did not install");
}
