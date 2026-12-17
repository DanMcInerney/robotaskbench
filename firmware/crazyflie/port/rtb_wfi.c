/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * The `wfi` trampoline (include/rtb_asm.h): called in place of the idle hook's wfi instruction. It keeps every
 * general register, the flags and the x87/MMX/SSE state (fxsave) as the caller had them, since the asm statement it
 * stands for declares no clobbers, and calls rtb_port_wfi on a 16-byte aligned stack. The port may switch tasks
 * inside rtb_port_wfi; each task has its own stack, so the frame waits there until the idle task runs again. */

#define RTB_STR2(x) #x
#define RTB_STR(x) RTB_STR2(x)
#define RTB_SYM(name) RTB_STR(__USER_LABEL_PREFIX__) #name

__asm__(".text\n"
        ".globl " RTB_SYM(rtb_wfi_trampoline) "\n"
        RTB_SYM(rtb_wfi_trampoline) ":\n"
        "\tpushfl\n"
        "\tpushal\n"
        "\tmovl %esp, %ebp\n"
        "\tsubl $528, %esp\n"
        "\tandl $-16, %esp\n"
        "\tfxsave (%esp)\n"
        "\tcall " RTB_SYM(rtb_port_wfi) "\n"
        "\tfxrstor (%esp)\n"
        "\tmovl %ebp, %esp\n"
        "\tpopal\n"
        "\tpopfl\n"
        "\tret\n");
