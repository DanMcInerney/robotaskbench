/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * The per-tick transport between a firmware program built for the PC and the world that steps it: one shared memory
 * region, two wake-ups and a sequence handshake. Nothing here knows a robot's records: the Crazyflie's are firmware/crazyflie/bsp/exchange.h, laid out in
 * the region by its bsp/exchange.c, so the next firmware in the loop (the TurtleBot3's OpenCR) takes this file as it
 * is. Its failures end the program through rtb_fatal (rtb_fatal.h), which the program defines.
 *
 * Command line, the world's choice of transport:
 * - Linux: --exchange-fd M --go-fd G --done-fd D: an inherited memfd holding the region and two eventfds (Python
 *   3.12's os.memfd_create and os.eventfd);
 * - Windows: --exchange NAME: a file mapping NAME and auto-reset events NAME.go and NAME.done in the session's
 *   Local\ namespace, created by the world before it starts the program.
 * With neither, the program runs standalone, with no world. On Linux, --spin-us N (opt-in, default 0) has the program
 * spin up to N µs on the world's next sequence number before it blocks on go (rtb_transport.c's text).
 *
 * The handshake, for each record pair: the world writes its record, then the record's sequence number last (a release
 * store), and signals go; the program waits for that number (an acquire load), runs, writes its answer, its sequence
 * number last, signals done and blocks on go again at once. The world ends a run cleanly by writing RTB_TRANSPORT_STOP
 * where the next sequence number would go, and signalling. If prebuilt world images are ever distributed externally,
 * this one module and its Python side can switch to a pipe while keeping the record layout unchanged. */
#ifndef RTB_TRANSPORT_H
#define RTB_TRANSPORT_H

#include <stddef.h>
#include <stdint.h>

#define RTB_TRANSPORT_STOP 0xFFFFFFFFu

/* A named value on the command line (`--name value`), or NULL. */
const char *rtb_arg(int argc, char **argv, const char *name);
/* The same as a non-negative number, or `fallback` when absent; anything else ends the process (rtb_fatal). */
long rtb_arg_number(int argc, char **argv, const char *name, long fallback);

/* Maps the world's region of `size` bytes and opens the wake-ups; returns the region, or NULL when the command line
 * names no transport (standalone). A transport named but not opened ends the process (rtb_fatal). */
void *rtb_transport_open(int argc, char **argv, size_t size);

/* Blocks until *seq_in == seq, returning 1, or until the world writes RTB_TRANSPORT_STOP there, returning 0. */
int rtb_transport_wait(const volatile uint32_t *seq_in, uint32_t seq);

/* *seq_out = seq (after everything written before it), then wakes the world. */
void rtb_transport_publish(volatile uint32_t *seq_out, uint32_t seq);

#endif
