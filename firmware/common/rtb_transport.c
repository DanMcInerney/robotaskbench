/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * The per-tick transport (rtb_transport.h): the region and the two wake-ups, Linux and Windows. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
#else
#include <errno.h>
#include <sys/eventfd.h>
#include <sys/mman.h>
#include <time.h>
#endif

#include "rtb_fatal.h"
#include "rtb_transport.h"

#ifdef _WIN32
static HANDLE go_event, done_event;
#else
/* The wake-ups go through eventfd_read and eventfd_write, never read() and write(): a firmware program defines its
 * own global functions by those names (2026.08's amg8833.c has read and write for its deck), and in the static link
 * they take the place of libc's. glibc's eventfd functions call its internal __read and __write. */
static int go_fd = -1, done_fd = -1;
/* --spin-us (Linux only, opt-in: the OpenCR's world passes it on the real-time host, the Crazyflie's doesn't): how long
 * the program spins on the world's next sequence number before it blocks on go. On a loaded machine a blocked program
 * waits for its CPU to be woken, which the world's next turn would wait on; a spin that sees the number needs no wake.
 * Its cost is that much CPU after each answer, whether the world's next turn comes or not. */
static long long spin_ns = 0;

static long long monotonic_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (long long)ts.tv_sec * 1000000000LL + ts.tv_nsec;
}
#endif

const char *rtb_arg(int argc, char **argv, const char *name)
{
    for (int i = 1; i + 1 < argc; i++)
        if (strcmp(argv[i], name) == 0)
            return argv[i + 1];
    return NULL;
}

long rtb_arg_number(int argc, char **argv, const char *name, long fallback)
{
    const char *v = rtb_arg(argc, argv, name);
    if (v == NULL)
        return fallback;
    char *end = NULL;
    long n = strtol(v, &end, 10);
    if (end == v || *end != '\0' || n < 0)
        rtb_fatal("%s wants a non-negative number, not '%s'", name, v);
    return n;
}

void *rtb_transport_open(int argc, char **argv, size_t size)
{
#ifdef _WIN32
    const char *name = rtb_arg(argc, argv, "--exchange");
    if (name == NULL)
        return NULL;
    char event_name[MAX_PATH];
    HANDLE mapping = OpenFileMappingA(FILE_MAP_READ | FILE_MAP_WRITE, FALSE, name);
    if (mapping == NULL)
        rtb_fatal("transport: no file mapping '%s' (error %lu)", name, (unsigned long)GetLastError());
    void *region = MapViewOfFile(mapping, FILE_MAP_READ | FILE_MAP_WRITE, 0, 0, size);
    if (region == NULL)
        rtb_fatal("transport: mapping '%s' failed (error %lu)", name, (unsigned long)GetLastError());
    snprintf(event_name, sizeof(event_name), "%s.go", name);
    go_event = OpenEventA(SYNCHRONIZE | EVENT_MODIFY_STATE, FALSE, event_name);
    snprintf(event_name, sizeof(event_name), "%s.done", name);
    done_event = OpenEventA(SYNCHRONIZE | EVENT_MODIFY_STATE, FALSE, event_name);
    if (go_event == NULL || done_event == NULL)
        rtb_fatal("transport: events '%s.go' and '%s.done' did not open (error %lu)", name, name,
                  (unsigned long)GetLastError());
    return region;
#else
    long fd = rtb_arg_number(argc, argv, "--exchange-fd", -1);
    if (fd < 0)
        return NULL;
    go_fd = (int)rtb_arg_number(argc, argv, "--go-fd", -1);
    done_fd = (int)rtb_arg_number(argc, argv, "--done-fd", -1);
    if (go_fd < 0 || done_fd < 0)
        rtb_fatal("transport: --exchange-fd wants --go-fd and --done-fd");
    spin_ns = (long long)rtb_arg_number(argc, argv, "--spin-us", 0) * 1000LL;
    void *region = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, (int)fd, 0);
    if (region == MAP_FAILED)
        rtb_fatal("transport: mapping descriptor %ld failed (errno %d)", fd, errno);
    return region;
#endif
}

int rtb_transport_wait(const volatile uint32_t *seq_in, uint32_t seq)
{
#ifndef _WIN32
    if (spin_ns > 0) { /* the go it skips stays counted in the eventfd: the next block reads it, looks again, and blocks */
        long long end = monotonic_ns() + spin_ns;
        for (unsigned n = 1;; n++) {
            uint32_t got = __atomic_load_n(seq_in, __ATOMIC_ACQUIRE);
            if (got == seq || got == RTB_TRANSPORT_STOP)
                break;
#if defined(__i386__) || defined(__x86_64__)
            __builtin_ia32_pause();
#endif
            if ((n & 63) == 0 && monotonic_ns() >= end)
                break;
        }
    }
#endif
    for (;;) {
        uint32_t got = __atomic_load_n(seq_in, __ATOMIC_ACQUIRE);
        if (got == seq)
            return 1;
        if (got == RTB_TRANSPORT_STOP)
            return 0;
#ifdef _WIN32
        if (WaitForSingleObject(go_event, INFINITE) != WAIT_OBJECT_0)
            rtb_fatal("transport: waiting for go failed (error %lu)", (unsigned long)GetLastError());
#else
        eventfd_t count;
        if (eventfd_read(go_fd, &count) != 0 && errno != EINTR)
            rtb_fatal("transport: the go wake-up failed (errno %d)", errno);
#endif
    }
}

void rtb_transport_publish(volatile uint32_t *seq_out, uint32_t seq)
{
    __atomic_store_n(seq_out, seq, __ATOMIC_RELEASE);
#ifdef _WIN32
    if (!SetEvent(done_event))
        rtb_fatal("transport: SetEvent failed (error %lu)", (unsigned long)GetLastError());
#else
    if (eventfd_write(done_fd, 1) != 0)
        rtb_fatal("transport: the done wake-up failed (errno %d)", errno);
#endif
}
