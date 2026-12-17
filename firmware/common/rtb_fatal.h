/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * RTB's own failure, for the RTB side of every firmware program RTB runs in the loop (firmware/<robot>/ and this
 * directory): a broken exchange, a page that will not map, a model's invariant, a world that sends what the contract
 * forbids. Never for anything the firmware or the solver causes, which ends with the robot's own status.
 *
 * Each program defines rtb_fatal (the Crazyflie's: firmware/crazyflie/bsp/main.c): the message to stderr with the
 * program's prefix, then exit(RTB_EXIT_FATAL). The world's host (rtb/hosts/firmware.py) reports that exit as
 * `crashed`, an invalid run. */
#ifndef RTB_FATAL_H
#define RTB_FATAL_H

#define RTB_EXIT_FATAL 2

__attribute__((noreturn, format(printf, 1, 2))) void rtb_fatal(const char *fmt, ...);

/* A state machine's refusals end the program in the one wording every mover in RTB uses (rtb/moves.py's, in C): a
 * move its owner does not make, rtb_no_move(owner, names, old, new), "<owner>: no move from <old> to <new>"; and a call
 * that comes out of its turn, rtb_refused(owner, call, names, state), "<owner>.<call>: refused while <state>". A state
 * is named by its entry in the owner's table of names, the enum's member names without their prefix, in the enum's
 * order; a value that is no state, as "no state (<value>)". Read only on the way to the fatal end. */
#define RTB_NAMES(table) (table), (int)(sizeof(table) / sizeof((table)[0]))

static inline const char *rtb_named(const char *const *names, int count, int state, char text[24])
{
    if (state >= 0 && state < count)
        return names[state];
    char digits[12];
    int n = 0;
    unsigned v = state < 0 ? 0u - (unsigned)state : (unsigned)state;
    do
        digits[n++] = (char)('0' + v % 10u);
    while ((v /= 10u) != 0);
    const char head[] = "no state (";
    int at = 0;
    for (int i = 0; head[i] != 0; i++)
        text[at++] = head[i];
    if (state < 0)
        text[at++] = '-';
    while (n > 0)
        text[at++] = digits[--n];
    text[at++] = ')';
    text[at] = 0;
    return text;
}

__attribute__((noreturn)) static inline void rtb_no_move(const char *owner, const char *const *names, int count,
                                                         int old, int next)
{
    char a[24], b[24];
    rtb_fatal("%s: no move from %s to %s", owner, rtb_named(names, count, old, a), rtb_named(names, count, next, b));
}

__attribute__((noreturn)) static inline void rtb_refused(const char *owner, const char *call, const char *const *names,
                                                         int count, int state)
{
    char a[24];
    rtb_fatal("%s.%s: refused while %s", owner, call, rtb_named(names, count, state, a));
}

#endif
