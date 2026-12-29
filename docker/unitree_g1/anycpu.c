/* Lets g1_ctrl run where a trial may not use CPU 0. Its control thread asks for CPU 0 by number, as on a computer of its
 * own, and it ends if it is refused. A trial has only some of the machine's CPUs, and trials side by side would all ask
 * for the same one. So, under LD_PRELOAD in g1_ctrl's unit (rtb/robots/unitree_g1/realtime.py), asking succeeds and the
 * thread stays on the trial's CPUs, as on a virtual machine whose CPU 0 is any of the real ones.
 */
#define _GNU_SOURCE
#include <pthread.h>
#include <sched.h>

int pthread_setaffinity_np(pthread_t thread, size_t size, const cpu_set_t *asked)
{
    (void)thread, (void)size, (void)asked;
    return 0;
}

int sched_setaffinity(pid_t pid, size_t size, const cpu_set_t *asked)
{
    (void)pid, (void)size, (void)asked;
    return 0;
}
