/* The device layer of the real-time host (research/2026-11-05/realtime.md §3): a library in /etc/ld.so.preload of a robot's
 * container, so a maker's program, or a solver's in a login, opens a bus node as on the robot and reaches the world's model
 * of the chip. Nothing else of a program is touched: no clock, no scheduling. With no table it does nothing, so a robot's
 * image can run anything else with it loaded or not.
 *
 * The table, /run/rtb/devices, which the world writes, one row a line:
 *     cpus N
 *     node PATH KIND FRAME HOLD_NS HZ SPI_MODE BITS       KIND: mailbox, spi or i2c, in the table's node order
 *
 * An open is a connection to the world's one socket, /run/rtb/devices.sock, whose first message names the node, and the fd a
 * program gets is that socket. What a mailbox shares comes with its answer, as two sealed memfds: the world's published
 * replies, which nothing here can write, and the commands' slots.
 *
 * What it answers:
 * - a mailbox's SPI_IOC_MESSAGE(1): the newest reply, the command left in the next slot, and a hold for the frame's time on
 *   the wire. It never waits on the world, so a late world shows as an old reply, never a late call.
 * - any other transfer: a round trip, the record in the layout rtb/hosts/links.py parses (`_SPI_HEAD`), and a hold for
 *   the time the world says the transfer takes.
 * - every call on a bus fd but those below gets the kernel's error for a socket, or ENOTTY, with a line on stderr.
 * - the board's CPU count, since a maker's executors size themselves from it.
 *
 * It keeps no statistics, and nothing it writes reaches the gate. A process that goes wrong here hurts itself alone.
 */
#define _GNU_SOURCE
#undef _FORTIFY_SOURCE /* this file defines what fortify's headers wrap */
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <linux/i2c-dev.h>
#include <linux/i2c.h>
#include <linux/spi/spidev.h>
#include <pthread.h>
#include <sched.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/sysinfo.h>
#include <sys/uio.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

/* rtb/hosts/realtime/__init__.py and world.py say the same */
#define TABLE "/run/rtb/devices"
#define SOCKET_PATH "/run/rtb/devices.sock"
#define MAILBOX_BYTES 8192u
#define MAILBOX_HEAD 64u
#define SLOTS 4u
#define MAX_RECORD 24576u
#define ANSWER_S 2 /* a call the world hasn't answered by then fails, as a stuck bus's does */

#define MAX_NODES 16
#define MAX_FD 4096
#define BUS_DEBT_NS 20000000ull /* the bus debt's cap: the design's §3 */
#define MAX_COMPLAINTS 20
#define SPI_BUFSIZ 4096u /* spidev's default bufsiz */
#define SPI_ALIGN 128u   /* spidev_message rounds each way's lengths up to it */
#define I2C_MAX 8192u    /* i2c-dev's cap on a read's or a write's count */
#define I2C_RDWR_MAX 42u /* I2C_RDWR_IOCTL_MAX_MSGS */

enum { K_MAILBOX = 1, K_SPI, K_I2C };

struct node {
    char path[64];
    int kind;
    uint32_t frame, hz, hold_ns;
    uint32_t table_mode;
    uint8_t table_bits;
    uint32_t spi_mode, spi_speed; /* as the program sets them, process by process */
    uint8_t spi_bits;
    uint64_t debt; /* lateness still to take off this bus's holds, under `lock` */
    pthread_mutex_t lock;
    uint32_t index_of_mailbox;
};

static struct node nodes[MAX_NODES];
static int n_nodes, cpus;
static uint8_t buffers[MAX_NODES][MAX_RECORD + 16];
static _Atomic uint8_t fd_node[MAX_FD]; /* a node's index + 1 */
static _Atomic uint64_t fd_ino[MAX_FD]; /* the socket's, so an fd closed by a way this library doesn't see isn't taken for a bus */
static _Atomic uint16_t fd_addr[MAX_FD];
static uint32_t fd_owed[MAX_FD]; /* records the world has not answered yet, by fd, under its node's lock (`exchange`) */
static const uint8_t *published;
static uint8_t *commands;
static pthread_mutex_t map_lock = PTHREAD_MUTEX_INITIALIZER;
static _Atomic int complaints;

/* A real call by its name, found at its first use: another library's constructor may call it before this one's runs */
#define REAL(name)                                                                                                     \
    ({                                                                                                                 \
        static __typeof__(&name) real_;                                                                                \
        if (!real_) real_ = (__typeof__(&name))dlsym(RTLD_NEXT, #name);                                                \
        real_;                                                                                                         \
    })

static uint64_t mono(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static void wait_until(uint64_t t) {
    struct timespec ts = {(time_t)(t / 1000000000ull), (long)(t % 1000000000ull)};
    while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, NULL) == EINTR) {
    }
}

static void complain(const char *what, unsigned long a) {
    if (atomic_fetch_add(&complaints, 1) >= MAX_COMPLAINTS) return;
    char line[128];
    int n = snprintf(line, sizeof line, "rtdev: %s (0x%lx)\n", what, a);
    if (syscall(SYS_write, 2, line, (size_t)n) < 0) return;
}

/* ---------------------------------------------------------------- the table */

static const char *word(const char *p, char *out, size_t room) {
    while (*p == ' ' || *p == '\t') p++;
    size_t n = 0;
    while (*p && *p != ' ' && *p != '\t' && *p != '\n') {
        if (n + 1 < room) out[n++] = *p;
        p++;
    }
    out[n] = 0;
    return p;
}

/* A child of a program with threads: whoever held a lock at the fork isn't here */
static void after_fork(void) {
    pthread_mutex_init(&map_lock, NULL);
    for (int i = 0; i < n_nodes; i++) pthread_mutex_init(&nodes[i].lock, NULL);
}

__attribute__((constructor)) static void read_table(void) {
    static char text[8192];
    long fd = syscall(SYS_openat, AT_FDCWD, TABLE, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return;
    long got = syscall(SYS_read, fd, text, sizeof text - 1);
    syscall(SYS_close, fd);
    if (got <= 0) return;
    text[got] = 0;
    uint32_t mailboxes = 0;
    for (const char *p = text; *p;) {
        char head[16], f[8][64];
        p = word(p, head, sizeof head);
        if (!strcmp(head, "cpus")) {
            p = word(p, f[0], sizeof f[0]);
            cpus = atoi(f[0]);
        } else if (!strcmp(head, "node") && n_nodes < MAX_NODES) {
            for (int i = 0; i < 7; i++) p = word(p, f[i], sizeof f[i]);
            struct node *nd = &nodes[n_nodes];
            snprintf(nd->path, sizeof nd->path, "%s", f[0]);
            nd->kind = !strcmp(f[1], "mailbox") ? K_MAILBOX : !strcmp(f[1], "spi") ? K_SPI : !strcmp(f[1], "i2c") ? K_I2C : 0;
            nd->frame = (uint32_t)strtoul(f[2], NULL, 10);
            nd->hold_ns = (uint32_t)strtoul(f[3], NULL, 10);
            nd->hz = (uint32_t)strtoul(f[4], NULL, 10);
            nd->spi_mode = (uint32_t)strtoul(f[5], NULL, 10);
            nd->spi_bits = nd->table_bits = (uint8_t)strtoul(f[6], NULL, 10);
            nd->table_mode = nd->spi_mode;
            nd->spi_speed = nd->kind == K_MAILBOX ? nd->hz : 0; /* 0: the device tree's, the world's to say */
            nd->index_of_mailbox = nd->kind == K_MAILBOX ? mailboxes++ : 0;
            pthread_mutex_init(&nd->lock, NULL);
            n_nodes++;
        }
        while (*p && *p != '\n') p++;
        if (*p) p++;
    }
    pthread_atfork(NULL, NULL, after_fork);
}

static int node_of(const char *path) {
    if (!n_nodes || !path || strncmp(path, "/dev/", 5)) return -1;
    for (int i = 0; i < n_nodes; i++)
        if (nodes[i].kind && !strcmp(path, nodes[i].path)) return i;
    return -1;
}

/* The node of a bus fd, or -1: a table entry whose socket isn't the fd's any more was closed by a way this library doesn't see
 * (close_range, a raw syscall), and the number now belongs to something else. */
static int node_at(int fd) {
    if (fd < 0 || fd >= MAX_FD) return -1;
    int v = atomic_load_explicit(&fd_node[fd], memory_order_relaxed);
    if (!v) return -1;
    struct stat st;
    if (fstat(fd, &st) || (uint64_t)st.st_ino != atomic_load_explicit(&fd_ino[fd], memory_order_relaxed)) {
        atomic_store(&fd_node[fd], 0);
        return -1;
    }
    return v - 1;
}

/* ---------------------------------------------------------------- an open */

static int map_mailboxes(int publish_fd, int commands_fd) {
    pthread_mutex_lock(&map_lock);
    int bad = 0;
    if (!commands) {
        size_t size = 0;
        for (int i = 0; i < n_nodes; i++) size += nodes[i].kind == K_MAILBOX ? MAILBOX_BYTES : 0;
        void *a = mmap(NULL, size, PROT_READ, MAP_SHARED, publish_fd, 0);
        void *b = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, commands_fd, 0);
        if (a == MAP_FAILED || b == MAP_FAILED) {
            bad = 1;
            if (a != MAP_FAILED) munmap(a, size);
            if (b != MAP_FAILED) munmap(b, size);
        } else {
            published = a;
            commands = b;
        }
    }
    pthread_mutex_unlock(&map_lock);
    return bad;
}

static int bus_open(int i, int flags) {
    struct node *nd = &nodes[i];
    /* The kernel's own permission check, on the node the launcher made with the robot's owner, group and mode. It says EACCES
     * if they refuse, or the node's gone; EPERM is Docker's device rule, which comes after them, so they let this caller in. */
    int want = (flags & O_ACCMODE) == O_RDONLY ? R_OK : (flags & O_ACCMODE) == O_WRONLY ? W_OK : R_OK | W_OK;
    if (faccessat(AT_FDCWD, nd->path, want, AT_EACCESS) && errno != EPERM) return -1;
    int fd = socket(AF_UNIX, SOCK_SEQPACKET | ((flags & O_CLOEXEC) ? SOCK_CLOEXEC : 0), 0);
    if (fd < 0) return -1;
    int saved = ENODEV; /* no world there: the node has no device behind it */
    struct timeval limit = {ANSWER_S, 0};
    struct sockaddr_un where = {.sun_family = AF_UNIX};
    strcpy(where.sun_path, SOCKET_PATH);
    if (fd >= MAX_FD) {
        saved = EMFILE;
        goto fail;
    }
    if (setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &limit, sizeof limit) ||
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &limit, sizeof limit) ||
        connect(fd, (struct sockaddr *)&where, sizeof where))
        goto fail;
    uint32_t named = (uint32_t)i;
    if (send(fd, &named, sizeof named, MSG_NOSIGNAL) != sizeof named) goto fail;
    int32_t answer = -EIO;
    struct iovec iov = {&answer, sizeof answer};
    union {
        char room[CMSG_SPACE(2 * sizeof(int))];
        struct cmsghdr align;
    } control;
    struct msghdr msg = {.msg_iov = &iov, .msg_iovlen = 1, .msg_control = control.room, .msg_controllen = sizeof control.room};
    ssize_t got;
    do got = recvmsg(fd, &msg, MSG_CMSG_CLOEXEC);
    while (got < 0 && errno == EINTR);
    if (got != sizeof answer) goto fail;
    struct cmsghdr *c = CMSG_FIRSTHDR(&msg);
    int handed = c && c->cmsg_level == SOL_SOCKET && c->cmsg_type == SCM_RIGHTS && c->cmsg_len == CMSG_LEN(2 * sizeof(int));
    int fds[2] = {-1, -1};
    if (handed) memcpy(fds, CMSG_DATA(c), sizeof fds);
    int unmapped = nd->kind == K_MAILBOX && (!handed || map_mailboxes(fds[0], fds[1]));
    if (handed) {
        REAL(close)(fds[0]);
        REAL(close)(fds[1]);
    }
    if (answer < 0) {
        saved = -answer;
        goto fail;
    }
    if (unmapped) goto fail;
    struct stat st;
    if (fstat(fd, &st)) goto fail;
    atomic_store(&fd_ino[fd], (uint64_t)st.st_ino);
    atomic_store(&fd_addr[fd], 0);
    fd_owed[fd] = 0;
    atomic_store(&fd_node[fd], (uint8_t)(i + 1));
    return fd;
fail:
    REAL(close)(fd);
    errno = saved;
    return -1;
}

/* ---------------------------------------------------------------- a transfer */

/* The time on the wire, with the bus debt: lateness paid back from the holds that follow. The maker's IMU driver drains the hub until it
 * reads an empty header, on a bus already 50 to 65 % busy, so lateness kept per call pushed the bus past 100 %. */
static void hold_bus(struct node *nd, uint64_t t0, uint64_t wire) {
    uint64_t paid = nd->debt < wire ? nd->debt : wire;
    uint64_t target = t0 + wire - paid;
    wait_until(target);
    uint64_t now = mono();
    uint64_t debt = nd->debt - paid + (now > target ? now - target : 0);
    nd->debt = debt < BUS_DEBT_NS ? debt : BUS_DEBT_NS;
}

/* The round trip: the record in the node's buffer, `n` bytes of it, under the node's lock; its bytes back in `rx`, `want` of them. 0, or -1
 * with errno. */
static int exchange(int fd, struct node *nd, uint8_t *buffer, size_t n, struct iovec *rx, int n_rx) {
    uint64_t t0 = mono();
    ssize_t sent;
    do sent = send(fd, buffer, n, MSG_NOSIGNAL);
    while (sent < 0 && errno == EINTR);
    if (sent != (ssize_t)n) {
        errno = EIO;
        return -1;
    }
    /* The world answers every record once, in order. A call that gave up on its answer (ANSWER_S) leaves it owed, and it may
     * still come, behind this record's: it is read and dropped here, or this call would take it for its own, and every answer
     * after it would be one behind. */
    fd_owed[fd]++;
    ssize_t got;
    for (;;) {
        do got = recv(fd, buffer, MAX_RECORD + 16, 0);
        while (got < 0 && errno == EINTR);
        if (got <= 0) {
            errno = EIO;
            return -1;
        }
        if (--fd_owed[fd] == 0) break;
        complain("an answer to a call that gave up on it, dropped; answers still owed", fd_owed[fd]);
    }
    if (got < 12) {
        errno = EIO;
        return -1;
    }
    uint64_t hold;
    int32_t result;
    memcpy(&hold, buffer, sizeof hold);
    memcpy(&result, buffer + 8, sizeof result);
    if (hold) hold_bus(nd, t0, hold);
    if (result < 0) {
        errno = -result;
        return -1;
    }
    const uint8_t *from = buffer + 12, *end = buffer + got;
    for (int i = 0; i < n_rx; i++) {
        if ((size_t)(end - from) < rx[i].iov_len) {
            errno = EIO;
            return -1;
        }
        memcpy(rx[i].iov_base, from, rx[i].iov_len);
        from += rx[i].iov_len;
    }
    return 0;
}

static uint8_t *put(uint8_t *p, const void *v, size_t n) {
    memcpy(p, v, n);
    return p + n;
}
static uint8_t *put8(uint8_t *p, uint8_t v) { return put(p, &v, 1); }
static uint8_t *put16(uint8_t *p, uint16_t v) { return put(p, &v, 2); }
static uint8_t *put32(uint8_t *p, uint32_t v) { return put(p, &v, 4); }

/* i2c-dev's read and write: one message from start to stop. Bus time is held under the node's lock, as the adapter's lock is. */
static ssize_t i2c_rw(int fd, int i, int rd, void *buf, size_t count) {
    struct node *nd = &nodes[i];
    if (count > I2C_MAX) count = I2C_MAX;
    pthread_mutex_lock(&nd->lock);
    uint8_t *p = buffers[i];
    p = put8(p, 2);
    p = put8(p, 0);
    p = put16(p, 1);
    p = put16(p, atomic_load_explicit(&fd_addr[fd], memory_order_relaxed));
    p = put16(p, rd ? I2C_M_RD : 0);
    p = put16(p, (uint16_t)count);
    if (!rd) p = put(p, buf, count);
    struct iovec rx = {buf, count};
    int bad = exchange(fd, nd, buffers[i], (size_t)(p - buffers[i]), &rx, rd ? 1 : 0);
    pthread_mutex_unlock(&nd->lock);
    return bad ? -1 : (ssize_t)count;
}

static int i2c_rdwr(int fd, int i, struct i2c_rdwr_ioctl_data *d) {
    if (!d || d->nmsgs > I2C_RDWR_MAX) {
        errno = EINVAL;
        return -1;
    }
    struct node *nd = &nodes[i];
    size_t room = 4 + d->nmsgs * 6u, answer = 12;
    struct iovec rx[I2C_RDWR_MAX];
    int n_rx = 0;
    for (uint32_t m = 0; m < d->nmsgs; m++) {
        if (d->msgs[m].len > I2C_MAX) {
            errno = EINVAL;
            return -1;
        }
        if (d->msgs[m].flags & I2C_M_RD) {
            rx[n_rx++] = (struct iovec){d->msgs[m].buf, d->msgs[m].len};
            answer += d->msgs[m].len;
        } else {
            room += d->msgs[m].len;
        }
    }
    if (room > MAX_RECORD || answer > MAX_RECORD) {
        errno = EMSGSIZE;
        return -1;
    }
    pthread_mutex_lock(&nd->lock);
    uint8_t *p = buffers[i];
    p = put8(p, 2);
    p = put8(p, 0);
    p = put16(p, (uint16_t)d->nmsgs);
    for (uint32_t m = 0; m < d->nmsgs; m++) {
        p = put16(p, d->msgs[m].addr);
        p = put16(p, d->msgs[m].flags);
        p = put16(p, d->msgs[m].len);
        if (!(d->msgs[m].flags & I2C_M_RD)) p = put(p, d->msgs[m].buf, d->msgs[m].len);
    }
    int bad = exchange(fd, nd, buffers[i], (size_t)(p - buffers[i]), rx, n_rx);
    pthread_mutex_unlock(&nd->lock);
    return bad ? -1 : (int)d->nmsgs;
}

/* spidev's message: the record in the layout rtb/hosts/links.py's SpiLink parses */
static int spi_message(int fd, int i, const struct spi_ioc_transfer *u, unsigned size) {
    struct node *nd = &nodes[i];
    if (size % sizeof *u) {
        errno = EINVAL;
        return -1;
    }
    unsigned n = size / sizeof *u;
    if (!n) return 0;
    uint64_t total = 0, tx = 0, rx_bytes = 0, room = 12;
    for (unsigned k = 0; k < n; k++) {
        uint64_t aligned = ((uint64_t)u[k].len + SPI_ALIGN - 1) / SPI_ALIGN * SPI_ALIGN;
        total += u[k].len;
        room += 16;
        if (u[k].tx_buf) {
            tx += aligned;
            room += u[k].len;
        }
        if (u[k].rx_buf) rx_bytes += aligned;
    }
    if (tx > SPI_BUFSIZ || rx_bytes > SPI_BUFSIZ || room > MAX_RECORD || n > 64) {
        errno = EMSGSIZE;
        return -1;
    }
    struct iovec rx[64];
    int n_rx = 0;
    pthread_mutex_lock(&nd->lock);
    uint8_t *p = buffers[i];
    p = put8(p, 1);
    p = put8(p, nd->spi_bits);
    p = put16(p, (uint16_t)n);
    p = put32(p, nd->spi_mode);
    p = put32(p, nd->spi_speed);
    for (unsigned k = 0; k < n; k++) {
        const struct spi_ioc_transfer *t = &u[k];
        p = put32(p, t->len);
        p = put32(p, t->speed_hz);
        p = put16(p, t->delay_usecs);
        p = put8(p, t->bits_per_word);
        p = put8(p, t->cs_change);
        p = put8(p, t->word_delay_usecs);
        p = put8(p, (uint8_t)((t->tx_buf ? 1 : 0) | (t->rx_buf ? 2 : 0)));
        p = put16(p, 0);
        if (t->tx_buf) p = put(p, (const void *)(uintptr_t)t->tx_buf, t->len);
        if (t->rx_buf) rx[n_rx++] = (struct iovec){(void *)(uintptr_t)t->rx_buf, t->len};
    }
    int bad = exchange(fd, nd, buffers[i], (size_t)(p - buffers[i]), rx, n_rx);
    pthread_mutex_unlock(&nd->lock);
    return bad ? -1 : (int)total;
}

/* A mailbox's frame: the command left, the newest reply taken, the frame's time held. A reply can only tear if this thread is
 * stopped for three of the world's steps while it copies, and then it copies again. */
static int mailbox_message(int i, const struct spi_ioc_transfer *x, unsigned size) {
    struct node *nd = &nodes[i];
    uint64_t t0 = mono();
    if (size != sizeof *x || x->len != nd->frame || !x->tx_buf || !x->rx_buf || x->cs_change || x->delay_usecs ||
        x->word_delay_usecs || (x->speed_hz ? x->speed_hz : nd->spi_speed) != nd->hz ||
        (x->bits_per_word ? x->bits_per_word : nd->spi_bits) != nd->table_bits || nd->spi_mode != nd->table_mode) {
        errno = EINVAL;
        return -1;
    }
    uint8_t *c = commands + nd->index_of_mailbox * MAILBOX_BYTES;
    const uint8_t *r = published + nd->index_of_mailbox * MAILBOX_BYTES;
    _Atomic uint32_t *seq = (_Atomic uint32_t *)c;
    const _Atomic uint32_t *newest = (const _Atomic uint32_t *)r;
    uint32_t next = atomic_load_explicit(seq, memory_order_relaxed) + 1;
    memcpy(c + MAILBOX_HEAD + (next % SLOTS) * nd->frame, (const void *)(uintptr_t)x->tx_buf, nd->frame);
    atomic_store_explicit(seq, next, memory_order_release);
    for (;;) {
        uint32_t k = atomic_load_explicit(newest, memory_order_acquire);
        memcpy((void *)(uintptr_t)x->rx_buf, r + MAILBOX_HEAD + (k % SLOTS) * nd->frame, nd->frame);
        atomic_thread_fence(memory_order_acquire); /* the copy is done before the count is read again (ARM64 reorders loads) */
        if (atomic_load_explicit(newest, memory_order_relaxed) - k < SLOTS - 1) break;
    }
    wait_until(t0 + nd->hold_ns);
    return (int)nd->frame;
}

static int spi_ioctl(int fd, int i, unsigned long request, void *arg) {
    struct node *nd = &nodes[i];
    switch (request) {
        case SPI_IOC_RD_MODE: *(uint8_t *)arg = (uint8_t)nd->spi_mode; return 0;
        case SPI_IOC_RD_MODE32: *(uint32_t *)arg = nd->spi_mode; return 0;
        case SPI_IOC_WR_MODE: nd->spi_mode = *(uint8_t *)arg; return 0;
        case SPI_IOC_WR_MODE32: nd->spi_mode = *(uint32_t *)arg; return 0;
        case SPI_IOC_RD_LSB_FIRST: *(uint8_t *)arg = (nd->spi_mode & SPI_LSB_FIRST) ? 1 : 0; return 0;
        case SPI_IOC_WR_LSB_FIRST:
            nd->spi_mode = *(uint8_t *)arg ? nd->spi_mode | SPI_LSB_FIRST : nd->spi_mode & ~(uint32_t)SPI_LSB_FIRST;
            return 0;
        case SPI_IOC_RD_BITS_PER_WORD: *(uint8_t *)arg = nd->spi_bits; return 0;
        case SPI_IOC_WR_BITS_PER_WORD: nd->spi_bits = *(uint8_t *)arg ? *(uint8_t *)arg : 8; return 0;
        case SPI_IOC_RD_MAX_SPEED_HZ: *(uint32_t *)arg = nd->spi_speed ? nd->spi_speed : nd->hz; return 0;
        case SPI_IOC_WR_MAX_SPEED_HZ:
            if (!*(uint32_t *)arg) {
                errno = EINVAL;
                return -1;
            }
            nd->spi_speed = *(uint32_t *)arg;
            return 0;
    }
    if (_IOC_TYPE(request) == SPI_IOC_MAGIC && _IOC_NR(request) == 0 && _IOC_DIR(request) == _IOC_WRITE)
        return nd->kind == K_MAILBOX ? mailbox_message(i, arg, _IOC_SIZE(request)) : spi_message(fd, i, arg, _IOC_SIZE(request));
    complain("an SPI ioctl with no model", request);
    errno = ENOTTY;
    return -1;
}

static int i2c_ioctl(int fd, int i, unsigned long request, unsigned long arg) {
    switch (request) {
        case I2C_SLAVE:
        case I2C_SLAVE_FORCE:
            if (arg > 0x7f) {
                errno = EINVAL;
                return -1;
            }
            atomic_store(&fd_addr[fd], (uint16_t)arg);
            return 0;
        case I2C_RDWR: return i2c_rdwr(fd, i, (struct i2c_rdwr_ioctl_data *)arg);
        case I2C_FUNCS: *(unsigned long *)arg = I2C_FUNC_I2C | I2C_FUNC_SMBUS_EMUL; return 0;
        case I2C_RETRIES:
        case I2C_TIMEOUT: return 0;
        case I2C_TENBIT:
        case I2C_PEC:
            if (!arg) return 0;
            break;
    }
    complain("an I2C ioctl with no model", request);
    errno = ENOTTY;
    return -1;
}

/* ---------------------------------------------------------------- the calls */

#define OPENED(path, flags, call)                                                                                      \
    do {                                                                                                               \
        int i_ = node_of(path);                                                                                        \
        if (i_ >= 0) return bus_open(i_, flags);                                                                       \
        return call;                                                                                                   \
    } while (0)

#define MODE_OF(flags, mode)                                                                                           \
    if ((flags) & (O_CREAT | __O_TMPFILE)) {                                                                           \
        va_list ap;                                                                                                    \
        va_start(ap, flags);                                                                                           \
        mode = va_arg(ap, mode_t);                                                                                     \
        va_end(ap);                                                                                                    \
    }

int open(const char *path, int flags, ...) {
    mode_t mode = 0;
    MODE_OF(flags, mode)
    OPENED(path, flags, REAL(open)(path, flags, mode));
}
int open64(const char *path, int flags, ...) {
    mode_t mode = 0;
    MODE_OF(flags, mode)
    OPENED(path, flags, REAL(open64)(path, flags, mode));
}
int openat(int dir, const char *path, int flags, ...) {
    mode_t mode = 0;
    MODE_OF(flags, mode)
    OPENED(path, flags, REAL(openat)(dir, path, flags, mode));
}
int openat64(int dir, const char *path, int flags, ...) {
    mode_t mode = 0;
    MODE_OF(flags, mode)
    OPENED(path, flags, REAL(openat64)(dir, path, flags, mode));
}
extern int __open_2(const char *, int);
extern int __open64_2(const char *, int);
extern int __openat_2(int, const char *, int);
extern int __openat64_2(int, const char *, int);
int __open_2(const char *path, int flags) { OPENED(path, flags, REAL(__open_2)(path, flags)); }
int __open64_2(const char *path, int flags) { OPENED(path, flags, REAL(__open64_2)(path, flags)); }
int __openat_2(int dir, const char *path, int flags) { OPENED(path, flags, REAL(__openat_2)(dir, path, flags)); }
int __openat64_2(int dir, const char *path, int flags) { OPENED(path, flags, REAL(__openat64_2)(dir, path, flags)); }

int close(int fd) {
    if (fd >= 0 && fd < MAX_FD) atomic_store_explicit(&fd_node[fd], 0, memory_order_relaxed);
    return REAL(close)(fd);
}

/* A read on a bus: i2c-dev's, or for spidev none of this layer's: EINVAL. An offset means nothing to either: pread is a read on i2c-dev. */
static ssize_t bus_read(int fd, int i, void *buf, size_t n) {
    if (nodes[i].kind == K_I2C) return i2c_rw(fd, i, 1, buf, n);
    complain("a read on an SPI node, which no maker's code here does", (unsigned long)n);
    errno = EINVAL;
    return -1;
}
static ssize_t bus_write(int fd, int i, const void *buf, size_t n) {
    if (nodes[i].kind == K_I2C) return i2c_rw(fd, i, 0, (void *)buf, n);
    complain("a write on an SPI node, which no maker's code here does", (unsigned long)n);
    errno = EINVAL;
    return -1;
}

ssize_t read(int fd, void *buf, size_t n) {
    int i = node_at(fd);
    return i >= 0 ? bus_read(fd, i, buf, n) : REAL(read)(fd, buf, n);
}
extern ssize_t __read_chk(int, void *, size_t, size_t);
ssize_t __read_chk(int fd, void *buf, size_t n, size_t room) {
    int i = node_at(fd);
    return i >= 0 ? bus_read(fd, i, buf, n) : REAL(__read_chk)(fd, buf, n, room);
}
ssize_t pread(int fd, void *buf, size_t n, off_t at) {
    int i = node_at(fd);
    return i >= 0 ? bus_read(fd, i, buf, n) : REAL(pread)(fd, buf, n, at);
}
ssize_t pread64(int fd, void *buf, size_t n, off64_t at) {
    int i = node_at(fd);
    return i >= 0 ? bus_read(fd, i, buf, n) : REAL(pread64)(fd, buf, n, at);
}
extern ssize_t __pread_chk(int, void *, size_t, off_t, size_t);
extern ssize_t __pread64_chk(int, void *, size_t, off64_t, size_t);
ssize_t __pread_chk(int fd, void *buf, size_t n, off_t at, size_t room) {
    int i = node_at(fd);
    return i >= 0 ? bus_read(fd, i, buf, n) : REAL(__pread_chk)(fd, buf, n, at, room);
}
ssize_t __pread64_chk(int fd, void *buf, size_t n, off64_t at, size_t room) {
    int i = node_at(fd);
    return i >= 0 ? bus_read(fd, i, buf, n) : REAL(__pread64_chk)(fd, buf, n, at, room);
}
ssize_t write(int fd, const void *buf, size_t n) {
    int i = node_at(fd);
    return i >= 0 ? bus_write(fd, i, buf, n) : REAL(write)(fd, buf, n);
}
ssize_t pwrite(int fd, const void *buf, size_t n, off_t at) {
    int i = node_at(fd);
    return i >= 0 ? bus_write(fd, i, buf, n) : REAL(pwrite)(fd, buf, n, at);
}
ssize_t pwrite64(int fd, const void *buf, size_t n, off64_t at) {
    int i = node_at(fd);
    return i >= 0 ? bus_write(fd, i, buf, n) : REAL(pwrite64)(fd, buf, n, at);
}
/* Each iovec is a transfer of its own, as the kernel's loop over a driver with no read_iter makes it */
ssize_t readv(int fd, const struct iovec *v, int n) {
    int i = node_at(fd);
    if (i < 0) return REAL(readv)(fd, v, n);
    ssize_t total = 0;
    for (int k = 0; k < n; k++) {
        ssize_t got = bus_read(fd, i, v[k].iov_base, v[k].iov_len);
        if (got < 0) return total ? total : -1;
        total += got;
    }
    return total;
}
ssize_t writev(int fd, const struct iovec *v, int n) {
    int i = node_at(fd);
    if (i < 0) return REAL(writev)(fd, v, n);
    ssize_t total = 0;
    for (int k = 0; k < n; k++) {
        ssize_t got = bus_write(fd, i, v[k].iov_base, v[k].iov_len);
        if (got < 0) return total ? total : -1;
        total += got;
    }
    return total;
}

int ioctl(int fd, unsigned long request, ...) {
    va_list ap;
    va_start(ap, request);
    void *arg = va_arg(ap, void *);
    va_end(ap);
    int i = node_at(fd);
    if (i < 0) return REAL(ioctl)(fd, request, arg);
    return nodes[i].kind == K_I2C ? i2c_ioctl(fd, i, request, (unsigned long)arg) : spi_ioctl(fd, i, request, arg);
}

static int copied(int from, int to) {
    if (to >= 0 && to < MAX_FD) {
        int i = from >= 0 && from < MAX_FD ? atomic_load(&fd_node[from]) : 0;
        if (i) {
            atomic_store(&fd_ino[to], atomic_load(&fd_ino[from]));
            atomic_store(&fd_addr[to], atomic_load(&fd_addr[from]));
            fd_owed[to] = fd_owed[from];
        }
        atomic_store(&fd_node[to], (uint8_t)i);
    }
    return to;
}
int dup(int fd) {
    int to = REAL(dup)(fd);
    return to < 0 ? to : copied(fd, to);
}
int dup2(int fd, int to) {
    int r = REAL(dup2)(fd, to);
    return r < 0 ? r : copied(fd, r);
}
int dup3(int fd, int to, int flags) {
    int r = REAL(dup3)(fd, to, flags);
    return r < 0 ? r : copied(fd, r);
}
#define FCNTL(name)                                                                                                    \
    va_list ap;                                                                                                        \
    va_start(ap, cmd);                                                                                                 \
    void *arg = va_arg(ap, void *);                                                                                    \
    va_end(ap);                                                                                                        \
    int r = REAL(name)(fd, cmd, arg);                                                                                  \
    return r >= 0 && (cmd == F_DUPFD || cmd == F_DUPFD_CLOEXEC) ? copied(fd, r) : r;
int fcntl(int fd, int cmd, ...) { FCNTL(fcntl) }
int fcntl64(int fd, int cmd, ...) { FCNTL(fcntl64) }

/* ---------------------------------------------------------------- the board's CPU count */

int get_nprocs(void) { return cpus ? cpus : REAL(get_nprocs)(); }
int get_nprocs_conf(void) { return cpus ? cpus : REAL(get_nprocs_conf)(); }

long sysconf(int name) {
    if (cpus && (name == _SC_NPROCESSORS_ONLN || name == _SC_NPROCESSORS_CONF)) return cpus;
    return REAL(sysconf)(name);
}

/* The first `cpus` of the set: the threads aren't pinned to them, which only the count's readers see */
static void first_cpus(size_t size, cpu_set_t *set) {
    if (!cpus) return;
    int kept = 0;
    for (size_t c = 0; c < size * 8; c++)
        if (CPU_ISSET_S(c, size, set) && ++kept > cpus) CPU_CLR_S(c, size, set);
}
int sched_getaffinity(pid_t pid, size_t size, cpu_set_t *set) {
    int r = REAL(sched_getaffinity)(pid, size, set);
    if (!r) first_cpus(size, set);
    return r;
}
int pthread_getaffinity_np(pthread_t thread, size_t size, cpu_set_t *set) {
    int r = REAL(pthread_getaffinity_np)(thread, size, set);
    if (!r) first_cpus(size, set);
    return r;
}
