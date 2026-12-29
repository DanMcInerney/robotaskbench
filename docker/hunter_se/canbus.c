/* The Hunter SE's CAN bus, inside the robot's own container (RTB's). AgileX's SDK talks to its chassis on a raw SocketCAN
 * socket. Linux's virtual CAN needs a kernel module and a privilege RTB's containers don't have, so this library, in the
 * LD_PRELOAD of the programs on the bus, makes that socket a connection to RTB's chassis (chassis.cpp), which carries every
 * frame to every other program on the bus, as a CAN bus does. A frame crosses as it is, the kernel's `struct can_frame`.
 *
 * It answers what AgileX's src/async_port/async_can.cpp asks: socket, SIOCGIFINDEX and bind. Reads, writes, polls and
 * close are the kernel's. There is one interface, can0, and any other name is no such device, as on the robot.
 *
 * It asks the kernel for the rest itself, and never dlsym: a thread that waits there while another loads a library stops
 * `ros2 launch` for good.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <linux/can.h>
#include <net/if.h>
#include <stdarg.h>
#include <stddef.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <sys/un.h>
#include <unistd.h>

#include "canbus.h"

int socket(int domain, int type, int protocol) {
  if (domain != PF_CAN) return (int)syscall(SYS_socket, domain, type, protocol);
  const int flags = type & (SOCK_NONBLOCK | SOCK_CLOEXEC);
  if ((type & ~flags) != SOCK_RAW || protocol != CAN_RAW) return errno = EPROTONOSUPPORT, -1;
  return (int)syscall(SYS_socket, AF_UNIX, SOCK_SEQPACKET | flags, 0);
}

int bind(int fd, const struct sockaddr *address, socklen_t size) {
  if (!address || address->sa_family != AF_CAN) return (int)syscall(SYS_bind, fd, address, size);
  if (((const struct sockaddr_can *)address)->can_ifindex != CAN0_INDEX) return errno = ENODEV, -1;
  struct sockaddr_un bus = {.sun_family = AF_UNIX};
  memcpy(bus.sun_path, CAN0_BUS, sizeof CAN0_BUS - 1);
  if (connect(fd, (struct sockaddr *)&bus, offsetof(struct sockaddr_un, sun_path) + sizeof CAN0_BUS - 1) == 0) return 0;
  return errno = ENETDOWN, -1; /* what Linux says of an interface that is down: the chassis has no power */
}

int ioctl(int fd, unsigned long request, ...) {
  va_list args;
  va_start(args, request);
  void *argument = va_arg(args, void *);
  va_end(args);
  struct ifreq *interface = argument;
  if (request != SIOCGIFINDEX || strcmp(interface->ifr_name, "can0")) return (int)syscall(SYS_ioctl, fd, request, argument);
  interface->ifr_ifindex = CAN0_INDEX;
  return 0;
}
