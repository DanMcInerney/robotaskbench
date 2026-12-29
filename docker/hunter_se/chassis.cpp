// The Hunter SE's chassis controller, written by RTB: AgileX publishes no source of it, so it follows what AgileX says of
// its messages. AgileX's own driver, hunter_base_node, runs unmodified on the other end of the CAN bus (canbus.c).
//
// Every 10 ms it swaps one frame with the simulated body over a bus of RTB's (rtb/robots/hunter_se/bus.py packs the other
// end): the motors' encoders, currents and the battery in, the rear wheels' speed, the steering angle and the brake out.
//
// FROM AGILEX, by its "Hunter-2.0 CAN protocol v2.1" and its Hunter 2.0 manual of 28 May 2021 (no Hunter SE one is
// published with its SDK):
// - the messages, their layouts and periods, and which commands there are;
// - it powers on in standby, where it takes no command but a mode;
// - in CAN mode, 500 ms with no motion command is a lost link: it reports the fault and goes to standby, and the next
//   motion command clears the fault and puts it back in CAN mode;
// - 1.5 m/s either way, and the parking brake must be off for it to move. The clamp on the inner wheel's angle is the
//   Hunter SE's own, 22 degrees.
// RTB'S OWN, where AgileX says nothing: the parking brake is on in standby and off in CAN mode, unless a brake command
// holds it (AgileX's ROS driver never sends one, and it drives); how fast the speed and the steering angle change; the
// battery's sag, the currents' and the temperatures' figures, and a battery fault's threshold for this 24 V pack.
#include <errno.h>
#include <fcntl.h>
#include <linux/can.h>
#include <linux/spi/spidev.h>
#include <math.h>
#include <poll.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <vector>

#include "canbus.h"

namespace {
constexpr long MS = 1'000'000, PERIOD_NS = 10 * MS, LOST_NS = 500 * MS;
constexpr double PERIOD_S = PERIOD_NS / 1e9;
constexpr double TRACK = 0.52, WHEELBASE = 0.55, WHEEL_RADIUS = 0.1375, REDUCTION = 30;  // AgileX's hunter_params.hpp
constexpr double MAX_SPEED = 1.5, MAX_INNER = 0.384;
constexpr double ACCELERATION = 1.5, BRAKING = 3.0, STEERING_RATE = 1.0;  // m/s2, rad/s: RTB's
constexpr double LOW_BATTERY_V = 24.0;  // the Hunter 2.0 manual's, where it cuts its motors' power
constexpr double TURN = 2 * M_PI;

enum Mode : uint8_t { STANDBY = 0, CAN = 1 };
enum Vehicle : uint8_t { NORMAL = 0, EXCEPTION = 2 };
enum Fault : uint16_t { LINK_LOST = 1 << 12, BATTERY_LOW = 1 << 0 };
enum Driver : uint8_t { VOLTAGE_LOW = 1 << 0, DISABLED = 1 << 6 };
enum Motor { STEERING, REAR_RIGHT, REAR_LEFT, MOTORS };  // AgileX's numbers 1, 2 and 3

// The body's frame, little-endian floats, the same size both ways
struct Up { uint32_t magic, tick; float battery_v, steering, angle[MOTORS], speed[MOTORS], current[MOTORS], heat[MOTORS]; };
struct Down { uint32_t magic, count; float left, right, steering, brake; };
constexpr uint32_t MAGIC = 0x31455348;
constexpr size_t FRAME = 128;
static_assert(sizeof(Up) <= FRAME && sizeof(Down) <= FRAME);

long now_ns() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1'000'000'000L + t.tv_nsec; }
double toward(double from, double to, double most) { return from + std::clamp(to - from, -most, most); }

// CAN's frames are big-endian
int16_t word(const can_frame& f, int at) { return int16_t(f.data[at] << 8 | f.data[at + 1]); }
void put(can_frame& f, int at, double value) {
  const auto v = int16_t(std::clamp(lround(value), -32768L, 32767L));
  f.data[at] = uint8_t(v >> 8), f.data[at + 1] = uint8_t(v);
}
can_frame frame(uint32_t id, uint8_t size = 8) {
  can_frame f{};
  f.can_id = id, f.can_dlc = size;
  return f;
}

class Bus {  // every frame of one reaches all the others
 public:
  Bus() : listener_(socket(AF_UNIX, SOCK_SEQPACKET | SOCK_NONBLOCK | SOCK_CLOEXEC, 0)) {
    sockaddr_un at{};
    at.sun_family = AF_UNIX;
    memcpy(at.sun_path, CAN0_BUS, sizeof CAN0_BUS - 1);
    if (bind(listener_, reinterpret_cast<sockaddr*>(&at), offsetof(sockaddr_un, sun_path) + sizeof CAN0_BUS - 1)
        || listen(listener_, 16)) {
      perror("can0");
      _exit(1);
    }
  }

  void send(const can_frame& f, int from = -1) {  // a program that doesn't read misses frames, as a full socket does
    for (int fd : nodes_)
      if (fd != from) (void)!::send(fd, &f, sizeof f, MSG_DONTWAIT | MSG_NOSIGNAL);
  }

  template <class Take> void until(long deadline, Take take) {
    for (;;) {
      std::vector<pollfd> fds{{listener_, POLLIN, 0}};
      for (int fd : nodes_) fds.push_back({fd, POLLIN, 0});
      const long left = deadline - now_ns();
      const timespec wait{0, std::max(left, 0L)};
      if (ppoll(fds.data(), fds.size(), &wait, nullptr) <= 0) return;
      for (size_t i = 1; i < fds.size(); i++) {
        if (!fds[i].revents) continue;
        can_frame f;
        const ssize_t n = recv(fds[i].fd, &f, sizeof f, MSG_DONTWAIT);
        if (n == sizeof f) {
          send(f, fds[i].fd);
          take(f);
        } else if (n >= 0 || errno != EAGAIN) {
          close(fds[i].fd);
          nodes_.erase(std::find(nodes_.begin(), nodes_.end(), fds[i].fd));
        }
      }
      if (fds[0].revents)
        for (int fd; (fd = accept4(listener_, nullptr, nullptr, SOCK_NONBLOCK | SOCK_CLOEXEC)) >= 0;) nodes_.push_back(fd);
      if (left <= 0) return;
    }
  }

 private:
  int listener_;
  std::vector<int> nodes_;
};

class Chassis {
 public:
  void take(const can_frame& f, long now) {
    if (f.can_id == 0x421 && f.can_dlc >= 1) {
      if (f.data[0] > CAN) return;
      mode_ = Mode(f.data[0]);
      fault_ &= ~LINK_LOST, heard_ = now, speed_ = inner_ = 0;
    } else if (f.can_id == 0x111 && f.can_dlc == 8) {
      if (fault_ & LINK_LOST) fault_ &= ~LINK_LOST, mode_ = CAN;  // it lost the link in CAN mode, so it goes back to it
      if (mode_ != CAN) return;
      heard_ = now;
      speed_ = std::clamp(word(f, 0) / 1000.0, -MAX_SPEED, MAX_SPEED);
      inner_ = std::clamp(word(f, 6) / 1000.0, -MAX_INNER, MAX_INNER);
    } else if (f.can_id == 0x131 && f.can_dlc >= 1 && mode_ == CAN && f.data[0] <= 1) {
      held_ = f.data[0];
    } else if (f.can_id == 0x441 && f.can_dlc >= 1 && (f.data[0] == 0x01 || f.data[0] == 0xFF)) {
      fault_ &= ~BATTERY_LOW;  // it comes back while the battery stays low. A lost link clears itself
    }
  }

  Down drive(const Up& seen, long now) {
    if (mode_ == CAN && now - heard_ > LOST_NS) fault_ |= LINK_LOST, mode_ = STANDBY, speed_ = inner_ = 0;
    if (seen.battery_v < LOW_BATTERY_V) fault_ |= BATTERY_LOW;
    const bool powered = mode_ == CAN && !(fault_ & BATTERY_LOW);
    const double wanted = powered && !held_ ? speed_ : 0;
    v_ = toward(v_, wanted, (fabs(wanted) > fabs(v_) && wanted * v_ >= 0 ? ACCELERATION : BRAKING) * PERIOD_S);
    if (powered) steering_ = toward(steering_, inner_, STEERING_RATE * PERIOD_S);
    // each rear wheel at its own radius, as the two motors of an Ackermann base turn
    const double turn = fabs(steering_) < 1e-3 ? 0 : 1 / (WHEELBASE / tan(steering_) + copysign(TRACK / 2, steering_));
    Down out{MAGIC, ++count_, float(v_ * (1 - turn * TRACK / 2)), float(v_ * (1 + turn * TRACK / 2)), float(steering_), 0};
    out.brake = braked_ = !powered || held_ ? fabs(v_) < 0.02 : false;
    return out;
  }

  void report(Bus& bus, const Up& seen, long tick) {
    if (tick % 2 == 0) {  // 20 ms
      can_frame motion = frame(0x221);
      put(motion, 0, 500.0 * (seen.speed[REAR_LEFT] + seen.speed[REAR_RIGHT]) * WHEEL_RADIUS);
      put(motion, 6, 1000.0 * seen.steering);
      bus.send(motion);
      for (int m = 0; m < MOTORS; m++) {
        can_frame fast = frame(0x251 + m);
        put(fast, 0, seen.speed[m] * REDUCTION * 60 / TURN);
        put(fast, 2, seen.current[m] * 10);
        const auto pulses = int32_t(lround(double(seen.angle[m]) * REDUCTION * PULSES / TURN));
        for (int b = 0; b < 4; b++) fast.data[4 + b] = uint8_t(pulses >> (24 - 8 * b));
        bus.send(fast);
      }
    }
    if (tick % 10 == 0) {  // 100 ms
      can_frame system = frame(0x211);
      system.data[0] = fault_ ? EXCEPTION : NORMAL, system.data[1] = mode_;
      put(system, 2, seen.battery_v * 10);
      system.data[4] = uint8_t(fault_ >> 8), system.data[5] = uint8_t(fault_);
      system.data[6] = braked_, system.data[7] = reports_++;
      bus.send(system);
      for (int m = 0; m < MOTORS; m++) {
        can_frame slow = frame(0x261 + m);
        put(slow, 0, seen.battery_v * 10);
        put(slow, 2, seen.heat[m]);
        slow.data[4] = uint8_t(int8_t(seen.heat[m]));
        slow.data[5] = uint8_t((fault_ & BATTERY_LOW ? VOLTAGE_LOW : 0) | (mode_ == CAN ? 0 : DISABLED));
        bus.send(slow);
      }
    }
  }

 private:
  static constexpr double PULSES = 2500;  // a motor's turn: the Hunter 2.0 manual's magnetic encoders
  Mode mode_ = STANDBY;
  uint16_t fault_ = 0;
  bool held_ = false, braked_ = true;
  long heard_ = 0;
  double speed_ = 0, inner_ = 0;  // as last asked
  double v_ = 0, steering_ = 0;   // as the motors are asked now
  uint32_t count_ = 0;
  uint8_t reports_ = 0;
};
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return fprintf(stderr, "chassis SPI_DEVICE\n"), 2;
  const int spi = open(argv[1], O_RDWR | O_CLOEXEC);
  if (spi < 0) return perror(argv[1]), 1;
  Bus bus;
  Chassis chassis;
  alignas(8) uint8_t out[FRAME]{}, in[FRAME]{};
  long next = now_ns();
  for (long tick = 0;; tick++) {
    spi_ioc_transfer swap{};
    swap.tx_buf = reinterpret_cast<uintptr_t>(out), swap.rx_buf = reinterpret_cast<uintptr_t>(in), swap.len = FRAME;
    if (ioctl(spi, SPI_IOC_MESSAGE(1), &swap) < 0) return perror("the body's bus"), 1;
    Up seen;
    memcpy(&seen, in, sizeof seen);
    if (seen.magic == MAGIC) {  // from the body's power-on
      const Down asked = chassis.drive(seen, now_ns());
      memcpy(out, &asked, sizeof asked);
      chassis.report(bus, seen, tick);
    }
    next = std::max(next + PERIOD_NS, now_ns());
    bus.until(next, [&](const can_frame& f) { chassis.take(f, now_ns()); });
  }
}
