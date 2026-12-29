// The frame the controller swaps with the simulated body (rtb/robots/franka_fr3/bus.py packs the other end). On the robot
// this link is inside its control box, which Franka doesn't document; what a solver meets is the interface's two ports.
#pragma once

#include <fcntl.h>
#include <linux/spi/spidev.h>
#include <stdint.h>
#include <string.h>
#include <sys/ioctl.h>

#include <stdexcept>

constexpr int ARM = 7, DRIVES = ARM + 1, ACCELEROMETERS = 12;
constexpr uint32_t MAGIC = 0x33524631;
constexpr size_t FRAME = 256;

struct Up { uint32_t magic, ms; float q[DRIVES], dq[DRIVES], tau[DRIVES], acc[ACCELEROMETERS][3]; };  // the last drive is a finger's
struct Drive { float q, dq, tau, kp, kd, limit; };  // tau + kp (q - its angle) + kd (dq - its speed), within +-limit
struct Down { uint32_t magic, count; Drive drive[DRIVES]; };
static_assert(sizeof(Up) <= FRAME && sizeof(Down) <= FRAME);

class Bus {
 public:
  explicit Bus(const char* path) : fd_(open(path, O_RDWR | O_CLOEXEC)) {
    if (fd_ < 0) throw std::runtime_error(std::string(path) + ": " + strerror(errno));
  }
  Up swap(const Down& down) {
    uint8_t out[FRAME]{}, in[FRAME]{};
    memcpy(out, &down, sizeof down);
    spi_ioc_transfer both{};
    both.tx_buf = reinterpret_cast<uint64_t>(out), both.rx_buf = reinterpret_cast<uint64_t>(in), both.len = FRAME;
    if (ioctl(fd_, SPI_IOC_MESSAGE(1), &both) < 0) throw std::runtime_error(std::string("the body's bus: ") + strerror(errno));
    Up up;
    memcpy(&up, in, sizeof up);
    return up;
  }

 private:
  int fd_;
};
