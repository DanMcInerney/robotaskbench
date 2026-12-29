// The parts of a Unitree G1 that Unitree publishes no source for, written by RTB: its motor board and hands, and the
// "sport" service that changes its mode. The balance and walking are Unitree's own program, g1_ctrl, beside this one.
//
// Every 2 ms it swaps one frame with the simulated body over the robot's bus (rtb/robots/unitree_g1/bus.py packs the
// other end) and does what the robot's board does on its network, by Unitree's own SDK and messages:
// - publishes rt/lowstate, rt/secondary_imu and rt/dex3/{left,right}/state, with rt/lf/lowstate and the hands'
//   rt/lf/dex3/{left,right}/state (g1_dex3_example.cpp reads that one) at 20 Hz;
// - takes rt/lowcmd and rt/dex3/{left,right}/cmd. A frame whose checksum is wrong is dropped.
//
// RTB'S OWN FRONT, not Unitree's: on a real G1 the sport service and mode 506 are one closed program. The published
// g1_ctrl changes mode only by the gamepad, so this service presses the gamepad's buttons for a client: SetFsmId 1 is
// L2+B, 4 is L2+up, 506 is R2+A, and SetVelocity moves the sticks, whose full deflection is g1_ctrl's 0.3 m/s and
// 1 rad/s. A client sees the presses in rt/lowstate's wireless_remote. Any other mode or call is refused by its code.
//
// ALSO RTB'S OWN: rt/odommodestate. Unitree's odometry is a closed program too, so this one counts the steps from what
// the robot itself measures (`Odometry`): the leg joints' angles and the pelvis IMU. It drifts, as leg odometry does.
#include <fcntl.h>
#include <linux/spi/spidev.h>
#include <math.h>
#include <string.h>
#include <sys/ioctl.h>
#include <time.h>
#include <unistd.h>

#include <Eigen/Geometry>
#include <array>
#include <atomic>
#include <deque>
#include <mutex>

#include <unitree/common/json/jsonize.hpp>
#include <unitree/idl/go2/SportModeState_.hpp>
#include <unitree/idl/hg/HandCmd_.hpp>
#include <unitree/idl/hg/HandState_.hpp>
#include <unitree/idl/hg/IMUState_.hpp>
#include <unitree/idl/hg/LowCmd_.hpp>
#include <unitree/idl/hg/LowState_.hpp>
#include <unitree/robot/channel/channel_publisher.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>
#include <unitree/robot/g1/loco/g1_loco_api.hpp>
#include <unitree/robot/g1/loco/g1_loco_error.hpp>
#include <unitree/robot/go2/public/jsonize_type.hpp>
#include <unitree/robot/internal/internal_error.hpp>
#include <unitree/robot/server/server.hpp>

using namespace unitree::robot;
using unitree_hg::msg::dds_::HandCmd_;
using unitree_hg::msg::dds_::HandState_;
using unitree_hg::msg::dds_::IMUState_;
using unitree_hg::msg::dds_::LowCmd_;
using unitree_hg::msg::dds_::LowState_;
using unitree_go::msg::dds_::SportModeState_;

namespace {
constexpr int BODY = 29, HAND = 7, MOTORS = BODY + 2 * HAND;  // the body's, the left hand's, the right hand's
constexpr long PERIOD_NS = 2'000'000;
constexpr uint32_t MAGIC = 0x31473130;
constexpr uint8_t MODE_MACHINE = 5;  // the 29-joint G1
enum Fsm { DAMP = 1, STAND = 4, DECOUPLED = 506 };

// The bus frame, little-endian floats, the same size both ways (an SPI transfer's)
struct Imu { float quat[4], gyro[3], acc[3]; };
struct Up { uint32_t magic, tick_ms; Imu pelvis, torso; float q[MOTORS], dq[MOTORS], ddq[MOTORS], tau[MOTORS]; };
struct Drive { float q, dq, tau, kp, kd; };
struct Down { uint32_t magic, count; Drive motor[MOTORS]; };
constexpr size_t FRAME = 1024;
static_assert(sizeof(Up) <= FRAME && sizeof(Down) <= FRAME);

long now_ns() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1'000'000'000L + t.tv_nsec; }

uint32_t crc32_core(const uint32_t* words, uint32_t n) {  // Unitree's (example/g1/low_level/g1_ankle_swing_example.cpp)
  uint32_t crc = 0xFFFFFFFF;
  for (uint32_t i = 0; i < n; i++)
    for (uint32_t bit = 1u << 31; bit; bit >>= 1) {
      const uint32_t top = crc & 0x80000000;
      crc <<= 1;
      if (top) crc ^= 0x04c11db7;
      if (words[i] & bit) crc ^= 0x04c11db7;
    }
  return crc;
}
template <class M> uint32_t checksum(const M& m) { return crc32_core(reinterpret_cast<const uint32_t*>(&m), sizeof(M) / 4 - 1); }

struct Pad {  // the gamepad's 40 bytes in rt/lowstate (Unitree's xRockerBtnDataStruct)
  enum : uint16_t { R2 = 1 << 4, L2 = 1 << 5, A = 1 << 8, B = 1 << 9, UP = 1 << 12 };
  uint16_t buttons = 0;
  float lx = 0, rx = 0, ry = 0, ly = 0;
  std::array<uint8_t, 40> bytes() const {
    std::array<uint8_t, 40> out{};
    const float axes[5] = {lx, rx, ry, 0.f, ly};
    memcpy(&out[2], &buttons, 2);
    memcpy(&out[4], axes, sizeof axes);
    return out;
  }
};

class Front : public Server {  // the text above: RTB's own
 public:
  Front() : Server(g1::LOCO_SERVICE_NAME) {}
  void Init() override {
    SetApiVersion(g1::LOCO_API_VERSION);
    auto on = [this](int32_t id, int32_t (Front::*f)(const std::string&, std::string&)) {
      RegistHandler(id, [this, f](const std::string& p, std::string& d) { return (this->*f)(p, d); });
    };
    on(g1::ROBOT_API_ID_LOCO_GET_FSM_ID, &Front::get_fsm);
    on(g1::ROBOT_API_ID_LOCO_SET_FSM_ID, &Front::set_fsm);
    on(g1::ROBOT_API_ID_LOCO_SET_VELOCITY, &Front::set_velocity);
  }

  // g1_ctrl's mode, as its first motor's stiffness says it: 0 damping, 100 its stand, 200 the decoupled controller
  void saw(float kp) { mode_ = kp < 1 ? DAMP : kp < 150 ? STAND : DECOUPLED; }

  Pad pad(long now) {
    std::lock_guard<std::mutex> hold(lock_);
    Pad out;
    if (!presses_.empty()) {
      if (!since_) since_ = now;
      out.buttons = presses_.front().first;
      if (now - since_ >= presses_.front().second) presses_.pop_front(), since_ = 0;
      return out;
    }
    if (now < until_ && mode_ == DECOUPLED) out.ly = ly_, out.lx = lx_, out.rx = rx_;
    return out;
  }

  void press(uint16_t trigger, uint16_t button) {  // the trigger first, then the button, then let go
    presses_ = {{trigger, 150'000'000}, {uint16_t(trigger | button), 150'000'000}, {0, 100'000'000}};
    since_ = 0, until_ = 0;
  }

  int32_t get_fsm(const std::string&, std::string& data) {
    go2::JsonizeDataInt out;
    out.data = mode_;
    data = unitree::common::ToJsonString(out);
    return 0;
  }

  int32_t set_fsm(const std::string& parameter, std::string&) {
    go2::JsonizeDataInt in;
    unitree::common::FromJsonString(parameter, in);
    std::lock_guard<std::mutex> hold(lock_);
    if (in.data == DAMP) return press(Pad::L2, Pad::B), 0;
    if (in.data == mode_) return 0;
    if (in.data == STAND && mode_ == DAMP) return press(Pad::L2, Pad::UP), 0;
    if (in.data == DECOUPLED && mode_ == STAND) return press(Pad::R2, Pad::A), 0;
    if (in.data == STAND || in.data == DECOUPLED) return g1::UT_ROBOT_LOCO_ERR_LOCOSTATE_NOT_AVAILABLE;
    return g1::UT_ROBOT_LOCO_ERR_INVALID_FSM_ID;
  }

  int32_t set_velocity(const std::string& parameter, std::string&) {
    g1::JsonizeVelocityCommand in;
    unitree::common::FromJsonString(parameter, in);
    if (in.velocity.size() != 3 || !isfinite(in.duration)) return UT_ROBOT_ERR_SERVER_API_PARAMETER;
    for (float v : in.velocity) if (!isfinite(v)) return UT_ROBOT_ERR_SERVER_API_PARAMETER;
    if (mode_ != DECOUPLED) return g1::UT_ROBOT_LOCO_ERR_LOCOSTATE_NOT_AVAILABLE;
    std::lock_guard<std::mutex> hold(lock_);
    ly_ = fmaxf(-1, fminf(1, in.velocity[0] / STICK_MPS));
    lx_ = fmaxf(-1, fminf(1, -in.velocity[1] / STICK_MPS));
    rx_ = fmaxf(-1, fminf(1, -in.velocity[2]));
    until_ = now_ns() + long(fminf(in.duration, 1e6f) * 1e9);
    return 0;
  }

 private:
  static constexpr float STICK_MPS = 0.3f;  // g1_ctrl's joystick_linear_scale
  std::mutex lock_;
  std::deque<std::pair<uint16_t, long>> presses_;
  long since_ = 0, until_ = 0;
  float ly_ = 0, lx_ = 0, rx_ = 0;
  std::atomic<int> mode_{DAMP};
};

// Where the pelvis has walked to, from its start: whatever of the two soles is lowest, a heel or a toe, stands still.
struct Odometry {
  Eigen::Vector3f at{0, 0, 0}, v{0, 0, 0};  // from the start, z over the sole
  float heading0 = NAN;

  static Eigen::Isometry3f foot(const float* q, float side) {  // in the pelvis: Unitree's own leg (g1_29dof's URDF)
    using Eigen::AngleAxisf, Eigen::Vector3f;
    const Vector3f x = Vector3f::UnitX(), y = Vector3f::UnitY(), z = Vector3f::UnitZ();
    Eigen::Isometry3f leg = Eigen::Isometry3f::Identity();
    leg.translate(Vector3f(0, side * 0.064452f, -0.1027f)).rotate(AngleAxisf(q[0], y));
    leg.translate(Vector3f(0, side * 0.052f, -0.030465f)).rotate(AngleAxisf(-0.1749f, y)).rotate(AngleAxisf(q[1], x));
    leg.translate(Vector3f(0.025001f, 0, -0.12412f)).rotate(AngleAxisf(q[2], z));
    leg.translate(Vector3f(-0.078273f, side * 0.0021489f, -0.17734f)).rotate(AngleAxisf(0.1749f, y)).rotate(AngleAxisf(q[3], y));
    leg.translate(Vector3f(0, side * -9.4445e-05f, -0.30001f)).rotate(AngleAxisf(q[4], y));
    leg.translate(Vector3f(0, 0, -0.017558f)).rotate(AngleAxisf(q[5], x));
    return leg;
  }

  void step(const Up& up, float dt) {
    const Eigen::Quaternionf imu(up.pelvis.quat[0], up.pelvis.quat[1], up.pelvis.quat[2], up.pelvis.quat[3]);
    const Eigen::Vector3f ahead = imu * Eigen::Vector3f::UnitX(), turn(up.pelvis.gyro[0], up.pelvis.gyro[1], up.pelvis.gyro[2]);
    if (std::isnan(heading0)) heading0 = atan2f(ahead.y(), ahead.x());
    const Eigen::Quaternionf pelvis = Eigen::AngleAxisf(-heading0, Eigen::Vector3f::UnitZ()) * imu;
    const Eigen::Vector3f sole[2] = {{-0.05f, 0, -0.035f}, {0.12f, 0, -0.035f}};  // its heel and its toe
    Eigen::Vector3f point[4], goes[4];
    float lowest = INFINITY, weight = 0;
    for (int leg = 0; leg < 2; leg++) {
      float then[6];
      for (int i = 0; i < 6; i++) then[i] = up.q[leg * 6 + i] + up.dq[leg * 6 + i] * dt;
      const Eigen::Isometry3f now = foot(&up.q[leg * 6], leg ? -1 : 1), next = foot(then, leg ? -1 : 1);
      for (int end = 0; end < 2; end++) {
        const Eigen::Vector3f p = now * sole[end];
        point[leg * 2 + end] = pelvis * p, goes[leg * 2 + end] = pelvis * ((next * sole[end] - p) / dt + turn.cross(p));
        lowest = fminf(lowest, point[leg * 2 + end].z());
      }
    }
    Eigen::Vector3f under{0, 0, 0}, slip{0, 0, 0};
    for (int i = 0; i < 4; i++) {
      const float bears = expf((lowest - point[i].z()) / 0.002f);  // within 2 mm of the lowest: shared
      under += bears * point[i], slip += bears * goes[i], weight += bears;
    }
    v += (-slip / weight - v) * (dt / (0.02f + dt));
    at += v * dt, at.z() = -under.z() / weight;
  }
};

template <class M> void fill(M& out, const Imu& in) {
  const float w = in.quat[0], x = in.quat[1], y = in.quat[2], z = in.quat[3];
  for (int i = 0; i < 4; i++) out.quaternion()[i] = in.quat[i];
  for (int i = 0; i < 3; i++) out.gyroscope()[i] = in.gyro[i], out.accelerometer()[i] = in.acc[i];
  out.rpy() = {atan2f(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)), asinf(fmaxf(-1, fminf(1, 2 * (w * y - z * x)))),
               atan2f(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))};
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) return fprintf(stderr, "board BUS INTERFACE\n"), 2;
  const int bus = open(argv[1], O_RDWR);
  if (bus < 0) return perror(argv[1]), 1;
  ChannelFactory::Instance()->Init(0, argv[2]);

  std::mutex lock;
  Down down{MAGIC, 0, {}};
  Front front;
  ChannelSubscriber<LowCmd_> lowcmd("rt/lowcmd");
  lowcmd.InitChannel([&](const void* message) {
    const LowCmd_& in = *static_cast<const LowCmd_*>(message);
    if (in.crc() != checksum(in)) return;
    std::lock_guard<std::mutex> hold(lock);
    for (int i = 0; i < BODY; i++) {
      const auto& m = in.motor_cmd()[i];
      down.motor[i] = m.mode() ? Drive{m.q(), m.dq(), m.tau(), m.kp(), m.kd()} : Drive{};
    }
    down.count++;
    front.saw(in.motor_cmd()[0].kp());
  }, 1);
  auto hand = [&](int first) {
    return [&, first](const void* message) {
      const HandCmd_& in = *static_cast<const HandCmd_*>(message);
      std::lock_guard<std::mutex> hold(lock);
      for (const auto& m : in.motor_cmd()) {
        // Its id, its status (1 drives it) and its timeout share a byte (g1_dex3_example.cpp's RIS_Mode_t). What the
        // timeout bit does on a real hand isn't published, and here it does nothing.
        const int id = m.mode() & 0x0F;
        if (id < HAND) down.motor[first + id] = (m.mode() >> 4 & 7) == 1 ? Drive{m.q(), m.dq(), m.tau(), m.kp(), m.kd()} : Drive{};
      }
    };
  };
  ChannelSubscriber<HandCmd_> left_cmd("rt/dex3/left/cmd"), right_cmd("rt/dex3/right/cmd");
  left_cmd.InitChannel(hand(BODY), 1);
  right_cmd.InitChannel(hand(BODY + HAND), 1);
  ChannelPublisher<LowState_> lowstate("rt/lowstate");
  ChannelPublisher<IMUState_> torso("rt/secondary_imu");
  ChannelPublisher<HandState_> left("rt/dex3/left/state"), right("rt/dex3/right/state");
  ChannelPublisher<HandState_> left_lf("rt/lf/dex3/left/state"), right_lf("rt/lf/dex3/right/state");
  ChannelPublisher<LowState_> lowstate_lf("rt/lf/lowstate");
  ChannelPublisher<SportModeState_> odom("rt/odommodestate"), odom_lf("rt/lf/odommodestate");
  lowstate.InitChannel(), torso.InitChannel(), left.InitChannel(), right.InitChannel();
  lowstate_lf.InitChannel(), odom.InitChannel(), odom_lf.InitChannel(), left_lf.InitChannel(), right_lf.InitChannel();
  front.Init();
  front.Start(false);

  uint8_t tx[FRAME]{}, rx[FRAME]{};
  LowState_ state;
  HandState_ hands[2];
  for (auto& h : hands) h.motor_state().resize(HAND);
  state.mode_machine() = MODE_MACHINE;
  Odometry walked;
  SportModeState_ where;
  long next = now_ns();
  for (uint64_t n = 0;; n++) {
    { std::lock_guard<std::mutex> hold(lock); memcpy(tx, &down, sizeof down); }
    spi_ioc_transfer swap{};
    swap.tx_buf = reinterpret_cast<uint64_t>(tx), swap.rx_buf = reinterpret_cast<uint64_t>(rx), swap.len = FRAME;
    if (ioctl(bus, SPI_IOC_MESSAGE(1), &swap) < 0) return perror("the bus"), 1;
    Up up;
    memcpy(&up, rx, sizeof up);
    if (up.magic == MAGIC) {
      state.tick() = up.tick_ms;
      fill(state.imu_state(), up.pelvis);
      for (int i = 0; i < BODY; i++) {
        auto& m = state.motor_state()[i];
        m.mode(1), m.q(up.q[i]), m.dq(up.dq[i]), m.ddq(up.ddq[i]), m.tau_est(up.tau[i]);
      }
      state.wireless_remote() = front.pad(now_ns()).bytes();
      state.crc() = checksum(state);
      lowstate.Write(state);
      IMUState_ imu;
      fill(imu, up.torso);
      torso.Write(imu);
      for (int side = 0; side < 2; side++)
        for (int i = 0; i < HAND; i++) {
          const int k = BODY + side * HAND + i;
          auto& m = hands[side].motor_state()[i];
          m.mode(uint8_t(i | 1 << 4)), m.q(up.q[k]), m.dq(up.dq[k]), m.ddq(up.ddq[k]), m.tau_est(up.tau[k]);
        }
      left.Write(hands[0]), right.Write(hands[1]);
      walked.step(up, PERIOD_NS / 1e9f);
      timespec wall;
      clock_gettime(CLOCK_REALTIME, &wall);
      where.stamp().sec(int32_t(wall.tv_sec)), where.stamp().nanosec(uint32_t(wall.tv_nsec));
      where.position() = {walked.at.x(), walked.at.y(), walked.at.z()};
      where.velocity() = {walked.v.x(), walked.v.y(), walked.v.z()};
      where.body_height() = walked.at.z(), where.yaw_speed() = up.pelvis.gyro[2];
      fill(where.imu_state(), up.pelvis);
      odom.Write(where);
      if (n % 25 == 0) lowstate_lf.Write(state), odom_lf.Write(where), left_lf.Write(hands[0]), right_lf.Write(hands[1]);
    }
    next += PERIOD_NS;
    if (now_ns() > next + 50 * PERIOD_NS) next = now_ns();  // a stall is not made up in a burst
    const timespec at{next / 1'000'000'000, next % 1'000'000'000};
    clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &at, nullptr);
  }
}
