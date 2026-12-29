// The computer in a Unitree Go2, written by RTB: Unitree publishes no source for its own. On the robot's network it is
// what Unitree's programs look for, by Unitree's own SDK and messages; behind them the legs are RTB's (legs.hpp).
//
// - "sport" (1.0.0.1): Damp, BalanceStand, StopMove, StandUp, StandDown, RecoveryStand, Euler, Move, Sit, RiseSit and
//   SwitchJoystick, which has no gamepad to switch. Any other call of Unitree's (the flips, the dances, the other gaits)
//   gets the SDK's own answer for a call a robot doesn't have, 3203. A call the robot can't do from the state it is in
//   gets 4205, "server function not init": which code a real one gives there isn't published.
// - "motion_switcher" (1.0.0.1): ReleaseMode ends the sport program, its service and its topics, and leaves the joints
//   damped. SelectMode "normal" starts it again, and it stands up, as at power-on.
// - "videohub" (1.0.0.0): the front camera's newest picture, a JPEG. 100 where the camera is off.
// - rt/lowstate, and rt/lowcmd once the sport program is released: until then the joints are the sport program's alone.
//   A command whose checksum is wrong is dropped.
// - rt/sportmodestate, the sport program's: its mode, and where it is by its legs and its IMU, which drifts.
// - rt/utlidar/cloud, the L1 lidar's points as it turns, and rt/utlidar/switch, "ON" or "OFF".
// rt/lf/lowstate and rt/lf/sportmodestate are the same at 20 Hz.
//
// Every 2 ms it swaps one frame with the simulated body over the robot's bus (rtb/robots/unitree_go2/bus.py packs the
// other end). It knows nothing of the world but what is in that frame.
#include <fcntl.h>
#include <linux/spi/spidev.h>
#include <string.h>
#include <sys/ioctl.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <memory>
#include <mutex>

#include <unitree/common/json/jsonize.hpp>
#include <unitree/idl/go2/LowCmd_.hpp>
#include <unitree/idl/go2/LowState_.hpp>
#include <unitree/idl/go2/SportModeState_.hpp>
#include <unitree/idl/ros2/PointCloud2_.hpp>
#include <unitree/idl/ros2/String_.hpp>
#include <unitree/robot/b2/motion_switcher/motion_switcher_api.hpp>
#include <unitree/robot/b2/motion_switcher/motion_switcher_error.hpp>
#include <unitree/robot/channel/channel_publisher.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>
#include <unitree/robot/go2/public/jsonize_type.hpp>
#include <unitree/robot/go2/sport/sport_api.hpp>
#include <unitree/robot/go2/sport/sport_error.hpp>
#include <unitree/robot/go2/video/video_api.hpp>
#include <unitree/robot/go2/video/video_error.hpp>
#include <unitree/robot/internal/internal_error.hpp>
#include <unitree/robot/server/server.hpp>

#include "legs.hpp"

using namespace unitree::robot;
using sensor_msgs::msg::dds_::PointCloud2_;
using sensor_msgs::msg::dds_::PointField_;
using std_msgs::msg::dds_::String_;
using unitree_go::msg::dds_::LowCmd_;
using unitree_go::msg::dds_::LowState_;
using unitree_go::msg::dds_::SportModeState_;

namespace {
constexpr int MOTORS = 12, POINTS = 48;
constexpr long PERIOD_NS = 2'000'000;
constexpr uint32_t PERIOD_MS = 2;
constexpr uint32_t MAGIC = 0x32303147;
constexpr float STOP_Q = 1e9f, STOP_DQ = 15999.f;  // PosStopF and VelStopF in Unitree's examples: hold no angle, no speed

// The bus frame, little-endian, the same size both ways (an SPI transfer's)
struct Point { int16_t mm[3]; };
struct Up {
  uint32_t magic, tick_ms;
  float quat[4], gyro[3], acc[3], q[MOTORS], dq[MOTORS], ddq[MOTORS], tau[MOTORS], foot[4];
  uint32_t first, count;  // the points' place in the lidar's own count, and how many there are
  Point points[POINTS];
};
struct Down { uint32_t magic, count, lidar; legs::Drive motor[MOTORS]; };
constexpr size_t FRAME = 1024;
static_assert(sizeof(Up) <= FRAME && sizeof(Down) <= FRAME);

long now_ns() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1'000'000'000L + t.tv_nsec; }

uint32_t crc32_core(const uint32_t* words, uint32_t n) {  // Unitree's (example/go2/go2_stand_example.cpp)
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

struct Joints {  // who drives the joints, and what is asked of them; what the services and the board's loop share
  std::mutex lock;
  std::unique_ptr<legs::Controller> sport = std::make_unique<legs::Controller>();  // none once it is released
  legs::Drive drive[MOTORS]{};
  uint32_t asked = 0;  // the requests and commands it has taken

  void start() { std::lock_guard<std::mutex> hold(lock); sport = std::make_unique<legs::Controller>(), sport->recover(), asked++; }
  void release() {
    std::lock_guard<std::mutex> hold(lock);
    sport.reset(), asked++;
    for (auto& d : drive) d = {0, 0, 0, 0, 3};
  }
};

class Sport : public Server {
 public:
  explicit Sport(Joints& joints) : Server(go2::ROBOT_SPORT_SERVICE_NAME), joints_(joints) {}
  void Init() override {
    using legs::Controller;
    SetApiVersion(go2::ROBOT_SPORT_API_VERSION);
    on(go2::ROBOT_SPORT_API_ID_DAMP, [](Controller& c) { return c.damp(), true; });
    on(go2::ROBOT_SPORT_API_ID_BALANCESTAND, [](Controller& c) { return c.balance(); });
    on(go2::ROBOT_SPORT_API_ID_STOPMOVE, [](Controller& c) { return c.stop(), true; });
    on(go2::ROBOT_SPORT_API_ID_STANDUP, [](Controller& c) { return c.stand_up(); });
    on(go2::ROBOT_SPORT_API_ID_STANDDOWN, [](Controller& c) { return c.stand_down(); });
    on(go2::ROBOT_SPORT_API_ID_RECOVERYSTAND, [](Controller& c) { return c.recover(), true; });
    on(go2::ROBOT_SPORT_API_ID_SIT, [](Controller& c) { return c.sit(); });
    on(go2::ROBOT_SPORT_API_ID_RISESIT, [](Controller& c) { return c.rise(); });
    on(go2::ROBOT_SPORT_API_ID_SWITCHJOYSTICK, [](Controller&) { return true; });
    with(go2::ROBOT_SPORT_API_ID_EULER, [](Controller& c, const go2::JsonizeVec3& v) { return c.lean(v.x, v.y, v.z); });
    with(go2::ROBOT_SPORT_API_ID_MOVE, [](Controller& c, const go2::JsonizeVec3& v) { return c.move(v.x, v.y, v.z); });
  }

 private:
  template <class F> int32_t ask(F f) {
    std::lock_guard<std::mutex> hold(joints_.lock);
    if (!joints_.sport || !f(*joints_.sport)) return go2::UT_ROBOT_SPORT_ERR_SERVER_NOT_INIT;
    return joints_.asked++, 0;
  }
  template <class F> void on(int32_t id, F f) {
    RegistHandler(id, [this, f](const std::string&, std::string&) { return ask(f); });
  }
  template <class F> void with(int32_t id, F f) {
    RegistHandler(id, [this, f](const std::string& parameter, std::string&) -> int32_t {
      go2::JsonizeVec3 v;
      try {
        unitree::common::FromJsonString(parameter, v);
      } catch (const std::exception&) {
        return UT_ROBOT_ERR_SERVER_API_PARAMETER;
      }
      if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z)) return UT_ROBOT_ERR_SERVER_API_PARAMETER;
      return ask([&](legs::Controller& c) { return f(c, v); });
    });
  }
  Joints& joints_;
};

class Switcher : public Server {
 public:
  explicit Switcher(Joints& joints) : Server(b2::MOTION_SWITCHER_SERVICE_NAME), joints_(joints) {}
  void Init() override {
    SetApiVersion(b2::MOTION_SWITCHER_API_VERSION);
    start();
    RegistHandler(b2::MOTION_SWITCHER_API_ID_CHECK_MODE, [this](const std::string&, std::string& data) {
      b2::JsonizeModeName out;
      out.form = "0", out.name = sport_ ? NAME : "";
      data = unitree::common::ToJsonString(out);
      return 0;
    });
    RegistHandler(b2::MOTION_SWITCHER_API_ID_SELECT_MODE, [this](const std::string& parameter, std::string&) -> int32_t {
      b2::JsonizeModeName in;
      try {
        unitree::common::FromJsonString(parameter, in);
      } catch (const std::exception&) {
        return b2::UT_SWITCH_ERR_PARAMETR;
      }
      if (in.name != NAME) return b2::UT_SWITCH_ERR_NAME;
      if (!sport_) start();
      return 0;
    });
    RegistHandler(b2::MOTION_SWITCHER_API_ID_RELEASE_MODE, [this](const std::string&, std::string&) {
      if (sport_) sport_.reset(), joints_.release();
      return 0;
    });
  }

 private:
  static constexpr const char* NAME = "normal";  // "sport_mode", as Unitree's examples translate it
  void start() {
    joints_.start();
    sport_ = std::make_unique<Sport>(joints_);
    sport_->Init();
    sport_->Start(false);
  }
  Joints& joints_;
  std::unique_ptr<Sport> sport_;
};

// The camera's newest picture, from the ring the world writes them to (rtb/kits/picture_ring.py): one part, a JPEG
class Video : public Server {
 public:
  explicit Video(const char* ring) : Server(go2::ROBOT_VIDEO_SERVICE_NAME), path_(ring) {}
  void Init() override {
    SetApiVersion(go2::ROBOT_VIDEO_API_VERSION);
    RegistBinaryHandler(go2::ROBOT_VIDEO_API_ID_GETIMAGESAMPLE, [this](const std::vector<uint8_t>&, std::vector<uint8_t>& picture) {
      for (int tries = 0; tries < 3; tries++)
        if (newest(picture)) return 0;
      return go2::UT_ROBOT_VIDEO_ERR_COMM;
    });
  }

 private:
  struct Head { char magic[8]; uint32_t slots, parts; uint64_t delay_ns, newest; };
  struct Part { char name[16]; uint32_t width, height, room, fills; };
  struct Slot { uint64_t sequence; double t; uint64_t shown, bytes; };
  static_assert(sizeof(Head) == 32 && sizeof(Part) == 32 && sizeof(Slot) == 32);
  template <class T> bool read(T& out, off_t at) const { return pread(fd_, &out, sizeof out, at) == ssize_t(sizeof out); }

  bool newest(std::vector<uint8_t>& picture) {  // false: none yet, or the writer lapped it as it read
    if (fd_ < 0 && (fd_ = open(path_, O_RDONLY | O_CLOEXEC)) < 0) return false;
    Head head;
    Part part;
    if (!read(head, 0) || memcmp(head.magic, "RTBCAM2", 8) || head.parts != 1 || !read(part, sizeof head)) return false;
    for (uint64_t n = head.newest; n && n + head.slots > head.newest; n--) {
      const off_t at = sizeof head + sizeof part + off_t(n % head.slots) * off_t(sizeof(Slot) + part.room);
      Slot slot;
      if (!read(slot, at) || slot.sequence != 2 * n || slot.bytes > part.room) return false;
      if (slot.shown + head.delay_ns > uint64_t(now_ns())) continue;
      picture.resize(slot.bytes);
      if (pread(fd_, picture.data(), slot.bytes, at + sizeof slot) != ssize_t(slot.bytes)) return false;
      std::atomic_thread_fence(std::memory_order_acquire);
      return read(slot, at) && slot.sequence == 2 * n;
    }
    return false;
  }
  const char* path_;
  int fd_ = -1;
};

class Lidar {  // its points gathered into the clouds it sends, one each `POINTS_A_CLOUD`, about 15 a second
 public:
  Lidar() {
    cloud_.InitChannel();
    switch_.InitChannel([this](const void* message) {
      const std::string& said = static_cast<const String_*>(message)->data();
      if (said == "ON" || said == "OFF") on = said == "ON";
    }, 1);
    out_.header().frame_id("utlidar_lidar");
    const std::pair<const char*, int> fields[] = {{"x", 0}, {"y", 4}, {"z", 8}, {"intensity", 16}, {"ring", 20}, {"time", 24}};
    for (const auto& [name, at] : fields) {
      PointField_ f;
      f.name(name), f.offset(at), f.datatype(name[0] == 'r' ? 4 : 7), f.count(1);  // UINT16, FLOAT32
      out_.fields().push_back(f);
    }
    out_.height(1), out_.point_step(sizeof(Row)), out_.is_dense(true);
  }
  void take(const Up& up, const timespec& wall) {
    if (up.count > uint32_t(POINTS)) return;
    if (up.first / POINTS_A_CLOUD != cloud_n_) send(), cloud_n_ = up.first / POINTS_A_CLOUD, began_ = wall;
    const float t = float(wall.tv_sec - began_.tv_sec) + float(wall.tv_nsec - began_.tv_nsec) * 1e-9f;
    for (uint32_t i = 0; i < up.count; i++) {
      const Point& p = up.points[i];
      if (!p.mm[0] && !p.mm[1] && !p.mm[2]) continue;  // nothing in its reach
      Row row{};
      row.x = p.mm[0] * 1e-3f, row.y = p.mm[1] * 1e-3f, row.z = p.mm[2] * 1e-3f, row.intensity = INTENSITY, row.ring = 1, row.time = t;
      const auto* bytes = reinterpret_cast<const uint8_t*>(&row);
      out_.data().insert(out_.data().end(), bytes, bytes + sizeof row);
    }
  }
  std::atomic<bool> on{true};

 private:
  static constexpr uint32_t POINTS_A_CLOUD = 1440;
  static constexpr float INTENSITY = 100;  // how much comes back isn't simulated
  struct Row { float x, y, z, pad, intensity; uint16_t ring, pad2; float time, pad3; };
  static_assert(sizeof(Row) == 32);
  void send() {
    if (out_.data().empty()) return;
    out_.header().stamp().sec(int32_t(began_.tv_sec)), out_.header().stamp().nanosec(uint32_t(began_.tv_nsec));
    out_.width(uint32_t(out_.data().size() / sizeof(Row))), out_.row_step(uint32_t(out_.data().size()));
    cloud_.Write(out_);
    out_.data().clear();
  }
  ChannelPublisher<PointCloud2_> cloud_{"rt/utlidar/cloud"};
  ChannelSubscriber<String_> switch_{"rt/utlidar/switch"};
  PointCloud2_ out_;
  uint32_t cloud_n_ = 0;
  timespec began_{};
};

template <class M> void fill(M& out, const Up& in) {
  const float w = in.quat[0], x = in.quat[1], y = in.quat[2], z = in.quat[3];
  for (int i = 0; i < 4; i++) out.quaternion()[i] = in.quat[i];
  for (int i = 0; i < 3; i++) out.gyroscope()[i] = in.gyro[i], out.accelerometer()[i] = in.acc[i];
  out.rpy() = {atan2f(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)), asinf(fmaxf(-1, fminf(1, 2 * (w * y - z * x)))),
               atan2f(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))};
}

void fill(SportModeState_& out, const legs::Controller& sport, const Up& up, const timespec& wall) {
  const legs::Self& self = sport.self();
  out.stamp().sec(int32_t(wall.tv_sec)), out.stamp().nanosec(uint32_t(wall.tv_nsec));
  fill(out.imu_state(), up);
  out.mode(sport.mode()), out.progress(sport.progress()), out.gait_type(sport.mode() == legs::WALK);
  out.foot_raise_height(legs::LIFT_M), out.body_height(-self.ground), out.yaw_speed(up.gyro[2]);
  const legs::Vector3f v = self.R.transpose() * self.v;  // along the body, as a real Go2 reports it whichever way it faces
  for (int i = 0; i < 3; i++) out.position()[i] = self.at[i], out.velocity()[i] = v[i];
  for (int i = 0; i < 4; i++) {
    out.foot_force()[i] = int16_t(up.foot[i]);
    for (int k = 0; k < 3; k++)
      out.foot_position_body()[3 * i + k] = self.leg[i].at[k], out.foot_speed_body()[3 * i + k] = self.goes[i][k];
  }
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) return fprintf(stderr, "board BUS PICTURES, its network in CYCLONEDDS_URI\n"), 2;
  const int bus = open(argv[1], O_RDWR);
  if (bus < 0) return perror(argv[1]), 1;
  ChannelFactory::Instance()->Init(0);

  Joints joints;
  ChannelSubscriber<LowCmd_> lowcmd("rt/lowcmd");
  lowcmd.InitChannel([&](const void* message) {
    const LowCmd_& in = *static_cast<const LowCmd_*>(message);
    if (in.crc() != checksum(in)) return;
    std::lock_guard<std::mutex> hold(joints.lock);
    if (joints.sport) return;
    for (int i = 0; i < MOTORS; i++) {
      const auto& m = in.motor_cmd()[i];
      const bool angle = fabsf(m.q()) < STOP_Q, speed = fabsf(m.dq()) < STOP_DQ;
      joints.drive[i] = m.mode() ? legs::Drive{angle ? m.q() : 0, speed ? m.dq() : 0, m.tau(), angle ? m.kp() : 0, speed ? m.kd() : 0}
                                 : legs::Drive{};
    }
    joints.asked++;
  }, 1);
  ChannelPublisher<LowState_> lowstate("rt/lowstate"), lowstate_lf("rt/lf/lowstate");
  ChannelPublisher<SportModeState_> sportstate("rt/sportmodestate"), sportstate_lf("rt/lf/sportmodestate");
  lowstate.InitChannel(), lowstate_lf.InitChannel(), sportstate.InitChannel(), sportstate_lf.InitChannel();
  Lidar lidar;
  Switcher switcher(joints);
  Video video(argv[2]);
  switcher.Init(), video.Init();
  switcher.Start(false), video.Start(false);

  uint8_t tx[FRAME]{}, rx[FRAME]{};
  LowState_ state;
  SportModeState_ sport;
  state.head() = {0xFE, 0xEF};
  Up up{};
  long next = now_ns();
  for (uint64_t n = 0;; n++) {
    {
      std::lock_guard<std::mutex> hold(joints.lock);
      Down down{MAGIC, joints.asked, lidar.on, {}};
      std::copy_n(joints.drive, MOTORS, down.motor);
      memcpy(tx, &down, sizeof down);
    }
    spi_ioc_transfer swap{};
    swap.tx_buf = reinterpret_cast<uint64_t>(tx), swap.rx_buf = reinterpret_cast<uint64_t>(rx), swap.len = FRAME;
    if (ioctl(bus, SPI_IOC_MESSAGE(1), &swap) < 0) return perror("the bus"), 1;
    const uint32_t before = up.tick_ms;
    memcpy(&up, rx, sizeof up);
    if (up.magic == MAGIC && up.tick_ms != before) {  // a new one: a body that is late says the same again
      // The controller's clock is the body's. Where the board missed a swap, this reading stands for the missed ones too,
      // or the legs would count less way than they went.
      const uint32_t steps = std::min((up.tick_ms - before) / PERIOD_MS, 25u);
      timespec wall;
      clock_gettime(CLOCK_REALTIME, &wall);
      bool sporting;
      {
        std::lock_guard<std::mutex> hold(joints.lock);
        if ((sporting = bool(joints.sport))) {
          legs::Sense sense;
          std::copy_n(up.quat, 4, sense.quat), std::copy_n(up.gyro, 3, sense.gyro), std::copy_n(up.acc, 3, sense.acc);
          std::copy_n(up.q, MOTORS, sense.q), std::copy_n(up.dq, MOTORS, sense.dq), std::copy_n(up.tau, MOTORS, sense.tau);
          std::copy_n(up.foot, 4, sense.foot);
          for (uint32_t i = 0; i < steps; i++) joints.sport->step(sense, joints.drive);
          fill(sport, *joints.sport, up, wall);
        }
      }
      state.tick() = up.tick_ms;
      fill(state.imu_state(), up);
      for (int i = 0; i < MOTORS; i++) {
        auto& m = state.motor_state()[i];
        m.mode(1), m.q(up.q[i]), m.dq(up.dq[i]), m.ddq(up.ddq[i]), m.tau_est(up.tau[i]);
      }
      for (int i = 0; i < 4; i++) state.foot_force()[i] = state.foot_force_est()[i] = int16_t(up.foot[i]);
      state.crc() = checksum(state);
      lowstate.Write(state);
      if (sporting) sportstate.Write(sport);
      if (n % 25 == 0) {
        lowstate_lf.Write(state);
        if (sporting) sportstate_lf.Write(sport);
      }
      lidar.take(up, wall);
    }
    next += PERIOD_NS;
    if (now_ns() > next + 50 * PERIOD_NS) next = now_ns();  // a stall is not made up in a burst
    const timespec at{next / 1'000'000'000, next % 1'000'000'000};
    clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &at, nullptr);
  }
}
