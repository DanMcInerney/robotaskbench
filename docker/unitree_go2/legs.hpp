// RTB'S OWN controller for a Unitree Go2's legs, in the place of Unitree's, which is a closed program: the balance, a
// trot, and the motions the "sport" service is asked for. It knows what rt/lowstate carries and nothing else: the
// joints' angles and speeds, the IMU and the force under each foot. board.cpp, beside this, gives it to the network.
//
// - Where it is (`Self`): the feet on the ground stand still, so what they do in the body's frame is the body's own
//   motion, backwards; the IMU fills in between. The ground's slope is the plane through the four last footholds.
// - Balance: the forces the feet on the ground must push with to hold the body where it should be, up to the grip of a
//   slippery floor, as joint torques.
// - The trot: diagonal legs together. A foot lands ahead of its hip by half of what the body travels while it stands
//   on it, and further where the body moves faster than it was asked to, which is also how it catches a push.
// - Uneven ground, felt and never seen: a foot that meets something on its way up starts its step again from there,
//   higher, and so does its pair. After that, or where the ground was lower than a step expects, it walks slowly and
//   lifts its feet high for a while.
// - StandUp, StandDown, Sit: joint angles, taken smoothly from where the legs are. RecoveryStand rolls it over first.
//
// Legs in Unitree's order, FR, FL, RR, RL, each its hip, thigh and calf. Metres, radians, newtons, seconds. `world` is
// level, its heading the IMU's from power-on.
#pragma once
#include <math.h>

#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <vector>

namespace legs {
using Eigen::Matrix3f;
using Eigen::Vector3f;

constexpr float DT = 0.002f, G = 9.81f;
constexpr float MASS = 15.2f, HIP_X = 0.1934f, HIP_Y = 0.0465f, HIP_OUT = 0.0955f, THIGH = 0.213f, CALF = 0.213f, FOOT = 0.022f;
const Vector3f INERTIA(0.20f, 0.42f, 0.50f);  // of the whole robot about its centre, standing
const Vector3f CENTRE(0.008f, 0, -0.02f);     // its centre of mass, standing
constexpr float ON_GROUND_N = 12, LIGHT_N = 4, GRIP = 0.42f;  // a foot that lands, and one that still bears; the friction it counts on
constexpr float STAND_M = 0.31f, STEP_S = 0.32f, ON_FOR = 0.51f, LIFT_M = 0.075f;  // body height; a stride, the share a foot is down, its lift
constexpr float GIVES = 5e-5f, SINKS_S = 0.04f, LETS_GO_S = 0.05f;  // how far a loaded foot sinks, a newton; how long it takes to settle
constexpr float DRAG = 2.0f;  // what a joint's own friction takes, by its speed
constexpr float ACC = 2.5f, TURN_ACC = 8, REACH_MPS = 0.5f, INTO_M = 0.015f, MOVE_HOLDS_S = 1;
// On uneven ground: a foot's lift, how fast it walks and reaches down, for how long (longer than a stair takes at that
// speed, or it is fast again at the next one's edge), and how far a foot must have sunk
constexpr float HIGH_M = 0.13f, ROUGH_MPS = 0.3f, ROUGH_REACH_MPS = 1, ROUGH_S = 2, SUNK_M = 0.05f;
constexpr float RISES = 0.8f;  // below 1, a foot rises sooner than it comes forward, to clear an edge
constexpr float DOWN = 0.7f;   // the share of its swing after which a foot that meets something has landed. Sooner, it is at an edge
constexpr std::array<float, 12> CROUCH{-0.1f, 1.36f, -2.65f, 0.1f, 1.36f, -2.65f, -0.3f, 1.36f, -2.65f, 0.3f, 1.36f, -2.65f};
constexpr std::array<float, 12> STAND{0, 0.72f, -1.44f, 0, 0.72f, -1.44f, 0, 0.72f, -1.44f, 0, 0.72f, -1.44f};
constexpr std::array<float, 12> SIT{0, 0.95f, -1.35f, 0, 0.95f, -1.35f, -0.1f, 2.2f, -2.65f, 0.1f, 2.2f, -2.65f};

struct Sense { float quat[4], gyro[3], acc[3], q[12], dq[12], tau[12], foot[4]; };
struct Drive { float q, dq, tau, kp, kd; };
// rt/sportmodestate's `mode`, as Unitree numbers them (unitree_ros2)
enum Mode { IDLE = 0, BALANCE = 1, POSE = 2, WALK = 3, LIE = 5, LOCKED = 6, DAMP = 7, RECOVERY = 8, SITTING = 10 };

inline float clamp(float v, float lo, float hi) { return fmaxf(lo, fminf(hi, v)); }
inline float clamp(float v, float most) { return clamp(v, -most, most); }
inline float wrapped(float a) { return remainderf(a, 2 * float(M_PI)); }
inline float side(int leg) { return leg % 2 ? 1 : -1; }
inline Vector3f hip(int leg) { return {leg < 2 ? HIP_X : -HIP_X, side(leg) * HIP_Y, 0}; }
inline Matrix3f skew(const Vector3f& v) { return (Matrix3f() << 0, -v.z(), v.y(), v.z(), 0, -v.x(), -v.y(), v.x(), 0).finished(); }
inline Matrix3f about_z(float a) { return Eigen::AngleAxisf(a, Vector3f::UnitZ()).toRotationMatrix(); }

// The point under a foot, in the body, how each joint moves it, and the joints' axes
struct Leg { Vector3f at = Vector3f::Zero(); Matrix3f moves = Matrix3f::Zero(), axes = Matrix3f::Zero(); };

using Points = std::array<Vector3f, 4>;
inline Points nowhere() { Points p; p.fill(Vector3f::Zero()); return p; }

inline Leg leg_at(int leg, const float* q, const Vector3f& down) {
  const float c0 = cosf(q[0]), s0 = sinf(q[0]);
  auto out = [&](float x, float y, float z) { return Vector3f(x, c0 * y - s0 * z, s0 * y + c0 * z); };  // about the hip's axis
  const Vector3f h = hip(leg), thigh = h + out(0, side(leg) * HIP_OUT, 0);
  const Vector3f knee = thigh + out(-THIGH * sinf(q[1]), 0, -THIGH * cosf(q[1]));
  const Vector3f foot = knee + out(-CALF * sinf(q[1] + q[2]), 0, -CALF * cosf(q[1] + q[2])) + down * FOOT;
  const Vector3f pitch = out(0, 1, 0);
  Leg got;
  got.at = foot;
  got.axes << Vector3f::UnitX(), pitch, pitch;
  got.moves << Vector3f::UnitX().cross(foot - h), pitch.cross(foot - thigh), pitch.cross(foot - knee);
  return got;
}

// The joints that put the point under a foot `at`, as near as the leg reaches
inline Vector3f leg_to(int leg, const Vector3f& at, const Vector3f& down) {
  const Vector3f p = at - down * FOOT - hip(leg);
  const float out = side(leg) * HIP_OUT, below = sqrtf(fmaxf(1e-6f, p.y() * p.y() + p.z() * p.z() - out * out));
  const float roll = atan2f(p.y(), -p.z()) - atan2f(out, below);
  const float reach = clamp(hypotf(p.x(), below), 0.10f, THIGH + CALF - 0.008f);
  const float calf = -acosf(clamp((reach * reach - THIGH * THIGH - CALF * CALF) / (2 * THIGH * CALF), -1, 1));
  const float thigh = atan2f(-p.x(), below) + acosf(clamp((reach * reach + THIGH * THIGH - CALF * CALF) / (2 * THIGH * reach), -1, 1));
  return {clamp(roll, 1.0f), clamp(thigh, -1.4f, 3.4f), clamp(calf, -2.70f, -0.86f)};
}

// Where the body is and how it moves, by its own legs and IMU
struct Self {
  Matrix3f R = Matrix3f::Identity();
  Vector3f at{0, 0, STAND_M}, v{0, 0, 0}, turn{0, 0, 0};  // in the world, from power-on; the turning, in the body
  float yaw = 0, slope_x = 0, slope_y = 0;                // the ground's rise along the world's x and y
  std::array<Leg, 4> leg;
  Points goes = nowhere(), foot = nowhere(), hold = nowhere();  // each foot's velocity in the body; its place in the world; its last foothold
  std::array<bool, 4> bears{};
  bool fresh = true;

  // `stands[i]`: the foot is meant to be on the ground, so it is trusted to be still
  void step(const Sense& in, const std::array<bool, 4>& stands) {
    const Eigen::Quaternionf quat(in.quat[0], in.quat[1], in.quat[2], in.quat[3]);
    R = quat.normalized().toRotationMatrix();
    yaw = atan2f(R(1, 0), R(0, 0));
    turn = Vector3f(in.gyro[0], in.gyro[1], in.gyro[2]);
    const Vector3f down = R.transpose() * Vector3f(0, 0, -1);
    v += (R * Vector3f(in.acc[0], in.acc[1], in.acc[2]) - Vector3f(0, 0, G)) * DT;
    at += v * DT;
    Vector3f v_seen(0, 0, 0), at_seen(0, 0, 0);
    int n = 0;
    for (int i = 0; i < 4; i++) leg[i] = leg_at(i, &in.q[3 * i], down);
    if (fresh) at.z() = -(R * std::min_element(leg.begin(), leg.end(), [&](const Leg& a, const Leg& b) { return (R * a.at).z() < (R * b.at).z(); })->at).z();
    for (int i = 0; i < 4; i++) {
      const Eigen::Map<const Vector3f> dq(&in.dq[3 * i]);
      goes[i] = leg[i].moves * dq;
      const bool now = in.foot[i] > ON_GROUND_N;
      if (now && stands[i]) {
        const Vector3f under = R * leg[i].at + Vector3f(0, 0, GIVES * in.foot[i]);
        if (!bears[i] || fresh) hold[i] = at + under;
        hold[i] -= R * (turn + leg[i].axes * dq).cross(down) * (FOOT * DT);  // a round foot rolls on
        v_seen -= R * (goes[i] + turn.cross(leg[i].at)), at_seen += hold[i] - under, n++;
      }
      bears[i] = now && stands[i];
    }
    if (n) {
      // Its height by the IMU mostly: a foot sinks as it lands and comes up again under the robot's weight
      const Vector3f from = at_seen / n - at;
      v.head<2>() += (v_seen / n - v).head<2>() * (DT / 0.02f), at.head<2>() += from.head<2>() * (DT / 0.04f);
      v.z() += from.z() * (DT / (2 * SINKS_S * SINKS_S)), at.z() += from.z() * (DT / SINKS_S);
      fresh = false;
    } else {
      v -= v * (DT / 0.3f);  // nothing to go by: it is lying down, or off its feet for a moment
    }
    if (!v.allFinite() || v.norm() > 8) v.setZero();
    for (int i = 0; i < 4; i++) {
      foot[i] = at + R * leg[i].at;
      if (bears[i]) hold[i] += (foot[i] + Vector3f(0, 0, GIVES * in.foot[i]) - hold[i]) * (DT / LETS_GO_S);  // a foot that slips takes its hold with it
    }
    // The plane through the footholds
    Eigen::Matrix<float, 4, 3> where;
    Eigen::Vector4f high;
    for (int i = 0; i < 4; i++) where.row(i) = Vector3f(1, hold[i].x() - at.x(), hold[i].y() - at.y()), high[i] = hold[i].z() - at.z();
    const Matrix3f least = where.transpose() * where + Vector3f(0, 1e-3f, 1e-3f).asDiagonal().toDenseMatrix();
    const Vector3f plane = least.ldlt().solve(where.transpose() * high);
    const float quick = DT / 0.12f;
    slope_x += (clamp(plane[1], 0.6f) - slope_x) * quick, slope_y += (clamp(plane[2], 0.6f) - slope_y) * quick;
    ground += (plane[0] - ground) * (DT / 0.05f);
  }
  float ground = -STAND_M;  // the ground under it, from the body
  float ground_at(const Vector3f& p) const { return at.z() + ground + slope_x * (p.x() - at.x()) + slope_y * (p.y() - at.y()); }
  float upright() const { return R(2, 2); }
};

class Controller {
 public:
  Mode mode() const { return mode_; }
  const Self& self() const { return self_; }
  float progress() const { return path_.empty() ? 1 : spent_ / total_; }
  float height() const { return height_; }

  // ---- what the "sport" service asks for. False: it can't, from the state it is in now.
  void damp() { rest(DAMP); }
  void stop() { asked_.setZero(), lean_.setZero(); }
  bool balance() {
    if (rising()) return next_ = BALANCE, true;
    if (balancing()) return stop(), after_ = nullptr, true;
    return on_feet() && (start_balance(), true);
  }
  bool stand_up() {
    if (rising()) return true;
    if (balancing()) return later(&Controller::lock);
    return self_.upright() > LEVEL && mode_ != RECOVERY && (mode_ == LOCKED || (lock(), true));
  }
  bool stand_down() {
    if (balancing()) return later(&Controller::lie);
    return self_.upright() > LEVEL && mode_ != RECOVERY && (next_ == LIE || (lie(), true));
  }
  bool sit() {
    if (balancing()) return later(&Controller::sit_down);
    return (mode_ == LOCKED || mode_ == SITTING) && path_.empty() && (mode_ == SITTING || (sit_down(), true));
  }
  bool rise() { return mode_ == SITTING && (go(SITTING, {{STAND, 1.4f}}, BALANCE), true); }
  void recover() {
    if (on_feet()) return void(balance());
    if (mode_ != RECOVERY || path_.empty()) tries_ = 0, right_itself();
  }
  bool lean(float roll, float pitch, float yaw) {
    return balancing() && (lean_ = {clamp(roll, 0.5f), clamp(pitch, 0.5f), clamp(yaw, 0.5f)}, true);
  }
  bool move(float vx, float vy, float turn) {
    return balancing() && !after_ && (asked_ = {vx, vy, turn}, holds_ = MOVE_HOLDS_S, true);
  }

  void step(const Sense& in, Drive* out) {
    std::array<bool, 4> stands;
    for (int i = 0; i < 4; i++) stands[i] = planned_[i] || early_[i];
    self_.step(in, stands);
    std::fill_n(out, 12, Drive{});
    if (balancing() && self_.upright() < 0.5f) rest(DAMP);  // it has fallen
    if (mode_ == DAMP) return void(std::for_each(out, out + 12, [](Drive& d) { d.kd = 3; }));
    if (!path_.empty()) return follow(in, out);
    if (balancing()) return carry(in, out);
    for (int i = 0; i < 12; i++) out[i] = {to_[i], 0, 0, STIFF, STEADY};
  }

 private:
  struct Turn { std::array<float, 12> to; float seconds; };
  static constexpr float STIFF = 80, STEADY = 3.5f;

  static constexpr float LEVEL = 0.7f;  // how upright it must be to use its feet

  bool balancing() const { return mode_ == BALANCE || mode_ == WALK; }
  bool on_feet() const { return balancing() || (mode_ == LOCKED && path_.empty()); }
  bool rising() const { return !path_.empty() && mode_ == LOCKED; }
  void rest(Mode m) { mode_ = next_ = m, path_.clear(), after_ = nullptr, stepping_ = false, asked_.setZero(), lean_.setZero(), planned_.fill(true); }
  void go(Mode now, std::vector<Turn> path, Mode then) {
    rest(now), next_ = then, path_ = std::move(path), spent_ = 0, leg_spent_ = 0, total_ = 0, starts_ = true;
    for (const auto& p : path_) total_ += p.seconds;
  }
  void lock() {
    const bool up = balancing();
    go(LOCKED, up ? std::vector<Turn>{{STAND, 0.6f}} : std::vector<Turn>{{CROUCH, 0.6f}, {STAND, 1.2f}}, LOCKED);
  }
  void lie() { go(LIE, {{CROUCH, 1.4f}}, LIE); }
  void sit_down() { go(SITTING, {{SIT, 1.6f}}, SITTING); }
  void right_itself() {
    if (self_.upright() > LEVEL) return go(RECOVERY, {{CROUCH, 0.8f}, {STAND, 1.2f}}, BALANCE);
    if (++tries_ > 4) return rest(DAMP);
    // On its back or its side: the legs of the side that is lower push it over, the others tucked out of the way
    const int low = self_.R(2, 1) < 0 ? 0 : 1;
    std::array<float, 12> push = CROUCH, over;
    for (int i = 0; i < 12; i += 3) {
      const bool pushes = i / 3 % 2 == low;
      const float out = side(i / 3) * 0.7f;
      push[i] = out, push[i + 1] = pushes ? 3.3f : 2.6f, push[i + 2] = pushes ? -1.2f : -1.4f;
    }
    over = push;
    for (int i = 3 * low; i < 12; i += 6) over[i] = side(i / 3) * 0.55f, over[i + 2] = -2.3f;
    go(RECOVERY, {{CROUCH, 0.6f}, {push, 0.75f}, {over, 0.4f}, {over, 0.4f}, {CROUCH, 0.8f}, {CROUCH, 0.5f}}, RECOVERY);
  }
  bool later(void (Controller::*what)()) { return stop(), after_ = what, true; }

  void follow(const Sense& in, Drive* out) {  // the joints along the path, each part as smooth as a cosine
    if (starts_) std::copy_n(in.q, 12, from_.begin()), starts_ = false;
    const Turn& part = path_.front();
    const float u = clamp(leg_spent_ / part.seconds, 0, 1), s = 0.5f - 0.5f * cosf(float(M_PI) * u);
    const float ds = 0.5f * float(M_PI) * sinf(float(M_PI) * u) / part.seconds;
    for (int i = 0; i < 12; i++) {
      const float way = part.to[i] - from_[i];
      out[i] = {from_[i] + s * way, ds * way, 0, STIFF, STEADY};
    }
    spent_ += DT, leg_spent_ += DT;
    if (leg_spent_ < part.seconds) return;
    to_ = from_ = part.to, leg_spent_ = 0;
    path_.erase(path_.begin());
    if (!path_.empty()) return;
    if (next_ == BALANCE) return start_balance();
    if (next_ == RECOVERY) return right_itself();
    mode_ = next_;
  }

  void start_balance() {
    rest(BALANCE), early_.fill(false), rough_ = 0, speed_.setZero(), leaning_.setZero(), settled_ = held_up_ = 0;
    yaw_ = self_.yaw, place_ = self_.at, height_ = clamp(-self_.ground, 0.15f, 0.36f);
  }

  bool underfoot(int leg, const Sense& in) const {  // whether what a foot met is a floor and not a wall, by the leg's torques
    Vector3f tau;
    for (int j = 0; j < 3; j++) tau[j] = in.tau[3 * leg + j] - DRAG * in.dq[3 * leg + j];
    const Vector3f push = -(self_.R * self_.leg[leg].moves.transpose().inverse() * tau);
    return push.z() > 0.7f * push.norm();
  }
  void carry(const Sense& in, Drive* out);
  void push(const std::array<bool, 4>& on, const Vector3f& force, const Vector3f& torque, const Sense& in, Drive* out);
  void swing(int leg, const Vector3f& to, const Vector3f& going, const Sense& in, Drive* out);

  Self self_;
  Mode mode_ = LIE, next_ = LIE;  // and the one it takes at the end of its path
  std::vector<Turn> path_;  // what is left of it
  std::array<float, 12> from_ = CROUCH, to_ = CROUCH;
  bool starts_ = false;
  int tries_ = 0;
  float spent_ = 0, leg_spent_ = 0, total_ = 1;
  void (Controller::*after_)() = nullptr;  // what it does once it stands still
  Vector3f asked_{0, 0, 0}, speed_{0, 0, 0}, lean_{0, 0, 0}, leaning_{0, 0, 0};  // forward, left and turn; roll, pitch and yaw
  float holds_ = 0, yaw_ = 0, height_ = STAND_M, phase_ = 0, settled_ = 0, held_up_ = 0, waited_ = 0;
  Vector3f place_{0, 0, 0};
  Eigen::Vector2f sway_{0, 0};
  bool stepping_ = false;
  std::array<bool, 4> planned_{true, true, true, true}, early_{}, bore_{}, free_{};  // free: the foot has left the ground
  std::array<float, 4> sunk_{};  // how far a foot has reached down past where the ground should be
  float rough_ = 0, lift_ = LIFT_M;  // how much longer the ground counts as uneven
  bool again_ = false;  // this step has been started again
  Points lifted_ = nowhere(), reach_ = nowhere();
};

inline void Controller::carry(const Sense& in, Drive* out) {
  // What is asked, for a second from the last Move, and what it makes of it: no faster than it can change
  if ((holds_ -= DT) <= 0) asked_.setZero();
  const Vector3f most(ACC * DT, ACC * DT, TURN_ACC * DT);
  const Vector3f within(clamp(asked_.x(), -1.0f, 1.3f), clamp(asked_.y(), 0.6f), clamp(asked_.z(), 2.0f));
  // Against a wall it walks on the spot, leaning on it lightly
  const float asks = speed_.head<2>().norm(), gets = asks > 0.05f ? (about_z(-self_.yaw) * self_.v).head<2>().dot(speed_.head<2>()) / asks : asks;
  held_up_ += (asks - gets - held_up_) * (DT / 0.25f);
  const bool rough = (rough_ -= DT) > 0;
  const float slowly = rough ? fminf(1, ROUGH_MPS / fmaxf(1e-3f, hypotf(within.x(), within.y()))) : 1;
  const Vector3f want = within * clamp(1 - (held_up_ - 0.18f) / 0.25f, 0.2f, 1) * slowly;
  speed_ += (want - speed_).cwiseMax(-most).cwiseMin(most);
  leaning_ += (lean_ - leaning_) * (DT / 0.15f);
  height_ += clamp(STAND_M - height_, 0.25f * DT);
  const float facing = self_.yaw - leaning_.z();  // where its feet are for, whatever it leans
  const Matrix3f ahead = about_z(facing);
  Vector3f going = ahead * Vector3f(speed_.x(), speed_.y(), 0);
  going.z() = self_.slope_x * going.x() + self_.slope_y * going.y();
  yaw_ = facing + clamp(wrapped(yaw_ + speed_.z() * DT - facing), 0.2f);
  place_ += going * DT;
  Vector3f off = place_ - self_.at;
  off.z() = 0;

  // Step, or stand
  Vector3f middle(0, 0, 0);
  for (int i = 0; i < 4; i++) middle += self_.foot[i] / 4;
  Vector3f lost = self_.at + self_.v * sqrtf(STAND_M / G) - middle;  // where it would come to rest, from its feet's middle
  lost.z() = 0;
  const bool moving = want.norm() > 0.01f || speed_.norm() > 0.01f;
  if (!stepping_ && (moving || lost.norm() > 0.11f)) stepping_ = true, phase_ = ON_FOR - 0.02f, settled_ = 0;
  sway_ += (self_.v.head<2>() - sway_) * (DT / STEP_S);
  settled_ = moving || lost.norm() > 0.06f || sway_.norm() > 0.08f ? 0 : settled_ + DT;
  // A pair stays down until the other has landed, for as long as that might take
  const float next = fmodf(phase_ + DT / STEP_S, 1), other = fmodf(next + 0.5f, 1);
  const bool lifts[2] = {phase_ < ON_FOR && next >= ON_FOR, fmodf(phase_ + 0.5f, 1) < ON_FOR && other >= ON_FOR};
  const auto landed = [&](int a, int b) { return in.foot[a] > ON_GROUND_N && in.foot[b] > ON_GROUND_N; };
  const bool waits = (lifts[0] && !landed(1, 2)) || (lifts[1] && !landed(0, 3));
  waited_ = waits ? waited_ + DT : 0;
  if (stepping_ && (!waits || waited_ > 0.06f)) phase_ = next;
  float s[4];
  bool all_down = true;
  for (int i = 0; i < 4; i++) {
    s[i] = fmodf(phase_ + (i == 0 || i == 3 ? 0 : 0.5f), 1);
    const bool down = !stepping_ || s[i] < ON_FOR;
    if (!down && planned_[i]) lifted_[i] = self_.foot[i], early_[i] = free_[i] = again_ = false, lift_ = rough ? HIGH_M : LIFT_M;
    if (down && !planned_[i]) reach_[i] = self_.foot[i], early_[i] = false;
    planned_[i] = down;
    all_down &= down;
  }
  if (stepping_ && all_down && settled_ > STEP_S) stepping_ = false, place_ = middle, yaw_ = facing;
  if (!stepping_) place_ += (middle - place_) * (DT / 0.2f);
  mode_ = stepping_ ? WALK : BALANCE;
  if (!stepping_ && after_ && settled_ > 0.3f) {
    const auto then = after_;
    after_ = nullptr;
    (this->*then)();
    return follow(in, out);
  }
  const float leash = stepping_ ? 0.10f : 0.05f;
  if (off.norm() > leash) off *= leash / off.norm(), place_ = self_.at + off;

  // The legs in the air
  std::array<bool, 4> on{};
  const float reaches = rough ? ROUGH_REACH_MPS : REACH_MPS;
  bool met = false;
  for (int i = 0; i < 4; i++) {
    if (planned_[i]) {
      if ((on[i] = in.foot[i] > (bore_[i] ? LIGHT_N : ON_GROUND_N))) { reach_[i] = self_.foot[i], sunk_[i] = 0; continue; }
      reach_[i].z() = fmaxf(reach_[i].z() - reaches * DT, self_.foot[i].z() - 0.03f);  // no ground where it should be: reach down for it
      if ((sunk_[i] += reaches * DT) > SUNK_M) rough_ = ROUGH_S;
      swing(i, reach_[i], Vector3f(0, 0, -reaches), in, out);
      continue;
    }
    const float air = (1 - ON_FOR) * STEP_S, u = (s[i] - ON_FOR) / (1 - ON_FOR), left = (1 - u) * air, down = ON_FOR * STEP_S;
    if (early_[i] |= u > DOWN && in.foot[i] > ON_GROUND_N && underfoot(i, in)) { on[i] = true; continue; }
    free_[i] |= in.foot[i] < LIGHT_N;
    met |= free_[i] && u < DOWN && in.foot[i] > ON_GROUND_N;
    const float then = facing + speed_.z() * (left + down / 2);
    const Vector3f hip_out(hip(i).x(), side(i) * (HIP_Y + HIP_OUT), 0);
    Vector3f from_hip = self_.v * (down / 2) + (self_.v - going) * 0.085f;
    from_hip.x() = clamp(from_hip.x(), 0.24f), from_hip.y() = clamp(from_hip.y(), 0.20f), from_hip.z() = 0;
    Vector3f to = self_.at + self_.v * left + about_z(then) * hip_out + from_hip;
    to.z() = self_.ground_at(to) - INTO_M;
    const float along = 0.5f - 0.5f * cosf(float(M_PI) * u), along_v = 0.5f * float(M_PI) * sinf(float(M_PI) * u) / air;
    const float rise = float(M_PI) * powf(u, RISES), up = lift_ * sinf(rise);
    const float up_v = lift_ * cosf(rise) * RISES * rise / fmaxf(u, 0.01f) / air;
    const Vector3f way = to - lifted_[i];
    Vector3f at = lifted_[i] + way * along, v = way * along_v;
    at.z() += up, v.z() += up_v;
    swing(i, at, v, in, out);
  }

  bore_ = on;
  if (met && !again_) {
    again_ = true, rough_ = ROUGH_S, lift_ = HIGH_M;
    place_ = self_.at, speed_.head<2>() *= fminf(1, ROUGH_MPS / fmaxf(1e-3f, speed_.head<2>().norm()));  // or it pushes on, and its nose comes up
    // Its path starts a little behind it, or it climbs with its toe against the edge
    for (int i = 0; i < 4; i++) if (!planned_[i]) lifted_[i] = self_.foot[i] - going.normalized() * 0.03f, phase_ -= (s[i] - ON_FOR - 0.01f) / 2;
  }

  // The body, by the legs on the ground
  const Vector3f up = Vector3f(-self_.slope_x, -self_.slope_y, 1).normalized();
  Matrix3f level;
  level.col(2) = up;
  level.col(1) = up.cross(Vector3f(cosf(yaw_), sinf(yaw_), 0)).normalized();
  level.col(0) = level.col(1).cross(up);
  const Matrix3f held = level * (Eigen::AngleAxisf(leaning_.z(), Vector3f::UnitZ()) * Eigen::AngleAxisf(leaning_.y(), Vector3f::UnitY()) *
                                 Eigen::AngleAxisf(leaning_.x(), Vector3f::UnitX())).toRotationMatrix();
  const Eigen::AngleAxisf wrong(held * self_.R.transpose());
  const Vector3f error = wrong.axis() * wrapped(wrong.angle()), turning = Vector3f(0, 0, speed_.z()) - self_.R * self_.turn;
  Vector3f pull = off * 25 + (going - self_.v) * 11;
  pull.z() = (height_ + self_.ground) * 180 + (going.z() - self_.v.z()) * 22 + G;
  pull.x() = clamp(pull.x(), 5), pull.y() = clamp(pull.y(), 5), pull.z() = clamp(pull.z(), 3, 20);
  const Vector3f spin = self_.R * INERTIA.cwiseProduct(self_.R.transpose() * (error * 235 + turning * 34));
  push(on, pull * MASS, spin, in, out);
}

inline void Controller::swing(int i, const Vector3f& to, const Vector3f& going, const Sense& in, Drive* out) {
  const Vector3f down = self_.R.transpose() * Vector3f(0, 0, -1);
  const Vector3f at = self_.R.transpose() * (to - self_.at);
  const Vector3f v = self_.R.transpose() * (going - self_.v) - self_.turn.cross(at);
  const Vector3f q = leg_to(i, at, down);
  const Matrix3f moves = leg_at(i, q.data(), down).moves;
  Vector3f dq = (moves.transpose() * moves + 1e-3f * Matrix3f::Identity()).ldlt().solve(moves.transpose() * v);
  for (int j = 0; j < 3; j++) {
    dq[j] = clamp(dq[j], 25);
    out[3 * i + j] = {q[j], dq[j], DRAG * dq[j], 70, 2.0f};
  }
}

inline void Controller::push(const std::array<bool, 4>& on, const Vector3f& force, const Vector3f& torque, const Sense& in, Drive* out) {
  std::vector<int> legs;
  for (int i = 0; i < 4; i++) if (on[i]) legs.push_back(i);
  if (legs.empty()) return;
  const int n = int(legs.size());
  Eigen::MatrixXf A(6, 3 * n);
  const Vector3f centre = self_.R * CENTRE;
  for (int k = 0; k < n; k++) {
    A.block<3, 3>(0, 3 * k) = Matrix3f::Identity();
    A.block<3, 3>(3, 3 * k) = skew(self_.R * self_.leg[legs[k]].at - centre);
  }
  Eigen::Matrix<float, 6, 1> b, weight;
  b << force, torque;
  weight << 1, 1, 2, 40, 40, 40;
  const Eigen::MatrixXf AtW = A.transpose() * weight.asDiagonal();
  const Eigen::MatrixXf H = AtW * A;
  const Eigen::VectorXf g = AtW * b;
  Eigen::VectorXf f = (H + 1e-3f * Eigen::MatrixXf::Identity(3 * n, 3 * n)).ldlt().solve(g);
  // The nearest to it that the feet can give: they only push, and no harder across than they grip. Cutting each foot's
  // force to that by itself would leave the body turning.
  for (int tries = 0; tries <= 40; tries++) {
    if (tries) f -= (H * f - g) / (0.3f * H.trace());
    for (int k = 0; k < n; k++) {
      auto at = f.segment<3>(3 * k);
      at.z() = clamp(at.z(), ON_GROUND_N, 220);
      const float across = hypotf(at.x(), at.y()), most = GRIP * at.z();
      if (across > most) at.head<2>() *= most / across;
    }
  }
  for (int k = 0; k < n; k++) {
    const int i = legs[k];
    const Vector3f at = f.segment<3>(3 * k);
    const Vector3f tau = -self_.leg[i].moves.transpose() * (self_.R.transpose() * at);
    for (int j = 0; j < 3; j++) {
      const float dq = in.dq[3 * i + j];
      out[3 * i + j] = {in.q[3 * i + j], 0, tau[j] + DRAG * dq, 0, 0.4f};
    }
  }
}
}  // namespace legs
