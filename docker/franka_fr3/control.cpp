// RTB's stand-in for the control box of a Franka Research 3. Franka publishes its client, libfranka, and the messages that
// client exchanges with the robot (libfranka-common), and not the program that answers. This one answers, by Franka's
// message definitions and its documentation, so that an unmodified libfranka drives the simulated arm:
// - port 1337: commands on TCP, and on UDP a state each millisecond and the command that answers it;
// - port 1338: the hand (hand.hpp).
//
// What it does each millisecond: reads the joints from the body (bus.hpp), takes the client's newest command, checks it as
// Franka documents (docs/overview.rst: limits on position, speed, acceleration and jerk by backward differences of what
// was last commanded; 20 commands missed in a row stop the robot; up to there it goes on at a constant acceleration or
// torque), turns it into joint set-points and torques, and sends the state. A command is timed by the state it answers, so
// one that comes late, or a cycle this program itself missed, is not read as a jump.
//
// Its model of the arm is Franka's URDF with the hand it is told of (arm.hpp). It never sees the simulator's own.
//
// control BUS URDF
#include <sched.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <time.h>

#include <fstream>
#include <optional>
#include <sstream>

#include <research_interface/robot/error.h>
#include <research_interface/robot/rbk_types.h>
#include <research_interface/robot/service_types.h>

#include "arm.hpp"
#include "bus.hpp"
#include "hand.hpp"
#include "port.hpp"

using namespace research_interface::robot;

namespace {
constexpr double DT = 1e-3;
constexpr long TICK_NS = 1'000'000;
constexpr int LOST_AT_MOST = 20;  // commands missed in a row (Franka's)
// Franka's limits for its interface (its robot_specifications page). The joints' own are in the URDF.
constexpr double JOINT_ACC = 10, JOINT_JERK = 5000, TORQUE_RATE = 1000;
constexpr double LINE_SPEED = 3.0, LINE_ACC = 9.0, LINE_JERK = 4500, TURN_SPEED = 2.5, TURN_ACC = 17.0, TURN_JERK = 8500;
constexpr double ELBOW_SPEED = 2.62, ELBOW_ACC = 10, ELBOW_JERK = 5000, ELBOW_FLIP = -0.467002423653011;
constexpr double SPRING = 7000;  // N m / rad, a joint's own (the URDF's K)
// RTB's choices, where Franka documents none
constexpr double ESTIMATE_HZ = 20;                  // the filter of the external torques
constexpr double STOPPING = 10;                     // rad/s^2, as it stops
constexpr double ASYNC_ACC = 5, ASYNC_JERK = 500;   // the robot's own way to an asynchronous target
constexpr double START_TURN = 0.003, START_LINE = 0.0015;  // rad and m, how far a motion may begin from where the arm is held
constexpr double SINGULAR = 0.03;                   // the Jacobian's least singular value for a Cartesian start, and for a wrench

template <class M> M rounded(const M& x) { return x.template cast<float>().template cast<double>(); }  // as the state carries it
template <class Out, class In> void put(Out& out, const In& in) { for (int i = 0; i < int(out.size()); i++) out[i] = float(in(i)); }
template <class V> Eigen::Map<const V> as(const double* p) { return Eigen::Map<const V>(p); }

// A commanded place, `n` cycles after the last one: its speed and acceleration by backward differences. With no cycle
// missed that is Franka's rule; over a gap it is the constant acceleration that leads there.
template <class V> void by_place(V& v, V& a, const V& moved, int n) {
  a = 2 * (moved - v * (n * DT)) / (DT * DT * n * (n + 1));
  v += a * (n * DT);
}
// How many of the `most` cycles since the last command this one moved on for. After a gap a client may count the cycles it
// missed in this command or only in its next (Franka's own Cartesian example in Python does), and neither is a jump.
template <class V> int moved_for(const V& v, const V& a, const V& moved, int most) {
  int best = most;
  double least = INFINITY;
  for (int n = most; n >= 1; n--) {
    V speed = v, acceleration;
    by_place<V>(speed, acceleration, moved, n);
    if (const double jump = (acceleration - a).norm(); jump < least) least = jump, best = n;
  }
  return best;
}
// The same from a commanded speed; gives how far it went
template <class V> V by_speed(V& v, V& a, const V& to, int n) {
  a = (to - v) / (n * DT);
  const V moved = v * (n * DT) + a * (DT * DT * n * (n + 1) / 2);
  v = to;
  return moved;
}

struct Goal {  // what the arm is asked to be at: its joints, and the end effector and elbow of a Cartesian motion
  Vec7 q, v = Vec7::Zero(), a = Vec7::Zero();
  Pose x = Pose::Identity();
  Vec6 dx = Vec6::Zero(), ddx = Vec6::Zero();
  Eigen::Matrix<double, 1, 1> e = e.Zero(), de = de.Zero(), dde = dde.Zero();
};

Pose from(const std::array<double, 16>& m) { Pose p; p.matrix() = as<Eigen::Matrix4d>(m.data()); return p; }
bool rigid(const std::array<double, 16>& m) {
  const Eigen::Matrix4d t = as<Eigen::Matrix4d>(m.data());
  const Mat3 r = t.topLeftCorner<3, 3>();
  return t.allFinite() && (r.transpose() * r - Mat3::Identity()).cwiseAbs().maxCoeff() < 1e-3 && r.determinant() > 0
      && (t.row(3) - Eigen::RowVector4d(0, 0, 0, 1)).cwiseAbs().maxCoeff() < 1e-5;
}
bool finite(const RobotCommand& c, bool external) {
  auto all = [](const auto& a) { for (double v : a) if (!std::isfinite(v)) return false; return true; };
  return all(c.motion.q_c) && all(c.motion.dq_c) && all(c.motion.O_T_EE_c) && all(c.motion.O_dP_EE_c) && all(c.motion.elbow_c)
      && (!external || all(c.control.tau_J_d));
}

class Robot {
 public:
  explicit Robot(const std::string& urdf) : urdf_(urdf), arm_(urdf), port_(kCommandPort) {
    // The hand as its owner sets it in Franka's Desk: the figures Franka gives for its hand, with the camera on it
    f_t_ne_.linear() = Eigen::AngleAxisd(-M_PI_4, Vec3::UnitZ()).toRotationMatrix(), f_t_ne_.translation() = Vec3(0, 0, 0.1034);
    const double camera = 0.072, bare = 0.73;
    const Vec3 at = Eigen::AngleAxisd(-M_PI_4, Vec3::UnitZ()) * Vec3(0.085, 0, -0.02);
    hand_.m = bare + camera, hand_.at = (bare * Vec3(-0.01, 0, 0.03) + camera * at) / hand_.m;
    hand_.inertia = Vec3(0.001, 0.0025, 0.0017).asDiagonal();
    for (const auto& [m, p] : {std::pair{bare, Vec3(-0.01, 0, 0.03)}, std::pair{camera, at}}) {
      const Vec3 r = p - hand_.at;
      hand_.inertia += m * (r.squaredNorm() * Mat3::Identity() - r * r.transpose());
    }
    arm_.carries(hand_, load_);
    k_joint_ << 3000, 3000, 3000, 2500, 2500, 2000, 2000;
    k_cartesian_ << 3000, 3000, 3000, 300, 300, 300;
    for (auto* t : {&force_.low_moving, &force_.low}) t->setConstant(t == &force_.low ? 10 : 20);
    for (auto* t : {&force_.high_moving, &force_.high}) t->setConstant(t == &force_.high ? 10 : 20);
    for (auto* t : {&torque_.low_moving, &torque_.low}) t->setConstant(t == &torque_.low ? 10 : 20);
    for (auto* t : {&torque_.high_moving, &torque_.high}) t->setConstant(t == &torque_.high ? 10 : 20);
  }

  // One cycle: `ms` is its number, which its state carries
  void step(uint64_t ms, const Up& up, Down& down) {
    since_ = int(std::min<uint64_t>(ms - ms_, 100)), ms_ = ms;
    sense(up);
    port_.look([&](const CommandHeader& head, const std::vector<char>& body) { command(head, body); });
    listen();
    if (mode_ == RobotMode::kMove) move();
    else come_to_rest();
    watch();
    drive(down);
    tell(up);
    port_.send_answers();
  }

 private:
  struct Motion {
    uint32_t id = 0;
    Move::ControllerMode controller{};
    Move::MotionGeneratorMode generator{};
    bool async = false, begun = false, ending = false;
    Vec7 fastest = Vec7::Zero(), target = Vec7::Zero();
    uint64_t answered = 0;  // the state its last command answered
    int gap = 1, behind = 0, lost = 0;  // cycles from the last command to this one; those it has not moved for yet; none come
  };
  template <class V> struct Thresholds { V low_moving, high_moving, low, high; };

  bool cartesian() const {
    return motion_.generator == Move::MotionGeneratorMode::kCartesianPosition || motion_.generator == Move::MotionGeneratorMode::kCartesianVelocity;
  }
  bool external() const { return motion_.controller == Move::ControllerMode::kExternalController; }
  bool torque_only() const { return motion_.generator == Move::MotionGeneratorMode::kNone; }
  Pose f_t_ee() const { return f_t_ne_ * ne_t_ee_; }

  // ------------------------------------------------------------------ what it measures
  void sense(const Up& up) {
    for (int i = 0; i < 7; i++) q_[i] = up.q[i], dq_[i] = up.dq[i], tau_[i] = up.tau[i];
    const int since = first_ ? 1 : int(up.ms - body_ms_);  // the body's own milliseconds since the last look
    if (first_) goal_ = Goal(), goal_.q = q_, tau_was_ = tau_, slow_dq_ = dq_, at_rest();
    j_ee_ = arm_.jacobian(q_, f_t_ee().translation(), &flange_);
    bias_ = arm_.bias(q_, dq_), gravity_ = arm_.gravity(q_), mass_ = arm_.mass(q_);
    if (since > 0) {
      const double dt = since * DT, share = 1 - std::exp(-2 * M_PI * ESTIMATE_HZ * dt);
      dtau_ += share * ((tau_ - tau_was_) / dt - dtau_), tau_was_ = tau_;
      const Vec7 was = slow_dq_;
      slow_dq_ += share * (dq_ - slow_dq_);
      if (first_) residual_ = tau_ - bias_;
      residual_ += share * (tau_ - bias_ - residual_);
      tau_ext_ = residual_ - mass_ * (slow_dq_ - was) / dt;  // what the joints carry beyond the arm's own weight and motion
    }
    first_ = false, body_ms_ = up.ms;
    const Pose k = f_t_ee() * ee_t_k_;
    const Jac j = shifted(j_ee_, flange_.linear() * (k.translation() - f_t_ee().translation()));
    const Eigen::Matrix<double, 6, 6> jj = j * j.transpose();
    const bool singular = jj.selfadjointView<Eigen::Lower>().eigenvalues()[0] < SINGULAR * SINGULAR;
    wrench_ = singular ? Vec6::Zero().eval() : Vec6(jj.ldlt().solve(j * tau_ext_));  // zero near a singularity, as Franka's
    const Mat3 turn = (flange_ * k).linear().transpose();
    wrench_k_ << turn * wrench_.head<3>(), turn * wrench_.tail<3>();
  }
  static Jac shifted(Jac j, const Vec3& r) {
    for (int i = 0; i < 7; i++) j.col(i).head<3>() += j.col(i).tail<3>().cross(r);
    return j;
  }

  // ------------------------------------------------------------------ what its client asks on TCP
  template <class C> void reply(const CommandHeader& head, typename C::Status status) {
    port_.answer(head.command, head.command_id, &status, sizeof status);
  }
  template <class C, class Do> void set(const CommandHeader& head, const std::vector<char>& body, bool while_moving, Do does) {
    using Request = typename C::Request;
    if (body.size() != sizeof(Request)) return reply<C>(head, C::Status::kInvalidArgumentRejected);
    if (mode_ == RobotMode::kMove && !while_moving) return reply<C>(head, C::Status::kCommandNotPossibleRejected);
    alignas(Request) char held[sizeof(Request)];
    memcpy(held, body.data(), sizeof held);
    reply<C>(head, does(*reinterpret_cast<const Request*>(held)) ? C::Status::kSuccess : C::Status::kInvalidArgumentRejected);
  }
  static bool within(const auto& values, double least, double most) {
    for (double v : values) if (!(v >= least && v <= most)) return false;
    return true;
  }

  void command(const CommandHeader& head, const std::vector<char>& body) {
    switch (head.command) {
      case Command::kConnect: {
        if (body.size() != sizeof(Connect::Request)) return;
        Connect::Request ask(0);
        memcpy(static_cast<void*>(&ask), body.data(), sizeof ask);
        const bool same = ask.version == kVersion;
        const Connect::Response back(same ? Connect::Status::kSuccess : Connect::Status::kIncompatibleLibraryVersion);
        if (same) port_.states_to(ask.udp_port);
        return port_.answer(head.command, head.command_id, &back, sizeof back);
      }
      case Command::kGetRobotModel: {
        const std::vector<uint8_t> back = GetRobotModel::Response(GetRobotModel::Status::kSuccess, urdf_).serialize();
        return port_.answer(head.command, head.command_id, back.data(), back.size());
      }
      case Command::kMove: return begin(head, body);
      case Command::kStopMove:
        if (mode_ == RobotMode::kMove) end(Move::Status::kPreempted);
        stop_ = head;
        return;
      case Command::kAutomaticErrorRecovery:
        if (mode_ == RobotMode::kMove) return reply<AutomaticErrorRecovery>(head, AutomaticErrorRecovery::Status::kCommandNotPossibleRejected);
        errors_.fill(false), struck_joint_.setZero(), struck_.setZero();
        mode_ = RobotMode::kIdle;
        return reply<AutomaticErrorRecovery>(head, AutomaticErrorRecovery::Status::kSuccess);
      case Command::kSetCollisionBehavior:
        return set<SetCollisionBehavior>(head, body, true, [&](const auto& r) {
          if (!within(r.lower_torque_thresholds_acceleration, 0, 1e6) || !within(r.upper_torque_thresholds_acceleration, 0, 1e6)
              || !within(r.lower_torque_thresholds_nominal, 0, 1e6) || !within(r.upper_torque_thresholds_nominal, 0, 1e6)
              || !within(r.lower_force_thresholds_acceleration, 0, 1e6) || !within(r.upper_force_thresholds_acceleration, 0, 1e6)
              || !within(r.lower_force_thresholds_nominal, 0, 1e6) || !within(r.upper_force_thresholds_nominal, 0, 1e6)) return false;
          torque_ = {as<Vec7>(r.lower_torque_thresholds_acceleration.data()), as<Vec7>(r.upper_torque_thresholds_acceleration.data()),
                     as<Vec7>(r.lower_torque_thresholds_nominal.data()), as<Vec7>(r.upper_torque_thresholds_nominal.data())};
          force_ = {as<Vec6>(r.lower_force_thresholds_acceleration.data()), as<Vec6>(r.upper_force_thresholds_acceleration.data()),
                    as<Vec6>(r.lower_force_thresholds_nominal.data()), as<Vec6>(r.upper_force_thresholds_nominal.data())};
          return true;
        });
      case Command::kSetJointImpedance:
        return set<SetJointImpedance>(head, body, false, [&](const auto& r) {
          return within(r.K_theta, 0, 14250) && (k_joint_ = as<Vec7>(r.K_theta.data()), true);
        });
      case Command::kSetCartesianImpedance:
        return set<SetCartesianImpedance>(head, body, false, [&](const auto& r) {
          for (int i = 0; i < 6; i++) if (!(r.K_x[i] >= (i < 3 ? 10 : 1) && r.K_x[i] <= (i < 3 ? 3000 : 300))) return false;
          return k_cartesian_ = as<Vec6>(r.K_x.data()), true;
        });
      case Command::kSetGuidingMode:  // for a hand on the arm, which is not here: taken, and nothing comes of it
        return set<SetGuidingMode>(head, body, false, [](const auto&) { return true; });
      case Command::kSetEEToK:
        return set<SetEEToK>(head, body, false, [&](const auto& r) { return rigid(r.EE_T_K) && (ee_t_k_ = from(r.EE_T_K), true); });
      case Command::kSetNEToEE:
        return set<SetNEToEE>(head, body, false, [&](const auto& r) { return rigid(r.NE_T_EE) && (ne_t_ee_ = from(r.NE_T_EE), at_rest(), true); });
      case Command::kSetLoad:
        return set<SetLoad>(head, body, false, [&](const auto& r) {
          if (!(r.m_load >= 0 && r.m_load <= 20) || !within(r.F_x_Cload, -1, 1) || !within(r.I_load, -10, 10)) return false;
          load_.m = r.m_load, load_.at = as<Vec3>(r.F_x_Cload.data()), load_.inertia = as<Mat3>(r.I_load.data());
          return arm_.carries(hand_, load_), true;
        });
    }
  }

  // ------------------------------------------------------------------ a motion, from its Move to its end
  void begin(const CommandHeader& head, const std::vector<char>& body) {
    using Status = Move::Status;
    if (body.size() != sizeof(Move::Request)) return reply<Move>(head, Status::kInvalidArgumentRejected);
    alignas(Move::Request) char held[sizeof(Move::Request)];
    memcpy(held, body.data(), sizeof held);
    const auto& ask = *reinterpret_cast<const Move::Request*>(held);
    if (mode_ != RobotMode::kIdle || waiting_) return reply<Move>(head, Status::kCommandNotPossibleRejected);
    if (goal_.v.any()) { waiting_ = {head, body}; return; }  // begun once the last movement is over
    Motion next;
    next.id = head.command_id, next.controller = ask.controller_mode, next.generator = ask.motion_generator_mode, next.async = ask.use_async_motion_generator;
    const bool known = uint32_t(next.controller) <= 2 && uint32_t(next.generator) <= 4
        && (next.generator != Move::MotionGeneratorMode::kNone || next.controller == Move::ControllerMode::kExternalController);
    if (!known) return reply<Move>(head, Status::kInvalidArgumentRejected);
    if (next.async) {
      if (next.generator != Move::MotionGeneratorMode::kJointPosition || next.controller == Move::ControllerMode::kExternalController
          || !within(ask.maximum_velocity, 1e-9, 1e6)) return reply<Move>(head, Status::kInvalidArgumentRejected);
      next.fastest = as<Vec7>(ask.maximum_velocity.data()).cwiseMin(arm_.speed), next.target = goal_.q;
    }
    motion_ = next;
    at_rest();
    if (cartesian()) {
      const Jac j = arm_.jacobian(goal_.q, f_t_ee().translation());
      if (Eigen::JacobiSVD<Eigen::MatrixXd>(j).singularValues()[5] < SINGULAR) return reply<Move>(head, Status::kStartAtSingularPoseRejected);
    }
    base_ = goal_, tau_d_.setZero(), heard_.fill(true);
    errors_.fill(false), reasons_.fill(false), struck_joint_.setZero(), struck_.setZero();
    mode_ = RobotMode::kMove;
    reply<Move>(head, Status::kMotionStarted);
  }

  void end(Move::Status status) {
    if (torque_only() || external() || motion_.controller == Move::ControllerMode::kCartesianImpedance) goal_.q = q_, goal_.v = dq_;
    mode_ = RobotMode::kIdle;
    at_rest();
    port_.answer(Command::kMove, motion_.id, &status, sizeof status);
  }

  // A reflex: what moved the arm is over, and it stops where it is. Every rule that a command broke is named, as Franka does.
  void fault(const std::vector<Error>& all, bool yields = false) {
    if (mode_ == RobotMode::kReflex) return;
    const bool moving = mode_ == RobotMode::kMove;
    for (const Error why : all) {
      fprintf(stderr, "control: %s at %llu ms\n", getErrorName(why), static_cast<unsigned long long>(ms_));
      errors_[size_t(why)] = reasons_[size_t(why)] = true;
    }
    if (yields || (moving && (external() || motion_.controller == Move::ControllerMode::kCartesianImpedance))) goal_.q = q_, goal_.v = dq_;
    if (yields) goal_.v.setZero();  // against something: a stop with a run-out would press on it harder
    mode_ = RobotMode::kReflex;
    at_rest();
    const auto status = Move::Status::kReflexAborted;
    if (moving) port_.answer(Command::kMove, motion_.id, &status, sizeof status);
  }

  void at_rest() {  // the end effector and elbow where the joints' set-point has them
    goal_.x = arm_.flange(goal_.q) * f_t_ee();
    goal_.dx.setZero(), goal_.ddx.setZero(), goal_.de.setZero(), goal_.dde.setZero();
    goal_.e[0] = goal_.q[2];
  }

  void stop_smoothly() {
    for (int i = 0; i < 7; i++) {
      const double less = std::clamp(-goal_.v[i], -STOPPING * DT, STOPPING * DT);
      goal_.a[i] = less / DT, goal_.v[i] += less;
      goal_.q[i] = std::clamp(goal_.q[i] + goal_.v[i] * DT, arm_.lower[i], arm_.upper[i]);
    }
    if (goal_.a.any()) at_rest();
  }

  void come_to_rest() {  // and then what waited for it
    stop_smoothly();
    if (goal_.v.any()) return;
    if (stop_) reply<StopMove>(*stop_, StopMove::Status::kSuccess), stop_.reset();
    if (const auto next = waiting_) waiting_.reset(), begin(next->first, next->second);
  }

  void listen() {  // the newest command that has come
    RobotCommand some;
    fresh_.reset();
    while (port_.heard(some)) if (!fresh_ || some.message_id >= fresh_->message_id) fresh_ = some;
    // an asynchronous client may set target after target and read no state between: they all answer the same one
    if (fresh_ && (fresh_->message_id > ms_ || (motion_.begun && fresh_->message_id + motion_.async <= motion_.answered))) fresh_.reset();
  }

  void move() {
    if (fresh_ && !finite(*fresh_, external())) return end(Move::Status::kInputErrorAborted);
    if (motion_.async) return go_to_target();
    std::rotate(heard_.begin(), heard_.begin() + 1, heard_.end());
    heard_.back() = fresh_.has_value() || !motion_.begun;
    if (!fresh_) {
      if (!motion_.begun) { if (!port_.connected()) end(Move::Status::kAborted); return; }
      if (++motion_.lost >= LOST_AT_MOST) return fault({Error::kCommunicationConstraintsViolation});
      return carry_on(since_);
    }
    const int before = motion_.gap;
    motion_.gap = motion_.begun ? int(std::min<uint64_t>(fresh_->message_id - motion_.answered, 100)) : 1;
    motion_.answered = fresh_->message_id, motion_.lost = 0;
    const bool first = !motion_.begun;
    motion_.begun = true;
    if (!torque_only() && !follow(*fresh_, first, motion_.gap == 1 && before == 1, motion_.gap + before)) return;
    if (!fresh_->motion.motion_generation_finished) carry_on(int(std::min<uint64_t>(ms_ - 1 - motion_.answered, 100)));  // one that came late: on to now
    if (external()) {
      const Vec7 asked = as<Vec7>(fresh_->control.tau_J_d.data());
      if (((asked - tau_d_).cwiseAbs().array() > TORQUE_RATE * DT * motion_.gap + 1e-6).any()) return fault({Error::kControllerTorqueDiscontinuity});
      if (((asked + gravity_).cwiseAbs().array() > arm_.torque.array()).any()) return fault({Error::kTauJRangeViolation});
      tau_d_ = rounded(asked);
    }
    if (fresh_->motion.motion_generation_finished || fresh_->control.torque_command_finished) {
      // it is over, and so must its movement be: what is left of it stops in one cycle
      if (!torque_only() && (goal_.v.cwiseAbs().array() > JOINT_ACC * DT).any())
        return fault({cartesian() ? Error::kCartesianMotionGeneratorJointVelocityDiscontinuity : Error::kJointMotionGeneratorVelocityDiscontinuity});
      goal_.v.setZero(), goal_.a.setZero();
      end(Move::Status::kSuccess);
    }
  }

  // Limits on a set-point: its speed, then its acceleration, then its jerk. Around a gap they allow for it: the acceleration
  // over it is an average, which the true one has left by the gap's own length.
  struct Allowed { double acceleration, change; };
  static Allowed allowed(double acceleration, double jerk, bool even, int cycles) {
    return {acceleration * (even ? 1 : 1.2), jerk * DT * (even ? 1 : 1.2 * cycles)};
  }

  bool follow(const RobotCommand& c, bool first, bool even, int cycles) {
    using Mode = Move::MotionGeneratorMode;
    Goal next = base_;
    int gap = motion_.gap;
    auto takes = [&](const auto& v, const auto& a, const auto& moved) {
      const int most = gap + motion_.behind;
      gap = first ? 1 : moved_for(v, a, moved, most), motion_.behind = motion_.gap > 1 ? most - gap : 0;
    };
    if (!cartesian()) {
      const Vec7 a = next.a;
      if (motion_.generator == Mode::kJointPosition) {
        const Vec7 to = as<Vec7>(c.motion.q_c.data());
        if (first && ((to - next.q).cwiseAbs().array() > START_TURN).any()) return fault({Error::kJointPositionMotionGeneratorStartPoseInvalid}), false;
        const Vec7 moved = to - next.q;
        takes(next.v, next.a, moved);
        if (!first) by_place<Vec7>(next.v, next.a, moved, gap);  // a client begins from the angles it measured
        next.q = to;
      } else next.q += by_speed<Vec7>(next.v, next.a, as<Vec7>(c.motion.dq_c.data()), gap);
      if (!joints_allow(next, a, even, cycles, Error::kJointMotionGeneratorPositionLimitsViolation, Error::kJointMotionGeneratorVelocityLimitsViolation,
                        Error::kJointMotionGeneratorVelocityDiscontinuity, Error::kJointMotionGeneratorAccelerationDiscontinuity)) return false;
      next.q = rounded(next.q), next.v = rounded(next.v), next.a = rounded(next.a);
      base_ = goal_ = next, at_rest();
      return true;
    }
    const Vec6 ddx = next.ddx;
    if (motion_.generator == Mode::kCartesianPosition) {
      if (!rigid(c.motion.O_T_EE_c)) return fault({Error::kCartesianPositionMotionGeneratorInvalidFrame}), false;
      const Pose to = from(c.motion.O_T_EE_c);
      Vec6 moved;
      moved << to.translation() - next.x.translation(), rotation_vector(to.linear() * next.x.linear().transpose());
      if (first && (moved.head<3>().norm() > START_LINE || moved.tail<3>().norm() > START_TURN))
        return fault({Error::kCartesianPositionMotionGeneratorStartPoseInvalid}), false;
      takes(next.dx, next.ddx, moved);
      if (!first) by_place<Vec6>(next.dx, next.ddx, moved, gap);
      next.x.matrix() = rounded(to.matrix());
    } else next.x = turned(next.x, by_speed<Vec6>(next.dx, next.ddx, as<Vec6>(c.motion.O_dP_EE_c.data()), gap));
    const Allowed line = allowed(LINE_ACC, LINE_JERK, even, cycles), turn = allowed(TURN_ACC, TURN_JERK, even, cycles);
    std::vector<Error> broken;
    auto breaks = [&](const Vec6& x, double straight, double around, Error rule) {
      if (x.head<3>().norm() > straight || x.tail<3>().norm() > around) broken.push_back(rule);
    };
    breaks(next.dx, LINE_SPEED, TURN_SPEED, Error::kCartesianMotionGeneratorVelocityLimitsViolation);
    breaks(next.ddx, line.acceleration, turn.acceleration, Error::kCartesianMotionGeneratorVelocityDiscontinuity);
    breaks(next.ddx - ddx, line.change, turn.change, Error::kCartesianMotionGeneratorAccelerationDiscontinuity);
    if (!broken.empty()) return fault(broken), false;
    if (c.motion.valid_elbow) {
      Eigen::Matrix<double, 1, 1> to;
      to[0] = c.motion.elbow_c[0];
      const auto dde = next.dde;
      if (first && std::abs(to[0] - next.e[0]) > START_TURN) return fault({Error::kCartesianMotionGeneratorStartElbowInvalid}), false;
      if (!first) by_place<Eigen::Matrix<double, 1, 1>>(next.de, next.dde, to - next.e, gap);
      const Allowed elbow = allowed(ELBOW_ACC, ELBOW_JERK, even, cycles);
      if (c.motion.elbow_c[1] != (goal_.q[3] > ELBOW_FLIP ? 1 : -1)) return fault({Error::kCartesianMotionGeneratorElbowSignInconsistent}), false;
      if (std::abs(next.de[0]) > ELBOW_SPEED || std::abs(next.dde[0]) > elbow.acceleration || std::abs((next.dde - dde)[0]) > elbow.change)
        return fault({Error::kCartesianMotionGeneratorElbowLimitViolation}), false;
      next.e = rounded(to);
    }
    next.dx = rounded(next.dx), next.ddx = rounded(next.ddx);
    Vec7 q = goal_.q;
    if (!reach(q, next.x, c.motion.valid_elbow ? std::optional<double>(next.e[0]) : std::nullopt))
      return fault({Error::kCartesianMotionGeneratorJointVelocityLimitsViolation}), false;
    const Vec7 a = next.a;
    if (!first || motion_.generator == Mode::kCartesianVelocity) by_place<Vec7>(next.v, next.a, q - next.q, gap);
    next.q = q;
    if (!c.motion.valid_elbow) next.e[0] = q[2], next.de[0] = next.v[2], next.dde[0] = next.a[2];
    if (!joints_allow(next, a, even, cycles, Error::kCartesianMotionGeneratorJointPositionLimitsViolation, Error::kCartesianMotionGeneratorJointVelocityLimitsViolation,
                      Error::kCartesianMotionGeneratorJointVelocityDiscontinuity, Error::kCartesianMotionGeneratorJointAccelerationDiscontinuity)) return false;
    base_ = goal_ = next;
    return true;
  }

  bool joints_allow(const Goal& next, const Vec7& a, bool even, int cycles, Error place, Error speed, Error acceleration, Error jerk) {
    const Allowed joint = allowed(JOINT_ACC, JOINT_JERK, even, cycles);
    Vec7 fastest;
    for (int i = 0; i < 7; i++) fastest[i] = arm_.fastest(i, next.q[i], next.v[i] > 0 ? 1 : -1) + 1e-3;
    std::vector<Error> broken;
    if ((next.q.array() < arm_.lower.array()).any() || (next.q.array() > arm_.upper.array()).any()) broken.push_back(place);
    if ((next.v.cwiseAbs().array() > fastest.array()).any()) broken.push_back(speed);
    if ((next.a.cwiseAbs().array() > joint.acceleration).any()) broken.push_back(acceleration);
    if (((next.a - a).cwiseAbs().array() > joint.change).any()) broken.push_back(jerk);
    if (!broken.empty()) return fault(broken), false;
    if (ms_ % 5 == 0 && arm_.folds(next.q, next.v)) return fault({Error::kSelfcollisionAvoidanceViolation}), false;
    return true;
  }

  static Pose turned(const Pose& at, const Vec6& by) {
    Pose out = at;
    const double angle = by.tail<3>().norm();
    out.translation() += by.head<3>();
    if (angle > 0) out.linear() = Eigen::Quaterniond(Eigen::AngleAxisd(angle, by.tail<3>() / angle) * at.linear()).normalized().toRotationMatrix();
    return out;
  }

  // The joints that put the end effector at `x`, the nearest to `q`: with the elbow's angle where it is commanded, and
  // else with the least movement
  bool reach(Vec7& q, const Pose& x, std::optional<double> elbow) {
    for (int turn = 0; turn < 10; turn++) {
      Pose flange;
      const Jac j = arm_.jacobian(q, f_t_ee().translation(), &flange);
      const Pose now = flange * f_t_ee();
      Vec6 off;
      off << x.translation() - now.translation(), rotation_vector(x.linear() * now.linear().transpose());
      const double bend = elbow ? *elbow - q[2] : 0;
      if (off.norm() < 1e-9 && std::abs(bend) < 1e-9) return true;
      if (elbow) {
        Mat7 all;
        all << j, Eigen::Matrix<double, 1, 7>::Unit(2);
        Vec7 want;
        want << off, bend;
        q += all.partialPivLu().solve(want);
      } else q += j.transpose() * (j * j.transpose()).ldlt().solve(off);
      if (!q.allFinite()) return false;
    }
    return false;
  }

  void carry_on(int cycles) {  // with commands missing: at a constant acceleration, or the last torque (Franka's)
    if (torque_only()) return;
    while (cycles-- > 0) carry_on();
  }
  void carry_on() {
    if (!cartesian()) {
      goal_.v += goal_.a * DT;
      for (int i = 0; i < 7; i++) goal_.v[i] = std::clamp(goal_.v[i], -arm_.fastest(i, goal_.q[i], -1), arm_.fastest(i, goal_.q[i], 1));
      goal_.q += goal_.v * DT;
      goal_.q = goal_.q.cwiseMax(arm_.lower).cwiseMin(arm_.upper);
      return at_joints();
    }
    Goal next = goal_;
    next.dx += next.ddx * DT, next.x = turned(next.x, next.dx * DT);
    next.de += next.dde * DT, next.e += next.de * DT;
    if (!reach(next.q, next.x, next.e[0]) || (next.q.array() < arm_.lower.array()).any() || (next.q.array() > arm_.upper.array()).any()) return;
    next.v = (next.q - goal_.q) / DT;
    goal_ = next;
  }
  void at_joints() { const Goal was = goal_; at_rest(); goal_.v = was.v, goal_.a = was.a; }

  void go_to_target() {  // the asynchronous interface: targets come when they come, and the robot makes its own way
    if (fresh_) {
      motion_.answered = fresh_->message_id, motion_.begun = true;
      const Vec7 to = as<Vec7>(fresh_->motion.q_c.data());
      if (fresh_->motion.motion_generation_finished) motion_.ending = true;  // its angles are no target
      else if ((to.array() < arm_.lower.array()).any() || (to.array() > arm_.upper.array()).any())
        return fault({Error::kJointMotionGeneratorPositionLimitsViolation});
      else motion_.target = to;
    }
    if (!port_.connected()) motion_.ending = true;
    if (motion_.ending) {
      stop_smoothly();
      if (!goal_.v.any()) end(Move::Status::kSuccess);
      return;
    }
    // straight there, every joint arriving together: the one that needs longest at its own best speed sets the pace
    const Vec7 left = motion_.target - goal_.q;
    double takes = 1 / 25.0;
    for (int i = 0; i < 7; i++) {
      const double most = std::min(motion_.fastest[i], arm_.fastest(i, goal_.q[i], left[i] > 0 ? 1 : -1));
      takes = std::max(takes, std::abs(left[i]) / std::max(1e-6, std::min(most, std::sqrt(2 * 0.8 * ASYNC_ACC * std::abs(left[i])))));
    }
    const auto capped = [](const Vec7& x, double most) { return Vec7(x * std::min(1.0, most / std::max(1e-12, x.cwiseAbs().maxCoeff()))); };
    goal_.a += capped(capped((left / takes - goal_.v) / DT, ASYNC_ACC) - goal_.a, ASYNC_JERK * DT);
    goal_.v += goal_.a * DT, goal_.q = (goal_.q + goal_.v * DT).cwiseMax(arm_.lower).cwiseMin(arm_.upper);
    at_joints();
    if (ms_ % 5 == 0 && arm_.folds(goal_.q, goal_.v)) fault({Error::kSelfcollisionAvoidanceViolation});
  }

  // ------------------------------------------------------------------ what stops it
  void watch() {
    if (mode_ == RobotMode::kReflex) return;
    const bool moving = goal_.a.cwiseAbs().maxCoeff() > 0.05 || goal_.ddx.cwiseAbs().maxCoeff() > 0.02;
    const Vec7 joint = tau_ext_.cwiseAbs();
    const Vec6 hand = wrench_k_.cwiseAbs();
    const Vec7& high_joint = moving ? torque_.high_moving : torque_.high;
    const Vec6& high = moving ? force_.high_moving : force_.high;
    touched_joint_ = (joint.array() > (moving ? torque_.low_moving : torque_.low).array()).cast<double>();
    touched_ = (hand.array() > (moving ? force_.low_moving : force_.low).array()).cast<double>();
    struck_joint_ = struck_joint_.cwiseMax((joint.array() > high_joint.array()).cast<double>().matrix());
    struck_ = struck_.cwiseMax((hand.array() > high.array()).cast<double>().matrix());
    if (struck_joint_.any()) return fault({Error::kJointReflex}, true);
    if (struck_.any()) return fault({Error::kCartesianReflex}, true);
    if (mode_ != RobotMode::kMove) return;
    for (int i = 0; i < 7; i++) {
      if (std::abs(dq_[i]) > arm_.speed[i] * 1.05) return fault({Error::kJointVelocityViolation});
      if (torque_only() && ((q_[i] < arm_.lower[i] + 0.01 && dq_[i] < 0) || (q_[i] > arm_.upper[i] - 0.01 && dq_[i] > 0)))
        return fault({Error::kJointPositionLimitsViolation});
    }
    if ((j_ee_ * dq_).head<3>().norm() > LINE_SPEED * 1.05) return fault({Error::kCartesianVelocityViolation});
    if (torque_only() && ms_ % 5 == 0 && dq_.cwiseAbs().maxCoeff() > 0.05 && arm_.folds(q_, dq_)) fault({Error::kSelfcollisionAvoidanceViolation});
  }

  // ------------------------------------------------------------------ what its motors do
  void drive(Down& down) {
    const bool moving = mode_ == RobotMode::kMove;
    Vec7 q = goal_.q, dq = goal_.v, tau, kp = k_joint_, kd;
    for (int i = 0; i < 7; i++) kd[i] = 2 * std::sqrt(kp[i] * (mass_(i, i) + arm_.rotor[i])) + 1;
    const Vec7 ahead = mass_ * goal_.a + arm_.rotor.cwiseProduct(goal_.a);
    if (moving && external()) {
      kp.setZero(), kd.setZero(), tau = tau_d_ + gravity_;
    } else if (moving && motion_.controller == Move::ControllerMode::kCartesianImpedance) {
      const Pose now = flange_ * f_t_ee();
      Vec6 off;
      off << goal_.x.translation() - now.translation(), rotation_vector(goal_.x.linear() * now.linear().transpose());
      const Mat7 whole = mass_ + Mat7(arm_.rotor.asDiagonal());
      const auto light = whole.ldlt();
      const Eigen::Matrix<double, 6, 6> felt = (j_ee_ * light.solve(j_ee_.transpose()) + 1e-4 * Eigen::Matrix<double, 6, 6>::Identity()).inverse();
      Vec6 damp;
      for (int i = 0; i < 6; i++) damp[i] = 1.6 * std::sqrt(k_cartesian_[i] * felt(i, i));
      const Vec6 pull = k_cartesian_.cwiseProduct(off) + damp.cwiseProduct(j_ee_ * (goal_.v - dq_));
      const Mat7 aside = Mat7::Identity() - j_ee_.transpose() * felt * j_ee_ * light.solve(Mat7::Identity());  // what moves no hand
      tau = bias_ + ahead + j_ee_.transpose() * pull + aside * (20 * (goal_.q - q_) - 10 * dq_);
      kp.setZero(), kd.setZero();
    } else tau = bias_ + ahead;
    for (int i = 0; i < 7; i++) {
      down.drive[i] = {float(q[i]), float(dq[i]), float(tau[i]), float(kp[i]), float(kd[i]), float(arm_.torque[i])};
      asked_[i] = tau[i] + kp[i] * (q[i] - q_[i]) + kd[i] * (dq[i] - dq_[i]) - gravity_[i];
    }
  }

  // ------------------------------------------------------------------ its state
  void tell(const Up& up) {
    RobotState s{};
    const Pose ee = flange_ * f_t_ee(), free = torque_only() && mode_ == RobotMode::kMove ? ee : goal_.x;
    s.message_id = ms_;
    put(s.O_T_EE, ee.matrix().reshaped()), put(s.O_T_EE_d, free.matrix().reshaped()), put(s.O_T_EE_c, goal_.x.matrix().reshaped());
    put(s.F_T_EE, f_t_ee().matrix().reshaped()), put(s.EE_T_K, ee_t_k_.matrix().reshaped());
    put(s.F_T_NE, f_t_ne_.matrix().reshaped()), put(s.NE_T_EE, ne_t_ee_.matrix().reshaped());
    s.m_ee = float(hand_.m), s.m_load = float(load_.m);
    put(s.F_x_Cee, hand_.at), put(s.I_ee, hand_.inertia.reshaped()), put(s.F_x_Cload, load_.at), put(s.I_load, load_.inertia.reshaped());
    auto flip = [](double q4) { return q4 > ELBOW_FLIP ? 1.f : q4 < ELBOW_FLIP ? -1.f : 0.f; };
    s.elbow = std::array<float, 2>{float(q_[2]), flip(q_[3])}, s.elbow_d = std::array<float, 2>{float(goal_.e[0]), flip(goal_.q[3])};
    s.elbow_c = s.elbow_d, s.delbow_c = std::array<float, 2>{float(goal_.de[0]), 0}, s.ddelbow_c = std::array<float, 2>{float(goal_.dde[0]), 0};
    put(s.tau_J, tau_), put(s.tau_J_d, mode_ == RobotMode::kMove && external() ? tau_d_ : asked_), put(s.dtau_J, dtau_);
    put(s.q, q_), put(s.dq, dq_);
    const bool loose = torque_only() && mode_ == RobotMode::kMove;  // no joint set-point under torques alone
    put(s.q_d, loose ? q_ : goal_.q), put(s.dq_d, loose ? dq_ : goal_.v), put(s.ddq_d, loose ? Vec7::Zero().eval() : goal_.a);
    put(s.joint_contact, touched_joint_), put(s.cartesian_contact, touched_), put(s.joint_collision, struck_joint_), put(s.cartesian_collision, struck_);
    put(s.tau_ext_hat_filtered, tau_ext_), put(s.O_F_ext_hat_K, wrench_), put(s.K_F_ext_hat_K, wrench_k_);
    put(s.O_dP_EE_d, goal_.dx), put(s.O_dP_EE_c, goal_.dx), put(s.O_ddP_EE_c, goal_.ddx);
    s.O_ddP_O = std::array<float, 3>{0, 0, -9.81f};
    put(s.theta, q_ + tau_ / SPRING), put(s.dtheta, dq_ + dtau_ / SPRING);
    for (int i = 0; i < 6; i++) for (int k = 0; k < 3; k++) s.accelerometer_top[i][k] = up.acc[i][k], s.accelerometer_bottom[i][k] = up.acc[6 + i][k];
    const bool moving = mode_ == RobotMode::kMove;
    s.motion_generator_mode = moving ? MotionGeneratorMode(uint8_t(motion_.generator) + 1) : MotionGeneratorMode::kIdle;
    s.controller_mode = moving ? ControllerMode(uint8_t(motion_.controller)) : ControllerMode::kOther;
    s.errors = errors_, s.reflex_reason = reasons_, s.robot_mode = mode_;
    s.control_command_success_rate = moving ? float(std::count(heard_.begin(), heard_.end(), true)) / float(heard_.size()) : 0;
    port_.tell(s);
  }

  const std::string urdf_;
  Arm arm_;
  Port<CommandHeader, Command> port_;
  RobotMode mode_ = RobotMode::kIdle;
  Motion motion_;
  Goal goal_, base_;  // the set-point now, and as the last command left it
  std::optional<RobotCommand> fresh_;
  std::optional<CommandHeader> stop_;                                      // a stop to answer once it has stopped,
  std::optional<std::pair<CommandHeader, std::vector<char>>> waiting_;     // and a motion that waits for that
  std::array<bool, 100> heard_{};
  std::array<bool, 41> errors_{}, reasons_{};
  uint64_t ms_ = 0;
  int since_ = 1;  // its own cycles since the last, more than one where it was late itself
  // what it has been told
  Pose f_t_ne_ = Pose::Identity(), ne_t_ee_ = Pose::Identity(), ee_t_k_ = Pose::Identity();
  Load hand_, load_;
  Vec7 k_joint_;
  Vec6 k_cartesian_;
  Thresholds<Vec7> torque_;
  Thresholds<Vec6> force_;
  // what it measures, and makes of it
  bool first_ = true;
  uint32_t body_ms_ = 0;
  Vec7 q_, dq_, tau_, bias_, gravity_, tau_d_ = Vec7::Zero(), asked_ = Vec7::Zero(), tau_was_, dtau_ = Vec7::Zero(), slow_dq_, residual_, tau_ext_ = Vec7::Zero();
  Mat7 mass_;
  Jac j_ee_;
  Pose flange_;
  Vec6 wrench_ = Vec6::Zero(), wrench_k_ = Vec6::Zero(), touched_ = Vec6::Zero(), struck_ = Vec6::Zero();
  Vec7 touched_joint_ = Vec7::Zero(), struck_joint_ = Vec7::Zero();
};

long now_ns() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1'000'000'000L + t.tv_nsec; }

std::string served(const char* path) {  // Franka's URDF as the robot itself serves it: its links and joints with no prefix
  std::ifstream file(path);
  std::stringstream all;
  all << file.rdbuf();
  std::string text = all.str();
  if (text.empty()) throw std::runtime_error(std::string("cannot read ") + path);
  const std::string prefix = "fr3v2_1_";
  for (size_t at; (at = text.find(prefix)) != std::string::npos;) text.erase(at, prefix.size());
  return text;
}
}  // namespace

int main(int argc, char** argv) try {
  if (argc != 3) return fprintf(stderr, "control BUS URDF\n"), 2;
  sched_param at{};
  at.sched_priority = 10;
  if (sched_setscheduler(0, SCHED_FIFO, &at)) fprintf(stderr, "control: no real-time priority: %s\n", strerror(errno));
  mlockall(MCL_CURRENT);
  Bus bus(argv[1]);
  Robot robot(served(argv[2]));
  Hand hand;
  Down down{MAGIC, 0, {}};
  long next = now_ns();
  for (uint64_t ms = 1;; ms++) {
    const Up up = bus.swap(down);
    if (up.magic == MAGIC) {
      robot.step(ms, up, down);
      down.drive[ARM] = hand.step(uint32_t(ms), 2 * double(up.q[ARM]));
      down.count++;
      bus.swap(down);
    }
    next += TICK_NS;
    if (const long late = now_ns() - next; late > TICK_NS) ms += uint64_t(late / TICK_NS), next += late / TICK_NS * TICK_NS;  // time went on without it
    const timespec until{next / 1'000'000'000, next % 1'000'000'000};
    clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &until, nullptr);
  }
} catch (const std::exception& e) {
  return fprintf(stderr, "control: %s\n", e.what()), 1;
}
