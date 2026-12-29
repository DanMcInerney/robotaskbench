// The arm as its controller knows it: Franka's own URDF, the hand and the load it has been told of, and nothing of the
// simulated body. The rigid-body arithmetic is Pinocchio's, which libfranka brings.
#pragma once

#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include <pinocchio/algorithm/crba.hpp>
#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/jacobian.hpp>
#include <pinocchio/algorithm/kinematics.hpp>
#include <pinocchio/algorithm/rnea.hpp>
#include <pinocchio/parsers/urdf.hpp>

using Vec7 = Eigen::Matrix<double, 7, 1>;
using Vec6 = Eigen::Matrix<double, 6, 1>;
using Vec3 = Eigen::Vector3d;
using Mat3 = Eigen::Matrix3d;
using Mat7 = Eigen::Matrix<double, 7, 7>;
using Jac = Eigen::Matrix<double, 6, 7>;
using Pose = Eigen::Isometry3d;

inline Vec3 rotation_vector(const Mat3& r) { const Eigen::AngleAxisd a(r); return a.axis() * a.angle(); }

struct Load {  // a mass on the flange: the hand's, or what it carries
  double m = 0;
  Vec3 at = Vec3::Zero();
  Mat3 inertia = Mat3::Zero();
};

class Arm {
 public:
  Vec7 lower, upper, speed, torque, rotor, slow_down, slow_offset;  // Franka's limits, from its URDF

  explicit Arm(const std::string& urdf) {
    pinocchio::urdf::buildModelFromXML(urdf, model_);
    if (model_.nv != 7) throw std::runtime_error("the URDF has not seven joints");
    flange_ = model_.getFrameId("link8");
    data_ = pinocchio::Data(model_);
    bare_ = model_.inertias[7];
    for (int i = 0; i < 7; i++) {
      const size_t from = urdf.find("<joint name=\"joint" + std::to_string(i + 1) + "\""), to = urdf.find("</joint>", from);
      if (from == std::string::npos || to == std::string::npos) throw std::runtime_error("the URDF lacks a joint");
      const std::string joint = urdf.substr(from, to - from);
      auto value = [&](const char* key) {
        const size_t at = joint.find(std::string(" ") + key + "=\"");
        if (at == std::string::npos) throw std::runtime_error(std::string("the URDF gives no ") + key);
        return std::stod(joint.substr(joint.find('"', at) + 1));
      };
      lower[i] = value("lower"), upper[i] = value("upper"), speed[i] = value("velocity"), torque[i] = value("effort");
      rotor[i] = value("motor_inertia") * std::pow(value("gear_ratio"), 2);
      slow_down[i] = value("deceleration_limit"), slow_offset[i] = value("velocity_offset");
    }
  }

  void carries(const Load& hand, const Load& load) {
    pinocchio::Inertia on(hand.m, hand.at, hand.inertia);
    if (load.m > 0) on += pinocchio::Inertia(load.m, load.at, load.inertia);
    model_.inertias[7] = bare_ + model_.frames[flange_].placement.act(on);
  }

  // the fastest a joint may go toward each of its stops from q: Franka's position-based limits, as libfranka computes them
  double fastest(int i, double q, int way) const {
    const double left = way > 0 ? upper[i] - q : q - lower[i];
    return std::min(speed[i], std::max(0.0, -slow_offset[i] + std::sqrt(std::max(0.0, 2 * slow_down[i] * left))));
  }

  Pose flange(const Vec7& q) {
    pinocchio::framesForwardKinematics(model_, data_, q);
    return pose(data_.oMf[flange_]);
  }

  // the Jacobian of a point fixed on the flange (its place in the flange's frame), in the base's axes: linear, then angular
  Jac jacobian(const Vec7& q, const Vec3& point, Pose* flange = nullptr) {
    pinocchio::computeJointJacobians(model_, data_, q);
    pinocchio::updateFramePlacement(model_, data_, flange_);
    Eigen::Matrix<double, 6, Eigen::Dynamic> j = Eigen::Matrix<double, 6, Eigen::Dynamic>::Zero(6, 7);
    pinocchio::getFrameJacobian(model_, data_, flange_, pinocchio::LOCAL_WORLD_ALIGNED, j);
    const Vec3 r = data_.oMf[flange_].rotation() * point;
    for (int i = 0; i < 7; i++) j.col(i).head<3>() += j.col(i).tail<3>().cross(r);
    if (flange) *flange = pose(data_.oMf[flange_]);
    return j;
  }

  Vec7 gravity(const Vec7& q) { return pinocchio::computeGeneralizedGravity(model_, data_, q); }
  Vec7 bias(const Vec7& q, const Vec7& dq) { return pinocchio::rnea(model_, data_, q, dq, Vec7::Zero().eval()); }
  Mat7 mass(const Vec7& q) {  // the links' and the load's; the motors' rotors are `rotor`
    pinocchio::crba(model_, data_, q);
    Mat7 m = data_.M;
    m.triangularView<Eigen::StrictlyLower>() = m.transpose().triangularView<Eigen::StrictlyLower>();
    return m;
  }

  // The nearest the arm comes to itself at q, in metres, by the coarse capsules Franka publishes for this
  // (franka_arm.xacro and franka_hand.xacro, `with_sc`): the base, the shoulder and the upper arm against the wrist and hand
  double clearance(const Vec7& q) {
    pinocchio::forwardKinematics(model_, data_, q);
    struct Capsule { int joint; Vec3 a, b; double r; };
    static const double s = std::sqrt(0.5);
    // the hand's and link7's are drawn turned 45 degrees, the hand's from the flange, 0.107 m on
    static const std::vector<Capsule> near = {
        {0, {-0.09, 0, 0.06}, {-0.06, 0, 0.06}, 0.06}, {1, {0, 0, -0.333}, {0, 0, -0.05}, 0.06}, {2, {0, 0, -0.06}, {0, 0, 0.06}, 0.06},
        {3, {0, 0, -0.22}, {0, 0, -0.07}, 0.06}};
    static const std::vector<Capsule> far = {
        {6, {0, 0, -0.07}, {0, 0, 0.01}, 0.05}, {7, {0, 0, -0.06}, {0, 0, 0.08}, 0.04},
        {7, {0.055 * s, 0.055 * s, 0.082}, {0.065 * s, 0.065 * s, 0.082}, 0.03},
        {7, {-0.05 * s, -0.05 * s, 0.147}, {0.05 * s, 0.05 * s, 0.147}, 0.04},
        {7, {-0.05 * s, -0.05 * s, 0.207}, {0.05 * s, 0.05 * s, 0.207}, 0.02}};
    double least = INFINITY;
    for (const auto& one : near)
      for (const auto& two : far)
        least = std::min(least, apart(data_.oMi[one.joint].act(one.a), data_.oMi[one.joint].act(one.b), data_.oMi[two.joint].act(two.a),
                                      data_.oMi[two.joint].act(two.b)) - one.r - two.r);
    return least;
  }

  // Whether it goes into itself at q. One that was stopped there may go out again
  bool folds(const Vec7& q, const Vec7& dq) {
    const double now = clearance(q);
    return now < 0 && clearance(q + 0.01 * dq) < now - 1e-6;
  }

 private:
  static Pose pose(const pinocchio::SE3& at) {
    Pose out = Pose::Identity();
    out.linear() = at.rotation(), out.translation() = at.translation();
    return out;
  }

  static double apart(const Vec3& a, const Vec3& b, const Vec3& c, const Vec3& d) {  // two segments' distance
    const Vec3 u = b - a, v = d - c, w = a - c;
    const double uu = u.dot(u), uv = u.dot(v), vv = v.dot(v), uw = u.dot(w), vw = v.dot(w), den = uu * vv - uv * uv;
    double s = den > 1e-12 ? std::clamp((uv * vw - vv * uw) / den, 0.0, 1.0) : 0.0;
    double t = (uv * s + vw) / vv;
    if (t < 0) t = 0, s = std::clamp(-uw / uu, 0.0, 1.0);
    else if (t > 1) t = 1, s = std::clamp((uv - uw) / uu, 0.0, 1.0);
    return (w + s * u - t * v).norm();
  }

  pinocchio::Model model_;
  pinocchio::Data data_;
  pinocchio::FrameIndex flange_ = 0;
  pinocchio::Inertia bare_;
};
