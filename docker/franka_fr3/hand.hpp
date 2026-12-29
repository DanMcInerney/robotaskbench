// The Franka Hand behind its own port (1338), as libfranka's Gripper speaks to it: homing, move, grasp, stop, and its state.
#pragma once

#include <math.h>

#include <research_interface/gripper/types.h>

#include "bus.hpp"
#include "port.hpp"

namespace hand_port = research_interface::gripper;

class Hand {
 public:
  Hand() : port_(hand_port::kCommandPort) {}

  // One millisecond: what its client asks, its fingers' opening from the body, and the drive that answers
  Drive step(uint32_t ms, double width) {
    if (!set_) at_ = width, set_ = true;
    port_.look([&](const hand_port::CommandHeader& head, const std::vector<char>& body) { command(head, body, width); });
    switch (doing_) {
      case HOLDING: break;
      case OPENING: case CLOSING: {
        at_ += fmax(-pace_ * 1e-3, fmin(pace_ * 1e-3, goal_ - at_));
        // stopped by something: the opening itself has held for a tenth of a second. The speed won't say so: pressed at
        // the motor's limit, the fingers go on trembling
        if (fabs(width - was_) > 2e-4 || fabs(at_ - width) < 2e-3) was_ = width, still_ = 0;
        else still_++;
        const bool there = at_ == goal_ && fabs(width - goal_) < 2e-3, met = still_ > 100;
        if (homing_ && there && doing_ == CLOSING) doing_ = OPENING, goal_ = OPEN_M;  // shut, then its whole travel
        else if (grasping_ && (there || met)) {
          const bool holds = width > want_ - inner_ && width < want_ + outer_;
          doing_ = holds ? GRIPPING : HOLDING, at_ = width;
          done(holds ? hand_port::Move::Status::kSuccess : hand_port::Move::Status::kUnsuccessful);
        } else if (there || met) {
          doing_ = HOLDING;
          if (met) at_ = width;
          done(there ? hand_port::Move::Status::kSuccess : hand_port::Move::Status::kUnsuccessful);
        }
        break;
      }
      case GRIPPING: break;
    }
    const bool gripped = doing_ == GRIPPING && width > want_ - inner_ && width < want_ + outer_;
    if (ms - told_ >= 20) {  // 50 a second: RTB's choice
      told_ = ms;
      port_.tell(hand_port::GripperState{ms, width, OPEN_M, gripped, 30});
      port_.send_answers();
    }
    // one motor on both fingers, so each has half of its force; each finger has half of the opening
    if (doing_ == GRIPPING) return {0, 0, float(-2 * force_), 0, 40, float(2 * MOST_N)};
    return {float(at_ / 2), 0, 0, 4000, 60, float(2 * (grasping_ && doing_ == CLOSING ? force_ : MOVE_N))};
  }

 private:
  enum Doing { HOLDING, OPENING, CLOSING, GRIPPING };
  static constexpr double OPEN_M = 0.08, FASTEST = 0.1, MOST_N = 70, MOVE_N = 30;  // Franka's: its travel, speed and continuous force; RTB's: a move's

  void done(hand_port::Move::Status status) {
    if (pending_) port_.answer(asked_, id_, &status, sizeof status);
    pending_ = homing_ = grasping_ = false, still_ = 0;
  }
  void begin(const hand_port::CommandHeader& head, double width, double goal, double pace) {
    pending_ = true, asked_ = head.command, id_ = head.command_id;
    at_ = width, goal_ = fmax(0, fmin(OPEN_M, goal)), pace_ = fmax(1e-3, fmin(FASTEST, pace)), still_ = 0;
    doing_ = goal_ > width ? OPENING : CLOSING;
  }
  void command(const hand_port::CommandHeader& head, const std::vector<char>& body, double width) {
    using Status = hand_port::Move::Status;
    if (head.command == hand_port::Command::kConnect && body.size() == sizeof(hand_port::Connect::Request)) {
      hand_port::Connect::Request ask(0);
      memcpy(static_cast<void*>(&ask), body.data(), sizeof ask);
      const bool same = ask.version == hand_port::kVersion;
      const hand_port::Connect::Response reply(same ? hand_port::Connect::Status::kSuccess : hand_port::Connect::Status::kIncompatibleLibraryVersion);
      if (same) port_.states_to(ask.udp_port);
      pending_ = false;  // what the client before asked goes on, and its answer is not this one's
      return port_.answer(head.command, head.command_id, &reply, sizeof reply);
    }
    done(Status::kAborted);  // what was running gives way
    double values[5] = {};
    memcpy(values, body.data(), fmin(body.size(), sizeof values));
    bool finite = true;
    for (double v : values) finite = finite && isfinite(v);
    const Status fail = Status::kFail, good = Status::kSuccess;
    if (!finite) return port_.answer(head.command, head.command_id, &fail, sizeof fail);
    switch (head.command) {
      case hand_port::Command::kHoming: begin(head, width, 0, 0.05), homing_ = true, doing_ = CLOSING; break;
      case hand_port::Command::kMove: begin(head, width, values[0], values[1]); break;
      case hand_port::Command::kGrasp:  // width, how much less and more will do, speed, force
        begin(head, width, 0, values[3]);
        grasping_ = true, doing_ = CLOSING, want_ = values[0], inner_ = values[1], outer_ = values[2], force_ = fmax(0, fmin(MOST_N, values[4]));
        break;
      case hand_port::Command::kStop: doing_ = HOLDING, at_ = width; port_.answer(head.command, head.command_id, &good, sizeof good); break;
      default: port_.answer(head.command, head.command_id, &fail, sizeof fail);
    }
  }

  Port<hand_port::CommandHeader, hand_port::Command> port_;
  Doing doing_ = HOLDING;
  bool set_ = false, pending_ = false, homing_ = false, grasping_ = false;
  hand_port::Command asked_{};
  uint32_t id_ = 0, told_ = 0;
  int still_ = 0;
  double at_ = 0, was_ = 0, goal_ = 0, pace_ = 0, want_ = 0, inner_ = 0, outer_ = 0, force_ = 0;
};
