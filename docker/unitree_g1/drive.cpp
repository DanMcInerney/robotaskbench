// RTB's own driving of the G1 on a run with no solver in it: what a program of an owner's sends, from lines the world
// writes to a socket. Unitree's controller lets go of a robot a second after its last command, so each line is sent
// again, 50 times a second, until the next. It is started on such runs alone.
//
// drive INTERFACE SOCKET. A line is JSON: {"base_cmd": [7], "arm_q": [14], "hands": [14]}, each as Unitree has it: the
// first two as rt/whole_body_sdk carries them (unifolm-decoupled-wbt's g1_sub.h), and the hands' angles, the left's seven
// and then the right's, for rt/dex3/{left,right}/cmd with the gains of Unitree's own grip (g1_dex3_example.cpp).
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <string>
#include <vector>

#include <nlohmann/json.hpp>
#include <unitree/idl/hg/HandCmd_.hpp>
#include <unitree/idl/ros2/String_.hpp>
#include <unitree/robot/channel/channel_publisher.hpp>

using namespace unitree::robot;
using unitree_hg::msg::dds_::HandCmd_;

int main(int argc, char** argv) {
  if (argc != 3) return fprintf(stderr, "drive INTERFACE SOCKET\n"), 2;
  const int door = socket(AF_UNIX, SOCK_STREAM, 0);
  sockaddr_un at{};
  at.sun_family = AF_UNIX;
  strncpy(at.sun_path, argv[2], sizeof at.sun_path - 1);
  if (door < 0 || bind(door, reinterpret_cast<sockaddr*>(&at), sizeof at) || listen(door, 1)) return perror(argv[2]), 1;
  ChannelFactory::Instance()->Init(0, argv[1]);
  ChannelPublisher<std_msgs::msg::dds_::String_> body("rt/whole_body_sdk");
  ChannelPublisher<HandCmd_> left("rt/dex3/left/cmd"), right("rt/dex3/right/cmd");
  body.InitChannel(), left.InitChannel(), right.InitChannel();
  const int link = accept(door, nullptr, nullptr);
  if (link < 0) return perror("accept"), 1;
  std::string held;
  nlohmann::json said;
  while (true) {
    char some[4096];
    ssize_t got;
    while ((got = recv(link, some, sizeof some, MSG_DONTWAIT)) > 0) held.append(some, got);
    if (got == 0) return 0;
    if (const auto end = held.rfind('\n'); end != std::string::npos) {
      const auto from = end ? held.rfind('\n', end - 1) : std::string::npos;
      said = nlohmann::json::parse(held.substr(from == std::string::npos ? 0 : from + 1, end - (from == std::string::npos ? 0 : from + 1)));
      held.erase(0, end + 1);
    }
    if (!said.is_null()) {
      std_msgs::msg::dds_::String_ out;
      out.data(nlohmann::json{{"base_cmd", said["base_cmd"]}, {"arm_q", said["arm_q"]}}.dump());
      body.Write(out);
      const auto hands = said["hands"].get<std::vector<float>>();
      for (int side = 0; side < 2; side++) {
        HandCmd_ cmd;
        cmd.motor_cmd().resize(7);
        for (int i = 0; i < 7; i++) {
          auto& m = cmd.motor_cmd()[i];
          m.mode(1 << 4 | i), m.q(hands.at(7 * side + i)), m.dq(0), m.tau(0), m.kp(1.5), m.kd(0.1);
        }
        (side ? right : left).Write(cmd);
      }
    }
    usleep(20'000);
  }
}
