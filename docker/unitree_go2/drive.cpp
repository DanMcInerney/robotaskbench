// A program of an owner's that drives the Go2 through Unitree's own SportClient, one call a line: its name and its
// numbers, "Move 0.5 0 0.2" or "StandDown". It prints what each call returned.
//
// drive INTERFACE [SOCKET]. The lines come from its input, or from the one that connects to a socket it makes: RTB's own
// driving, on a run with no solver in it. It is started on such runs alone.
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <functional>
#include <iostream>
#include <map>
#include <sstream>

#include <unitree/robot/go2/sport/sport_client.hpp>

using unitree::robot::go2::SportClient;

int main(int argc, char** argv) {
  if (argc < 2 || argc > 3) return fprintf(stderr, "drive INTERFACE [SOCKET]\n"), 2;
  FILE* lines = stdin;
  int door = -1;
  if (argc == 3) {
    sockaddr_un at{};
    at.sun_family = AF_UNIX;
    strncpy(at.sun_path, argv[2], sizeof at.sun_path - 1);
    door = socket(AF_UNIX, SOCK_STREAM, 0);
    if (door < 0 || bind(door, reinterpret_cast<sockaddr*>(&at), sizeof at) || listen(door, 1)) return perror(argv[2]), 1;
  }
  unitree::robot::ChannelFactory::Instance()->Init(0, argv[1]);
  SportClient sport;
  sport.SetTimeout(2.0f);
  sport.Init();
  bool flag = false;
  float a[3];
  const std::map<std::string, std::function<int32_t()>> calls = {
#define CALL(name, ...) {#name, [&] { return sport.name(__VA_ARGS__); }}
      CALL(Damp), CALL(BalanceStand), CALL(StopMove), CALL(StandUp), CALL(StandDown), CALL(RecoveryStand), CALL(Sit), CALL(RiseSit),
      CALL(Euler, a[0], a[1], a[2]), CALL(Move, a[0], a[1], a[2]), CALL(SpeedLevel, int(a[0])), CALL(SwitchJoystick, a[0] != 0),
      CALL(Hello), CALL(Stretch), CALL(Content), CALL(Heart), CALL(Pose, a[0] != 0), CALL(Scrape), CALL(FrontFlip), CALL(FrontJump),
      CALL(FrontPounce), CALL(Dance1), CALL(Dance2), CALL(LeftFlip), CALL(BackFlip), CALL(HandStand, a[0] != 0), CALL(FreeWalk),
      CALL(FreeBound, a[0] != 0), CALL(FreeJump, a[0] != 0), CALL(FreeAvoid, a[0] != 0), CALL(ClassicWalk, a[0] != 0),
      CALL(WalkUpright, a[0] != 0), CALL(CrossStep, a[0] != 0), CALL(AutoRecoverSet, a[0] != 0), CALL(AutoRecoverGet, flag),
      CALL(StaticWalk), CALL(TrotRun), CALL(EconomicGait), CALL(SwitchAvoidMode),
      {"wait", [&] { return usleep(useconds_t(a[0] * 1e6f)); }}};
  if (door >= 0) {
    const int link = accept(door, nullptr, nullptr);
    if (link < 0 || !(lines = fdopen(link, "r"))) return perror("accept"), 1;
  }
  char line[256];
  while (fgets(line, sizeof line, lines)) {
    std::istringstream words(line);
    std::string name;
    if (!(words >> name)) continue;
    a[0] = a[1] = a[2] = 0;
    words >> a[0] >> a[1] >> a[2];
    const auto call = calls.find(name);
    if (call == calls.end()) return fprintf(stderr, "no call %s\n", name.c_str()), 2;
    const int32_t code = call->second();
    if (name != "Move" || door < 0) std::cout << name << ": " << code << std::endl;
  }
}
