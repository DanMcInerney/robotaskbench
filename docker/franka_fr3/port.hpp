// One of the robot's two ports: a TCP connection for commands and, to the port its client names, UDP for states and for
// what the client sends each cycle. One client at a time, as on the robot: another's connection is closed at once.
#pragma once

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

#include <stdexcept>
#include <vector>

template <class Header, class Command>
class Port {
 public:
  explicit Port(uint16_t port) {
    const int one = 1;
    door_ = socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    udp_ = socket(AF_INET, SOCK_DGRAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    setsockopt(door_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    sockaddr_in at{};
    at.sin_family = AF_INET, at.sin_port = htons(port);
    if (door_ < 0 || udp_ < 0 || bind(door_, reinterpret_cast<sockaddr*>(&at), sizeof at) || listen(door_, 4))
      throw std::runtime_error("cannot listen on port " + std::to_string(port) + ": " + strerror(errno));
  }

  bool connected() const { return link_ >= 0; }

  // What came since the last look. `on` is given each whole command: its header and its bytes.
  template <class On>
  void look(On on) {
    const int came = next_ >= 0 ? next_ : accept4(door_, nullptr, nullptr, SOCK_NONBLOCK | SOCK_CLOEXEC);
    next_ = -1;
    if (came >= 0 && link_ >= 0) {
      if (leaving()) next_ = came;  // the one before has hung up: it goes now, and this one has the next cycle
      else close(came);
    } else if (came >= 0) {
      const int one = 1, idle = 2, every = 1, tries = 3;  // a client that vanished is noticed in about 5 s
      setsockopt(came, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
      setsockopt(came, SOL_SOCKET, SO_KEEPALIVE, &one, sizeof one);
      setsockopt(came, IPPROTO_TCP, TCP_KEEPIDLE, &idle, sizeof idle);
      setsockopt(came, IPPROTO_TCP, TCP_KEEPINTVL, &every, sizeof every);
      setsockopt(came, IPPROTO_TCP, TCP_KEEPCNT, &tries, sizeof tries);
      client_ = {};
      socklen_t size = sizeof client_;
      getpeername(came, reinterpret_cast<sockaddr*>(&client_), &size);
      link_ = came, client_.sin_port = 0, held_.clear(), answers_.clear();
    }
    if (link_ < 0) return;
    char some[4096];
    ssize_t n;
    while ((n = recv(link_, some, sizeof some, 0)) > 0) held_.insert(held_.end(), some, some + n);
    if (n == 0 || (n < 0 && errno != EAGAIN && errno != EINTR)) return drop();
    while (link_ >= 0 && held_.size() >= sizeof(Header)) {
      Header head;
      memcpy(&head, held_.data(), sizeof head);
      if (head.size < sizeof(Header) || head.size > 65536) return drop();
      if (held_.size() < head.size) break;
      const std::vector<char> body(held_.begin() + sizeof head, held_.begin() + head.size);
      held_.erase(held_.begin(), held_.begin() + head.size);
      on(head, body);
    }
  }

  // An answer, sent by `send_answers` once this cycle's state is out: a client that has it then reads no state from before it
  void answer(Command command, uint32_t id, const void* body, size_t size) {
    const Header head(command, id, uint32_t(sizeof(Header) + size));
    const auto *from = reinterpret_cast<const char*>(&head), *rest = static_cast<const char*>(body);
    answers_.insert(answers_.end(), from, from + sizeof head), answers_.insert(answers_.end(), rest, rest + size);
  }
  void send_answers() {
    for (size_t at = 0; link_ >= 0 && at < answers_.size();) {
      const ssize_t n = send(link_, answers_.data() + at, answers_.size() - at, MSG_NOSIGNAL);
      if (n > 0) at += n;
      else if (errno == EAGAIN) { pollfd room{link_, POLLOUT, 0}; if (poll(&room, 1, 20) <= 0) drop(); }
      else drop();
    }
    answers_.clear();
  }

  void states_to(uint16_t port) { client_.sin_port = htons(port); }
  template <class State> void tell(const State& state) {
    if (link_ >= 0 && client_.sin_port) sendto(udp_, &state, sizeof state, 0, reinterpret_cast<sockaddr*>(&client_), sizeof client_);
  }
  // The next datagram of the client's, of exactly this size; false when there is none
  template <class Message> bool heard(Message& out) {
    char some[2048];
    sockaddr_in from{};
    socklen_t size = sizeof from;
    ssize_t n;
    while ((n = recvfrom(udp_, some, sizeof some, 0, reinterpret_cast<sockaddr*>(&from), &size)) >= 0)
      if (n == sizeof out && link_ >= 0 && from.sin_addr.s_addr == client_.sin_addr.s_addr) return memcpy(&out, some, sizeof out), true;
    return false;
  }

 private:
  void drop() { close(link_), link_ = -1, held_.clear(); }
  bool leaving() const {
    pollfd it{link_, POLLRDHUP, 0};
    return poll(&it, 1, 0) > 0;
  }

  int door_, udp_, link_ = -1, next_ = -1;
  sockaddr_in client_{};
  std::vector<char> held_, answers_;
};
