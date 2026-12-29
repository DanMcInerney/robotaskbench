"""PID 1 of a robot's container, as root, on the standard library only: `launcher.py ROOT`, the volume it shares with
the world. It connects to the world's socket in ROOT/control, which the world then removes, so no other program can
reach it. Each packet is one JSON object, with descriptors by `SCM_RIGHTS`. The world says:
- `{"prepare": {"nodes": [...], "preload": path}}`: make the device nodes and /etc/ld.so.preload. A bus node is a real
  character device, so the kernel's check says who may open it, and Docker's device rule refuses an open the preload
  misses. A tty is a pty with a symlink at its path; the answer hands over its master.
- `{"environment": {"env": {...}, "setup": line}}`: what the units start from, with what the setup line adds to it.
- `{"unit": {...}}` for each, in order, then `{"start": true}`: each runs as its account, in its own session.

It says `{"exit": name, "code": n}` when a unit has gone, by `waitpid`, which returns only once its sockets are closed.
A unit that should end (`ends`) and fails is started once more: the maker's own timeout can run out under a boot's load.
When the world closes the channel it exits, which ends every program in the container, a login's too.
"""

from __future__ import annotations

import ctypes
import fcntl
import grp
import json
import os
import pwd
import re
import secrets
import select
import signal
import socket
import stat
import struct
import subprocess
import termios
import sys
import time

MAX_MESSAGE = 1 << 17
WAIT_S = 300.0  # how long the launcher waits for the world, whose start holds its imports and its scene
SPI_MAJOR, I2C_MAJOR = 153, 89  # Linux's


def meet(root: str, wait_s: float) -> socket.socket:
    path = os.path.join(root, "control", "sock")
    deadline = time.monotonic() + wait_s
    while True:
        conn = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        try:
            conn.connect(path)
            return conn
        except (FileNotFoundError, ConnectionRefusedError, NotADirectoryError):
            conn.close()
        if time.monotonic() > deadline:
            raise SystemExit(f"no world at {path} in {wait_s:g} s")
        time.sleep(0.02)


def bus_node(node: dict) -> None:
    path, mode = node["path"], node["file_mode"]
    found = re.fullmatch(r"/dev/(?:spidev(\d+)\.(\d+)|i2c-(\d+))", path)
    if not found:
        raise SystemExit(f"a bus node's path must be /dev/spidevB.C or /dev/i2c-N: {path}")
    device = os.makedev(I2C_MAJOR, int(found[3])) if found[3] else os.makedev(SPI_MAJOR, int(found[1]) * 16 + int(found[2]))
    os.mknod(path, stat.S_IFCHR | mode, device)
    os.chown(path, 0, grp.getgrnam(node["group"]).gr_gid)
    os.chmod(path, mode)


class SerialOwners:
    """Releases TIOCEXCL on a tty at its last program's close, which the kernel never does, since the world holds the
    slave open. Made after the world has connected and before any program starts. The directory is watched too, so that
    its events come between and inotify can't merge two adjacent opens or closes."""

    OPEN, CLOSE = 0x20, 0x18  # IN_OPEN, IN_CLOSE_WRITE | IN_CLOSE_NOWRITE
    EVENT = struct.Struct("iIII")
    GET_EXCLUSIVE = 0x80045440  # Linux TIOCGEXCL

    def __init__(self, path: str):
        libc = ctypes.CDLL(None, use_errno=True)
        self.count = 0
        self.slave = os.open(path, os.O_RDWR | os.O_NOCTTY)
        # Linux gives a user 128 inotify instances, and root's are shared by every container on the machine: root's
        # launcher takes its own as a user that no one is
        me = os.geteuid()
        os.seteuid(me or secrets.randbelow(1 << 30) + (1 << 30))
        self.fd, refused = libc.inotify_init1(os.O_NONBLOCK | os.O_CLOEXEC), ctypes.get_errno()
        os.seteuid(me)
        try:
            if self.fd < 0:
                raise OSError(refused, "cannot watch the serial port")
            for name in (os.path.dirname(os.ttyname(self.slave)), path):
                self.watch = libc.inotify_add_watch(self.fd, os.fsencode(name), self.OPEN | self.CLOSE)
                if self.watch < 0:
                    raise OSError(ctypes.get_errno(), "cannot monitor serial owners")
        except BaseException:
            self.close()
            raise

    def drain(self) -> None:
        # an exclusive tty can't gain an owner meanwhile, so a lock seen before the queue is empty is safe to clear
        while True:
            locked = not self.count and any(fcntl.ioctl(self.slave, self.GET_EXCLUSIVE, bytes(4)))
            try:
                events = os.read(self.fd, 16384)
            except BlockingIOError:
                if locked:
                    fcntl.ioctl(self.slave, termios.TIOCNXCL)
                return
            offset = 0
            while offset < len(events):
                watch, mask, _, size = self.EVENT.unpack_from(events, offset)
                offset += self.EVENT.size + size
                if watch < 0 or mask & 0x8000:  # IN_Q_OVERFLOW or IN_IGNORED
                    raise RuntimeError("lost serial owner events")
                if watch == self.watch:
                    self.count += 1 if mask & self.OPEN else -1
                    if self.count < 0:
                        raise RuntimeError("unmatched serial close")

    def close(self) -> None:
        if self.fd >= 0:
            os.close(self.fd)
        os.close(self.slave)


def serial_node(node: dict) -> int:
    """The node's pty: its master, through which the world sets its modes."""
    master, slave = os.openpty()
    name = os.ttyname(slave)
    os.chown(name, 0, grp.getgrnam(node["group"]).gr_gid)
    os.chmod(name, node["file_mode"])
    os.symlink(name, node["path"])
    os.close(slave)
    return master


def prepare(what: dict) -> tuple[dict, list[int]]:
    named, masters = [], []
    for node in what["nodes"]:
        if os.path.lexists(node["path"]):
            raise SystemExit(f"the device node {node['path']} exists already")
        if node["kind"] == "Serial":
            masters.append(serial_node(node))
            named.append({"path": node["path"]})
        else:
            bus_node(node)
    with open("/etc/ld.so.preload", "w", encoding="ascii") as f:
        f.write(what["preload"] + "\n")
    return {"prepared": named}, masters


def environment(what: dict) -> dict[str, str]:
    env = dict(what["env"])
    if what["setup"]:
        out = subprocess.run(["bash", "-c", f"{what['setup']} && env -0"], env=env, capture_output=True, check=True).stdout
        env = dict(kv.split("=", 1) for kv in out.decode("utf-8", "replace").split("\0") if "=" in kv)
        for name in ("PWD", "OLDPWD", "SHLVL", "_"):
            env.pop(name, None)
    return env


def start(unit: dict, base: dict[str, str], logs: str) -> subprocess.Popen:
    who = pwd.getpwnam(unit["user"])
    fd = os.open(os.path.join(logs, f"{unit['name']}.log"), os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW, 0o600)
    # Its input stays open and silent, as a terminal's: at the end of one, Unitree's keyboard thread takes a whole CPU
    try:
        return subprocess.Popen(unit["argv"], env={**base, **unit["env"]}, cwd=unit["cwd"], stdin=subprocess.PIPE, stdout=fd,
                                stderr=subprocess.STDOUT, start_new_session=True, user=who.pw_uid, group=who.pw_gid,
                                extra_groups=os.getgrouplist(unit["user"], who.pw_gid))
    finally:
        os.close(fd)


def main(root: str) -> None:
    conn = meet(root, WAIT_S)
    logs = os.path.join(root, "logs")
    wake_r, wake_w = os.pipe()
    os.set_blocking(wake_r, False)
    os.set_blocking(wake_w, False)
    signal.set_wakeup_fd(wake_w)
    signal.signal(signal.SIGCHLD, lambda *_: None)
    units: list[dict] = []
    base: dict[str, str] = {}
    running: dict[int, tuple[dict, subprocess.Popen]] = {}  # each kept, so `subprocess` never reaps one itself
    again: set[str] = set()  # the units started once more
    owners: dict[int, SerialOwners] = {}
    ports = []
    poller = select.poll()
    poller.register(conn, select.POLLIN)
    poller.register(wake_r, select.POLLIN)
    while True:
        for fd, _ in poller.poll():
            if fd in owners:
                owners[fd].drain()
                continue
            if fd == wake_r:
                os.read(wake_r, 4096)
                continue
            data = conn.recv(MAX_MESSAGE)
            if not data:
                return
            message = json.loads(data)
            if "prepare" in message:
                reply, masters = prepare(message["prepare"])
                ports = [node["path"] for node in reply["prepared"]]
                socket.send_fds(conn, [json.dumps(reply).encode()], masters)
                for master in masters:
                    os.close(master)
            elif "environment" in message:
                base = environment(message["environment"])
            elif "unit" in message:
                units.append(message["unit"])
            elif "start" in message:
                for port in ports:
                    owner = SerialOwners(port)
                    owners[owner.fd] = owner
                    poller.register(owner.fd, select.POLLIN)
                for unit in units:
                    process = start(unit, base, logs)
                    running[process.pid] = (unit, process)
        while True:  # PID 1 reaps whoever comes to it, and says so of a unit
            try:
                pid, status = os.waitpid(-1, os.WNOHANG)
            except ChildProcessError:
                break
            if not pid:
                break
            if pid in running:
                unit, _ = running.pop(pid)
                code = os.waitstatus_to_exitcode(status)
                retry = bool(unit.get("ends")) and code != 0 and unit["name"] not in again
                try:
                    conn.send(json.dumps({"exit": unit["name"], "code": code, **({"again": True} if retry else {})}).encode())
                except OSError:  # the world closed the channel meanwhile
                    return
                if retry:
                    again.add(unit["name"])
                    process = start(unit, base, logs)
                    running[process.pid] = (unit, process)


if __name__ == "__main__":
    main(sys.argv[1])
