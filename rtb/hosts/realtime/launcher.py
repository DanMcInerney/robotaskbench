"""The launcher of a robot's container on the real-time host: PID 1 there, root, the
standard library only. The robot's image holds it at /opt/rtb/realtime/launcher.py beside rtdev.so.

`launcher.py ROOT`: ROOT is the volume it shares with the world. It waits for the world's listener in ROOT/control and connects.
The world then removes that address, so the channel is the one way between the launcher and the world: unnamed, sequenced
packets, each one JSON object, with descriptors by `SCM_RIGHTS`.

What the world says:
- `{"prepare": {"nodes": [...], "preload": path}}`: each bus node as a real character device, with the robot's owner, group and
  mode, so `ls` shows it, the kernel's check says who may open it, and Docker's device rule refuses its real open to anything
  the preload misses; each tty as a pty whose slave is reached by a symlink at its path; then /etc/ld.so.preload. The answer
  names each tty and hands its master.
- `{"environment": {"env": {...}, "setup": line}}`: what the units start from, with what the setup line adds to it.
- `{"unit": {...}}`, once for each, in order, then `{"start": true}`: each started as its account, in its own session, its output
  in ROOT/logs/<name>.log.

What it says: `{"exit": name, "code": n}`, as `waitpid` says it, when a unit has gone: that returns once the whole process has,
where /proc can show a process with threads as a zombie for a while before its sockets close. A negative code is a signal. A
unit that should end (`ends`, a spawner) and fails is started once more, and its first exit says `"again": true`: under load at
boot a spawner's own timeout can run out, and that timeout is the maker's, never lengthened.

When the world closes the channel, it kills every unit and exits, which ends the container.
"""

from __future__ import annotations

import ctypes
import fcntl
import grp
import json
import os
import pwd
import re
import select
import shutil
import signal
import socket
import stat
import struct
import subprocess
import termios
import sys
import time

MAX_MESSAGE = 1 << 17
WAIT_S = 300.0  # how long the launcher waits for the world: its start, imports and scene and all
SPI_MAJOR, I2C_MAJOR = 153, 89  # Linux's
_SHUTDOWN = False


def _on_term(_signum, _frame) -> None:
    global _SHUTDOWN
    _SHUTDOWN = True


def meet(root: str, wait_s: float) -> socket.socket | None:
    path = os.path.join(root, "control", "sock")
    deadline = time.monotonic() + wait_s
    while not _SHUTDOWN:
        conn = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        try:
            conn.connect(path)
            return conn
        except (FileNotFoundError, ConnectionRefusedError, NotADirectoryError):
            conn.close()
        if time.monotonic() > deadline:
            raise SystemExit(f"no world at {path} in {wait_s:g} s")
        time.sleep(0.02)
    return None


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
    """Release TIOCEXCL on the last program close, including exit and inherited fds.

    The world holds the slave open. Watch after it has connected and before any
    program starts. Linux sends one close per open file description. Watching
    the directory too interleaves distinct events so adjacent opens or closes
    on the same inode cannot be coalesced by inotify.
    """

    OPEN, CLOSE = 0x20, 0x18  # IN_OPEN, IN_CLOSE_WRITE | IN_CLOSE_NOWRITE
    EVENT = struct.Struct("iIII")
    GET_EXCLUSIVE = 0x80045440  # Linux TIOCGEXCL

    def __init__(self, path: str):
        libc = ctypes.CDLL(None, use_errno=True)
        self.count = 0
        self.slave = os.open(path, os.O_RDWR | os.O_NOCTTY)
        self.fd = libc.inotify_init1(os.O_NONBLOCK | os.O_CLOEXEC)
        try:
            for name in (os.path.dirname(os.ttyname(self.slave)), path):
                self.watch = libc.inotify_add_watch(self.fd, os.fsencode(name), self.OPEN | self.CLOSE)
                if self.watch < 0:
                    raise OSError(ctypes.get_errno(), "cannot monitor serial owners")
        except BaseException:
            self.close()
            raise

    def drain(self) -> None:
        # Only clear an observed lock after draining all prior owner transitions.
        # An exclusive tty cannot gain another owner while we check the queue.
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
    """The node's pty, and its master. The world sets its modes through the master."""
    master, slave = os.openpty()
    name = os.ttyname(slave)
    os.chown(name, 0, grp.getgrnam(node["group"]).gr_gid)
    os.chmod(name, node["file_mode"])
    os.symlink(name, node["path"])
    os.close(slave)
    return master


def prepare(what: dict, *, allow_existing: bool = False) -> tuple[dict, list[int], list[str]]:
    named, masters, created = [], [], []
    for node in what["nodes"]:
        if os.path.lexists(node["path"]):
            if not allow_existing:
                raise SystemExit(f"the device node {node['path']} exists already")
            os.unlink(node["path"])
        if node["kind"] == "Serial":
            masters.append(serial_node(node))
            named.append({"path": node["path"]})
        else:
            bus_node(node)
        created.append(node["path"])
    with open("/etc/ld.so.preload", "w", encoding="ascii") as f:
        f.write(what["preload"] + "\n")
    return {"prepared": named}, masters, created


def _kill_and_reap(running: dict[int, tuple[dict, subprocess.Popen]]) -> None:
    for pid in list(running):
        try:
            os.killpg(pid, signal.SIGKILL)  # its session's: the shells and children it started
        except (ProcessLookupError, PermissionError):
            pass
    running.clear()
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        try:
            pid, _ = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            break
        if pid == 0:
            time.sleep(0.01)


def _clean_standing(created_nodes: list[str], *, preload_path: str = "/etc/ld.so.preload",
                    scratch_dirs: tuple[str, ...] = ("/dev/shm", "/tmp", "/run/rtb-login"),
                    ephemeral_files: tuple[str, ...] = (
                        "/etc/ssh/ssh_host_ed25519_key",
                        "/etc/ssh/ssh_host_ed25519_key.pub",
                    )) -> None:
    """Reset ephemeral per-trial state inside a standing robot container between soft-reset power cycles."""
    for path in [*created_nodes, preload_path, *ephemeral_files]:
        try:
            if os.path.lexists(path):
                os.unlink(path)
        except OSError:
            pass
    for scratch in scratch_dirs:
        if not os.path.isdir(scratch):
            continue
        try:
            entries = list(os.scandir(scratch))
        except OSError:
            continue
        for entry in entries:
            try:
                if entry.is_dir(follow_symlinks=False):
                    shutil.rmtree(entry.path, ignore_errors=True)
                else:
                    os.unlink(entry.path)
            except OSError:
                pass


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
    try:
        return subprocess.Popen(unit["argv"], env={**base, **unit["env"]}, cwd=unit["cwd"], stdin=subprocess.DEVNULL, stdout=fd,
                                stderr=subprocess.STDOUT, start_new_session=True, user=who.pw_uid, group=who.pw_gid,
                                extra_groups=os.getgrouplist(unit["user"], who.pw_gid))
    finally:
        os.close(fd)


def _serve_session(conn: socket.socket, logs: str, wake_r: int, *, standing: bool) -> None:
    units: list[dict] = []
    base: dict[str, str] = {}
    running: dict[int, tuple[dict, subprocess.Popen]] = {}  # each kept, so `subprocess` never reaps one itself
    again: set[str] = set()  # the units started once more
    created_nodes: list[str] = []
    owners: dict[int, SerialOwners] = {}
    ports = []
    poller = select.poll()
    poller.register(conn, select.POLLIN)
    poller.register(wake_r, select.POLLIN)
    try:
        while not _SHUTDOWN:
            for fd, _ in poller.poll(250 if standing else None):
                if fd in owners:
                    owners[fd].drain()
                    continue
                if fd == wake_r:
                    try:
                        os.read(wake_r, 4096)
                    except BlockingIOError:
                        pass
                    continue
                data = conn.recv(MAX_MESSAGE)
                if not data:
                    return
                message = json.loads(data)
                if "prepare" in message:
                    reply, masters, created = prepare(message["prepare"], allow_existing=standing)
                    created_nodes.extend(created)
                    ports = [node["path"] for node in reply["prepared"]]
                    socket.send_fds(conn, [json.dumps(reply).encode()], masters)
                    for master in masters:
                        os.close(master)
                elif "environment" in message:
                    base = environment(message["environment"])
                elif "unit" in message:
                    units.append(message["unit"])
                elif "start" in message:
                    os.makedirs(logs, exist_ok=True)
                    for port in ports:
                        owner = SerialOwners(port)
                        owners[owner.fd] = owner
                        poller.register(owner.fd, select.POLLIN)
                    for unit in units:
                        process = start(unit, base, logs)
                        running[process.pid] = (unit, process)
                elif message.get("reset"):
                    return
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
                        conn.send(json.dumps({"exit": unit["name"], "code": code,
                                              **({"again": True} if retry else {})}).encode())
                    except OSError:
                        return
                    if retry:
                        again.add(unit["name"])
                        process = start(unit, base, logs)
                        running[process.pid] = (unit, process)
    finally:
        _kill_and_reap(running)
        for owner in owners.values():
            owner.close()
        if standing:
            _clean_standing(created_nodes)


def main(root: str, *, standing: bool = False) -> None:
    logs = os.path.join(root, "logs")
    wake_r, wake_w = os.pipe()
    os.set_blocking(wake_r, False)
    os.set_blocking(wake_w, False)
    signal.set_wakeup_fd(wake_w)
    signal.signal(signal.SIGCHLD, lambda *_: None)
    if standing:
        signal.signal(signal.SIGTERM, _on_term)
    while not _SHUTDOWN:
        conn = meet(root, WAIT_S if not standing else 86400.0)
        if conn is None:
            return
        try:
            _serve_session(conn, logs, wake_r, standing=standing)
        finally:
            conn.close()
        if not standing:
            return


if __name__ == "__main__":
    main(sys.argv[1], standing="--standing" in sys.argv[2:])
