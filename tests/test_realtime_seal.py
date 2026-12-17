"""The seal's real-time path, on a stand-in kit
(tests/fixtures/realtime_standin.py), so that neither the Pupper's kit nor the Microduck's is needed.

- The agent reaches the robot's own program at `ROBOT_HOST`, through the device layer to the world's chip, and the task
  channel on its socket. The world has no address. The agent's only mount is its own volume, which holds the channel's
  socket alone (no device volume), and it gets the robot's login's key.
- On the episode's network, in a trial with no way out (`internet: false`), the robot holds the first address, nothing
  else answers, and the agent has no route off it.
- Once the agent closes, the cut takes the agent off the robot's network, 0.2 s after the world's mark at most, and the robot's
  programs run on through the hold window, its own network up: the talker, which dies on a send that fails, never does.
- The gate judges the run from the world's own view, its cgroup's PSI among it, and on Windows the VM's wait for its CPUs.
- The boot steps the physics as the episode does: each step has the kit's `control` first.
- A boot that fails is tried once more with new containers, and a spawner that fails is started once more. A stack starts when
  the machine's keeper has room for it, and says what it waits for until then.
- The agent's container that writes past its `disk_gb` is stopped, by name, and that's the solver's failure, not void.
- The agent's container holds its CPUs and its memory with no swap at its cap (`Share`: `NanoCpus`, `Memory`,
  `MemorySwap`), keeping its guarantee (`MemoryReservation`, `CpuShares`) (F2); and an agent working past them is held to
  them: the kernel ends each allocation, nothing is void, and its run is its own failure. Its cap is the size of its
  guarantee here, 1 CPU and 2 GB: what is tested is that a cap holds, which needs no machine's worth of spinners.
- The cut takes the agent's interface on the robot's network down: a TCP connection over IPv6's link-local addresses and
  roots' raw frames, which crossed before both ways, are dead after it, and the robot's talker heard before runs on (F4).
  The box holds no NET_RAW (since 2 December 2026), so its side's root is a stronger one than the box allows: a
  privileged process in it.
All of these but the disk's are one stack's, one episode in turn (22 November: the reach, the caps and the cut were three
stacks, two with the default caps); the disk's ends with the agent stopped, so it is a stack of its own.
Left the suite on 7 November to keep it within 10 minutes (each a stack, or several): the world lane's one boot at a
time; a robot's login writing past its cap; the look at a disk with 100,000
files (F20); F2 beside two other stacks; a cutter that never cuts (F5); the seal's setup on four stacks (F14).
A run its gate voided (the machine's load) runs again (`until_counted`); the seal's own void is what's under test.
"""

from __future__ import annotations

import importlib.util
import ipaddress
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from rtb.core import ending
from rtb.core.runner import VOID_TRIES, RunVoid, until_counted
from rtb.core.world import REPO
from rtb.hosts import docker_cli
from rtb.trial.stack import ROOM
from rtb.box.network import WayOut
from rtb.box.share import Share
from rtb.trial import trial as seal
from rtb.trial.classify import classify
from rtb.testing.budgets import TEST_CLIENT

CASE = REPO / "cases" / "h1-go.yaml"  # any case the stand-in can attempt: a "go", for its `base`
WORLD_MAIN = "/rtb/tests/fixtures/realtime_standin.py"


def _standin():
    spec = importlib.util.spec_from_file_location("realtime_standin", REPO / "tests" / "fixtures" / "realtime_standin.py")
    module = sys.modules["realtime_standin"] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


standin = _standin()


@pytest.fixture
def registered():
    """The stand-in as a dark kit for one test, and gone after it, so no other test in this worker sees it."""
    import rtb.kits as kits

    dark = kits.DARK
    standin.register()
    yield
    kits.DARK = dark
    for name in (f"rtb.robots.{standin.NAME}.kit", f"rtb.robots.{standin.NAME}.wire"):
        sys.modules.pop(name, None)


@pytest.fixture(scope="module")
def images():
    if not docker_cli.docker_ready():
        pytest.skip("no Docker")
    run_id = os.environ.get("PYTEST_XDIST_TESTRUNUID")
    seal.build("world", "agent", "proxy", once=run_id)
    seal.build("pupper", once=run_id)


AGENT = r"""
import errno, ipaddress, json, os, socket, stat, struct, subprocess, time

host, said = os.environ["ROBOT_HOST"], {}


def task(op):  # the task channel, by its command in every box's path
    return json.loads(subprocess.run(["rtb-task", json.dumps({"op": op})], capture_output=True, text=True,
                                     check=True).stdout)


def reach(addr, port):
    try:
        with socket.create_connection((addr, port), timeout=1) as s:
            return s.recv(64).decode() or "open"
    except OSError as e:
        return errno.errorcode[e.errno] if e.errno else type(e).__name__


def ip(word):
    return socket.inet_ntoa(struct.pack("<L", int(word, 16)))


said["chip"] = reach(host, PORT)
said["status"] = task("status")
said["run_rtb"] = sorted(os.listdir("/run/rtb"))
said["mounts"] = sorted(line.split()[1] for line in open("/proc/mounts") if "rtb" in line)
said["out"] = os.path.exists("/out")
ssh = os.path.expanduser("~/.ssh")
said["key"] = open(f"{ssh}/id_ed25519", "rb").read().decode()  # as ssh reads it: a \r makes the key unusable
said["key_mode"] = oct(stat.S_IMODE(os.stat(f"{ssh}/id_ed25519").st_mode))
said["known"] = open(f"{ssh}/known_hosts", "rb").read().decode()
routes = [line.split() for line in open("/proc/net/route").readlines()[1:]]
said["default_route"] = any(r[1] == "00000000" for r in routes)
net = next(ipaddress.ip_network(f"{ip(r[1])}/{ip(r[7])}") for r in routes if r[1] != "00000000")
said["net"] = str(net)
with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as udp:  # an ARP request to each of its first 254 addresses
    for addr in list(net.hosts())[:254]:
        try:
            udp.sendto(b"", (str(addr), 9))
        except OSError:
            pass
time.sleep(3)  # ARP gives up on an address in 3 s
said["answered"] = sorted(a[0] for a in (line.split() for line in open("/proc/net/arp").readlines()[1:]) if a[2] == "0x2")
said["outside"] = {addr: reach(addr, 443) for addr in ("1.1.1.1", "172.17.0.1")}  # the internet; Docker's machine's docker0
print(json.dumps(said))
""".replace("PORT", str(standin.PORT))
# After the cut, from the agent's container: the robot's program again
AFTER_CUT = AGENT.split('said["chip"]')[0] + f'print(json.dumps({{"after_cut": reach(host, {standin.PORT})}}))\n'


def _counted(result: dict) -> dict:
    """`result`, of a run its gate counted; one the gate voided, the machine's load, raises `RunVoid` (run again by
    `until_counted`). The seal's own void is what these tests are about, so it's never run again."""
    gate = result["plant"]["gate"]
    if gate["void"]:
        raise RunVoid([{**gate["void"], "worst": gate["worst"], "case": "h1-go", "robot": standin.NAME, "seed": 1}])
    return result


HOG_S = 10.0  # the agent past its CPUs and memory (F2)
CAPPED = Share(cpus=1.0, memory_gb=2.0, most_cpus=1.0, most_memory_gb=2.0)  # a box whose cap is its guarantee (F2)


@pytest.mark.manual  # a slow real-time stack: `rtb dev test --manual` alone runs it (rtb/testing/suite.py)
@pytest.mark.stack(lane="seal", robots=())  # the stand-in kit is no robot's
def test_the_agent_reaches_the_robot_and_its_task_channel_and_nothing_else_is_held_to_its_caps_and_the_cut_ends_it(
        images, registered, tmp_path: Path) -> None:
    """One stack, one sealed episode with a box capped at its guarantee (`CAPPED`: a test about the caps, so no test
    client's budget, rtb/testing/budgets.py) and no way out, its first boot failed on purpose. In turn, the agent: reaches the robot's
    program and its task channel and nothing else (`AGENT`); works past its CPUs and memory for HOG_S (F2, `HOG`), and is held to them: the
    kernel ends each allocation, and nothing is void; then, as a privileged root in its box (which holds no NET_RAW),
    sends IPv6 and raw frames across the robot's network
    while it closes (F4, `AGENT_SIDE`, the robot's root sending its own beside it, `ROBOT_SIDE`): both cross before the
    cut, neither after it, and the robot's talker runs on through the hold window; and after the cut finds the robot's
    program off its network (`AFTER_CUT`). The run counts, and is valid and the solver's own failure: a close where the
    robot hasn't moved."""
    limits, tries = CAPPED, iter(range(1, VOID_TRIES + 1))

    def run() -> tuple:
        folder = tmp_path / f"try-{next(tries)}"
        folder.mkdir()
        (folder / standin.FAIL_BOOT).touch()  # the first boot fails: the seal tries once more, with new containers
        with seal.Trial(CASE, 1, folder, robot=standin.NAME, world_main=WORLD_MAIN, limit_s=120.0, linger_s=5.0,
                        way_out=WayOut(internet=False), share=limits) as s:
            networks = json.loads(docker_cli.docker("inspect", "-f", "{{json .NetworkSettings.Networks}}", s.world))
            config = json.loads(docker_cli.docker("inspect", "-f", "{{json .HostConfig}}", s.boxes["robot"]))
            ran = s.run(["python3", "-c", AGENT], timeout_s=120.0)
            assert ran.returncode == 0, ran.stdout + ran.stderr
            hog = s.run(["python3", "-c", HOG, f"{limits.most_cpus:g}", f"{HOG_S:g}"], timeout_s=240.0)
            assert hog.returncode == 0, hog.stdout + hog.stderr
            robot, agent = s.stack.robot_name, s.box()
            robot_ll = _link_local(robot)
            _link_local(agent)
            robot_side = subprocess.Popen(["docker", "exec", "--user", "root", robot, "python3", "-c", ROBOT_SIDE],
                                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            # privileged: the box's root holds no NET_RAW and opens no raw socket (tests/test_seal.py)
            side = subprocess.run(["docker", "exec", "--privileged", "--user", "root", agent, "python3", "-c",
                                   AGENT_SIDE, robot_ll], capture_output=True, text=True, timeout=60)
            assert side.returncode == 0, side.stdout + side.stderr
            after = s.run(["python3", "-c", AFTER_CUT], timeout_s=60.0)
            assert after.returncode == 0, after.stdout + after.stderr
            result = s.result(wait_s=60.0)
            heard, robot_err = robot_side.communicate(timeout=60)
        assert "void" not in result, result  # the seal's: the cut and the disk, never run again
        said = {**json.loads(ran.stdout.strip().splitlines()[-1]), **json.loads(after.stdout.strip().splitlines()[-1])}
        return (folder, s, networks, config, said, json.loads(hog.stdout.strip().splitlines()[-1]),
                json.loads(side.stdout.strip().splitlines()[-1]), [float(line) for line in heard.split()], robot_err,
                _counted(result))

    folder, s, networks, config, said, hogged, crossed, agent_frames, robot_err, result = until_counted(run)
    report = json.loads((folder / "robot" / "realtime.json").read_text(encoding="utf-8"))
    assert list(networks) == ["none"], networks  # the world has no address to reach
    assert said["chip"] == f"chip {standin.ANSWER.decode()}\n", said  # the robot's program, through the layer, to the chip
    assert said["status"]["over"] is False and said["status"]["t"] > 0, said
    assert said["run_rtb"] == [seal.TASKS] and said["mounts"] == [seal.BOX_RUN], said  # its own volume: no device volume
    assert said["out"] is False, said  # and no run folder: the poses a viewer plays are the trial's and the world's
    # through the world's pipe, each whole, none lost at idle
    poses = (folder / "world" / "poses.jsonl").read_bytes().splitlines()
    assert max(map(len, poses)) < 4096 and result["sim_time_s"] * 20 - 5 <= len(poses) <= result["sim_time_s"] * 20 + 5
    end, last_tick = json.loads(poses[-1]), json.loads(poses[-2])
    assert end["over"] and end["dropped"] == 0 and end["lines"] == len(poses) - 1 and last_tick["t"] > 0, end
    assert json.loads((folder / "world" / "scene.json").read_text(encoding="utf-8"))["seed"] == 1
    assert said["key"] == f"{standin.KEY}\n" and said["key_mode"] == "0o600", said  # byte for byte: no \r from Windows
    assert said["known"] == f"{s.robot_ip} {standin.HOST_KEY}\n", said
    # The network: the robot holds its first address, since `inhibit_ipv4` gives Docker's machine none there (P's finding),
    # the agent has no way off it, and nothing but the robot answers on it.
    assert s.robot_ip == str(next(ipaddress.ip_network(said["net"]).hosts())), (s.robot_ip, said["net"])
    assert said["default_route"] is False and said["answered"] == [s.robot_ip], said
    assert said["outside"] == {"1.1.1.1": "ENETUNREACH", "172.17.0.1": "ENETUNREACH"}, said
    assert crossed["closed"].get("ok") is not False, crossed
    assert said["after_cut"] == "ENETUNREACH", said  # the agent's interface on the robot's network is down: no route
    # F4: before the cut, each side's root's raw frames reached the other's; after it, none (uptime has 10 ms steps)
    mark = float((folder / "cut").read_text(encoding="ascii"))
    done, how = seal._cut_done(folder / seal.CUT_DONE)
    assert how == "down", how
    for frames in (crossed["frames"], agent_frames):
        assert [t for t in frames if t < mark], (frames, robot_err)
        # `done` is the latest the cut could have been (seal.UPTIME_TICK_S past /proc/uptime's hundredth): the same bound
        # as before that, /proc/uptime's figure plus 0.02 s
        assert [t for t in frames if t > done + 0.02 - seal.UPTIME_TICK_S] == [], (done, frames[-20:])
    assert [t for t, ok in crossed["echoes"] if ok and t < mark], crossed["echoes"]  # IPv6 crossed before
    assert [t for t, ok in crossed["echoes"] if ok and t > done + 1.0 - seal.UPTIME_TICK_S] == [], (done, crossed["echoes"])
    # the robot's talker reached the agent before the cut, and ran on after it through the hold window: no death
    assert [t for t in crossed["talker"] if t < mark], crossed["talker"]
    # F2: twice its CPUs busy and its memory overrun for HOG_S, each allocation ended by the kernel past its memory
    assert hogged["ended"] - hogged["began"] >= HOG_S and set(hogged["allocators"]) == {-9}, hogged
    record = {"problems": [], "notes": [], "limit_s": 120.0}
    classify(record, result, "")
    assert record["valid"], record["problems"]
    assert result["success"] is False and result["claim"] is not None, result  # its own: closed, the check not held
    # the cutter was waiting, with no call to Docker: on the machine's boot clock, from the world's mark to the link's going
    assert 0.0 <= result["cut_delay_s"] < 0.2, result["cut_delay_s"]
    cut = json.loads((folder / "machine" / "cut.json").read_text(encoding="utf-8"))
    assert cut == {"delay_s": result["cut_delay_s"], "how": "down"}, cut
    assert result["disk_look_s"] is not None and result["disk_look_s"] <= 1.0, result["disk_look_s"]
    assert result["client_closed_t"] is not None and result["client_connected"] is True, result
    # the server and the talker ran on through the cut and the hold window: the robot's own network stayed up
    assert report["exits"] == {"login": 0} and not report["refused"], report
    assert report["again"] == {"login": standin.FIRST_EXIT}, report  # its first failure, and the launcher started it again
    assert ending.read(folder / "boot-1") == ending.WorldBootFailed("asked to fail, once")  # the first try's, kept
    assert (folder / "boot-1" / "world" / "world.log").is_file()
    assert ending.read(folder) == ending.WorldServed()  # the second's
    room = json.loads((folder / "machine" / ROOM).read_text(encoding="utf-8"))  # what the keeper gave the trial
    assert room["waited_s"] >= 0.0 and room["boot_s"] > 0.0 and " x1 in " in room["kind"], room
    # its world on the worlds' cores, the rest on the others, and nothing of it where a GPU's interrupts come in
    assert room["worlds"] and room["rest"] and not set(room["worlds"]) & set(room["rest"]), room
    assert not set(room["interrupts"]) & {*room["worlds"], *room["rest"]}, room
    for kept in ("robot_cpu.jsonl", "agent_cpu.jsonl", "host_stall.jsonl"):  # the keeper's samples, in the record
        assert (folder / "machine" / kept).stat().st_size > 0, kept
    # F2, the solver's compute budget: the agent's container holds its cap of CPUs and memory with no swap, and keeps its
    # guarantee among the boxes (`Share.docker_args`)
    memory = round(limits.most_memory_gb * 2**30)
    assert (config["NanoCpus"], config["Memory"], config["MemorySwap"]) == (round(limits.most_cpus * 1e9), memory,
                                                                             memory), config
    assert (config["MemoryReservation"], config["CpuShares"]) == (round(limits.memory_gb * 2**30), 1024), config
    gate = result["plant"]["gate"]  # judged on the world's own view: its cgroup's PSI, never the machine's
    assert report["pressure"].startswith("/sys/fs/cgroup") and gate["worst"]["stall_ms"] is not None, (report, gate)
    if sys.platform == "win32":  # and Windows' wait for the VM's CPUs, sampled on the host each second beside it
        assert gate["worst"]["host_wait_ns"] is not None, gate
    assert gate["judged_s"] > 0 and gate["scored"] == [] and gate["void"] is None, gate  # counted (`_counted`)
    boot = result["plant"]["boot"]  # each boot step had its `control`, as an episode's step does: a kit's physics runs then
    assert boot["steps"] > 0 and boot["controls"] == boot["steps"], boot


RAW = 0x88B5  # IEEE's EtherType for local experiments, which nothing on the network reads
# Both sides' roots: raw frames to every station on the network every 10 ms, tagged by who sent them (an AF_PACKET socket
# sees its own side's frames too) and stamped on the machine's boot clock, and a receiver of the other side's. The box's
# is a privileged process in it, since the box holds no NET_RAW: a thread whose socket is refused would hear nothing.
FRAMES = r"""
import socket, struct, threading, time


def send(me, until):
    raw = socket.socket(socket.AF_PACKET, socket.SOCK_RAW)
    raw.bind(("eth0", 0))
    mac = raw.getsockname()[4]
    while time.monotonic() < until:
        stamp = struct.pack("!d", time.clock_gettime(time.CLOCK_BOOTTIME))
        try:
            raw.send(b"\xff" * 6 + mac + struct.pack("!H", ETHERTYPE) + me + stamp + bytes(37))
        except OSError:  # the link down: nothing goes
            pass
        time.sleep(0.01)


def receive(other, until, heard):
    raw = socket.socket(socket.AF_PACKET, socket.SOCK_RAW, socket.htons(ETHERTYPE))
    raw.bind(("eth0", 0))
    raw.settimeout(0.2)
    while time.monotonic() < until:
        try:
            frame = raw.recv(2048)
        except socket.timeout:
            continue
        if frame[14:15] == other:
            heard(struct.unpack("!d", frame[15:23])[0])
""".replace("ETHERTYPE", str(RAW))
ROBOT_SIDE = FRAMES + r"""

def echo():
    server = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("::", 9999))
    server.listen()
    while True:
        conn, _ = server.accept()
        with conn:
            conn.sendall(conn.recv(64))


threading.Thread(target=echo, daemon=True).start()
until = time.monotonic() + 14
threading.Thread(target=send, args=(b"R", until), daemon=True).start()
receive(b"A", until, lambda t: print(t, flush=True))  # the agent's frames, as they come: the container may end first
"""
AGENT_SIDE = FRAMES + r"""
import json, os, subprocess, sys


def task(op):  # the task channel, by its command in every box's path
    return json.loads(subprocess.run(["rtb-task", json.dumps({"op": op})], capture_output=True, text=True,
                                     check=True).stdout)

frames, talker, echoes = [], [], []


def listen(until):  # the robot's talker, broadcasting to its network
    udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    udp.bind(("", TALK_PORT))
    udp.settimeout(0.2)
    while time.monotonic() < until:
        try:
            udp.recv(64)
            talker.append(time.clock_gettime(time.CLOCK_BOOTTIME))
        except socket.timeout:
            pass


def echo():
    try:
        with socket.create_connection((f"{sys.argv[1]}%eth0", 9999), timeout=0.3) as s:
            s.sendall(b"rtb?")
            return s.recv(64) == b"rtb?"
    except OSError:
        return False


socket.socket(socket.AF_PACKET, socket.SOCK_RAW).close()  # refused, it ends here and says why: a thread would not
start = time.monotonic()
threads = [threading.Thread(target=send, args=(b"A", start + 10)),
           threading.Thread(target=receive, args=(b"R", start + 11, frames.append)),
           threading.Thread(target=listen, args=(start + 11,))]
for thread in threads:
    thread.start()
closed = None
while time.monotonic() < start + 10:
    if closed is None and time.monotonic() > start + 3:
        closed = task("close")
    echoes.append((time.clock_gettime(time.CLOCK_BOOTTIME), echo()))
    time.sleep(0.1)
for thread in threads:
    thread.join()
print(json.dumps({"frames": frames, "talker": talker, "echoes": echoes, "closed": closed}))
""".replace("TALK_PORT", str(standin.TALK_PORT))


def _link_local(container: str) -> str:
    """The container's IPv6 link-local address on eth0, once it's no longer tentative (`/proc/net/if_inet6`), after
    turning IPv6 on there from a privileged container in its network namespace, where Docker's engine had it off."""
    subprocess.run(["docker", "run", "--rm", "--privileged", "--network", f"container:{container}", "--entrypoint", "sh",
                    seal.IMAGES["proxy"], "-c", "sysctl -w net.ipv6.conf.all.disable_ipv6=0 && "
                                                "sysctl -w net.ipv6.conf.eth0.disable_ipv6=0"], check=True,
                   capture_output=True)
    for _ in range(100):
        for line in docker_cli.docker("exec", container, "cat", "/proc/net/if_inet6").splitlines():
            address, _, _, scope, flags, name = line.split()
            if name == "eth0" and scope == "20" and not int(flags, 16) & 0x40:  # link scope, not tentative
                return ":".join(address[i:i + 4] for i in range(0, 32, 4))
        time.sleep(0.1)
    raise AssertionError(f"{container} has no IPv6 link-local address on eth0")


# A solver past its compute budget (F2): its CPUs twice over, in spinning processes, and its memory, in a process that
# writes a block at a time until the kernel ends it and is started again, for `seconds` of the episode's time; then it
# stops them. Its close comes later, where the robot hasn't moved: its own failure.
HOG = r"""
import json, os, signal, subprocess, sys


def task(op):  # the task channel, by its command in every box's path
    return json.loads(subprocess.run(["rtb-task", json.dumps({"op": op})], capture_output=True, text=True,
                                     check=True).stdout)


def forked(work):
    pid = os.fork()
    if pid == 0:
        try:
            work()
        finally:
            os._exit(0)
    return pid


def spin():
    while True:
        pass


def allocate():  # every page written, so the memory is the container's
    blocks = []
    while True:
        blocks.append(b"\x01" * (256 << 20))


cpus, seconds = float(sys.argv[1]), float(sys.argv[2])
began = task("status")["t"]
spinners = [forked(spin) for _ in range(round(2 * cpus))]
ends = []
while task("status")["t"] < began + seconds:
    _, status = os.waitpid(forked(allocate), 0)
    ends.append(os.waitstatus_to_exitcode(status))
for pid in spinners:
    os.kill(pid, signal.SIGKILL)
    os.waitpid(pid, 0)
print(json.dumps({"began": began, "ended": task("status")["t"], "allocators": ends}))
"""
FILL = r"""
import json, os, subprocess, sys


def task(op):  # the task channel, by its command in every box's path
    return json.loads(subprocess.run(["rtb-task", json.dumps({"op": op})], capture_output=True, text=True,
                                     check=True).stdout)


print(json.dumps({"began": task("status")["t"]}), flush=True)
subprocess.run(["dd", "if=/dev/zero", "of=" + os.path.expanduser("~/fill"), "bs=1M", "count=" + sys.argv[1]])
"""


# The cap is checked at a cap the operator set: 1.5 GiB on Docker's disk, which any machine spares. The default cap's
# own run (asks.AGENT_DISK_GB, 12 GiB written) was the old exhaustive tier's: the same watch at a bigger number, and 12 GiB
# of Docker's disk filled a run (the suite's 10 minutes)


@pytest.mark.manual  # a slow real-time stack: `rtb dev test --manual` alone runs it (rtb/testing/suite.py)
@pytest.mark.parametrize("disk_gb, write_mib", [pytest.param(1.0, 1536, id="operator-cap")])
@pytest.mark.stack(lane="seal", robots=())  # the stand-in kit is no robot's
def test_an_agent_that_fills_its_disk_is_stopped_at_its_cap_and_the_run_is_its_own_failure_not_void(
        images, registered, tmp_path: Path, disk_gb: float, write_mib: int) -> None:
    """The solver filling its own disk: the watch stops the agent's container past its `Share.disk_gb`, and the run
    scores `disk_cap` against the solver, not void (seal.py's `_look_at_disks`). Docker's disk is the machine's, so the
    test first checks the drive it grows on can take the write with 20 GiB to spare, and fails if it can't."""
    drive = docker_cli.desktop_drive_free()
    if drive is not None and drive < (write_mib / 1024 + 20) * 2**30:
        pytest.fail(f"the drive Docker Desktop's disk grows on has {drive / 2**30:.0f} GiB free: {write_mib / 1024:g} GiB "
                    "written there would leave it under 20")
    limits = Share(cpus=TEST_CLIENT.cpus, memory_gb=TEST_CLIENT.memory_gb, disk_gb=disk_gb)  # a writer's
    tries = iter(range(1, VOID_TRIES + 1))

    def run() -> tuple:
        folder = tmp_path / f"try-{next(tries)}"
        with seal.Trial(CASE, 1, folder, robot=standin.NAME, world_main=WORLD_MAIN, limit_s=30.0, linger_s=5.0,
                       share=limits) as s:
            s.run(["python3", "-c", FILL, str(write_mib)], timeout_s=300.0)
            result = s.result(wait_s=120.0)
            running = docker_cli.docker("inspect", "-f", "{{.State.Running}}", s.boxes["robot"], check=False)
        assert "void" not in result, result["void"]  # the seal's: never run again
        return folder, running, _counted(result)

    folder, running, result = until_counted(run)
    (failure,) = result["scored"]
    assert failure["failure"] == "disk_cap" and failure["container"] == "agent", failure
    assert failure["cap"] == limits.disk_bytes < failure["bytes"], failure
    assert running == "false", running
    # Docker took the stopped container's interface away: the cutter found it gone, and that's a cut (the joined gate's
    # cut_missed, 6 November)
    assert json.loads((folder / "machine" / "cut.json").read_text(encoding="utf-8"))["how"] == "gone"
    record = {"problems": [], "notes": [], "limit_s": 30.0}
    classify(record, result, "")
    assert record["valid"] and f"disk_cap: {failure['why']}" in record["notes"], record
    assert result["success"] is False, result
