"""A trial on the real-time host (rtb/trial/trial.py, rtb/hosts/realtime), on a stand-in kit
(tests/fixtures/realtime_standin.py): what its box reaches, is held to and loses at the cut, and what the trial
keeps."""

from __future__ import annotations

import importlib.util
import ipaddress
import json
import sys
from pathlib import Path

import pytest
from budgets import TEST_CLIENT

from rtb import robots
from rtb.box.network import WayOut
from rtb.box.share import Share
from rtb.core import ending
from rtb.core.runner import VOID_TRIES, RunVoid, until_counted
from rtb.core.world import REPO
from rtb.hosts import docker_cli
from rtb.trial import boxes, wiring
from rtb.trial import trial as seal
from rtb.trial.classify import classify
from rtb.trial.stack import ROOM

pytestmark = [pytest.mark.manual, pytest.mark.stack]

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
    """The stand-in as a kit for one test, and gone after it."""
    dark = robots.DARK
    standin.register()
    yield
    robots.DARK = dark
    for name in (f"rtb.robots.{standin.NAME}.kit", f"rtb.robots.{standin.NAME}.wire"):
        sys.modules.pop(name, None)


@pytest.fixture(scope="module")
def images():
    if not docker_cli.docker_ready():
        pytest.skip("no Docker")
    seal.build("world", "agent", "proxy")
    seal.build("lekiwi")


TASK = r"""
import json, subprocess


def task(op):
    return json.loads(subprocess.run(["rtb-task", op], capture_output=True, text=True, check=True).stdout)

"""
REACH = r"""
import errno, os, socket, sys


def reach(addr, port):
    try:
        with socket.create_connection((addr, port), timeout=1) as s:
            return s.recv(64).decode() or "open"
    except OSError as e:
        return errno.errorcode[e.errno] if e.errno else type(e).__name__

"""
AGENT = TASK + REACH + r"""
import ipaddress, stat, struct, time

host, port, said = os.environ["ROBOT_HOST"], int(sys.argv[1]), {}


def ip(word):
    return socket.inet_ntoa(struct.pack("<L", int(word, 16)))


said["chip"] = reach(host, port)
said["status"] = task("status")
said["run_rtb"] = sorted(os.listdir("/run/rtb"))
said["mounts"] = sorted(line.split()[1] for line in open("/proc/mounts") if "rtb" in line)
said["out"] = os.path.exists("/out")
ssh = os.path.expanduser("~/.ssh")
said["key"] = open(f"{ssh}/id_ed25519", "rb").read().decode()  # a \r would make it no key to ssh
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
arp = [line.split() for line in open("/proc/net/arp").readlines()[1:]]
said["answered"] = sorted(a[0] for a in arp if a[2] == "0x2")
said["outside"] = {addr: reach(addr, 443) for addr in ("1.1.1.1", "172.17.0.1")}  # the internet; this machine's docker0
print(json.dumps(said))
"""
# Past its CPUs, by twice as many programs that spin, and its memory, by one program that takes what it is given and
# then by two at once, for argv[2] seconds of the world's clock
HOG = TASK + r"""
import sys, time

EAT = '''
held = []
try:
    while True:
        held.append(b"x" * (256 << 20))
except MemoryError:
    print("refused", flush=True)
    input()
'''


def eater():
    return subprocess.Popen([sys.executable, "-c", EAT], stdin=subprocess.PIPE, stdout=subprocess.PIPE)


spinners = [subprocess.Popen([sys.executable, "-c", "while True: pass"]) for _ in range(2 * int(sys.argv[1]))]
began, refused, ended = task("status")["t"], 0, 0
while (t := task("status")["t"]) < began + float(sys.argv[2]):
    one = eater()
    refused += one.stdout.readline() == b"refused\n"
    two = eater()
    while one.poll() is None and two.poll() is None:  # the kernel ends whichever it likes
        time.sleep(0.01)
    ended += -9 in (one.poll(), two.poll())
    for each in (one, two):
        each.kill()
        each.wait()
for each in spinners:
    each.kill()
print(json.dumps({"s": t - began, "refused": refused, "ended": ended}))
"""


def _counted(result: dict) -> dict:
    """`result`, of a run its gate counted: one that the machine's load voided is run again."""
    assert "void" not in result, result["void"]  # the trial's own: never run again
    gate = result["plant"]["gate"]
    if gate["void"]:
        raise RunVoid([{**gate["void"], "worst": gate["worst"], "case": "h1-go", "robot": standin.NAME, "seed": 1}])
    return result


def _last(ran):
    assert ran.returncode == 0, ran.stdout + ran.stderr
    return json.loads(ran.stdout.strip().splitlines()[-1])


def test_a_box_reaches_its_robot_and_task_channel_alone_is_held_to_its_caps_and_loses_the_robot_as_it_closes(
        images, registered, tmp_path: Path) -> None:
    """One trial with no way out, whose first boot fails on purpose. Its box is capped at its guarantee, and works past
    both for 10 s, which voids nothing. The robot's programs run on through the cut: its talker dies of a send that
    fails."""
    limits, tries = Share(cpus=1.0, memory_gb=2.0, most_cpus=1.0, most_memory_gb=2.0), iter(range(1, VOID_TRIES + 1))

    def run() -> tuple:
        folder = tmp_path / f"try-{next(tries)}"
        folder.mkdir()
        (folder / standin.FAIL_BOOT).touch()
        with seal.Trial(CASE, 1, folder, robot=standin.NAME, world_main=WORLD_MAIN, limit_s=120.0, linger_s=5.0,
                        way_out=WayOut(internet=False), share=limits) as s:
            box = s.box()
            networks = json.loads(docker_cli.docker("inspect", "-f", "{{json .NetworkSettings.Networks}}", s.world))
            config = json.loads(docker_cli.docker("inspect", "-f", "{{json .HostConfig}}", box))
            said = _last(s.run(["python3", "-c", AGENT, str(standin.PORT)], timeout_s=120.0))
            hogged = _last(s.run(["python3", "-c", HOG, "1", "10"], timeout_s=240.0))
            closed = _last(s.run(["rtb-task", "close"]))
            result = s.result(wait_s=60.0)
            after = docker_cli.docker("exec", box, "python3", "-c",
                                      REACH + f"print(reach(os.environ['ROBOT_HOST'], {standin.PORT}))")
            link = int(docker_cli.docker("exec", box, "cat", "/sys/class/net/eth0/flags"), 16)
        return folder, s.sides["robot"].address, networks, config, said, hogged, closed, after, link, _counted(result)

    folder, address, networks, config, said, hogged, closed, after, link, result = until_counted(run)
    assert list(networks) == ["none"], networks  # the world has no address to reach
    assert said["chip"] == f"chip {standin.ANSWER.decode()}\n", said  # the robot's program, by its devices, to the chip
    assert said["status"]["over"] is False and said["status"]["t"] > 0, said
    assert said["run_rtb"] == [seal.TASKS] and said["mounts"] == [boxes.BOX_RUN] and said["out"] is False, said
    assert said["key"] == f"{standin.KEY}\n" and said["key_mode"] == "0o600", said
    assert said["known"] == f"{address} {standin.HOST_KEY}\n", said
    # the robot holds the network's first address, and nothing but it answers there
    assert address == str(next(ipaddress.ip_network(said["net"]).hosts())), (address, said["net"])
    assert said["default_route"] is False and said["answered"] == [address], said
    assert said["outside"] == {"1.1.1.1": "ENETUNREACH", "172.17.0.1": "ENETUNREACH"}, said

    memory = round(limits.most_memory_gb * 2**30)
    assert (config["NanoCpus"], config["Memory"], config["MemorySwap"]) == (10**9, memory, memory), config
    assert (config["MemoryReservation"], config["CpuShares"]) == (memory, 1024), config
    assert hogged["s"] >= 10.0 and hogged["refused"] and hogged["ended"], hogged

    assert closed == {"ok": True} and result["client_closed_t"] is not None and result["client_connected"], result
    assert after == "ENETUNREACH" and not link & 1, (after, link)  # its interface is down: nothing crosses, raw or IPv6
    assert wiring.cut_done(folder / seal.CUT_DONE)[1] == "down" and 0.0 <= result["cut_delay_s"] < 0.2, result
    cut = json.loads((folder / "machine" / "cut.json").read_text(encoding="utf-8"))
    assert cut == {"delay_s": result["cut_delay_s"], "how": "down"}, cut
    report = json.loads((folder / "robot" / "realtime.json").read_text(encoding="utf-8"))
    assert report["exits"] == {"login": 0} and not report["refused"], report
    assert report["again"] == {"login": standin.FIRST_EXIT}, report  # it failed once, and was started again

    record = {"problems": [], "notes": [], "limit_s": 120.0}
    classify(record, result, "")
    assert record["valid"] and result["success"] is False and result["claim"] is not None, (record["problems"], result)
    gate, boot = result["plant"]["gate"], result["plant"]["boot"]
    assert gate["judged_s"] > 0 and gate["scored"] == [] and gate["worst"]["stall_ms"] is not None, gate
    assert boot["steps"] > 0 and boot["controls"] == boot["steps"], boot  # each with its `control`, as an episode's has
    assert result["disk_look_s"] is not None and result["disk_look_s"] <= 1.0, result["disk_look_s"]

    # what the trial keeps: its first boot, its poses, whole, and what the keeper gave it and saw of it
    assert ending.read(folder / "boot-1") == ending.WorldBootFailed("asked to fail, once")
    assert (folder / "boot-1" / "world" / "world.log").is_file() and ending.read(folder) == ending.WorldServed()
    poses = (folder / "world" / "poses.jsonl").read_bytes().splitlines()
    assert max(map(len, poses)) < 4096 and abs(len(poses) - result["sim_time_s"] * 20) <= 5
    end, last_tick = json.loads(poses[-1]), json.loads(poses[-2])
    assert end["over"] and end["dropped"] == 0 and end["lines"] == len(poses) - 1 and last_tick["t"] > 0, end
    assert json.loads((folder / "world" / "scene.json").read_text(encoding="utf-8"))["seed"] == 1
    room = json.loads((folder / "machine" / ROOM).read_text(encoding="utf-8"))
    assert room["waited_s"] >= 0.0 and room["boot_s"] > 0.0 and " x1 in " in room["kind"], room
    # its world on the worlds' cores, the rest on the others, and nothing of it where a GPU's interrupts come in
    assert room["worlds"] and room["rest"] and not set(room["worlds"]) & set(room["rest"]), room
    assert not set(room["interrupts"]) & {*room["worlds"], *room["rest"]}, room
    for kept in ("robot_cpu.jsonl", "agent_cpu.jsonl", "host_stall.jsonl"):
        assert (folder / "machine" / kept).stat().st_size > 0, kept


FILL = TASK + r"""
import os, sys
task("status")
subprocess.run(["dd", "if=/dev/zero", "of=" + os.path.expanduser("~/fill"), "bs=1M", "count=" + sys.argv[1]])
"""


def test_a_box_that_fills_its_disk_is_stopped_at_its_cap_and_the_run_is_its_solvers_own_failure(
        images, registered, tmp_path: Path) -> None:
    write_mib, limits = 1536, Share(cpus=TEST_CLIENT.cpus, memory_gb=TEST_CLIENT.memory_gb, disk_gb=1.0)
    drive = docker_cli.desktop_drive_free()
    if drive is not None and drive < (write_mib / 1024 + 20) * 2**30:
        pytest.fail(f"the drive Docker Desktop's disk grows on has {drive / 2**30:.0f} GiB free: this would leave it "
                    "under 20")
    tries = iter(range(1, VOID_TRIES + 1))

    def run() -> tuple:
        folder = tmp_path / f"try-{next(tries)}"
        with seal.Trial(CASE, 1, folder, robot=standin.NAME, world_main=WORLD_MAIN, limit_s=30.0, linger_s=5.0,
                        share=limits) as s:
            s.run(["python3", "-c", FILL, str(write_mib)], timeout_s=300.0)
            result = s.result(wait_s=120.0)
            running = docker_cli.docker("inspect", "-f", "{{.State.Running}}", s.sides["robot"].box, check=False)
        return folder, running, _counted(result)

    folder, running, result = until_counted(run)
    (failure,) = result["scored"]
    assert failure["failure"] == "disk_cap" and failure["container"] == "agent", failure
    assert failure["cap"] == limits.disk_bytes < failure["bytes"] and running == "false", (failure, running)
    # Docker took the stopped container's interface away, which is a cut
    assert json.loads((folder / "machine" / "cut.json").read_text(encoding="utf-8"))["how"] == "gone"
    record = {"problems": [], "notes": [], "limit_s": 30.0}
    classify(record, result, "")
    assert record["valid"] and f"disk_cap: {failure['why']}" in record["notes"] and not result["success"], record
