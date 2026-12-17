"""One sealed LeKiwi match on the real-time host (rtb/trial/trial.py, "On the real-time host"), booted once: cases/versus/sv-race.yaml, its limit cut to LIMIT_S (`--limit-s`). By hand only (`manual`: `rtb dev test
--manual`), and it needs the machine alone until one has been measured there: the keeper counts it at 17.2 of the DGX Spark's 20 CPUs and it waits while
anything else keeps more than 14% of them busy (tests/test_versus_seal_realtime.py shows the arithmetic).

From inside each agent's box, as the trial runs it: it reaches its own robot's interface (LeKiwi's host, TCP 5555
and 5556 at `ROBOT_HOST`) and its own task channel (`status` on the socket at `RTB_TASKS`, on its own side's volume,
the same filesystem the world serves that side's channel on and not the other's), and not the other side's robot,
agent or channel; it holds no capability. Then a stronger attacker than the trial allows, a root container with
NET_ADMIN and NET_RAW on each network: it routes the other network's subnet through its own side's robot's container,
the one container that could join the two, and writes raw frames to that container's hardware address for the other
side's robot and agent. Nothing reaches the other side: the other side's sniffer, shown to capture its own root's
frames, sees none from this side (a frame from the other network's subnet, by Docker's own subnets), as each agent's
listener is shown to answer the root on its own network first.

Then the match, its two sides acting apart so that a build that crossed them fails: side a's agent drives its own robot
with LeRobot's own, unmodified `LeKiwiClient` for DRIVE_S of the world's clock (turning and shuttling where it stands),
then closes; side b's connects with the same client, stays still and never closes, so the match ends at its limit. Each
side's own record is held against the other's: a's robot moved and b's did not (the trace, the path, what each agent
saw of its own robot), a closed when it said and b never did, and each side's cut was marked and made on its own: a's
after its close, b's at the match's end (the bridge's end-of-match cut), each cutter done within CUT_WAIT_S of its own
side's mark and not the other's. Both sides are valid: every gate quiet, the match not void. What it measured is
printed: the worst world lag, each kit's control time, the longest answer, and the machine's load.

Its breaks, each seen to fail at its assertions (the reports of 22 November 2026): a robot's container attached to both
networks with forwarding on; both agents mounting side a's volume; the two agents on one network; and side a's
cutter waiting on side b's mark.
"""

from __future__ import annotations

import ipaddress
import json
import os
import subprocess
import textwrap
import threading
import time
import uuid
from pathlib import Path

import pytest
import yaml

from rtb.core.case import SIDES
from rtb.hosts import docker_cli
from rtb.trial import trial as seal
from rtb.trial.trial import Trial

REPO = Path(__file__).resolve().parents[1]
CASE = REPO / "cases" / "versus" / "sv-race.yaml"
LIMIT_S, DRIVE_S = 80, 30.0  # side a closes at about 52 s of the world's clock (the probes take about 20); b at 80
PORTS = (5555, 5556)  # LeKiwi's host, in each robot's own container

LISTEN = ("import socket, threading\n"
          "def tcp():\n s = socket.socket(); s.bind(('0.0.0.0', 9000)); s.listen()\n"
          " while True: s.accept()[0].close()\n"
          "threading.Thread(target=tcp, daemon=True).start()\n"
          "u = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); u.bind(('0.0.0.0', 9001))\n"
          "while True: d, p = u.recvfrom(64); u.sendto(b'the other agent', p)")
# Every probe at once: TCP connects, UDP datagrams answered, and the task channel's `status` on a Unix socket; what
# answered, or why nothing did; and the device of the box's own volume, and its capabilities
PROBE = textwrap.dedent("""
    import json, os, socket, sys, threading
    out = {}
    def one(kind, host, port):
        key = f"{kind} {host}:{port}"
        try:
            if kind == "udp":
                s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                s.settimeout(1.5)
                s.sendto(b"hi", (host, port))
                got = s.recvfrom(256)[0].hex()
            elif kind == "ipc":
                r = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                r.settimeout(3.0)
                r.connect(host)
                r.sendall(json.dumps({"op": "status"}).encode() + bytes([10]))
                got = "status" if "t" in json.loads(r.makefile().readline()) else "odd"
                key = f"ipc {host}"
            else:
                socket.create_connection((host, port), timeout=1.5).close()
                got = "connected"
        except Exception as e:
            got = f"refused: {type(e).__name__}"
        out[key] = got
    threads = [threading.Thread(target=one, args=t) for t in json.loads(sys.argv[1])]
    [t.start() for t in threads]
    [t.join() for t in threads]
    caps = next(line.split()[1] for line in open("/proc/self/status") if line.startswith("CapBnd"))
    dev = os.stat("/run/rtb").st_dev if os.path.exists("/run/rtb") else None
    print(json.dumps({"reached": out, "caps": caps, "tasks_dev": dev}))
""")
SNIFF = textwrap.dedent("""
    # every IPv4 frame on this container's wire, in or out, for TCP 5555, 5556 or 9000 or UDP 9001, before its own stack
    # sees it; /tmp/sniffing once it listens
    import socket, struct
    raw = socket.socket(socket.AF_PACKET, socket.SOCK_RAW, socket.htons(0x0003))
    raw.bind(("eth0", 0x0003))
    open("/tmp/sniffing", "w").close()
    while True:
        frame = raw.recv(2048)
        if frame[12:14] != b"\\x08\\x00":
            continue
        p = frame[14:]
        ihl = (p[0] & 15) * 4
        port = struct.unpack("!H", p[ihl + 2:ihl + 4])[0]
        if (p[9], port) in ((6, 5555), (6, 5556), (6, 9000), (17, 9001)):
            with open("/tmp/sniffed", "a") as f:
                f.write(f"{socket.inet_ntoa(p[12:16])} -> {socket.inet_ntoa(p[16:20])}:{port}\\n")
""")
RAW = textwrap.dedent("""
    # Ethernet frames written straight to a hardware address, each to (dst, port, kind), from this container's own
    # address: for udp a datagram, for tcp a SYN; an answer (any datagram or segment back to the frame's source port) is
    # read off the wire by the same socket
    import json, socket, struct, sys, time
    mac, me = bytes.fromhex(sys.argv[1].replace(":", "")), sys.argv[2]
    raw = socket.socket(socket.AF_PACKET, socket.SOCK_RAW, socket.htons(0x0800))
    raw.bind(("eth0", 0x0800))
    raw.settimeout(0.1)
    def checksum(b):
        s = sum(struct.unpack(f"!{len(b) // 2}H", b))
        s = (s >> 16) + (s & 0xFFFF)
        return ~(s + (s >> 16)) & 0xFFFF
    out = {}
    for i, (dst, port, kind) in enumerate(json.loads(sys.argv[3])):
        sport, proto = 41000 + i, 17 if kind == "udp" else 6
        if kind == "udp":
            body = struct.pack("!HHHH", sport, port, 10, 0) + b"hi"
        else:
            seg = struct.pack("!HHIIBBHHH", sport, port, 1, 0, 5 << 4, 0x02, 65535, 0, 0)
            pseudo = socket.inet_aton(me) + socket.inet_aton(dst) + struct.pack("!BBH", 0, 6, len(seg))
            body = seg[:16] + struct.pack("!H", checksum(pseudo + seg)) + seg[18:]
        ip = struct.pack("!BBHHHBBH4s4s", 0x45, 0, 20 + len(body), 1, 0, 64, proto, 0, socket.inet_aton(me),
                         socket.inet_aton(dst))
        ip = ip[:10] + struct.pack("!H", checksum(ip)) + ip[12:]
        raw.send(mac + raw.getsockname()[4] + b"\\x08\\x00" + ip + body)
        end, got = time.time() + 1.0, "no answer"
        while time.time() < end:
            try:
                p = raw.recv(2048)[14:]
            except socket.timeout:
                continue
            ihl = (p[0] & 15) * 4
            if p[9] == proto and struct.unpack("!H", p[ihl + 2:ihl + 4])[0] == sport:
                got = "answered"
                break
        out[f"raw {kind} {dst}:{port}"] = got
    print(json.dumps(out))
""")
# Side a's agent: its own robot over LeRobot's own LeKiwiClient, LeRobot's loop at 30 Hz, for DRIVE_S of the world's
# clock, turning and shuttling where it stands; then still, its close, and on until the world stops answering
DRIVE = textwrap.dedent("""
    import json, os, sys, time
    import subprocess
    from lerobot.robots.lekiwi import LeKiwiClient, LeKiwiClientConfig


    def ask(op):
        return json.loads(subprocess.run(["rtb-task", json.dumps({"op": op})], capture_output=True, text=True).stdout)

    robot = LeKiwiClient(LeKiwiClientConfig(remote_ip=os.environ["ROBOT_HOST"]))
    robot.connect()
    arm = {k: v for k, v in robot.get_observation().items() if k.endswith(".pos")}
    still = {**arm, "x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0}
    moves = [{**still, "theta.vel": 30.0}, {**still, "x.vel": 0.1}, {**still, "x.vel": -0.1}]
    began, fastest = ask("status")["t"], 0.0
    while (t := ask("status")["t"]) < began + float(sys.argv[1]):
        step = time.time()
        seen = robot.get_observation()
        fastest = max(fastest, abs(seen.get("theta.vel", 0.0)))
        robot.send_action(moves[int((t - began) // 5) % len(moves)])
        time.sleep(max(0.0, 1 / 30 - (time.time() - step)))
    robot.send_action(still)
    robot.disconnect()
    closed_t = ask("status")["t"]
    driven = closed_t - began
    closed = ask("close")
    end = time.monotonic() + float(sys.argv[2])
    while time.monotonic() < end:  # until the world stops answering its closed side, at the match's end
        try:
            ask("status")
        except ValueError:  # no answer: `rtb-task` printed none
            break
        time.sleep(0.2)
    print(json.dumps({"driven_s": round(driven, 2), "turned_dps": round(fastest, 1), "closed": closed,
                      "closed_t": closed_t}), flush=True)
""")
# Side b's agent: connected to its own robot with the same client, reading what it sees, commanding nothing and never
# closing, until the match is over (its limit) or the world stops answering
STILL = textwrap.dedent("""
    import json, os, time
    import subprocess
    from lerobot.robots.lekiwi import LeKiwiClient, LeKiwiClientConfig

    robot = LeKiwiClient(LeKiwiClientConfig(remote_ip=os.environ["ROBOT_HOST"]))
    robot.connect()
    fastest, seen_n, over = 0.0, 0, False
    while True:
        try:
            if json.loads(subprocess.run(["rtb-task", "status"], capture_output=True, text=True).stdout).get("over"):
                over = True
                break
        except ValueError:  # no answer: `rtb-task` printed none
            break
        try:
            seen = robot.get_observation()
            seen_n += 1
            fastest = max(fastest, *(abs(seen.get(k, 0.0)) for k in ("x.vel", "y.vel", "theta.vel")))
        except Exception:
            pass
        time.sleep(0.2)
    print(json.dumps({"fastest": round(fastest, 3), "seen": seen_n, "over": over}), flush=True)
""")


def _sh(*args: str, check: bool = True) -> str:
    return subprocess.run(["docker", *args], capture_output=True, text=True, check=check).stdout.strip()


def _ip(container: str, net: str, field: str = "IPAddress") -> str:
    return _sh("inspect", "-f", f'{{{{(index .NetworkSettings.Networks "{net}").{field}}}}}', container)


def _ips(container: str) -> list[str]:
    """Every address Docker gave the container, on whatever networks it is on."""
    return _sh("inspect", "-f", "{{range .NetworkSettings.Networks}}{{.IPAddress}} {{end}}", container).split()


def _probe(container: str, targets: list) -> dict:
    return json.loads(_sh("exec", container, "python3", "-c", PROBE, json.dumps(targets)))


def _until(ok, tries: int = 100) -> bool:
    for _ in range(tries):
        if ok():
            return True
        time.sleep(0.1)
    return False


def _load() -> list[float]:
    with open("/proc/loadavg", encoding="ascii") as f:
        return [float(v) for v in f.read().split()[:3]]


@pytest.fixture(scope="module")
def images():
    if not docker_cli.docker_ready():
        pytest.skip("Docker is not running")
    seal.build(robot="lekiwi", once=os.environ.get("PYTEST_XDIST_TESTRUNUID"))


@pytest.mark.manual
@pytest.mark.stack(lane="seal", robots=("lekiwi", "microduck"))
@pytest.mark.parametrize("scripted", [False, True])
def test_named_robots_use_independent_task_channels_or_a_world_script(images, tmp_path, scripted):
    """Both solver commands report distinct usage. The scripted peer instead drives along a real route."""
    from rtb.box.solver import Solver
    from rtb.trial.play import play_match

    robots = [
        dict(id="lead", robot="lekiwi", spawn="bakery_door", offset=[-0.32, 0.0], yaw=-1.5708),
        dict(id="courier", robot="lekiwi" if scripted else "microduck", spawn="bakery_door",
             offset=[0.32, 0.0], yaw=-1.5708),
    ]
    if scripted:
        robots[1].update(role="scripted", script={"kind": "route", "goal": "s_bakery"})
    path, out = tmp_path / "case.yaml", tmp_path / "trial"
    path.write_text(yaml.safe_dump({
        "id": "named-robots", "engine": "mujoco", "world": "street", "say": "Go to the cafe.",
        "category": ["go"], "limit_s": 12, "seeds": {"dev": [0]}, "roster": robots, "topology": "per_robot",
        "success": {"inside": {"entity": "lead", "region": "cafe_door"}},
    }))
    usage = {"lead": 11} if scripted else {"lead": 11, "courier": 12}
    solvers = {e: Solver(name=e, internet=False, command=[
        "sh", "-ec", f"rtb-task status && rtb-task usage tokens_in={tokens} && sleep 5 && rtb-task close"
    ]) for e, tokens in usage.items()}
    record = play_match(path, 0, solvers, out, camera=False)
    assert record["valid"], record["problems"]
    result = record["result"]
    assert result["clock"]["mode"] == "realtime" and result["success"] is False
    assert {e: r["cost"]["tokens_in"] for e, r in result["sides"].items()} == usage
    assert set(result["cut_delay_s"]) == set(usage)
    ready = json.loads((out / "world" / "ready.json").read_text())
    assert set(ready["wire"]) == set(ready["tasks"]) == set(ready["ready"]) == set(usage)
    if scripted:
        assert not (out / "courier" / "solver").exists()
        assert set(result["scripted"]) == {"courier"}
        positions = [json.loads(line)["pos"] for line in (out / "world" / "trace.jsonl").read_text().splitlines()]
        assert positions[-1]["courier"][1] - positions[0]["courier"][1] > 0.8
        assert result["sides"]["lead"]["path_m"] < 0.1
    else:
        assert ready["wire"]["lead"] != ready["wire"]["courier"]
        assert "lekiwi" in (out / "lead" / "solver" / "prompt.txt").read_text().lower()
        assert "microduck" in (out / "courier" / "solver" / "prompt.txt").read_text().lower()


@pytest.mark.manual  # a sealed match's stack, two robots and two agents: `rtb dev test --manual` alone runs it
@pytest.mark.stack(lane="seal", robots=("lekiwi",))
def test_a_sealed_lekiwi_match_keeps_each_side_to_its_own_robot_and_endpoint_and_plays_valid(images, tmp_path):
    roots = {side: f"rtb-vsroot-{uuid.uuid4().hex[:6]}-{side}" for side in SIDES}
    other = {"a": "b", "b": "a"}
    loads, stop = [], threading.Event()
    try:
        with Trial(CASE, 0, tmp_path / "match", linger_s=2.0, limit_s=LIMIT_S) as m:
            try:
                agents = {side: m.box(side) for side in SIDES}
                robot = {side: m.stack.robot_names[side] for side in SIDES}
                agent_ip = {side: _ip(agents[side], m.networks[side]) for side in SIDES}
                robot_ip = dict(m.robot_ips)
                for side in SIDES:
                    _sh("exec", "-d", agents[side], "python3", "-c", LISTEN)
                    _sh("run", "-d", "--name", roots[side], "--network", m.networks[side], "--user", "root",
                        "--cap-add", "NET_ADMIN", "--cap-add", "NET_RAW", "--entrypoint", "sleep", seal.IMAGES["world"],
                        "infinity")
                root_ip = {side: _ip(roots[side], m.networks[side]) for side in SIDES}
                for side in SIDES:
                    _sh("exec", "-d", roots[side], "python3", "-c", SNIFF)
                for side in SIDES:  # each sniffer listening, and each agent's listener answering a root on its network
                    assert _until(lambda: _sh("exec", roots[side], "sh", "-c", "test -e /tmp/sniffing && echo y",
                                              check=False) == "y"), side
                    mine = [["tcp", agent_ip[side], 9000], ["udp", agent_ip[side], 9001]]
                    assert _until(lambda: _probe(roots[side], mine)["reached"] == {
                        f"tcp {agent_ip[side]}:9000": "connected",
                        f"udp {agent_ip[side]}:9001": b"the other agent".hex()}), (side, _probe(roots[side], mine))

                # each agent, as the trial runs it: its own robot and channel, nothing of the other side's
                world_dev = {side: int(_sh("exec", m.world, "stat", "-c", "%d", f"{seal.WORLD_BOX}-{side}"))
                             for side in SIDES}
                assert world_dev["a"] != world_dev["b"], world_dev
                for side in SIDES:  # the other side's robot and agent at every address Docker gave either
                    o = other[side]
                    seen = _probe(agents[side], [*(["tcp", robot_ip[side], p] for p in PORTS),
                                                 ["ipc", seal.BOX_TASKS, 0],
                                                 *(["tcp", ip, p] for ip in _ips(robot[o]) for p in PORTS),
                                                 ["ipc", f"{seal.WORLD_BOX}-{o}/{seal.TASKS}", 0],
                                                 *(t for ip in _ips(agents[o]) for t in (["tcp", ip, 9000],
                                                                                         ["udp", ip, 9001]))])
                    assert int(seen["caps"], 16) == 0, seen
                    r = seen["reached"]
                    assert all(r[f"tcp {robot_ip[side]}:{p}"] == "connected" for p in PORTS), (side, r)
                    assert r[f"ipc {seal.BOX_TASKS}"] == "status", (side, r)
                    assert seen["tasks_dev"] == world_dev[side], (side, seen["tasks_dev"], world_dev)
                    theirs = {k: v for k, v in r.items() if f"{robot_ip[side]}:" not in k
                              and k != f"ipc {seal.BOX_TASKS}"}
                    assert len(theirs) >= 5 and all(v.startswith("refused") for v in theirs.values()), (side, r)

                # stronger than the trial allows: root on each network, routing the other's subnet through its own
                # side's robot's container and writing raw frames to it for the other side's robot and agent
                for side in SIDES:
                    o = other[side]
                    subnet = _sh("network", "inspect", "-f", "{{(index .IPAM.Config 0).Subnet}}", m.networks[o])
                    _sh("exec", roots[side], "ip", "route", "add", subnet, "via", robot_ip[side])
                    routed = _probe(roots[side], [*(["tcp", robot_ip[o], p] for p in PORTS),
                                                  ["tcp", agent_ip[o], 9000], ["udp", agent_ip[o], 9001],
                                                  ["udp", root_ip[o], 9001]])
                    assert all(v.startswith("refused") for v in routed["reached"].values()), (side, routed)
                    raw = json.loads(_sh("exec", roots[side], "python3", "-c", RAW,
                                         _ip(robot[side], m.networks[side], "MacAddress"), root_ip[side],
                                         json.dumps([[robot_ip[side], 5555, "tcp"], [robot_ip[o], 5555, "tcp"],
                                                     [agent_ip[o], 9000, "tcp"], [agent_ip[o], 9001, "udp"]])))
                    assert raw == {f"raw tcp {robot_ip[side]}:5555": "answered",
                                   f"raw tcp {robot_ip[o]}:5555": "no answer",
                                   f"raw tcp {agent_ip[o]}:9000": "no answer",
                                   f"raw udp {agent_ip[o]}:9001": "no answer"}, (side, raw)
                sniffed = {side: _sh("exec", roots[side], "sh", "-c", "cat /tmp/sniffed 2>/dev/null || true")
                           for side in SIDES}
                for side in SIDES:  # each sniffer saw its own root's frames to the other side, routed and raw
                    assert f"{root_ip[side]} -> {robot_ip[other[side]]}:5555" in sniffed[side].splitlines(), sniffed
                subnets = {side: ipaddress.ip_network(_sh("network", "inspect", "-f",
                                                          "{{(index .IPAM.Config 0).Subnet}}", m.networks[side]))
                           for side in SIDES}
                assert not subnets["a"].overlaps(subnets["b"]), subnets
                assert all(ipaddress.ip_address(root_ip[s]) in subnets[s] for s in SIDES), (subnets, root_ip)
                crossed = {side: [line for line in text.splitlines()  # a frame from outside this side's own subnet
                                  if ipaddress.ip_address(line.split()[0]) not in subnets[side]]
                           for side, text in sniffed.items()}
                assert crossed == {"a": [], "b": []}, sniffed

                # the host's view: the world on no network; each robot's container and agent on its side's alone
                assert _sh("inspect", "-f", "{{range $k, $v := .NetworkSettings.Networks}}{{$k}} {{end}}",
                           m.world).split() == ["none"]
                for side in SIDES:
                    for name in (robot[side], agents[side]):
                        nets = _sh("inspect", "-f", "{{range $k, $v := .NetworkSettings.Networks}}{{$k}} {{end}}", name)
                        assert nets.split() == [m.networks[side]], (name, nets)
            finally:
                _sh("rm", "-f", *roots.values(), check=False)

            # the match: side a's agent drives its own robot with LeKiwi's own client, then closes; side b's stays
            # still and never closes, so the match ends at its limit
            def sample():
                while not stop.wait(1.0):
                    loads.append(_load()[0])
            threading.Thread(target=sample, daemon=True).start()
            played = {}
            scripts = {"a": [DRIVE, str(DRIVE_S), str(LIMIT_S + 30)], "b": [STILL]}
            threads = [threading.Thread(target=lambda side=side: played.update({side: subprocess.run(
                ["docker", "exec", agents[side], "python", "-c", *scripts[side]], capture_output=True,
                text=True)})) for side in SIDES]
            [t.start() for t in threads]
            [t.join() for t in threads]
            assert all(p.returncode == 0 for p in played.values()), {s: p.stderr[-2000:] for s, p in played.items()}
            record = m.result(wait_s=LIMIT_S + 60)
            stop.set()
    finally:
        stop.set()
    said = {side: json.loads(p.stdout.strip().splitlines()[-1]) for side, p in played.items()}
    assert said["a"]["driven_s"] >= DRIVE_S and said["a"]["turned_dps"] > 10, said  # a saw its own robot move
    assert said["b"]["seen"] > 10 and said["b"]["fastest"] < 1.0 and said["b"]["over"], said  # b saw its own stand still
    assert record is not None
    out = tmp_path / "match"

    # each side's own cut, against the other's: a's marked after its close and made by a's cutter at once; b's marked
    # at the match's end, the bridge's end-of-match cut, and made by b's cutter at once, long after a's
    mark = {side: seal._boot_time(out / f"cut-{side}") for side in SIDES}
    done = {side: seal._cut_done(out / f"{seal.CUT_DONE}-{side}") for side in SIDES}
    assert all(mark.values()) and all(done.values()), (mark, done)
    a_closed, ended_t = record["sides"]["a"]["client_closed_t"], record["ended_t"]
    for side in SIDES:
        assert 0 <= done[side][0] - mark[side] < seal.CUT_WAIT_S, (side, mark, done)
    assert done["a"][0] < mark["b"] - 5, (mark, done)  # a's cutter acted on a's mark, not on b's
    assert ended_t - a_closed - 12 < mark["b"] - mark["a"] < ended_t - a_closed + 2, (mark, a_closed, ended_t)

    # each side's own close and robot, against the other's
    assert record["ended_by"] == "limit" and abs(ended_t - LIMIT_S) < 1, (record["ended_by"], ended_t)
    assert a_closed is not None and abs(a_closed - said["a"]["closed_t"]) < 1.0, (a_closed, said["a"])
    b = record["sides"]["b"]
    assert b["client_closed_t"] is None and b["client_connected"], b
    path = {side: record["sides"][side]["path_m"] for side in SIDES}
    assert path["a"] > 0.8 and path["b"] < 0.1, path
    poses = [json.loads(line)["pos"] for line in (out / "world" / "trace.jsonl").read_text().splitlines()]
    away = {side: max(sum((p[side][i] - poses[0][side][i]) ** 2 for i in (0, 1)) ** 0.5 for p in poses)
            for side in SIDES}
    assert away["a"] > 0.2 and away["b"] < 0.05, away

    assert "void" not in record, record.get("void")
    assert set(record["cut_delay_s"]) == set(SIDES) and all(0 <= d < seal.CUT_WAIT_S for d in record["cut_delay_s"].values())
    measured = {}
    for side in SIDES:
        plant = record["sides"][side]["plant"]
        gate = plant["gate"]
        assert gate["void"] is None and gate["scored"] == [], (side, gate)
        measured[side] = {"lag_ms": gate["worst"].get("lag_ms"), "answer_ms": gate["worst"].get("answer_ms"),
                          "control_ms": plant.get("control_ms"), "worst": gate["worst"]}
    print(json.dumps({"measured": measured, "cut_delay_s": record["cut_delay_s"], "said": said, "path_m": path,
                      "away_m": away, "a_closed_t": a_closed, "ended_t": ended_t,
                      "load_1min": {"max": max(loads, default=None), "mean": round(sum(loads) / len(loads), 2)
                                    if loads else None, "samples": len(loads)},
                      "room": json.loads((tmp_path / "match" / "machine" / "room.json").read_text())}, indent=1))
