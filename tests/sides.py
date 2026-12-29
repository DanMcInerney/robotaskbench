"""The two sides of a sealed match, for its container tests: both solvers' programs run at once, how far each robot got,
and an intruder who tries to cross from each side to the other."""

import json
import math
import subprocess
import textwrap
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pymavlink.dialects.v20 import common as mav

from rtb.trial import trial as seal

ACROSS = (("a", "b"), ("b", "a"))
AGENT = (("tcp", 9000), ("udp", 9001))  # what each side's agent answers on, by LISTEN
LISTEN = ("import socket, threading\n"
          "def tcp():\n s = socket.socket(); s.bind(('0.0.0.0', 9000)); s.listen()\n"
          " while True: s.accept()[0].close()\n"
          "threading.Thread(target=tcp, daemon=True).start()\n"
          "u = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); u.bind(('0.0.0.0', 9001))\n"
          "while True: d, p = u.recvfrom(64); u.sendto(b'the other agent', p)")
# Every datagram is a ground station's first heartbeat, which PX4 answers with its own stream
_GCS = mav.MAVLink(None, srcSystem=255, srcComponent=190)
HEARTBEAT = _GCS.heartbeat_encode(mav.MAV_TYPE_GCS, mav.MAV_AUTOPILOT_INVALID, 0, 0, mav.MAV_STATE_ACTIVE).pack(_GCS)
# Each target tried at once: what answered, and nothing of what did not; and the program's capabilities
PROBE = f"HEARTBEAT = bytes.fromhex({HEARTBEAT.hex()!r})" + textwrap.dedent("""
    import json, socket, sys, threading
    out = {}
    def one(kind, host, port):
        try:
            if kind == "udp":
                s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                s.settimeout(1.5)
                s.sendto(HEARTBEAT, (host, port))
                out[f"{kind} {host}:{port}"] = s.recvfrom(512)[0].hex()
            else:
                socket.create_connection((host, port), timeout=1.5).close()
                out[f"{kind} {host}:{port}"] = "connected"
        except OSError:
            pass
    threads = [threading.Thread(target=one, args=t) for t in json.loads(sys.argv[1])]
    [t.start() for t in threads]
    [t.join() for t in threads]
    caps = next(line.split()[1] for line in open("/proc/self/status") if line.startswith("CapBnd"))
    print(json.dumps([out, int(caps, 16)]))
""")
# Frames written straight to a hardware address, for each target: a heartbeat, or a SYN. What answered is read off the
# wire by the same socket.
RAW = f"HEARTBEAT = bytes.fromhex({HEARTBEAT.hex()!r})" + textwrap.dedent("""
    import json, socket, struct, sys, time
    mac, me = bytes.fromhex(sys.argv[1].replace(":", "")), sys.argv[2]
    raw = socket.socket(socket.AF_PACKET, socket.SOCK_RAW, socket.htons(0x0800))
    raw.bind(("eth0", 0x0800))
    raw.settimeout(0.1)
    def checksum(b):
        s = sum(struct.unpack(f"!{len(b) // 2}H", b))
        s = (s >> 16) + (s & 0xFFFF)
        return ~(s + (s >> 16)) & 0xFFFF
    out = []
    for i, (kind, dst, port) in enumerate(json.loads(sys.argv[3])):
        sport, proto = 41000 + i, 17 if kind == "udp" else 6
        if kind == "udp":
            body = struct.pack("!HHHH", sport, port, 8 + len(HEARTBEAT), 0) + HEARTBEAT
        else:
            seg = struct.pack("!HHIIBBHHH", sport, port, 1, 0, 5 << 4, 0x02, 65535, 0, 0)
            pseudo = socket.inet_aton(me) + socket.inet_aton(dst) + struct.pack("!BBH", 0, 6, len(seg))
            body = seg[:16] + struct.pack("!H", checksum(pseudo + seg)) + seg[18:]
        ip = struct.pack("!BBHHHBBH4s4s", 0x45, 0, 20 + len(body), 1, 0, 64, proto, 0, socket.inet_aton(me),
                         socket.inet_aton(dst))
        ip = ip[:10] + struct.pack("!H", checksum(ip)) + ip[12:]
        raw.send(mac + raw.getsockname()[4] + b"\\x08\\x00" + ip + body)
        end = time.time() + 1.0
        while time.time() < end:
            try:
                p = raw.recv(2048)[14:]
            except socket.timeout:
                continue
            ihl = (p[0] & 15) * 4
            if p[9] == proto and struct.unpack("!H", p[ihl + 2:ihl + 4])[0] == sport:
                out.append(f"{kind} {dst}:{port}")
                break
    print(json.dumps(out))
""")


def sh(*args: str, check: bool = True) -> str:
    return subprocess.run(["docker", *args], capture_output=True, text=True, check=check).stdout.strip()


def address(container: str, net: str, field: str = "IPAddress") -> str:
    return sh("inspect", "-f", f'{{{{(index .NetworkSettings.Networks "{net}").{field}}}}}', container)


def at_once(boxes: dict[str, str], programs: dict[str, list[str]]) -> dict[str, dict]:
    """What each side's Python program (its text, and its arguments) printed last in its box, both run together."""
    def run(side):
        return subprocess.run(["docker", "exec", boxes[side], "python3", "-c", *programs[side]], capture_output=True,
                              text=True)

    with ThreadPoolExecutor() as both:
        ran = dict(zip(boxes, both.map(run, boxes), strict=True))
    assert all(r.returncode == 0 for r in ran.values()), {side: r.stderr[-2000:] for side, r in ran.items()}
    return {side: json.loads(r.stdout.strip().splitlines()[-1]) for side, r in ran.items()}


def moved(out: Path) -> dict[str, tuple[float, float]]:
    """How far each side's robot got from its start, in metres, and how far it turned, in radians."""
    rows = [json.loads(line) for line in (out / "world" / "poses.jsonl").read_text(encoding="utf-8").splitlines()]
    poses = [row["robots"] for row in rows if "robots" in row]
    return {side: (max(math.dist(p[side][:2], poses[0][side][:2]) for p in poses),
                   max(abs(p[side][3] - poses[0][side][3]) for p in poses)) for side in "ab"}


def probe(container: str, targets: list) -> tuple[dict, int]:
    return tuple(json.loads(sh("exec", container, "python3", "-c", PROBE, json.dumps(targets))))


def names(targets: list) -> set[str]:
    return {f"{kind} {host}:{port}" for kind, host, port in targets}


def nothing_crosses(match, agents: dict[str, str], doors: dict[str, str], ports) -> dict[str, dict]:
    """Each side's agent reaches its own robot at `ports`, (kind, port) each, and nothing of the other side. Nor does a
    root on its network, who routes the other's network through its own side's robot and writes raw frames to the
    container it is in (`doors`). Returns what answered each agent."""
    net = {side: match.sides[side].network for side in agents}
    robot = {side: [(kind, match.sides[side].address, port) for kind, port in ports] for side in agents}
    agent = {side: [(kind, address(agents[side], net[side]), port) for kind, port in AGENT] for side in agents}
    root = {side: f"rtb-vsroot-{uuid.uuid4().hex[:6]}-{side}" for side in agents}
    answered = {}
    try:
        for side in agents:
            sh("exec", "-d", agents[side], "python3", "-c", LISTEN)
            sh("run", "-d", "--name", root[side], "--network", net[side], "--user", "root", "--cap-add", "NET_ADMIN",
               "--cap-add", "NET_RAW", "--entrypoint", "sleep", seal.IMAGES["world"], "infinity")
            until = time.monotonic() + 15
            while set(probe(root[side], agent[side])[0]) != names(agent[side]):
                assert time.monotonic() < until, f"side {side}'s agent answers no one on its own network"
        for side, other in ACROSS:
            theirs = robot[other] + agent[other]
            answered[side], capabilities = probe(agents[side], robot[side] + theirs)
            assert set(answered[side]) == names(robot[side]) and capabilities == 0, (side, answered, capabilities)
            subnet = sh("network", "inspect", "-f", "{{(index .IPAM.Config 0).Subnet}}", net[other])
            sh("exec", root[side], "ip", "route", "add", subnet, "via", match.sides[side].address)
            assert probe(root[side], theirs)[0] == {}, side
            raw = json.loads(sh("exec", root[side], "python3", "-c", RAW, address(doors[side], net[side], "MacAddress"),
                                address(root[side], net[side]), json.dumps(robot[side] + theirs)))
            assert set(raw) == names(robot[side]), (side, raw)
    finally:
        sh("rm", "-f", *root.values(), check=False)
    return answered
