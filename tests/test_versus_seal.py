"""The seal of a match: one sealed match of two Crazyflies
(tests/fixtures/v02.yaml, sv-race-air shortened to a rise and hold over the bakery's door), booted once, on which every
claim that needs the real seal is checked together.

Both drones carry the launcher deck and the camera stream. From inside each agent's container, as the seal runs it,
both ways: it reaches its own bridge endpoint, its own drone's radio (a cflib scan answered on UDP 19850 at
`ROBOT_HOST`) and its own drone's camera stream (TCP 19860), and not the other side's endpoint, radio or stream, or the
other agent; and it holds no capability. Then two stronger attackers than the seal allows, a root container
with NET_ADMIN and NET_RAW on each network. One routes the other network's subnet through the world and writes raw frames to the world's own hardware
address for its address on the other network, to the other side's radio, camera stream and agent; a datagram of
either that the world forwarded would be seen on the other network's wire by the root container there, whose sniffer
is shown to see its own container's frames, as each agent's listener is shown to answer a root on its own network.
None gets through. The world's forwarding is off, and its bridge, both
radios and both streams listen on each side's own address and nowhere else.

Last, the match is played: side a's agent fires its launcher once and flies its drone up over the door with unmodified
cflib and holds it there, side b's connects to its own drone and leaves it on the ground; each reads its own camera
stream meanwhile. a's launcher logs one shot and b's none; each agent's pictures are its own side's recorded frames
(a/eyes/front, b/eyes/front, each drawn as a part of its own) and none of the other's; a wins at its own success, and
the world's record has the form of `runner.run_match`'s.
"""

import hashlib
import json
import subprocess
import textwrap
import threading
import time
import uuid
from pathlib import Path

import pytest

from rtb.core.agents import AGENTS
from rtb.core.case import load_case
from rtb.core.runner import run_match
from rtb.fake.plant import KinematicPlant
from rtb.hosts import docker_cli
from rtb.trial import trial as seal
from rtb.trial.trial import Trial
from rtb.testing.budgets import TEST_CLIENT

FIX = Path(__file__).resolve().parent / "fixtures"
CASE = FIX / "v02.yaml"
RADIO = 19850  # each side's drone's port, at the world's address on its own network
STREAM = 19860  # each side's drone's camera stream, beside it
STREAM_PARTS = 5

LISTEN = ("import socket, threading\n"
          "def tcp():\n s = socket.socket(); s.bind(('0.0.0.0', 9000)); s.listen()\n"
          " while True: s.accept()[0].close()\n"
          "threading.Thread(target=tcp, daemon=True).start()\n"
          "u = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); u.bind(('0.0.0.0', 9001))\n"
          "while True: d, p = u.recvfrom(64); u.sendto(b'the other agent', p)")
# Every probe at once, each one's outcome: what answered, or why nothing did. A UDP probe is cflib's scan (one byte,
# 0xff), which a drone's wire answers in kind and which takes no link from its client
PROBE = textwrap.dedent("""
    import json, socket, sys, threading
    out = {}
    def one(kind, host, port):
        try:
            if kind == "udp":
                s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                s.settimeout(1.5)
                s.sendto(b"\\xff", (host, port))
                got = s.recvfrom(256)[0].hex()
            else:
                socket.create_connection((host, port), timeout=1.5).close()
                got = "connected"
        except OSError as e:
            got = f"refused: {type(e).__name__}"
        out[f"{kind} {host}:{port}"] = got
    threads = [threading.Thread(target=one, args=t) for t in json.loads(sys.argv[1])]
    [t.start() for t in threads]
    [t.join() for t in threads]
    caps = next(line.split()[1] for line in open("/proc/self/status") if line.startswith("CapBnd"))
    print(json.dumps({"reached": out, "caps": caps}))
""")
SNIFF = textwrap.dedent("""
    # every IPv4 frame on this container's wire, in or out, for UDP 9001 or 19850 or TCP 7555 or 19860, before its own
    # stack sees it; /tmp/sniffing once it listens. Every protocol's (ETH_P_ALL), since a socket bound to IPv4's alone
    # is given only the frames that come in, and this one must see its own container's going out too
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
        if (p[9], port) in ((17, 9001), (6, 7555), (17, 19850), (6, 19860)):
            with open("/tmp/sniffed", "a") as f:
                f.write(f"{socket.inet_ntoa(p[12:16])} -> {socket.inet_ntoa(p[16:20])}:{port}\\n")
""")
RAW = textwrap.dedent("""
    # Ethernet frames written straight to the world's hardware address, each to (dst, port, kind), from this
    # container's own address: for udp cflib's scan, for tcp a SYN (the camera stream's first segment); an answer (any
    # datagram or segment back to the frame's source port) is read off the wire by the same socket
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
            body = struct.pack("!HHHH", sport, port, 9, 0) + b"\\xff"  # the scan alone, which takes no drone's link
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
# Side a's agent: its own drone over unmodified cflib, one shot of its launcher, then up to 0.6 m where it is and held
# there until the world says the match is over; side b's: its own drone connected and left on the ground. Each logs its
# launcher's shot count, reads its own camera stream (the first STREAM_PARTS pictures' SHA-256) as a stock MJPEG client
# does, and asks its world's `status` as it goes.
PLAY = textwrap.dedent("""
    import hashlib, json, os, socket, sys, threading, time
    import cflib.crtp, subprocess
    from cflib.crazyflie import Crazyflie
    from cflib.crazyflie.log import LogConfig
    from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
    flies = sys.argv[1] == "fly"
    def status():
        return json.loads(subprocess.run(["rtb-task", json.dumps({"op": "status"})], capture_output=True, text=True).stdout)
    seen, lock, pictures = {}, threading.Lock(), []
    def logged(t_ms, data, block):
        with lock:
            seen.update(data)
            if "launcher.shots" in data:
                seen["shots_max"] = max(seen.get("shots_max", 0), data["launcher.shots"])
    def stream():
        c = socket.create_connection((os.environ["ROBOT_HOST"], 19860), timeout=20)
        c.sendall(b"GET /stream HTTP/1.0\\r\\n\\r\\n")
        f = c.makefile("rb")
        while f.readline() != b"\\r\\n":
            pass
        while len(pictures) < int(sys.argv[2]):
            f.readline(); f.readline()
            size = int(f.readline().split(b":")[1])
            f.readline()
            pictures.append(hashlib.sha256(f.read(size)).hexdigest())
            f.readline()
    reader = threading.Thread(target=stream, daemon=True)
    reader.start()
    cflib.crtp.init_drivers()
    with SyncCrazyflie(f"udp://{os.environ['ROBOT_HOST']}:19850", cf=Crazyflie(rw_cache="/tmp/cf")) as scf:
        block = LogConfig("pose", 100)
        block.add_variable("stateEstimate.z")
        block.add_variable("launcher.shots")
        block.data_received_cb.add_callback(logged)
        scf.cf.log.add_config(block)
        block.start()
        deadline = time.monotonic() + 60
        while not seen and time.monotonic() < deadline:
            time.sleep(0.02)
        if flies:
            scf.cf.param.set_value("launcher.fire", 1)
            while seen.get("shots_max", 0) < 1 and time.monotonic() < deadline:
                time.sleep(0.02)
            scf.cf.high_level_commander.takeoff(0.6, 1.5)
        top = 0.0
        while not status()["over"] and time.monotonic() < deadline:
            with lock:
                top = max(top, seen.get("stateEstimate.z", 0.0))
            time.sleep(0.05)
    reader.join(timeout=20)
    print(json.dumps({"top_z": round(top, 2), "shots": seen.get("shots_max", 0), "pictures": pictures}), flush=True)
""")


def _sh(*args: str, check: bool = True) -> str:
    return subprocess.run(["docker", *args], capture_output=True, text=True, check=check).stdout.strip()


def _ip(container: str, net: str, field: str = "IPAddress") -> str:
    return _sh("inspect", "-f", f'{{{{(index .NetworkSettings.Networks "{net}").{field}}}}}', container)


def _probe(container: str, targets: list) -> dict:
    return json.loads(_sh("exec", container, "python3", "-c", PROBE, json.dumps(targets)))


def _until(ok, tries: int = 50) -> bool:
    """Whether `ok()` came true within `tries` tries, a tenth of a second apart (a container's process starting)."""
    for _ in range(tries):
        if ok():
            return True
        time.sleep(0.1)
    return False


def _listening(world: str, table: str, state: str) -> set[str]:
    """The world's sockets in /proc/net/<table> in `state` (0A: TCP listening; 07: UDP bound), as address:port in its
    hex, the address little-endian."""
    rows = _sh("exec", world, "cat", f"/proc/net/{table}").splitlines()[1:]
    return {row.split()[1] for row in rows if row.split()[3] == state}


def _hex(ip: str, port: int) -> str:
    return f"{bytes(map(int, reversed(ip.split('.')))).hex().upper()}:{port:04X}"


@pytest.fixture(scope="module")
def images():
    if not docker_cli.docker_ready():
        pytest.skip("Docker is not running")
    seal.build()


@pytest.mark.stack(lane="sealhost", robots=("crazyflie",))
def test_a_sealed_match_keeps_each_side_to_its_own_drone_agent_and_endpoint_and_is_played_on_its_wires(images, tmp_path):
    form = run_match(KinematicPlant(), load_case(FIX / "v01.yaml"), 0, AGENTS["do-nothing"](), AGENTS["do-nothing"]())
    roots = [f"rtb-vsroot-{uuid.uuid4().hex[:6]}-{side}" for side in "ab"]
    with Trial(CASE, 0, tmp_path / "match", linger_s=2.0, first_request_timeout_s=90,
                   share=TEST_CLIENT) as m:
        world, ip, other = m.world, m.world_ips, {"a": "b", "b": "a"}
        try:
            agents = {side: m.box(side) for side in "ab"}
            agent_ip = {side: _ip(agents[side], m.networks[side]) for side in "ab"}
            for side in "ab":
                _sh("exec", "-d", agents[side], "python3", "-c", LISTEN)
                _sh("run", "-d", "--name", roots[side == "b"], "--network", m.networks[side], "--user", "root",
                    "--cap-add", "NET_ADMIN", "--entrypoint", "sleep", seal.IMAGES["world"], "infinity")
            root = dict(zip("ab", roots))
            root_ip = {side: _ip(root[side], m.networks[side]) for side in "ab"}
            for side in "ab":
                _sh("exec", "-d", root[side], "python3", "-c", SNIFF)
            for side in "ab":  # each sniffer listening, and each agent's listener answering on its own network
                assert _until(lambda: _sh("exec", root[side], "sh", "-c", "test -e /tmp/sniffing && echo y",
                                          check=False) == "y"), side
                mine = [["tcp", agent_ip[side], 9000], ["udp", agent_ip[side], 9001]]
                assert _until(lambda: _probe(root[side], mine)["reached"] == {
                    f"tcp {agent_ip[side]}:9000": "connected",
                    f"udp {agent_ip[side]}:9001": b"the other agent".hex()}), (side, _probe(root[side], mine))
            # each agent, as the seal runs it: its own endpoint and radio, and nothing of the other side's
            for side in "ab":
                o = other[side]
                seen = _probe(agents[side], [["tcp", ip[side], seal.BRIDGE_PORT], ["udp", ip[side], RADIO],
                                             ["tcp", ip[side], STREAM], ["tcp", ip[o], STREAM],
                                             ["tcp", ip[o], seal.BRIDGE_PORT], ["udp", ip[o], RADIO],
                                             ["tcp", agent_ip[o], 9000], ["udp", agent_ip[o], 9001]])
                assert int(seen["caps"], 16) == 0, seen
                r = seen["reached"]
                assert r[f"tcp {ip[side]}:{seal.BRIDGE_PORT}"].startswith("refused"), r  # the bridge is the world's own
                assert r[f"tcp {ip[side]}:{STREAM}"] == "connected", r  # its own drone's camera stream
                assert r[f"udp {ip[side]}:{RADIO}"] == "ff", r  # its drone answered cflib's scan
                assert all(v.startswith("refused") for k, v in r.items() if ip[side] not in k), (side, r)

            # stronger than the seal allows: root on each network, routing the other's subnet through the world and
            # writing raw frames to the world for its address there; nothing reaches the other side, nor its wire. A
            # probe's "refused" alone could be the lack of a way back; what shows nothing was forwarded is the other
            # side's sniffer, which sees its own root's frames and none from this side's subnet
            for side in "ab":
                o = other[side]
                subnet = _sh("network", "inspect", "-f", "{{(index .IPAM.Config 0).Subnet}}", m.networks[o])
                _sh("exec", root[side], "ip", "route", "add", subnet, "via", ip[side])
                routed = _probe(root[side], [["tcp", ip[o], seal.BRIDGE_PORT], ["udp", ip[o], RADIO],
                                             ["tcp", ip[o], STREAM], ["udp", agent_ip[o], 9001],
                                             ["udp", root_ip[o], 9001]])
                assert all(v.startswith("refused") for v in routed["reached"].values()), (side, routed)
                raw = json.loads(_sh("exec", root[side], "python3", "-c", RAW,
                                     _ip(world, m.networks[side], "MacAddress"), root_ip[side],
                                     json.dumps([[ip[side], RADIO, "udp"], [ip[side], STREAM, "tcp"],
                                                 [ip[o], RADIO, "udp"], [ip[o], STREAM, "tcp"],
                                                 [agent_ip[o], 9001, "udp"]])))
                assert raw == {f"raw udp {ip[side]}:{RADIO}": "answered", f"raw tcp {ip[side]}:{STREAM}": "answered",
                               f"raw udp {ip[o]}:{RADIO}": "no answer", f"raw tcp {ip[o]}:{STREAM}": "no answer",
                               f"raw udp {agent_ip[o]}:9001": "no answer"}, (side, raw)
            sniffed = {side: _sh("exec", root[side], "sh", "-c", "cat /tmp/sniffed 2>/dev/null || true")
                       for side in "ab"}
            for side in "ab":  # each sniffer saw its own root's frames, routed and raw, to the other side
                o = other[side]
                for port in (RADIO, STREAM):
                    assert f"{root_ip[side]} -> {ip[o]}:{port}" in sniffed[side].splitlines(), (side, sniffed[side])
            crossed = {side: [line for line in text.splitlines() if not line.split()[0].startswith(
                agent_ip[side].rsplit(".", 2)[0] + ".")] for side, text in sniffed.items()}
            assert crossed == {"a": [], "b": []}, sniffed

            # the world: forwarding off; the bridge on its own loopback, a port a side, and both radios on each
            # side's own address alone
            assert _sh("exec", world, "cat", "/proc/sys/net/ipv4/ip_forward") == "0"
            tcp = {a for a in _listening(world, "tcp", "0A")
                   if a.endswith((f":{seal.BRIDGE_PORT:04X}", f":{seal.BRIDGE_PORT + 1:04X}"))}
            assert tcp == {_hex("127.0.0.1", seal.BRIDGE_PORT + n) for n in (0, 1)}, tcp
            udp = {a for a in _listening(world, "udp", "07") if a.endswith(f":{RADIO:04X}")}
            assert udp == {_hex(ip[s], RADIO) for s in "ab"}, udp
            streams = {a for a in _listening(world, "tcp", "0A") if a.endswith(f":{STREAM:04X}")}
            assert streams == {_hex(ip[s], STREAM) for s in "ab"}, streams
        finally:
            _sh("rm", "-f", *roots, check=False)

        # the match: a flies its own drone up and holds it; b connects to its own and leaves it down
        played = {}
        threads = [threading.Thread(target=lambda side=side: played.update({side: subprocess.run(
            ["docker", "exec", agents[side], "python", "-c", PLAY, "fly" if side == "a" else "stay",
             str(STREAM_PARTS)],
            capture_output=True, text=True)})) for side in "ab"]
        [t.start() for t in threads]
        [t.join() for t in threads]
        assert all(p.returncode == 0 for p in played.values()), {s: p.stderr[-2000:] for s, p in played.items()}
        record = m.result(wait_s=60)
    said = {side: json.loads(p.stdout.strip().splitlines()[-1]) for side, p in played.items()}
    tops = {side: said[side]["top_z"] for side in "ab"}
    assert tops["a"] > 0.45 and tops["b"] < 0.1, tops
    assert {side: said[side]["shots"] for side in "ab"} == {"a": 1, "b": 0}  # each launcher its own, by its own logs
    drawn = {side: {hashlib.sha256(f.read_bytes()).hexdigest()
                    for f in (tmp_path / "match" / side / "eyes" / "front").glob("*.jpg")} for side in "ab"}
    for side, o in (("a", "b"), ("b", "a")):  # each agent's pictures are its own camera's, and none the other's
        got = set(said[side]["pictures"])
        assert len(said[side]["pictures"]) == STREAM_PARTS and got <= drawn[side] and not got & drawn[o], side
    assert record is not None and "void" not in record, record
    assert (record["outcome"], record["decided_by"]) == ("a", "first_success"), {k: record.get(k) for k in form}
    assert set(form) <= set(record), set(form) - set(record)
    for side in "ab":
        assert set(form["sides"][side]) <= set(record["sides"][side])
        assert record["sides"][side]["plant"]["host"]["link"] == "wire", record["sides"][side]["plant"]
    assert record["sides"]["a"]["success"] and not record["sides"]["b"]["success"]
