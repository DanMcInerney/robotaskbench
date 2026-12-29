"""The seal of a match (rtb/trial/trial.py): one match of two X500s (tests/fixtures/v02.yaml: rise and hold over the
bakery's door), booted once. Nothing crosses between its sides, and it is played on its wires."""

import hashlib
import textwrap
from pathlib import Path

import pytest
from budgets import TEST_CLIENT
from sides import ACROSS, at_once, nothing_crosses, sh

from rtb.core.agents import AGENTS
from rtb.core.case import load_case
from rtb.core.runner import run_match
from rtb.fake.plant import KinematicPlant
from rtb.hosts import docker_cli
from rtb.trial import trial as seal
from rtb.trial.trial import Trial

FIX = Path(__file__).resolve().parent / "fixtures"
RADIO = 14550  # each side's drone's MAVLink, at the world's address on its own network
STREAM = 19860  # each side's drone's camera, beside it
PICTURES = 5

# Side a's agent flies its own drone with unmodified MAVSDK up to 1.4 m, over the door, and holds it there until the
# match is over; b's connects to its own and leaves it on the ground. Each reads the first PICTURES of its own camera.
PLAY = textwrap.dedent("""
    import hashlib, json, os, subprocess, sys, threading, time, urllib.request
    from mavsdk import ComponentType, Configuration, Mavsdk
    from mavsdk.plugins.action import Action
    from mavsdk.plugins.offboard import Offboard, VelocityBodyYawspeed
    from mavsdk.plugins.telemetry import Telemetry

    host, flies, pictures, tops = os.environ["ROBOT_HOST"], sys.argv[1] == "fly", [], []

    def over():
        return json.loads(subprocess.run(["rtb-task", json.dumps({"op": "status"})], capture_output=True, text=True).stdout)["over"]

    def camera():
        data = b""
        with urllib.request.urlopen("http://" + host + ":19860/stream.mjpeg", timeout=20) as stream:
            while len(pictures) < int(sys.argv[2]):
                data += stream.read1(65536)
                while b"\\xff\\xd9" in data:
                    part, data = data.split(b"\\xff\\xd9", 1)
                    pictures.append(hashlib.sha256(part[part.index(b"\\xff\\xd8"):] + b"\\xff\\xd9").hexdigest())

    reader = threading.Thread(target=camera, daemon=True)
    reader.start()
    sdk = Mavsdk(Configuration.create_with_component_type(ComponentType.GROUND_STATION))
    sdk.add_any_connection("udpout://" + host + ":14550")
    drone = sdk.first_autopilot(10)
    telemetry, action, offboard = Telemetry(drone), Action(drone), Offboard(drone)
    until = time.monotonic() + 60

    def go(ok, forward=0.0, down=0.0):
        while not ok():
            assert time.monotonic() < until, telemetry.health()
            up = -telemetry.position_velocity_ned().position.down_m
            if up == up:  # MAVSDK's is not a number until the drone's first
                tops.append(up)
            if flies:
                offboard.set_velocity_body(VelocityBodyYawspeed(forward, 0.0, down, 0.0))
            time.sleep(0.05)

    go(lambda: telemetry.health().is_local_position_ok)
    if flies:
        began = time.monotonic()
        go(lambda: time.monotonic() > began + 1.3)  # PX4 wants setpoints for a second before it takes offboard
        offboard.start()
        action.arm()
        ground = tops[-1]
        go(lambda: tops and tops[-1] - ground > 1.2, down=-0.7)
        began = time.monotonic()
        go(lambda: time.monotonic() > began + 3.2, forward=0.5)
    ended = threading.Event()
    threading.Thread(target=lambda: ([time.sleep(0.2) for _ in iter(over, True)], ended.set()), daemon=True).start()
    go(ended.is_set)
    reader.join(timeout=20)
    print(json.dumps({"rose": round(max(tops) - tops[0], 2), "pictures": pictures}), flush=True)
""")


def _listening(world: str, table: str, state: str) -> set[str]:
    """The world's sockets in /proc/net/<table> in `state` (0A: TCP listening; 07: UDP bound), as address:port in its
    hex, the address little-endian."""
    rows = sh("exec", world, "cat", f"/proc/net/{table}").splitlines()[1:]
    return {row.split()[1] for row in rows if row.split()[3] == state}


def _hex(ip: str, port: int) -> str:
    return f"{bytes(map(int, reversed(ip.split('.')))).hex().upper()}:{port:04X}"


@pytest.fixture(scope="module")
def images():
    if not docker_cli.docker_ready():
        pytest.skip("Docker is not running")
    seal.build()


@pytest.mark.stack
def test_a_sealed_match_keeps_each_side_to_its_own_drone_agent_and_endpoint_and_is_played_on_its_wires(images, tmp_path):
    form = run_match(KinematicPlant(), load_case(FIX / "v01.yaml"), 0, AGENTS["do-nothing"](), AGENTS["do-nothing"]())
    out = tmp_path / "match"
    with Trial(FIX / "v02.yaml", 0, out, linger_s=2.0, first_word_s=90, share=TEST_CLIENT) as m:
        agents, ip = {side: m.box(side) for side in "ab"}, {side: m.sides[side].address for side in "ab"}
        answered = nothing_crosses(m, agents, dict.fromkeys("ab", m.world), (("udp", RADIO), ("tcp", STREAM)))
        for side in "ab":
            assert answered[side][f"udp {ip[side]}:{RADIO}"].startswith("fd"), answered  # its drone's own MAVLink 2
        assert sh("exec", m.world, "cat", "/proc/sys/net/ipv4/ip_forward") == "0"  # it is on both sides' networks
        for table, state, port in (("udp", "07", RADIO), ("tcp", "0A", STREAM)):  # each on its side's address alone
            at = {a for a in _listening(m.world, table, state) if a.endswith(f":{port:04X}")}
            assert at == {_hex(ip[s], port) for s in "ab"}, at

        said = at_once(agents, {"a": [PLAY, "fly", str(PICTURES)], "b": [PLAY, "stay", str(PICTURES)]})
        record = m.result(wait_s=60)
    assert said["a"]["rose"] > 1.0 and said["b"]["rose"] < 0.4, {side: said[side]["rose"] for side in "ab"}
    drawn = {side: {hashlib.sha256(f.read_bytes()).hexdigest() for f in (out / side / "eyes" / "front").glob("*.jpg")}
             for side in "ab"}
    for side, other in ACROSS:  # each agent's pictures are its own camera's, and none the other's
        got = set(said[side]["pictures"])
        assert len(said[side]["pictures"]) == PICTURES and got <= drawn[side] and not got & drawn[other], side
    assert record is not None and "void" not in record, record
    assert (record["outcome"], record["decided_by"]) == ("a", "first_success"), {k: record.get(k) for k in form}
    assert set(form) <= set(record), set(form) - set(record)
    for side in "ab":
        assert set(form["sides"][side]) <= set(record["sides"][side])
        assert record["sides"][side]["plant"]["host"]["link"] == "wire", record["sides"][side]["plant"]
    assert record["sides"]["a"]["success"] and not record["sides"]["b"]["success"]
