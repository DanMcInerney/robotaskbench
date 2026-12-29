"""The AgileX Hunter SE's body and the two instruments fitted to it (rtb/robots/hunter_se/, rtb/kits/rplidar.py and
ublox.py), against the figures their makers publish. Their real drivers read them in tests/test_hunter_se_stack.py."""

from __future__ import annotations

import math
import struct
from collections import deque

import mujoco
import numpy as np
import pytest

from rtb.kits import rplidar, ublox
from rtb.robots.hunter_se import bus
from rtb.robots.hunter_se.body import MODEL, Body
from rtb.robots.hunter_se.kit import Kit

S = 1_000_000_000


class Line:
    """A stream between the physics and the devices process (rtb/hosts/realtime/tables.py), in this one."""

    def __init__(self):
        self.records = deque()

    def put(self, record: bytes) -> bool:
        self.records.append(record)
        return True

    def take(self) -> bytes | None:
        return self.records.popleft() if self.records else None


@pytest.mark.parametrize("way", [1, -1])
def test_the_body_weighs_steers_and_turns_as_agilexs_figures_say(way):
    """Its manual's: 42 kg (and 2.5 kg of RTB's instruments), a 0.55 m wheelbase, 22 degrees of steering."""
    scene = mujoco.MjSpec.from_string('<mujoco><worldbody><geom type="plane" size="30 30 .1"/></worldbody></mujoco>')
    child = mujoco.MjSpec.from_file(str(MODEL))
    scene.option.timestep, scene.option.integrator = 0.002, child.option.integrator
    scene.attach(child, prefix="robot/", frame=scene.worldbody.add_frame())
    model = scene.compile()
    data = mujoco.MjData(model)
    body, base = Body(model, data, "robot/", np.random.default_rng(3)), model.body("robot/base_link").id
    assert model.body_subtreemass[base] == pytest.approx(44.5, abs=0.1)

    def after(seconds, left, right, steering, brake=False):
        body.asked, path = bus.Asked(left, right, steering, brake), []
        for _ in range(round(seconds / 0.002)):
            body.drive()
            mujoco.mj_step(model, data)
            path.append(data.site_xpos[model.site("robot/gnss").id][:2].copy())
        return np.array(path)

    after(1.0, 0, 0, way * math.radians(22))
    radius = 0.55 / math.tan(math.radians(22)) + 0.26  # of the rear axle's middle, a Hunter SE's 1.62 m
    path = after(14.0, 0.5 * (1 - way * 0.26 / radius), 0.5 * (1 + way * 0.26 / radius), way * math.radians(22))
    settled = path[len(path) // 3:]
    x, y, c = np.linalg.lstsq(np.c_[2 * settled, np.ones(len(settled))], (settled ** 2).sum(1), rcond=None)[0]
    assert math.sqrt(c + x * x + y * y) == pytest.approx(radius, rel=0.03) and y * way > 1.5
    assert data.xmat[base][8] > 0.999
    after(2.0, 0, 0, 0)
    still = after(2.0, 0, 0, 0, brake=True)
    assert np.hypot(*(still[-1] - still[0])) < 0.002


def test_the_lidar_sends_a_turn_of_slamtecs_samples_clockwise_and_within_its_accuracy():
    """Slamtec's protocol for a standard sample: a quality and a start flag, an angle in 1/64 degrees, a distance in 1/4
    mm."""
    packets, commands = Line(), Line()
    head = rplidar.A3(lambda a: np.where(a < math.pi, 2.0, np.where(a < 1.5 * math.pi, 12.0, 20.0)), packets, commands,
                      np.random.default_rng(0))
    port = rplidar.Port(packets, commands)
    head.measure(0)
    assert head.since is None, "it scans before it is asked"
    port.command(0, b"\xa5\x20")
    for ms in range(0, 1100, 2):
        head.measure(ms * S // 1000)
    out = port.due(S)
    assert out[0][1] == bytes.fromhex("a55a0500004081")
    data = b"".join(sent for _, sent in out[1:])
    raw = np.frombuffer(data, dtype=[("flags", "u1"), ("angle", "<u2"), ("distance", "<u2")])
    starts = np.flatnonzero(raw["flags"] & 1)
    assert len(starts) == 10 and set(np.diff(starts)) == {400}  # ten turns a second, of 400
    assert np.all((raw["flags"] & 1) != (raw["flags"] >> 1 & 1)) and np.all(raw["angle"] & 1)  # the protocol's two checks
    turn = raw[starts[1]:starts[2]]
    degrees, metres = (turn["angle"] >> 1) / 64, turn["distance"] / 4000
    assert degrees == pytest.approx(np.arange(400) * 0.9, abs=1 / 64)
    near, far, nothing = metres[degrees < 179.9], metres[(degrees > 180.1) & (degrees < 269.9)], metres[degrees > 270.1]
    assert abs(near - 2).max() < 0.04 and near.std() > 0.004 and abs(far - 12).max() < 0.6 and far.std() > 0.05
    assert not nothing.any()  # past what this mode's 16 bits reach
    port.command(S, b"\xa5\x25")
    head.measure(2 * S)
    assert head.since is None and not packets.records


@pytest.mark.parametrize("sky, metres, status", [("rtk", 0.04, 0x83), ("field", 2.5, 0x01), ("urban_canyon", 8.0, 0x01)])
def test_the_receivers_fixes_are_u_bloxs_message_and_as_good_as_the_sky(sky, metres, status):
    """UBX-NAV-PVT by the offsets of u-blox's interface description, sent once the driver asks for it."""
    fixes, hidden = Line(), [0.0]
    port = ublox.Port(fixes)
    receiver = ublox.ZedF9P(sky, fixes, lambda antenna: hidden[0], np.random.default_rng(1))
    antenna, east = np.array([30.0, -40.0, 1.0]), np.array([1.2, 0.0, 0.0])

    def heard(seconds, since=0):
        for ms in range(since * 1000, (since + seconds) * 1000, 2):
            receiver.measure(ms * 1_000_000, antenna, east)
        return [data for _, data in port.due((since + seconds + 1) * S)]

    assert heard(2) == [], "it sends what nobody asked for"
    port.command(3 * S, ublox.message((0x06, 0x01), b"\x01\x07\x01"))
    ack, *sent = heard(200, since=4)
    assert ack[2:4] == b"\x05\x01" and len(sent) == 1000
    assert all(len(m) == 100 and m[:6] == bytes.fromhex("b56201075c00") for m in sent)
    lat0, lon0, up0 = ublox.ORIGIN
    off, speeds = [], []
    for m in sent:
        p = m[6:-2]
        lon, lat, height = struct.unpack_from("<iii", p, 24)
        assert p[20] == 3 and p[21] == status
        off.append(((lon / 1e7 - lon0) * 111_320 * math.cos(math.radians(lat0)) - 30, (lat / 1e7 - lat0) * 111_320 + 40,
                    height / 1000 - up0 - 1))
        speeds.append(struct.unpack_from("<iii", p, 48))
    off = np.array(off)
    assert metres / 20 < np.hypot(*off[:, :2].T).mean() < metres and np.hypot(*off[:, :2].T).max() < 2 * metres
    assert np.hypot(*np.diff(off[:, :2], axis=0).T).mean() < np.hypot(*off[:, :2].T).mean()  # it wanders: it doesn't jump about
    assert np.mean(speeds, axis=0) / 1000 == pytest.approx([0, 1.2, 0], abs=0.02)  # north, east, down
    hidden[0] = 1.0
    covered = heard(1, since=205)
    assert len(covered) == 5 and all(m[6 + 20] == 0 and not m[6 + 21] & 1 for m in covered), "a fix with no sky"


def test_an_instrument_a_case_leaves_off_has_no_driver_running():
    every, few = ({u.name for u in Kit(options).REALTIME.units} for options in ({}, {"lidar": False, "gps": False}))
    assert every - few == {"rplidar", "gnss"}
    for options in ({"gps": True}, {"gps": "perfect"}, {"lidar": 1.5}):
        with pytest.raises(ValueError, match="hunter_se"):
            Kit(options)
