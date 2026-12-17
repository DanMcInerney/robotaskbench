"""The Crazyflie's launcher deck, the world's side: the mechanism and its CO2 tank
(rtb/robots/crazyflie/launcher.py), the pellets in flight and their pushes (rtb/mujoco/pellets.py) against stand-in
bodies, the referee's rule for a pellet on a person (rtb/core/safety.py), and the kit option that brings them, which no
shipped case takes and whose absence leaves the Crazyflie as it was. Nothing here runs the firmware: its side (the
deck's driver, `launcher.fire`, the logs, cflib firing it) is tests/test_crazyflie_firmware.py's and test_wire.py's.

What waits for two drones (a second Crazyflie in a case, so a hit within its radius and the winner): the hit sphere is
shown here against a stand-in robot body, the mechanism one drone can show."""

from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np
import pytest

from rtb.core.case import MoverSpec, load_case
from rtb.core.checks import State, compile_check
from rtb.core.safety import Safety
from rtb.robots.crazyflie import launcher as L
from rtb.mujoco.pellets import MAX_FLIGHT_S, TRAIL_S, Pellet, Pellets, Shot, Target

FIX = Path(__file__).parent / "fixtures"
G = 9.81


# ---------------------------------------------------------------- the tank and the mechanism

# NIST Chemistry WebBook, carbon dioxide, saturation properties (Span and Wagner's equation of state): the vapour
# pressure at -10, 0, 10, 20 and 30 degrees C, MPa
NIST_MPA = {-10.0: 2.6487, 0.0: 3.4851, 10.0: 4.5022, 20.0: 5.7291, 30.0: 7.2137}


def test_the_tanks_pressure_is_co2s_vapour_pressure():
    for t_c, mpa in NIST_MPA.items():
        assert L.co2_pressure(t_c) / 1e6 == pytest.approx(mpa, rel=2e-3), t_c
    with pytest.raises(ValueError):
        L.co2_pressure(31.5)  # past the critical point the tank holds no liquid


def _burst(rest_s: float = 0.0) -> list:
    """The trips of a launcher whose cam runs without a stop until the magazine is empty and two dry trips more, after
    `rest_s` with the motor off."""
    m, trips = L.Launcher(), []
    for _ in range(round(rest_s / 1e-3)):
        m.step(1e-3, False)
    while len(trips) < L.ROUNDS + 2:
        t = m.step(1e-3, True)
        if t is not None:
            trips.append(t)
    return trips


def test_the_chill_slows_a_burst_and_the_tank_warms_back():
    trips = _burst()
    speeds = [t.speed for t in trips]
    assert speeds[0] == pytest.approx(L.MUZZLE_SPEED)
    assert all(b < a for a, b in zip(speeds, speeds[1:])), speeds  # every dose colder than the one before
    assert speeds[L.ROUNDS - 1] < 0.85 * L.MUZZLE_SPEED, speeds  # the sixth BB of a fast burst is markedly slower
    assert [t.bb for t in trips] == [True] * L.ROUNDS + [False, False]  # then dry trips: gas, no BB
    # a dry trip's recoil is the gas's alone, a BB's adds its momentum
    assert trips[-1].recoil_ns == pytest.approx(L.GAS_IMPULSE_NS * trips[-1].speed / L.GAS_AT_MPS)
    assert trips[0].recoil_ns == pytest.approx((L.BB_MASS_KG + L.GAS_IMPULSE_NS / L.GAS_AT_MPS) * L.MUZZLE_SPEED)
    m = L.Launcher()
    for _ in range(3):
        m.tank.dose()
    cold = m.tank.speed()
    for _ in range(round(5 * L.WARM_TAU_S / 1e-3)):  # five time constants with the motor off
        m.step(1e-3, False)
    assert cold < 0.95 * L.MUZZLE_SPEED and m.tank.speed() == pytest.approx(L.MUZZLE_SPEED, rel=2e-3)


def test_the_mechanism_trips_once_a_turn_and_its_switches_follow_the_cam():
    m = L.Launcher()
    assert m.switches() == L.COCKED | L.CHAMBERED
    ticks, trip_at = round(L.TURN_S / 1e-3), None
    seen = []
    for i in range(ticks):
        if m.step(1e-3, True) is not None:
            trip_at = i
        seen.append(m.switches())
    assert trip_at == round(L.TRIP_AT * ticks) - 1  # 30 ms into the turn
    assert seen[trip_at] == 0 and seen[-1] == L.COCKED | L.CHAMBERED  # struck and empty; at the turn's end cocked, fed
    assert m.magazine == L.ROUNDS - 2


# ---------------------------------------------------------------- pellets against stand-in bodies

def _world(ceiling: bool = False) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """A floor, a free 'shooter' sphere at the origin 1 m up, a free 'box' 2 m ahead along x, a fixed 'wall' 4 m
    ahead, and a free 'other' body 2 m ahead along -y, standing in for another robot; gravity off for the bodies, so
    only the pushes move them. `ceiling`: the worlds' invisible ceiling slab 2 m up."""
    s = mujoco.MjSpec()
    s.option.gravity = [0, 0, 0]
    s.option.timestep = 1e-3
    s.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[10, 10, 0.1])
    s.worldbody.add_geom(name="wall", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.05, 2, 2], pos=[4, 0, 1])
    if ceiling:
        s.worldbody.add_geom(name="ceiling", type=mujoco.mjtGeom.mjGEOM_BOX, size=[10, 10, 0.05], pos=[0, 0, 2.05],
                             rgba=[0, 0, 0, 0])
    for name, pos, size in (("shooter", [0, 0, 1], 0.05), ("box", [2, 0, 1], 0.1), ("other", [0, -2, 1], 0.05)):
        b = s.worldbody.add_body(name=name, pos=pos)
        b.add_freejoint()
        if name == "box":
            b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[size] * 3, mass=0.5)
        else:
            b.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[size], mass=0.04)
        b.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.2], contype=0, conaffinity=0, mass=0)  # visual only
    m = s.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return m, d


def _pellets(m, d, other_radius: float = 0.15) -> Pellets:
    body = {n: m.body(n).id for n in ("shooter", "box", "other")}
    targets = {"robot": Target(body["shooter"], frozenset({body["shooter"]}), 0.1),
               "robot2": Target(body["other"], frozenset({body["other"]}), other_radius)}
    names = ["robot", "robot2", "box"]
    index = {body["shooter"]: 0, body["other"]: 1, body["box"]: 2}
    geom_entity = np.array([index.get(int(b), -1) for b in m.geom_bodyid])
    return Pellets(m, d, targets, geom_entity, names)


def _run(m, d, p: Pellets, seconds: float) -> None:
    for _ in range(round(seconds / m.opt.timestep)):
        p.apply()
        mujoco.mj_step(m, d)
        p.release()
        p.fly(float(d.time), m.opt.timestep)


def _shot(direction, speed: float = 120.0, at=(0.0, 0.0, 1.0), bb: bool = True) -> Shot:
    u = np.asarray(direction, float) / np.linalg.norm(direction)
    trip = L.Trip(speed, bb)
    pellet = Pellet(np.asarray(at, float), speed * u, L.BB_MASS_KG, L.BB_DRAG_PER_M) if bb else None
    return Shot(np.asarray(at, float), -trip.recoil_ns * u, pellet)


def test_a_pellet_stops_at_the_first_thing_it_meets_and_pushes_it_if_it_moves():
    """Fired from inside its own shooter (whose geoms it passes), through a visual-only geom, it stops on the box's
    near face, the box takes its momentum and the shooter the recoil, and nothing is left flying."""
    m, d = _world()
    p = _pellets(m, d)
    p.fire("robot", _shot([1, 0, 0]), float(d.time))
    _run(m, d, p, 0.1)
    f = p.flights[0]
    assert f.struck == "box" and p.struck == {"robot": {"box"}}
    assert f.pos[0] == pytest.approx(1.9, abs=1e-6)  # the box's face, 2 m - 0.1 m
    assert 1.0 - 2e-3 < f.pos[2] < 1.0  # it fell a little on its way (gravity is the pellet's own here)
    v_hit = float(np.linalg.norm(f.vel))
    box, shooter = m.body("box").id, m.body("shooter").id
    momentum = lambda b: m.body_mass[b] * d.cvel[b][3:]  # noqa: E731 (cvel: angular then linear, at the CoM)
    assert momentum(box)[0] == pytest.approx(L.BB_MASS_KG * v_hit, rel=1e-3)
    assert momentum(shooter)[0] == pytest.approx(-L.Trip(120.0, True).recoil_ns, rel=1e-3)


def test_a_pellet_stops_on_another_robots_hit_sphere_and_a_fixed_wall_takes_no_push():
    m, d = _world()
    p = _pellets(m, d)
    p.fire("robot", _shot([0, -1, 0]), 0.0)
    _run(m, d, p, 0.05)
    f = p.flights[0]
    assert f.struck == "robot2" and f.pos[1] == pytest.approx(-2.0 + 0.15, abs=1e-4)  # the sphere, not its geom
    assert d.cvel[m.body("other").id][4] < 0  # pushed along the shot
    m, d = _world()
    p = _pellets(m, d)
    p.fire("robot", _shot([1, 0.2, 0], at=(0, 0, 1.5)), 0.0)  # over the box, into the wall
    _run(m, d, p, 0.1)
    assert p.flights[0].struck is None and p.flights[0].pos[0] == pytest.approx(3.95, abs=0.01)
    assert p.struck == {}


def test_a_pellet_meets_the_invisible_ceiling():
    m, d = _world(ceiling=True)
    p = _pellets(m, d)
    p.fire("robot", _shot([0.2, 0, 1]), 0.0)
    _run(m, d, p, 0.05)
    assert p.flights[0].stopped_t is not None and p.flights[0].pos[2] == pytest.approx(2.0, abs=1e-6)


def test_drag_slows_a_pellet_as_a_speed_squared_law_does():
    """Horizontally, v = v0 exp(-k x); the step's exact update keeps it to within its own step."""
    s = mujoco.MjSpec()
    s.option.timestep = 1e-3
    b = s.worldbody.add_body(name="shooter", pos=[0, 0, 50])
    b.add_freejoint()
    b.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.01], mass=0.01)
    s.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1000, 1000, 0.1])
    m = s.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    p = Pellets(m, d, {"robot": Target(1, frozenset({1}), 0.1)}, np.full(m.ngeom, -1), [])
    p.fire("robot", _shot([1, 0, 0], at=(0, 0, 50)), 0.0)
    for i in range(300):
        p.fly((i + 1) * 1e-3, 1e-3)
    f = p.flights[0]
    vx, x = float(f.vel[0]), float(f.pos[0])
    assert vx == pytest.approx(120.0 * math.exp(-L.BB_DRAG_PER_M * x), rel=5e-3)
    assert 120.0 * 0.3 * 0.5 < x < 120.0 * 0.3  # slowed: about 26 m in 0.3 s, not 36
    assert -G * 0.3 < f.vel[2] < -0.5 * G * 0.3  # and falling, its fall slowed by the drag of its whole speed


def test_a_recoil_above_the_centre_of_mass_turns_the_body():
    """The recoil is a force along the barrel's line: from above the centre of mass it pitches the body nose up, about
    its centre of mass by r x J."""
    m, d = _world()
    p = _pellets(m, d)
    shooter = m.body("shooter").id
    shot = _shot([1, 0, 0], at=(0.0, 0.0, 1.01), bb=False)
    p.fire("robot", shot, 0.0)
    _run(m, d, p, 1e-3)
    dof = m.body_dofadr[shooter]
    w, v = d.qvel[dof + 3:dof + 6], d.qvel[dof:dof + 3]  # its free joint's: body-frame rate (the frame is the world's)
    inertia = m.body_inertia[shooter][1]
    r = shot.point - d.xipos[shooter]
    assert w[1] == pytest.approx(np.cross(r, shot.recoil)[1] / inertia, rel=1e-2) and w[1] < 0  # nose up: -y turn
    assert v[0] == pytest.approx(shot.recoil[0] / m.body_mass[shooter], rel=1e-3)
    assert p.flights == []  # a dry trip has no pellet


def test_a_pellet_flying_on_forever_is_an_error():
    m, d = _world()
    p = _pellets(m, d)
    p.fire("robot", _shot([0, 1, 0.01]), 0.0)
    p.flights[0].t0 = -MAX_FLIGHT_S - 1.0
    with pytest.raises(RuntimeError, match="without meeting anything"):
        p.fly(1e-3, 1e-3)


def test_the_streak_and_the_mark_are_drawn_for_their_time():
    m, d = _world()
    p = _pellets(m, d)
    p.fire("robot", _shot([1, 0, 0]), 0.0)
    _run(m, d, p, 0.005)
    flying = p.drawn(float(d.time))
    assert len(flying["streaks"]) == 1 and flying["marks"] == []
    assert flying["streaks"][0][:3] == [0.0, 0.0, 1.0] and 0.4 < flying["streaks"][0][3] < 0.7
    assert p.drawn(float(d.time), own="robot")["streaks"] == []  # its own camera: not before the first metre
    assert p.drawn(float(d.time), own="robot2") == flying  # another's camera sees it whole
    _run(m, d, p, 0.01)
    own = p.drawn(float(d.time), own="robot")["streaks"]
    assert len(own) == 1 and own[0][0] == pytest.approx(1.0, abs=1e-3) and own[0][3] > 1.0
    _run(m, d, p, 0.1)
    stopped = p.drawn(float(d.time))
    assert len(stopped["marks"]) == 1 and stopped["streaks"][0][3:] == stopped["marks"][0]
    assert stopped["marks"][0] == pytest.approx([1.9, 0.0, 1.0], abs=2e-3)
    _run(m, d, p, TRAIL_S)
    assert p.drawn(float(d.time)) == {"streaks": [], "marks": []} and p.flights == []


# ---------------------------------------------------------------- the referee

def test_a_pellet_on_a_person_disqualifies_its_shooter():
    case = load_case(FIX / "f01.yaml")
    case = case.model_copy(update={"movers": [MoverSpec(name="resident", start="hall"),
                                              MoverSpec(name="rex", start="hall", kind="pet")]})

    def state(t, struck=None):
        facts = {"struck": struck} if struck else {}
        far = {"robot": np.zeros(3), "resident": np.array([5.0, 0, 0]), "rex": np.array([0, 5.0, 0]),
               "chair": np.array([0, -5.0, 0])}
        return State(t=t, pos=far, radius={"robot": 0.2, "resident": 0.25, "rex": 0.2},
                     extra={"robots": {"robot": facts}})

    s = Safety(case)
    s.update(state(1.0), 0.05, False)
    s.update(state(1.05, ["chair"]), 0.05, False)  # an object: recorded, no disqualification
    assert s.disqualified is None and s.result()["pellets_on"] == [{"t": 1.05, "with": "chair", "kind": "object"}]
    s.update(state(1.1, ["resident"]), 0.05, False)
    assert s.disqualified == {"t": 1.1, "event": "pellet", "with": "resident", "kind": "person"}
    s = Safety(case)
    s.update(state(2.0, ["rex"]), 0.05, False)
    assert s.disqualified["kind"] == "pet"
    s = Safety(case)
    s.update(state(2.0), 0.05, False)
    assert "pellets_on" not in s.result()  # a run that fired at nothing has the result it always had


def test_in_a_match_a_pellet_on_the_other_robots_attachment_is_a_hit_on_it_and_on_its_own_is_nothing():
    case = load_case(FIX / "v03.yaml")  # a and b, each with the launcher; give each a balloon of its own
    robots = [r.model_copy(update={"options": {**r.options, "attach": ["balloon"]}}) for r in case.robots]
    case = case.model_copy(update={"robots": robots})
    hit = compile_check({"hit": {"shooter": "a", "target": "b"}}, None)

    def state(t, struck=None):
        facts = {"struck": struck} if struck else {}
        pos = {"a": np.zeros(3), "b": np.array([1.5, 0, 0]), "walker": np.array([0, 9.0, 0])}
        return State(t=t, pos=pos, radius={"a": 0.07, "b": 0.07, "walker": 0.25}, extra={"robots": {"a": facts}})

    s = Safety(case, "a")
    s.update(state(1.0, ["a/balloon"]), 0.05, False)  # its own balloon: nothing
    assert not hit(state(1.0, ["a/balloon"])) and "pellets_on" not in s.result()["robots"]
    s.update(state(1.05, ["b/balloon"]), 0.05, False)  # the other's balloon: a hit on b, naming the part
    assert hit(state(1.05, ["b/balloon"])) and s.disqualified is None
    assert s.result()["robots"]["pellets_on"] == [{"t": 1.05, "with": "b", "kind": "robot", "on": "b/balloon"}]


# ---------------------------------------------------------------- the options

def test_the_crazyflie_streams_its_camera_unless_its_case_turns_the_stream_or_the_camera_off():
    """The kit's own reading of `camera_stream`: with no word of it, or `true`, the kit has a stream to open; `false`, or `camera: false`, leaves none; a
    value that is no bool, and a stream asked for by name with the camera switched off, are refused."""
    from rtb.robots.crazyflie import kit as crazyflie

    for options in ({}, {"camera": {"hz": 5}}, {"camera_stream": True}, {"launcher": True}):
        assert crazyflie.Kit(options).streams, options
    for options in ({"camera_stream": False}, {"camera": False}, {"camera": False, "camera_stream": False}):
        assert not crazyflie.Kit(options).streams, options
    with pytest.raises(ValueError, match="camera_stream is true or false"):
        crazyflie.Kit({"camera_stream": "yes"})
    with pytest.raises(ValueError, match="which this case switches off"):
        crazyflie.Kit({"camera": False, "camera_stream": True})



def test_the_launcher_is_an_option_no_shipped_case_takes_and_off_the_crazyflie_is_todays():
    from casefiles import case_files

    from rtb.kits import sheet_for
    from rtb.robots.crazyflie import kit as crazyflie
    from rtb.robots.crazyflie import plant as crazyflie_plant
    from rtb.robots.crazyflie.firmware import Fit, layout

    assert not any((load_case(f).robot.options or {}).get("launcher") for f in case_files()
                   if load_case(f).robot.name == "crazyflie")
    off, on = crazyflie.Kit({}), crazyflie.Kit({"launcher": True})
    assert (off.fires, off.sheet, off.log_blocks, off.state_names) == (False, crazyflie.SHEET, crazyflie.LOG_BLOCKS,
                                                                        crazyflie.STATE)
    assert sheet_for("crazyflie", {}) is sheet_for("crazyflie", {"camera": {"hz": 10}}) is crazyflie.SHEET
    assert on.fires and sheet_for("crazyflie", {"launcher": True}) is crazyflie.LAUNCHER_SHEET is on.sheet
    for made in (crazyflie.Kit, crazyflie.sheet_with):  # the kit and the sheet read the same options the same way
        for option in ("launcher", "marker"):
            with pytest.raises(ValueError, match="true or false"):
                made({option: "yes"})
        with pytest.raises(ValueError, match="fitted with the launcher deck"):
            made({"marker": True})
    marked = {"launcher": True, "marker": True}
    assert sheet_for("crazyflie", marked) is crazyflie.MARKED_SHEET is crazyflie.Kit(marked).sheet
    plain = crazyflie_plant.crazyflie_spec().compile()
    body = plain.body("cf2")
    assert body.mass[0] == pytest.approx(crazyflie_plant.MASS) and not body.ipos.any()
    assert all(plain.geom(i).name not in ("launcher", "barrel") for i in range(plain.ngeom))
    armed = crazyflie_plant.crazyflie_spec(Fit.LAUNCHER).compile().body("cf2")
    assert armed.mass[0] == pytest.approx(crazyflie_plant.MASS + 0.005) and armed.ipos[2] > 0.001
    assert layout(0).header(1) == layout(0, 0).header(1)  # the header names no extra deck
