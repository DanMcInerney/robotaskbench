"""Every kit in rtb.robots.KITS (rtb/kits/), so a new robot is tested as soon as it is listed: what a solver is told of
it is what it does, it refuses what is not its own with a reason, and, left alone, it doesn't move and tells of no world
coordinates. Each kit's own h1-go reference (tests/test_cases.py) drives it. What only one robot does is in that robot's
own test file."""

import dataclasses
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import mujoco
import mujoco_menagerie
import numpy as np
import pytest

from rtb.box.task import first_task
from rtb.core import cachefile, runner
from rtb.core.agents import Agent, RandomAgent, Reference, ReplayAgent
from rtb.core.checks import carriers
from rtb.core.checks.reach import EPS_M
from rtb.core.episode import Episode
from rtb.core.referee import TURN_RAD
from rtb.core.runner import refuse_void, run_episode
from rtb.hosts.realtime import RELAY_SOCKET, ROOT, BootFailed, gate
from rtb.hosts.realtime.client import HostClient
from rtb.install import needs
from rtb.kits.sheet import REQUIRED
from rtb.kits.wire import kit_link, realtime, relayed
from rtb.mujoco.plant import MujocoPlant
from rtb.render.optics import FrameDelay, served_hz
from rtb.robots import DARK, KITS, kit_module
from rtb.robots.b601 import realtime as b601
from rtb.robots.b601.wire import CAMERA_SNAPSHOT
from rtb.robots.so101 import realtime as so101
from rtb.testing.baselines import case_for
from rtb.testing.cheaters import InstantDone
from rtb.trial import live

CASE = Path(__file__).resolve().parents[1] / "cases" / "h1-go.yaml"
SHEETED = [*KITS, *DARK]  # a dark kit runs in no episode: only its sheet and its body are checked
GENERIC = ({"verb": "move_to_point", "x": 1.0, "y": 0.0}, {"verb": "move_by_speed", "vx": 0.1, "yaw_rate": 0.0},
           {"verb": "hold"}, {"verb": "rotate", "yaw": 1.0}, {"verb": "land"}, {"verb": "move_hand_to", "x": 0.2,
                                                                                "y": 0, "z": 0.1})
FAR_SPOT = "corr_w"  # the corridor: 10 m of open floor east of it
REST_S = 10.0
REST_YAW = 1.3  # turned, so no reported number may be the true yaw by chance (not 1 rad: an IMU reads 1.0 g at rest)


def house_case(robot: str, spawn: str = FAR_SPOT, yaw: float = 0.0, limit_s: float = 60.0, world: str | None = None,
               **options):
    """The h1-go case with `robot` in it, no movers, at `spawn`; `world`, a map file, in place of the house, with a
    success that never holds."""
    case = case_for(CASE)
    elsewhere = {} if world is None else {"world": world, "success": {"after": {"seconds": 2 * limit_s}}}
    return case.model_copy(update={"movers": [], "limit_s": limit_s, **elsewhere,
                                   "robot": case.robot.model_copy(update={"name": robot, "spawn": spawn, "yaw": yaw,
                                                                          "options": options})})


_plants: list[MujocoPlant] = []  # this test's


@pytest.fixture(autouse=True)
def _close_plants():
    yield
    while _plants:
        _plants.pop().close()


def episode(robot: str, seed: int = 0, **kw) -> Episode:
    """An episode of `robot` with RTB's relay on it, its plant closed when the test ends."""
    _plants.append(MujocoPlant())
    return Episode(_plants[-1], relayed(house_case(robot, **kw)), seed)


def ticks(ep: Episode, seconds: float, cmds=None) -> None:
    for _ in range(round(seconds / ep.control_dt)):
        for c in (cmds() if callable(cmds) else cmds or []):
            ep.solver.command(c)
        ep.tick()


def numbers(x, path=""):
    """Every number in an observation, with its path."""
    if isinstance(x, dict):
        for k, v in x.items():
            yield from numbers(v, f"{path}.{k}")
    elif isinstance(x, (list, tuple)):
        for i, v in enumerate(x):
            yield from numbers(v, f"{path}[{i}]")
    elif isinstance(x, (int, float)) and not isinstance(x, bool):
        yield path, float(x)


# ---------------------------------------------------------------- the contracts: the sheet against the emulation


@pytest.mark.host  # it builds the kit's model and reads its sheet: no robot runs
@pytest.mark.parametrize("kit", SHEETED)
def test_a_solver_is_told_the_commands_a_kit_takes_its_cameras_rate_and_that_the_task_ends_at_its_limit(kit):
    sheet, k = kit_module(kit).SHEET, kit_module(kit).Kit({})
    scene = mujoco.MjSpec()
    k.build(scene, "r/", (0.0, 0.0, 0.0), 0.0)
    scene.compile()
    assert sheet.levels and sheet.capabilities, f"{kit} offers no command or has no capabilities"
    text = sheet.datasheet()
    assert sheet.product in text and sheet.pose in text
    for c in sheet.commands:
        if c.emulated:
            assert callable(getattr(k, c.handler, None)) and c.name in text, (kit, c.name)
        else:
            assert f"- {c.name} [" not in text, f"{kit}: {c.name} is not emulated but offered"
    case = house_case(kit)
    prompt = first_task(case)
    assert f"## Datasheet: {sheet.maker} {sheet.product}" in prompt and "world frame" not in prompt and prompt.isascii()
    assert "status` says over" in prompt
    if sheet.cameras:
        camera = case.robot.options.get("camera")
        hz, late = served_hz(camera, camera=sheet.cameras[0]), sheet.cameras[0].latency_s
        assert prompt.count(f"a new picture {hz:g} times a second, arriving ") == len(sheet.cameras), (kit, hz)
        assert (f"at least {late:g} s after it is taken, as rendering allows" in prompt) == bool(late), (kit, late)
        assert k.camera_config(camera)["hz"] == hz
        assert "switched off" in first_task(house_case(kit, camera=False)).lower()


TOLD = {  # what a solver needs to connect; and where its pictures are, which it is told only when it has them
    "b601": ((f"ssh {b601.USER}@$ROBOT_HOST", b601.LEROBOT, f"id='{b601.ROBOT_ID}'", b601.BUS_PORT),
             (f"RealSenseCameraConfig(serial_number_or_name='{b601.CAMERA_SERIAL}'", CAMERA_SNAPSHOT)),
    "so101": ((f"ssh {so101.USER}@$ROBOT_HOST", so101.LEROBOT, f"id='{so101.ROBOT_ID}'", so101.BUS_PORT, "SO101Follower("),
              ("ZMQCameraConfig(", f"port={so101.FEED_PORT}")),
    "dexi3": (("/dexi/flight/command",), ("/cam0/image_raw",)),
    "franka_fr3": (("force sensor", "O_F_ext_hat_K"), ("/camera/front/color/image_raw", "/camera/wrist/color/image_raw")),
    "holybro_x500": (("udpout://", "global position and a home"), ("snapshot.jpg",)),
    "turtlebot3": (("/cmd_vel", "ROS_DOMAIN_ID"),
                   ("/camera/image_raw/compressed", "/camera/camera_info", "bgr8", "640 x 480")),
    "aloha": (("/dev/ttyDXL_follower_left",), ("30 pictures a second",)),
}


@pytest.mark.host
@pytest.mark.parametrize("kit", TOLD)
def test_a_solver_is_told_how_to_connect_and_where_its_pictures_are_when_it_has_a_camera(kit):
    link, camera = TOLD[kit]
    on, off = (kit_link(kit).about(options) for options in ({}, {"camera": False}))
    assert not [said for said in (*link, *camera) if said not in on]
    assert not [said for said in link if said not in off] and not [said for said in camera if said in off]


@pytest.mark.host
@pytest.mark.parametrize("kit, says", [("b601", "use_depth=True"),
                                       ("franka_fr3", "/camera/front/aligned_depth_to_color/image_raw")])
def test_a_solver_is_told_of_the_depth_only_when_the_case_gives_it(kit, says):
    assert says in kit_link(kit).about({"camera": {"depth": True}}) and says not in kit_link(kit).about({})


@pytest.mark.host
@pytest.mark.parametrize("kit", KITS)
def test_a_number_that_is_not_finite_is_refused(kit):
    sheet = kit_module(kit).SHEET

    def fits(a):  # a value the argument takes
        if a.type not in ("float", "int"):
            return True if a.type == "bool" else (a.choices or ("x",))[0]
        if a.choices:
            return a.choices[0]
        v = 1 if a.lo is None else max(1, a.lo)
        return v if a.hi is None else min(v, a.hi)

    for c in (c for c in sheet.commands if c.emulated):
        for target in (a for a in c.args if a.type in ("float", "int")):
            for bad in (math.nan, math.inf, -math.inf, 10 ** 400):
                reason, _ = sheet.check({"verb": c.name, **{a.name: bad if a is target else fits(a) for a in c.args}})
                assert reason and "finite" in reason, (c.name, target.name, bad, reason)


@pytest.mark.host
@pytest.mark.parametrize("kit", KITS)
def test_setup_fetches_the_models_a_kits_body_is_built_from(kit, monkeypatch):
    """A model that rtb/install/needs.py's tables leave out would be fetched by the first run, or fail it where there is
    no network."""
    pinned, menagerie = set(), set()
    fetch, get = cachefile.fetch_pinned, mujoco_menagerie.get
    monkeypatch.setattr(cachefile, "fetch_pinned", lambda cache, *rest: pinned.add(cache) or fetch(cache, *rest))
    monkeypatch.setattr(mujoco_menagerie, "get", lambda name: menagerie.add(name) or get(name))
    kit_module(kit).Kit({}).build(mujoco.MjSpec(), "r/", (0.0, 0.0, 0.0), 0.0)
    kept = Path(kit_module(kit).__file__).with_name("model.xml").is_file() or kit == "franka_fr3"  # in the tree
    assert bool(pinned or menagerie) != kept, f"{kit}'s body is built from a model fetched some other way"
    assert pinned == {m.MODEL_CACHE for m in needs.model_modules([kit])}
    assert menagerie == set(needs.MENAGERIE.get(kit, ()))


def refuses_what_is_not_its_own(kit: str, command) -> None:
    """Generic verbs, unknown commands, missing or bad arguments are refused with a reason, through `command`."""
    own = {c.name for c in kit_module(kit).SHEET.commands}
    for cmd in (c for c in GENERIC + ({"verb": "teleport", "x": 6.0},) if c["verb"] not in own):
        ack = command(cmd)
        assert not ack["ok"] and ack["reason"], (kit, cmd)
    for c in kit_module(kit).SHEET.commands:
        required = [a for a in c.args if a.default is REQUIRED]
        if c.emulated and required:
            ack = command({"verb": c.name})
            assert not ack["ok"] and required[0].name in ack["reason"], (kit, c.name, ack)
            assert not command({"verb": c.name, **{a.name: "fast" for a in required}})["ok"], (kit, c.name)


@pytest.mark.host
@pytest.mark.parametrize("kit", KITS)
def test_a_kit_refuses_what_is_not_its_own(kit):
    k = kit_module(kit).Kit({})
    refuses_what_is_not_its_own(kit, lambda cmd: k.command(cmd, 0.0))


def _rest_heading(quat, axis=None):
    """The heading of the body's axis that is the more horizontal at the first tick: a seated body's forward axis turns
    over as it pitches through vertical."""
    mat = np.empty(9)
    mujoco.mju_quat2Mat(mat, quat)
    if axis is None:
        axis = 0 if abs(mat[6]) <= abs(mat[7]) else 1
    return math.atan2(mat[3 + axis], mat[axis]), axis


def at_rest(kit: str, seed: int = 0, seconds: float = REST_S, before=None, after=None, counted: bool = True) -> dict:
    """Left alone for `seconds`, turned, in the corridor: when the referee's motion gate said the robot first moved
    (None: never), the farthest any part of it went in the plane from its first tick, and how far it turned.
    `before(ep)` runs at its start and `after(ep)` at its end, so that one stack's boot serves every check. Judged only
    if the run counts, unless `counted` is False."""
    ep = Episode(MujocoPlant(), relayed(house_case(kit, yaw=REST_YAW)), seed)
    try:
        if before is not None:
            before(ep)
        first: dict[str, np.ndarray] = {}
        yaw0, axis, plane_m, turned = None, None, 0.0, 0.0
        while ep.t < seconds - 1e-9:
            ep.tick()
            s = ep.truth()
            for name in carriers("robot"):
                if name in s.pos:
                    p = np.asarray(s.pos[name], float)
                    plane_m = max(plane_m, float(np.hypot(*(p - first.setdefault(name, p.copy()))[:2])))
            yaw, axis = _rest_heading(ep.plant.adapters["robot"].view.quat(), axis)
            yaw0 = yaw if yaw0 is None else yaw0
            turned = max(turned, abs((yaw - yaw0 + math.pi) % (2 * math.pi) - math.pi))
        if after is not None:
            after(ep)
        if counted:
            refuse_void({"plant": ep.plant.report(), "robot": kit, "seed": seed})  # judged only if it counts
        return {"first_motion_t": ep.solver.referee.motion.t, "plane_m": round(plane_m, 4),
                "turned_deg": round(math.degrees(turned), 3)}
    finally:
        ep.plant.close()


def reports_no_world_coordinates(kit: str, ep: Episode) -> None:
    """Spawned away from the origin and turned: no reported number may be the true x, y or yaw, and a reported position
    starts from zero at switch-on."""
    obs = ep.solver.obs
    json.dumps({k: v for k, v in obs.items() if k != "camera"})
    assert set(obs) <= {"t", "state", "replies", "camera"} and "pose" not in obs
    x, y = ep.truth().pos["robot"][:2]
    yaw = ep.truth().robot("robot", "yaw")
    assert math.hypot(x, y) > 1.0 and abs(yaw) > 0.5, "the spawn must be away from the origin and turned"
    for path, v in numbers(obs["state"]):
        assert abs(v - x) > 0.05, f"{kit}: {path} = {v} is the true x"
        assert abs(v - y) > 0.05, f"{kit}: {path} = {v} is the true y"
        assert abs(v - yaw) > 0.05 and abs(v - math.degrees(yaw)) > 2.0, f"{kit}: {path} = {v} is the true yaw"
    text = json.dumps(ep.solver.command({"verb": "teleport"}))
    assert f"{x:.2f}" not in text and f"{y:.2f}" not in text
    for key in ("odom", "odometry"):
        if key in obs["state"]:
            assert abs(obs["state"][key]["x"]) < 0.02 and abs(obs["state"][key]["y"]) < 0.02, (kit, obs["state"][key])


def left_alone(kit: str, before=None, after=None, counted: bool = True) -> None:
    """A robot at rest never moves by the referee's gate, though its start is its first tick, inside the spawn's settle:
    what it does as it settles stays inside a quarter of EPS_M and a fifth of TURN_RAD. The Microduck turns the most,
    1.65 degrees as it slumps (measured). At its start it is sent what is not its own, and at its end it has reported no
    world coordinates. `before(ep)` and `after(ep)` add a test's own steps."""
    def start(ep):
        refuses_what_is_not_its_own(kit, ep.solver.command)
        assert ep.result("t")["refusals"] > 0
        if before is not None:
            before(ep)

    def end(ep):
        reports_no_world_coordinates(kit, ep)
        if after is not None:
            after(ep)

    rest = at_rest(kit, before=start, after=end, counted=counted)
    assert (rest["first_motion_t"] is None and rest["plane_m"] < EPS_M / 4
            and rest["turned_deg"] < math.degrees(TURN_RAD) / 5), (kit, rest)


# in their own files, each left alone and then held in one episode, on one boot (`held_is_only_lag`)
HELD_WHEN_LEFT_ALONE = {"lekiwi", "turtlebot3"}


# the robots whose stacks are slow
LEFT_ALONE_BY_HAND = {"microduck", "b601", "so101", "unitree_g1", "unitree_go2", "hunter_se",
                      "aloha", "stretch3", "franka_fr3", "dexi3"}


@pytest.mark.parametrize("kit", [pytest.param(k, marks=pytest.mark.manual) if k in LEFT_ALONE_BY_HAND else k
                                 for k in KITS if k not in HELD_WHEN_LEFT_ALONE])
def test_a_kit_left_alone_has_not_moved_by_the_referees_motion_gate_and_reports_no_world_coordinates(kit):
    left_alone(kit)


def held_is_only_lag(kit, stall, answer_ms: float, writes: float) -> dict:
    """The run's report, once `stall` (tests/realtime_stall.py) has held the physics thread: the devices process answers
    from the tables, so in the seconds around the hold every answer took under `answer_ms`, beside what the world waited
    for a CPU, and the robot's program wrote `writes` times a second or more. The run's only mark is the lag, which voids
    it at the robot's limit and not at a looser one."""
    (held_at, held_ms), = stall.made
    assert held_at >= stall.at_s and held_ms >= 200, stall.made
    began = kit.anchor_ns + round(held_at * 1e9)
    ended = began + round(held_ms * 1e6)
    report = kit.host.report()
    around = [row for row in report["seconds"] if began // 10**9 <= row["t"] <= ended // 10**9 + 1]
    assert max(row["lag_ms"] for row in around) >= 190.0, around
    for row in around:
        assert row["answer_ms"] < answer_ms + (row["stall_ms"] or 0) and row["arrived"][0] >= writes, row
        assert row["late_run"] == row["tty_refused"] == row["tty_failed"] == 0, row
    assert kit.host.exits == {} and kit.host.failed is None
    verdict = gate.judge(report, kit.REALTIME, kit.anchor_ns)
    assert verdict["void"]["failure"] == "world_late" and verdict["scored"] == [], verdict
    assert kit.report()["gate"]["void"]["failure"] == "world_late"
    kit.REALTIME = dataclasses.replace(kit.REALTIME, limits=dataclasses.replace(kit.REALTIME.limits, lag_ms=1000.0))
    assert kit.judged()["void"] is None
    return report


@pytest.mark.host
@pytest.mark.parametrize("kit", KITS)
def test_a_kit_takes_only_its_own_options_and_a_withheld_level_is_refused(kit):
    mod = kit_module(kit)
    for bad in ({"cruise_z": 1.0}, {"levels": ["teleportation"]}, {"levels": []}):
        with pytest.raises(ValueError):
            mod.Kit(bad)
    sheet = mod.SHEET
    keep = [lv for lv in sheet.levels if lv != "system"][:1] or ["system"]
    k = mod.Kit({"levels": keep})
    for c in sheet.commands:
        if c.emulated and c.level not in keep:
            args = {a.name: (a.choices[0] if a.choices else (a.lo if a.lo is not None else 0) if a.type != "bool"
                             else True) for a in c.args if a.default is REQUIRED}
            ack = k.command({"verb": c.name, **args}, 0.0)
            assert not ack["ok"] and "level" in ack["reason"], (kit, c.name, ack)


def test_a_robot_on_the_real_time_host_has_rtbs_relay_on_every_unsealed_run_and_never_on_a_sealed_one(monkeypatch):
    """Whoever drives it, RTB's own hosting reaches it by the relay. A solver's robot never has one, even when its case
    asks. Each episode stops where it is built, so no robot starts."""
    class Built(Exception):
        pass

    def built(plant, case, seed, **kw):
        raise Built(case.robot.options)

    for module in (runner, live):
        monkeypatch.setattr(module, "Episode", built)

    def options(start) -> dict:
        with pytest.raises(Built) as e:
            start()
        return e.value.args[0]

    plant = SimpleNamespace(engine="mujoco")
    for robot in ("microduck", "turtlebot3"):
        case = house_case(robot)
        for agent in (Reference(), ReplayAgent(log=[]), InstantDone(), RandomAgent(None)):
            assert options(lambda a=agent: run_episode(plant, case, 0, a)) == {"relay": True}, (robot, agent.name)
        solver, house = {"tasks": {"robot": "nowhere"}}, {"tasks": {}, "house": {"robot": "reference"}}
        assert options(lambda: live.play(None, case, 0, **solver)) == {}, robot
        assert options(lambda: live.play(None, case, 0, **house)) == {"relay": True}, robot
        with pytest.raises(ValueError, match="a sealed run has no relay"):
            live.play(None, house_case(robot, relay=True), 0, **solver)
    assert realtime("holybro_x500") is None
    assert options(lambda: run_episode(plant, house_case("holybro_x500"), 0, Reference())) == {}


def test_a_robot_whose_launcher_never_comes_fails_its_boot_and_leaves_none_of_its_mailboxes(monkeypatch):
    met, closed = [], []

    def meet(host, wait_s=0.0):
        met.append(host)
        raise BootFailed("no launcher")

    monkeypatch.setattr(HostClient, "meet", meet)
    monkeypatch.setattr(HostClient, "close", lambda host, close=HostClient.close: (closed.append(host), close(host)))
    kit_class = kit_module("unitree_go2").Kit
    monkeypatch.setattr(kit_class, "unavailable", lambda self: None)  # as in a stack's world
    spec, kit = mujoco.MjSpec(), kit_class({})
    kit.build(spec, "", (0.0, 0.0, 0.0), 0.0)
    model = spec.compile()
    kit.bind(model, mujoco.MjData(model), "", np.random.default_rng(0))
    with pytest.raises(BootFailed, match="no launcher"):
        kit.start(None, 0)
    kit.close()
    assert len(met) == 1 and closed == met


def test_a_relayed_robot_on_a_side_of_a_match_reaches_its_own_sides_relay():
    spec = mujoco.MjSpec()
    kit = kit_module("unitree_go2").Kit({"relay": True})
    kit.build(spec, "b/", (0.0, 0.0, 0.0), 0.0)
    model = spec.compile()
    kit.entity = "b"
    kit.bind(model, mujoco.MjData(model), "b/", np.random.default_rng(0))
    try:
        assert kit.relay.path == f"{ROOT}-b{RELAY_SOCKET[len(ROOT):]}" != RELAY_SOCKET
    finally:
        kit.close()


@pytest.mark.host
@pytest.mark.parametrize("robot", ["lekiwi"])
def test_a_picture_reaches_the_agent_after_the_cameras_latency(robot, held_lekiwi):
    """LeKiwi's 0.1 s, on a stand-in camera. Until a newer one is due the last one delivered is served."""
    class StandIn:
        def __init__(self):
            self.frames = FrameDelay(camera.latency_s, 5)
            self.draw(0.)

        def draw(self, t):
            self.frames.push({"t": t, "format": "jpeg", "width": 640, "height": 480, "data": "AAAA"})

        def latest(self, now):
            return self.frames.ready(now)

        def refuses(self, t):
            return True

        def close(self):
            pass

    camera = kit_module(robot).SHEET.cameras[0]
    assert camera.latency_s == 0.1
    ep = episode(robot, camera={"hz": 5})  # a camera, but no renderer
    ep.plant.eyes["robot"].camera = StandIn()
    ticks(ep, 0.06)
    assert "camera" not in ep.solver.obs
    ticks(ep, 0.06)
    assert ep.solver.obs["camera"]["t"] == 0.0 and ep.solver.obs["camera"]["data"] == "AAAA"
    taken = ep.t
    ep.plant.camera.draw(taken)
    ticks(ep, 0.06)
    assert ep.solver.obs["camera"]["t"] == 0.0
    ticks(ep, 0.06)
    assert ep.solver.obs["camera"]["t"] == pytest.approx(taken)


@pytest.mark.host
@pytest.mark.parametrize("robot", ["lekiwi"])
@pytest.mark.parametrize("hz", [30.0, 5.0])
def test_a_camera_is_asked_for_its_rate_whatever_the_physics_step(robot, hz, held_lekiwi):
    """Each picture is asked for at the first step at or past its slot, so the rate is the camera's though LeKiwi's 5 ms
    steps don't divide a thirtieth of a second."""
    asked: list[float] = []
    ep = episode(robot, camera={"hz": hz})
    eye, step = ep.plant.eyes["robot"], ep.plant.model.opt.timestep
    eye.picture = SimpleNamespace(poses=lambda d: [])
    eye.camera = SimpleNamespace(refuses=lambda t: False, latest=lambda now: None, close=lambda: None,
                                 request=lambda t, cam, **shown: asked.append(t) or object())
    ticks(ep, 2.0)
    late = [t - n / hz for n, t in enumerate(asked)]
    assert len(asked) == 2 * hz + 1 and -1e-6 < min(late) and max(late) < step == 0.005, late


@pytest.mark.host
@pytest.mark.parametrize("kit, cmd", [("turtlebot3", {"verb": "land"}), ("microduck", {"verb": "land"}),
                                      ("turtlebot3", {"verb": "grip", "close": True}),
                                      ("dexi3", {"verb": "move_hand_to", "x": 0, "y": 0, "z": 0.5})])
def test_a_kits_pilot_refuses_a_verb_its_body_cannot_carry_and_says_why(kit, cmd):
    """Else a robot told to drive and then to land would drive on at its last speed, and nothing would say why."""
    pilot = kit_module(kit).Pilot(Agent(), plant=None)
    pilot.case = house_case(kit)
    with pytest.raises(ValueError, match=f"the {kit} pilot cannot carry it: {cmd['verb']} needs one of"):
        pilot.accept(cmd)


@pytest.mark.host
@pytest.mark.parametrize("robot", ["lekiwi"])
@pytest.mark.parametrize("before", ["move_to_point", "move_hand_to"])
def test_an_agent_waiting_on_a_hand_point_out_of_reach_is_not_told_that_it_arrived(robot, before, held_lekiwi):
    """Given after a goal that was reached, of the base or of the hand. Nothing is sent to the robot."""
    given: list[dict] = []

    class Inner(Agent):
        def reset(self, case, world, obs):
            pass

        def act(self, obs, truth=None):
            out, given[:] = list(given), []
            return out

    ep = episode(robot)
    pilot = kit_module(robot).Pilot(Inner(), ep.plant)
    pilot.reset(ep.case, ep.world, ep.plant.observe())
    base = dict(zip("xy", map(float, ep.plant.truth().pos["robot"][:2])))
    here = pilot.kit.hand_pose() if before == "move_hand_to" else base
    given.append({"verb": before, **{k: v for k, v in here.items() if k in "xyz"}})
    for t in (ep.t, ep.t + 2.0):  # an arm move's profile done
        pilot.act({"t": t}, ep.plant.truth())
    seen = pilot.inner_obs({"t": ep.t + 2.0})
    assert (seen["active"], seen["arrived"]) == (before, True), seen
    given.append({"verb": "move_hand_to", "x": 5.0, "y": 5.0, "z": 3.0})  # metres past the arm's reach
    assert pilot.act({"t": ep.t + 2.05}, ep.plant.truth()) == []
    seen = pilot.inner_obs({"t": ep.t + 2.05})
    assert (seen["active"], seen["arrived"]) == ("move_hand_to", False), seen


def test_a_pinned_file_reaches_the_cache_only_when_its_bytes_match(tmp_path):
    """Nothing is written on a wrong hash, a failure to fetch says what to run where there is a network, and a cached
    file that no longer matches is refused."""
    source, cache = tmp_path / "source", tmp_path / "cache"
    source.mkdir()
    (source / "body.xml").write_bytes(b"pinned")
    sha = hashlib.sha256(b"pinned").hexdigest()
    url = lambda name: (source / name).as_uri()  # noqa: E731
    fetch = lambda files: cachefile.fetch_pinned(cache, files, url, "the model", "a pin", "kit.model_dir()")  # noqa: E731

    with pytest.raises(RuntimeError, match="not the pinned .*a pin.*not written"):
        fetch({"body.xml": "0" * 64})
    assert not (cache / "body.xml").exists()
    with pytest.raises(cachefile.NotCached, match=r"the model isn't in assets/cache .*kit\.model_dir\(\)"):
        fetch({"gone.xml": sha})
    assert fetch({"body.xml": sha}) == cache and (cache / "body.xml").read_bytes() == b"pinned"
    (cache / "body.xml").write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="delete it to fetch it again"):
        fetch({"body.xml": sha})
