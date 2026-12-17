"""Kit tests (rtb/kits/): every kit listed in rtb.kits.KITS is checked here, so a new robot is tested as soon as it
is listed.

Contracts (the marker `contract`: no stack, no container; `host`, so a kit on the real-time host is checked here too):
- The sheet and the emulation agree: every command the sheet offers has a handler, every refusal has a reason, the
  datasheet, the tools' text and the prompt name every command, and RTB's generic verbs are refused.
- A kit takes only its own options and levels, and refuses what is not its own, by its own adapter.
End to end:
- No free truth, and no motion at rest: a kit left alone in the corridor, turned, never moves by the referee's motion
  gate, refuses what is not its own through the running episode, and reports no world coordinates; any position it
  reports starts from zero at switch-on. One episode, so a kit on the real-time host boots once for all of it.
- Each product's own behaviour as its sheet states it, which the reference episodes cannot pin (a kit's video link;
  the Crazyflie's firmware: its supervisor, watchdog, crash recovery and landing
  against RTB's physics), and a live agent's view of a kit over the bridge and the MCP tools. The TurtleBot3 Burger's
  own behaviour is tests/test_turtlebot3.py's, on the real-time host. LeKiwi's host tests (its watchdog, base-only
  actions, servo readings and wheel faults, each a stack) left the suite on 7 November to keep it within 10 minutes.
- The Crazyflie's pilot reaching a point through its own commands; a kit on the real-time host drives its pilot in its
  h1-go reference (tests/test_cases.py).

The episodes run in h1-go's house with no movers and no camera (the video link's has a stand-in), from the corridor
(corr_w) facing east, as tests/test_contracts.py's.
"""

import dataclasses
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from rtb.core import cachefile  # noqa: E402
from rtb.core.agents import Agent, Reference  # noqa: E402
from rtb.core.episode import Episode  # noqa: E402
from rtb.core.runner import refuse_void, run_episode  # noqa: E402
from rtb.kits import DARK, KITS, kit_module  # noqa: E402
from rtb.robots.crazyflie.kit import (BIT_ARMED, BIT_AUTO_ARMED, BIT_CAN_FLY, BIT_CRASHED, BIT_FLYING,  # noqa: E402
                                BIT_HL_ACTIVE, BIT_HL_FINISHED, BIT_LOCKED, BIT_TUMBLED)
from rtb.robots.crazyflie.plant import FOOT  # noqa: E402
from rtb.kits.sheet import REQUIRED, Command  # noqa: E402
from rtb.kits.wire import realtime as is_realtime, relayed  # noqa: E402
from rtb.mujoco.plant import MujocoPlant  # noqa: E402
from rtb.testing.baselines import case_for  # noqa: E402

CASE = Path(__file__).resolve().parents[1] / "cases" / "h1-go.yaml"
MOBILE = [k for k in KITS if kit_module(k).SHEET.capabilities & {"base.planar", "base.flight"}]
# Every kit in KITS takes every contract. A kit on the real-time host (the Pupper, the TurtleBot3 Burger, LeKiwi, the
# Microduck) runs its makers' programs in a robot's container beside the world's, so the world lane runs each item
# parametrised by it in a stack of its own (rtb/testing/world_lane.py). A dark kit (rtb.kits.DARK) takes only the sheet's
# contract, which builds the kit's model and so
# fetches it into assets/cache before a world image is built: the contracts that run an episode leave a dark kit out
# rather than skip it, because rtb dev test counts a skipped MuJoCo test as a broken install (rtb/testing/suite.py)
SHEETED = [*KITS, *DARK]
CONTRACTED = list(KITS)
GENERIC = ({"verb": "move_to_point", "x": 1.0, "y": 0.0}, {"verb": "move_by_speed", "vx": 0.1, "yaw_rate": 0.0},
           {"verb": "hold"}, {"verb": "rotate", "yaw": 1.0}, {"verb": "land"}, {"verb": "move_hand_to", "x": 0.2,
                                                                                "y": 0, "z": 0.1})
FAR_SPOT = "corr_w"  # the corridor: 10 m of open floor east of it
contract = pytest.mark.contract


def lekiwi_stack(test):
    """LeKiwi's own behaviour is LeRobot's host's, in a robot's container on the real clock: each test of it is a stack of
    its own (the world lane, by its `robot` parameter), its episode on the wall's clock."""
    return pytest.mark.parametrize("robot", ["lekiwi"])(test)


def house_case(robot: str, spawn: str = FAR_SPOT, yaw: float = 0.0, limit_s: float = 60.0, world: str | None = None,
               **options):
    """The case with `robot` in it, no movers, at `spawn`; `world` (a map file) in place of the house, with a success
    that never holds, since the case's own names are the house's."""
    case = case_for(CASE)
    elsewhere = {} if world is None else {"world": world, "success": {"after": {"seconds": 2 * limit_s}}}
    return case.model_copy(update={"movers": [], "limit_s": limit_s, **elsewhere,
                                   "robot": case.robot.model_copy(update={"name": robot, "spawn": spawn, "yaw": yaw,
                                                                          "options": options})})


_plants: list[MujocoPlant] = []  # this test's, closed when it ends: a LeKiwi plant holds its host's process


@pytest.fixture(autouse=True)
def _close_plants():
    yield
    while _plants:
        _plants.pop().close()


def episode(robot: str, seed: int = 0, **kw) -> Episode:
    """An unsealed episode, as `run_episode` builds one (`kits.wire.relayed`)."""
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


@contract
@pytest.mark.host  # it builds the kit's model and reads its sheet: no robot runs, here or in a stack
@pytest.mark.parametrize("kit", SHEETED)
def test_a_kits_sheet_and_emulation_agree_and_the_agent_is_told_its_commands(kit):
    from rtb.box.task import first_task

    mod = kit_module(kit)
    sheet, k = mod.SHEET, mod.Kit({})
    scene = mujoco.MjSpec()  # its model builds (and a model fetched on first use is in assets/cache from here on)
    k.build(scene, "r/", (0.0, 0.0, 0.0), 0.0)
    scene.compile()
    assert sheet.levels and sheet.capabilities, f"{kit} offers no command or has no capabilities"
    text, help_ = sheet.datasheet(), sheet.command_help()
    for c in sheet.commands:
        if c.emulated:
            assert callable(getattr(k, c.handler, None)), f"{kit}: no handler for {c.name}"
            assert c.name in text and c.name in help_, f"{kit}: {c.name} missing from the datasheet or the tools"
        else:
            assert f"- {c.name} [" not in text, f"{kit}: {c.name} is not emulated but offered"
    assert sheet.product in text and sheet.pose in text
    case = house_case(kit)
    prompt = first_task(case)  # what the agent reads: the datasheet, and no claim of a world frame
    assert f"## Datasheet: {sheet.maker} {sheet.product}" in prompt and "world frame" not in prompt and prompt.isascii()
    assert "status` says over" in prompt, "the solver is told the task ends at the limit, closed or not"
    if sheet.cameras:  # the rate it is served at, beside the maker's, from the one place that sets it
        from rtb.mujoco.camera import served_hz

        hz = served_hz(case.robot.options.get("camera"))
        assert prompt.count(f"a new picture {hz:g} times a second, arriving ") == len(sheet.cameras), (kit, hz)
        late = sheet.cameras[0].latency_s  # and how late, at least: the sheet's latency, as rendering allows
        assert (f"at least {late:g} s after it is taken, as rendering allows" in prompt) == bool(late), (kit, late)
        assert k.camera_config(case.robot.options.get("camera"))["hz"] == hz
    def fits(a):  # a number the argument takes: its first choice, or 1 brought into its range (the Burger's 0.21 m/s)
        if a.choices:
            return a.choices[0]
        v = 1 if a.lo is None else max(1, a.lo)
        return v if a.hi is None else min(v, a.hi)

    for bad in (math.nan, math.inf, -math.inf, 10 ** 400):  # a number that is not finite is refused, never raised
        for c in (c for c in sheet.commands if c.emulated):
            for target in (a for a in c.args if a.type in ("float", "int")):
                args = {a.name: bad if a is target else fits(a) if a.type in ("float", "int") else True
                        if a.type == "bool" else (a.choices or ("x",))[0] for a in c.args}
                reason, _ = sheet.check({"verb": c.name, **args})
                assert reason and "finite" in reason, (kit, c.name, target.name, bad, reason)


@contract
@pytest.mark.host  # it builds the kit's model and reads the tables: no robot runs, here or in a stack
@pytest.mark.parametrize("kit", CONTRACTED)
def test_setup_fetches_the_models_a_kits_body_is_built_from_and_a_firmware_build_is_its_kits(kit, monkeypatch):
    """rtb/install/needs.py's tables are what `rtb setup` fetches, what `rtb doctor` looks for and what names the
    world's base. A model they leave out is fetched by the first run on a machine with a network, so nothing there
    misses it, and a change of its pins renames no base. Building the kit's body reads each model it is of through one
    of two calls, and those are the tables' models for it. A firmware's build (`<kit>_build.py`) is its kit's
    `firmware_build`: one neither the kit nor the tables name agree with each other (tests/test_images.py compares
    them), and the episode cache's key has nothing of that firmware."""
    import importlib

    import mujoco_menagerie

    from rtb.install import needs

    pinned, menagerie = set(), set()
    fetch, get = cachefile.fetch_pinned, mujoco_menagerie.get
    monkeypatch.setattr(cachefile, "fetch_pinned", lambda cache, *rest: pinned.add(cache) or fetch(cache, *rest))
    monkeypatch.setattr(mujoco_menagerie, "get", lambda name: menagerie.add(name) or get(name))
    emulation = kit_module(kit).Kit
    emulation({}).build(mujoco.MjSpec(), "r/", (0.0, 0.0, 0.0), 0.0)
    assert pinned or menagerie, f"{kit}'s body is built from a model fetched some other way"
    assert pinned == {m.MODEL_CACHE for m in needs.model_modules([kit])}, kit
    assert menagerie == set(needs.MENAGERIE.get(kit, ())), kit
    build = f"rtb.robots.{kit}.build"
    has = importlib.util.find_spec(build) is not None
    assert emulation.firmware_build is (importlib.import_module(build).BUILD if has else None), kit


def refuses_what_is_not_its_own(kit: str, command) -> None:
    """Generic verbs, unknown commands, missing or bad arguments are refused with a reason, through `command` (the
    kit's adapter's, or an episode's)."""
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


@contract
@pytest.mark.host  # the refusals are the kit's sheet's, RTB's code, before anything reaches a robot
@pytest.mark.parametrize("kit", CONTRACTED)
def test_a_kit_refuses_what_is_not_its_own(kit):
    """Generic verbs, unknown commands, missing or bad arguments are refused with a reason by the kit's own adapter,
    the one every episode of it builds. The same refusals through a running episode, with what the kit then reports,
    are `test_a_kit_left_alone_has_not_moved_by_the_referees_motion_gate_and_reports_no_world_coordinates`'s. A kit
    that runs here (the Crazyflie: its handlers need its built model) is sent them through an episode."""
    from rtb.hosts.realtime import lane

    if lane.unavailable(kit) is None:
        refuses_what_is_not_its_own(kit, episode(kit).solver.command)
    else:
        k = kit_module(kit).Kit({})
        refuses_what_is_not_its_own(kit, lambda cmd: k.command(cmd, 0.0))


# Where each kit that reports a position in its state keeps it (its own frame, from switch-on), at the episode's end. The
# Burger reports over ROS 2 alone, to a node RTB doesn't run: its /odom's drift is tests/test_turtlebot3.py's
ESTIMATES = {"crazyflie": lambda ep: (ep.solver.obs["state"]["stateEstimate.x"], ep.solver.obs["state"]["stateEstimate.y"])}


def drift(kit: str, seed: int) -> float:
    """Driven along the corridor to the kitchen by its pilot on `seed`, how far off the truth the kit's own position
    estimate ends, a share of the path."""
    from rtb.kits.pilot import pilot_for

    case = relayed(house_case(kit))
    ep = Episode(MujocoPlant(), case, seed)
    try:
        agent = pilot_for(case, Reference(), ep.plant)
        agent.reset(case, ep.world, ep.solver.obs)
        start = last = ep.truth().pos["robot"][:2].copy()
        path = 0.0
        while not ep.solver.over and not ep.solver.referee.done:
            for cmd in agent.act(ep.solver.obs, ep.truth()):
                ep.solver.command(cmd)
            ep.tick()
            here = ep.truth().pos["robot"][:2].copy()
            path, last = path + float(np.hypot(*(here - last))), here
        assert ep.solver.referee.done, f"{kit} seed {seed}: the pilot did not reach the kitchen"
        # the spawn faces +x (yaw 0), so the estimate's frame is the house's, moved to the spawn
        return float(np.hypot(*(np.asarray(ESTIMATES[kit](ep), float) - (last - start)))) / path
    finally:
        ep.plant.close()


@pytest.mark.parametrize("kit", [k for k in KITS if k in ESTIMATES])
def test_a_kits_own_position_estimate_drifts_as_a_products_does(kit):
    """No free truth in dead reckoning: a kit's own position estimate ends off the truth by more than 1% of the path
    on a drive (`drift`, seed 0). Noise drawn afresh each tick averages away (the first odometry of the Create 3, a kit
    since retired, ended 0.25-0.72% off here, 0.4 mm over a straight 10 m); a real estimate drifts (the Crazyflie's
    ended 7.4%, 8.2% and 6.7% off on seeds 0, 1 and 2, measured 22 November: one drive is the test, the seeds a
    sweep)."""
    error = drift(kit, 0)
    assert error > 0.01, f"{kit}: its estimate ends {error:.2%} of the path off the truth"


REST_S = 10.0


def _rest_heading(quat, axis=None):
    """Track one body axis for the entire run. Pick the more horizontal one at the first tick."""
    mat = np.empty(9)
    mujoco.mju_quat2Mat(mat, quat)
    if axis is None:
        # The forward projection reverses when a seated body pitches through vertical.
        axis = 0 if abs(mat[6]) <= abs(mat[7]) else 1
    return math.atan2(mat[3 + axis], mat[axis]), axis


@pytest.mark.parametrize("pitch", [0, 81])
def test_rest_heading_distinguishes_a_real_turn_from_pitch(pitch):
    def rotation(turn, lean):
        yaw, tilt = math.radians(turn) / 2, math.radians(lean) / 2
        return np.array([math.cos(yaw) * math.cos(tilt), -math.sin(yaw) * math.sin(tilt),
                         math.cos(yaw) * math.sin(tilt), math.sin(yaw) * math.cos(tilt)])

    start, axis = _rest_heading(rotation(0, pitch))
    for degrees in (0, 4, 90):
        end, _ = _rest_heading(rotation(degrees, pitch + 10), axis)
        assert math.degrees(end - start) == pytest.approx(degrees)


def at_rest(kit: str, seed: int = 0, seconds: float = REST_S, before=None, after=None, counted: bool = True) -> dict:
    """Left alone for `seconds` on `seed`, sent no command it takes: when the referee's motion gate said the robot first
    moved (None: never), the farthest any part of it went in the plane from its first tick, and how far it turned.
    Spawned in the corridor (FAR_SPOT), turned 1.3 rad. `before(ep)` runs at its start, `after(ep)` at its end: one
    stack's boot on the real-time host serves every check of a robot left alone (tests/conftest.py). Judged only if the
    run counts, unless `counted` is False: a run whose physics thread the test holds is void by its lag, and its `after`
    judges it."""
    from rtb.core.checks import carriers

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


REST_YAW = 1.3  # turned, so no reported number may be the true yaw by chance (not 1 rad: a drone reads 1.0 g at rest)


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
    text = json.dumps(ep.plant.interface()) + json.dumps(ep.solver.command({"verb": "teleport"}))
    assert f"{x:.2f}" not in text and f"{y:.2f}" not in text
    for key in ("odom", "odometry"):
        if key in obs["state"]:
            assert abs(obs["state"][key]["x"]) < 0.02 and abs(obs["state"][key]["y"]) < 0.02, (kit, obs["state"][key])


def left_alone(kit: str, before=None, after=None, counted: bool = True) -> None:
    """A robot at rest never moves by the referee's gate (`first_motion_t` None, rtb/core/referee.py's `_Motion`),
    though its start is its first tick, inside the spawn's settle: whatever it does as it settles and stands stays far
    inside EPS_M and TURN_RAD (`at_rest`, the figures the gate's text gives): a quarter of the first, a fifth of the
    second. The Microduck turns the most: left limp where it was set down, it slumps and turned 1.65 degrees in 10 s
    (measured in lockstep, D6). LeKiwi's hand goes the farthest: in the episode's first 0.15 s its arm goes from
    where it is spawned to where its host's servos hold it: 7.8 to 8.2 mm at its peak before the keeper placed the
    robot's computer, and 10.1 to 10.4 mm since, on a DGX Spark's slow cores (six runs and ten, 1 December 2026: the
    world was under 1 ms late in both, and the robot's boot took 3.7 s where it had taken 2.9 s, so its host may
    take hold of an arm that has sunk further; that cause was not checked). Until then the line was a fifth of
    EPS_M, 10 mm.
    At its start it is sent what is not its own (generic verbs, unknown commands, missing or bad arguments), each
    refused with a reason through the running episode; at its end, spawned in the corridor away from the origin and
    turned, it reports no world coordinates (`reports_no_world_coordinates`). One episode, so a robot on the real-time
    host boots once for all three; `before(ep)` and `after(ep)` add a test's own steps to it (`at_rest`'s)."""
    from rtb.core.checks.reach import EPS_M
    from rtb.core.referee import TURN_RAD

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


# The robots whose own files leave them alone and hold their physics thread in the same episode, on one boot
# (tests/test_lekiwi_realtime.py, tests/test_turtlebot3.py)
HELD_WHEN_LEFT_ALONE = {"lekiwi", "turtlebot3"}


# The robots whose left-alone run here is a slow real-time stack: `rtb dev test --manual` alone runs it (rtb/testing/suite.py).
# The reBot B601-DM's since its wire (30 November 2026), and the SO-101's since its own (2 December 2026): an arm's base
# is bolted down, so the gate's motion is never its, and what it refuses is its in-process tests'
# (`test_a_kit_refuses_what_is_not_its_own`). The SO-101's stack needs its PC's image, which fetches packages to build.
LEFT_ALONE_BY_HAND = {"pupper", "microduck", "b601", "so101"}


@pytest.mark.parametrize("kit", [pytest.param(k, marks=pytest.mark.manual) if k in LEFT_ALONE_BY_HAND else k
                                 for k in CONTRACTED if k not in HELD_WHEN_LEFT_ALONE])
def test_a_kit_left_alone_has_not_moved_by_the_referees_motion_gate_and_reports_no_world_coordinates(kit):
    """`left_alone`'s checks."""
    left_alone(kit)


@contract
def test_a_querys_command_reaches_the_handler_its_sheet_names():
    """A product whose command is a query (`battery?`) has its kit's method of the name the contract above looks for
    (`Command.handler`), and the dispatcher calls that one: it looked for `on_battery?`, a name no method has."""
    from rtb.kits.base import KitAdapter
    from rtb.robots.crazyflie.kit import SHEET

    class Asked(KitAdapter):
        sheet = dataclasses.replace(SHEET, commands=(Command("battery?", "system"),))

        def build(self, scene, prefix, pos, yaw):
            raise NotImplementedError

        def on_battery_q(self, a, t):
            return {"ok": True, "reason": "87"}

    assert Asked({}).command({"verb": "battery?"}, 0.0) == {"ok": True, "reason": "87"}


@contract
@pytest.mark.host  # the options and levels are the kit's adapter's, RTB's code, checked before any robot starts
@pytest.mark.parametrize("kit", CONTRACTED)
def test_a_kit_takes_only_its_own_options_and_a_withheld_level_is_refused(kit):
    """The case's robot options build the kit's adapter (`KitAdapter.__init__`), which refuses an option or a level it
    does not know, and its sheet refuses a command of a level the case withheld. A kit that runs here takes the same
    through an episode."""
    from rtb.hosts.realtime import lane

    mod = kit_module(kit)
    for bad in ({"cruise_z": 1.0}, {"levels": ["teleportation"]}, {"levels": []}):
        with pytest.raises(ValueError):
            mod.Kit(bad)
        if lane.unavailable(kit) is None:
            with pytest.raises(ValueError):
                Episode(MujocoPlant(), house_case(kit, **bad), 0)
    sheet = mod.SHEET
    keep = [lv for lv in sheet.levels if lv != "system"][:1] or ["system"]
    k = mod.Kit({"levels": keep})
    command = episode(kit, levels=keep).solver.command if lane.unavailable(kit) is None else lambda c: k.command(c, 0.0)
    for c in sheet.commands:
        if c.emulated and c.level not in keep:
            args = {a.name: (a.choices[0] if a.choices else (a.lo if a.lo is not None else 0) if a.type != "bool"
                             else True) for a in c.args if a.default is REQUIRED}
            ack = command({"verb": c.name, **args})
            assert not ack["ok"] and "level" in ack["reason"], (kit, c.name, ack)


@pytest.mark.host  # the option, the sheet and the battery's own arithmetic: no robot starts
def test_the_crazyflies_endless_battery_is_an_option_no_case_takes_no_other_kit_has_and_off_everything_is_as_it_was():
    """`battery: endless` (rtb/robots/crazyflie/kit.py): a battery that does not run down, which is not the real
    robot's. Off (no option, or `battery: real`) the kit, its sheet and its battery are today's: the sheet is `SHEET`
    itself, and the battery is empty after the sheet's 7 minutes at the stock drone's hover. On, the sheet an agent
    reads says it is not the real robot, the battery has used nothing after an hour and reads what a fresh one does
    under the same load, and a supply pad's swap leaves it endless. A kit with no such option refuses it."""
    from collections import deque

    from casefiles import case_files

    from rtb.core.case import load_case
    from rtb.kits import sheet_for
    from rtb.robots.crazyflie import kit as crazyflie
    from rtb.robots.crazyflie.drone import Drone
    from rtb.robots.crazyflie.plant import HOVER_STOCK_N, Battery

    assert not any("battery" in (load_case(f).robot.options or {}) for f in case_files())
    for off in ({}, {"battery": "real"}, {"camera": {"hz": 10}}):
        kit = crazyflie.Kit(off)
        assert kit.sheet is crazyflie.SHEET and not kit.endless_battery, off
    assert sheet_for("crazyflie", {"battery": "real"}) is crazyflie.SHEET
    assert sheet_for("crazyflie", {"launcher": True, "battery": "real"}) is crazyflie.LAUNCHER_SHEET
    on = crazyflie.Kit({"battery": "endless"})
    assert on.endless_battery and on.sheet == sheet_for("crazyflie", {"battery": "endless"})
    assert on.sheet.body == crazyflie.SHEET.body + crazyflie.ENDLESS_BATTERY and "NOT the real robot" in on.sheet.body
    assert dataclasses.replace(on.sheet, body=crazyflie.SHEET.body) == crazyflie.SHEET  # that sentence, nothing else
    armed = crazyflie.Kit({"launcher": True, "battery": "endless"}).sheet
    assert armed.body == crazyflie.LAUNCHER_SHEET.body + crazyflie.ENDLESS_BATTERY
    for bad in ("full", True, 1.0, None):
        with pytest.raises(ValueError, match="battery is one of real, endless"):
            crazyflie.Kit({"battery": bad})
    for other in (k for k in KITS if k != "crazyflie"):
        with pytest.raises(ValueError, match="unknown robot options"):
            kit_module(other).Kit({"battery": "endless"})

    hover = np.full(4, HOVER_STOCK_N)
    real, endless, fresh = Battery(), Battery(endless=True), Battery()
    loaded = fresh.step(0.1, hover)
    for _ in range(7 * 60 * 10):  # the sheet's 7 minutes, in steps of 0.1 s
        real.step(0.1, hover)
    assert real.used > 0.98 and real.voltage < 3.2, (real.used, real.voltage)
    for _ in range(60 * 60 * 10):
        endless.step(0.1, hover)
    held = endless.voltage  # settled: the current it draws at this voltage gives this voltage
    assert endless.used == 0.0 and endless.step(0.1, hover) == pytest.approx(held, abs=1e-9)
    assert held == pytest.approx(loaded, abs=2e-3) and 3.9 < held < 4.1, (held, loaded)  # a fresh one's, hovering
    drone = Drone(None, None, deque(), lambda raw: None, endless_battery=True)
    drone.resupply()
    assert drone.battery.endless and not Drone(None, None, deque(), lambda raw: None).battery.endless


@contract
def test_a_robot_on_the_real_time_host_has_rtbs_relay_on_every_unsealed_run_and_never_on_a_sealed_one(monkeypatch):
    """A kit on the real-time host (its wire declares `REALTIME`: the Pupper, the Burger) has RTB's relay on the robot (`relay: true`:
    its `reference_units`) on every unsealed run, RTB's own hosting, whoever drives it: a pilot, a replay, a cheater that
    sends its own commands, or a tools-mode solver over the bridge. A sealed run's never has it, even when its case asks
    (refused), and no other kit's case is changed. The rule is `kits.wire.relayed`'s alone. Each episode stops where it is
    built (`Episode` stood in for), so no robot starts."""
    from rtb.core import bridge, runner
    from rtb.core.agents import RandomAgent, ReplayAgent
    from rtb.kits.wire import realtime
    from rtb.testing.cheaters import InstantDone

    class Built(Exception):
        pass

    def built(plant, case, seed, **kw):
        raise Built(case.robot.options)

    for module in (runner, bridge):
        monkeypatch.setattr(module, "Episode", built)
    monkeypatch.delenv("RTB_EPISODE_CACHE", raising=False)  # no plant to key an episode by

    def options(start) -> dict:
        with pytest.raises(Built) as e:
            start()
        return e.value.args[0]

    flyer = house_case("crazyflie")
    assert realtime("crazyflie") is None
    for robot in ("pupper", "turtlebot3"):
        case = house_case(robot)
        assert realtime(robot) is not None
        for agent in (Reference(), ReplayAgent(log=[]), InstantDone(), RandomAgent(None)):
            assert options(lambda a=agent: run_episode(None, case, 0, a)) == {"relay": True}, (robot, agent.name)
        assert options(lambda: bridge.serve_episode(None, case, 0)) == {"relay": True}, robot
        assert options(lambda: bridge.serve_episode(None, case, 0, sealed=True)) == {}, robot
        with pytest.raises(ValueError, match="a sealed run has no relay"):
            bridge.serve_episode(None, house_case(robot, relay=True), 0, sealed=True)
    assert options(lambda: run_episode(None, flyer, 0, Reference())) == {}
    assert options(lambda: bridge.serve_episode(None, flyer, 0)) == {}


@contract
def test_a_relayed_pupper_on_a_side_of_a_match_reaches_its_own_sides_relay():
    """The relay's socket is in the robot's volume (kit.py's `RELAY_SOCKET`, `in_volume`): a match's side b reaches
    side b's relay, at ROOT-b, not the lone robot's path that both sides' would share. Nothing connects at the bind."""
    import mujoco

    from rtb.hosts.realtime import ROOT
    from rtb.robots.pupper import kit as pupper
    from rtb.robots.pupper import realtime as pr

    spec = mujoco.MjSpec()
    kit = pupper.Kit({"relay": True})
    kit.build(spec, "b/", (0.0, 0.0, 0.0), 0.0)
    model = spec.compile()
    kit.entity = "b"
    kit.bind(model, mujoco.MjData(model), "b/", np.random.default_rng(0))
    try:
        assert kit.relay.path == f"{ROOT}-b{pr.REFERENCE_SOCKET[len(ROOT):]}" != pr.REFERENCE_SOCKET
    finally:
        kit.close()


@contract
def test_a_real_time_kit_whose_meet_fails_closes_its_client_with_it(monkeypatch):
    """The devices process's meet with the robot's launcher fails (a launcher that never came, which fails the boot:
    client.py's `meet`): the kit's start raises it, and its `close` closes the client the meet was made by, which lets
    the Pupper's mailboxes go. A kit that took its client only once the meet was done would have none to close."""
    import mujoco

    from rtb.hosts.realtime import BootFailed
    from rtb.hosts.realtime.client import ClientPhase, HostClient
    from rtb.robots.pupper import kit as pupper

    met = []

    def meet(self, wait_s=0.0):
        met.append(self)
        raise BootFailed("the robot's launcher didn't come, or didn't answer, in 0 s: no launcher")

    monkeypatch.setattr(HostClient, "meet", meet)
    monkeypatch.setattr(pupper.Kit, "unavailable", lambda self: None)  # as in a stack's world
    spec = mujoco.MjSpec()
    kit = pupper.Kit({})
    kit.build(spec, "", (0.0, 0.0, 0.0), 0.0)
    model = spec.compile()
    kit.bind(model, mujoco.MjData(model), "", np.random.default_rng(0))
    try:
        with pytest.raises(BootFailed, match="no launcher"):
            kit.start(None, 0)
    finally:
        kit.close()
    assert len(met) == 1 and met[0].phase is ClientPhase.CLOSED


@contract
def test_the_turtlebot3s_start_clock_senses_and_devices_faults_are_refused_by_name_out_of_their_phase(monkeypatch):
    """The TurtleBot3 kit's clock (`moment_at`) is the boot's and the episode's, its senses the episode's, and the
    faults its devices process makes (the board's, the bus's, the USB link's) are there from the robot's power-on to its
    close: each asked before (bound, or met with a power-on that failed) or after (closed) is refused in the kit's own
    name, while the pack's sag, the physics' own, is taken in any phase. Its start is the build's, once: a second, or
    one after its close, is refused before a client is made (main made one, and left it open, before its move failed)."""
    import mujoco

    from rtb.hosts.realtime.client import HostClient
    from rtb.robots.turtlebot3 import kit as tb
    from rtb.robots.turtlebot3 import realtime as tr

    monkeypatch.setattr(HostClient, "meet", lambda self, wait_s=0.0: None)  # met, with no process: its power-on fails
    monkeypatch.setattr(tb.Kit, "unavailable", lambda self: None)  # as in a stack's world, which the meet stand-in needs none of
    scene = mujoco.MjSpec.from_string(tr.room_xml())
    kit = tb.Kit({})
    kit.build(scene, "tb3/", (0.0, 0.0, 0.0), 0.0)
    model = scene.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    kit.bind(model, data, "tb3/", np.random.default_rng(0))

    def refusals(phase: str) -> None:
        with pytest.raises(RuntimeError, match=f"^Kit.moment_at: refused while {phase}$"):
            kit.moment_at(0.0)
        for call, ask in (("senses", kit.senses), *(
                ("fault", lambda kind=kind: kit.fault(kind, 5)) for kind in ("cut", "drop2", "unplug2", "unlink", "late7"))):
            with pytest.raises(RuntimeError, match=f"^turtlebot3.Kit.{call}: refused while {phase}$"):
                ask()

    try:
        refusals("Bound")
        with pytest.raises(RuntimeError, match="HostClient.power_on: refused while NEW"):
            kit.start(None, 0)
        refusals("Met")
        with pytest.raises(RuntimeError, match="^Kit.start: refused while Met$"):
            kit.start(None, 0)
        kit.fault("sag", 5)
    finally:
        kit.close()
    refusals("Closed")
    with pytest.raises(RuntimeError, match="^Kit.start: refused while Closed$"):
        kit.start(None, 0)
    kit.fault("sag", 7)
    assert kit.faults == ["sag@5", "sag@7"]


@contract
@pytest.mark.parametrize("step_ns", [500_000, 1_000_000, 2_000_000, 5_000_000])  # every real-time kit's, and 1 ms
def test_a_steps_moment_is_whole_steps_from_its_anchor_however_far_the_physics_clock_has_drifted(step_ns):
    """MuJoCo's clock is a float sum of steps: an hour in, it is 55 to 504 ns off its step (the sum here, as MuJoCo
    makes it). A step's moment is counted in whole steps all the same, and a time that is no step's start is refused.
    Before, each kit rounded that float to the nanosecond for itself, so a moment was off its grid with it."""
    from types import SimpleNamespace

    from rtb.hosts.realtime.kit import Episode, Moment
    from rtb.robots.pupper.kit import Kit

    clock = np.add.accumulate(np.full(3600 * 10**9 // step_ns, step_ns / 1e9))  # after each step of an hour
    kit = Kit()
    kit.step_ns, kit.phase = step_ns, Episode(SimpleNamespace(), 12_345_678_901)
    off = 0
    for step in (1, 2, 3, len(clock) // 2, len(clock) - 1, len(clock)):
        t = float(clock[step - 1])
        assert kit.moment_at(t) == Moment(step, 12_345_678_901 + step * step_ns)
        off = max(off, abs(round(t * 1e9) - step * step_ns))
    assert 50 < off < 600, off  # the float's own error, which the moment has none of
    with pytest.raises(ValueError, match="no physics step"):
        kit.moment_at(3.0 + 0.4 * step_ns / 1e9)


@contract
def test_a_real_time_kit_saves_the_hosts_report_exactly_when_its_client_is_powered(tmp_path):
    """`save` writes `realtime.json` from the client's power-on, which is when `HostClient.report` answers, and the units'
    logs always: a boot that failed before it (a refused scheduling policy fails in STARTED, a meet in MET) writes none
    and saves without raising, so the bench keeps its bench.json; a kit whose client is powered writes it, even while
    the kit itself is still met (a match's world powers both clients before either kit moves)."""
    from types import SimpleNamespace

    from rtb.hosts.realtime.client import ClientPhase
    from rtb.hosts.realtime.kit import Met
    from rtb.robots.turtlebot3 import kit as tb

    def report():
        if host.phase is not ClientPhase.POWERED:  # as HostClient.report refuses
            raise RuntimeError(f"HostClient.report while the client is {host.phase.name.lower()}")
        return {"rows": []}

    for phase in ClientPhase:
        if phase in (ClientPhase.NEW, ClientPhase.CLOSED):
            continue  # a kit holds no client before it is started, nor after it closes (`close`)
        kit, out, logged = tb.Kit({}), tmp_path / phase.name, []
        out.mkdir()
        host = SimpleNamespace(phase=phase, report=report, save_logs=logged.append)
        kit.phase = Met(host)  # its client made, as `_meet` leaves it
        kit.save(out)
        assert logged == [out], phase  # the units' logs, beside the report
        assert (out / "realtime.json").exists() is (phase is ClientPhase.POWERED), phase


# ---------------------------------------------------------------- the pilot (full: the references drive every kit)


class GoEast(Agent):
    """move_to_point 1.5 m east of the start (at 1 m for a flyer), then hold."""
    name = "go-east"
    privileged = True

    def reset(self, case, world, obs):
        x, y = obs["pose"][:2]
        self.goal = {"verb": "move_to_point", "x": float(x) + 1.5, "y": float(y), "z": 1.0}
        self.sent = False

    def act(self, obs, truth=None):
        if not self.sent:
            self.sent = True
            return [self.goal]
        return []


PILOT_S = 8.0  # long enough to get there and stay: the Crazyflie is within 0.3 m of the point for good from 3.9 s

# A kit on the real-time host drives its pilot through its own commands in its h1-go reference (tests/test_cases.py,
# which refuses a refused command too), so its own stack for this would be a second boot for the same (the suite's 10
# minutes, 7 November)
@pytest.mark.parametrize("kit", [k for k in MOBILE if is_realtime(k) is None])
def test_the_pilot_reaches_a_point_through_the_kits_own_commands(kit, tmp_path):
    case = house_case(kit, limit_s=PILOT_S)
    plant = MujocoPlant()
    try:
        r = run_episode(plant, case, 0, GoEast(), out_dir=tmp_path, stop_on_success=False, counted=True)
        sent = [json.loads(line) for line in (tmp_path / "world" / "commands.jsonl").read_text().splitlines()]
        names = {c.name for c in kit_module(kit).SHEET.commands}
        assert sent and all(row["cmd"]["verb"] in names for row in sent), "a generic verb reached the robot"
        assert r["refusals"] == 0, r["refused_commands"]
        trace =[json.loads(line) for line in (tmp_path / "world" / "trace.jsonl").read_text().splitlines()]
        start, end = np.array(trace[0]["pos"]["robot"]), np.array(trace[-1]["pos"]["robot"])
        assert abs(end[0] - start[0] - 1.5) < 0.3 and abs(end[1] - start[1]) < 0.3, (start, end)
    finally:
        plant.close()


# ---------------------------------------------------------------- each product


@pytest.mark.host  # the plant's video link and LeKiwi's sheet: its body held still here, no stack (held_lekiwi)
@pytest.mark.parametrize("robot", ["lekiwi"])
def test_a_kits_frames_reach_the_agent_after_its_video_link_and_lekiwis_without_their_capture_time(robot, held_lekiwi):
    """The plant's video link, with a stand-in camera: a frame waits out the kit's latency (LeKiwi's 0.1 s) and the
    newest old enough is served, and the agent's copy has no `t` (LeKiwi's JPEGs carry none) while the harness's keeps
    it."""
    from rtb.mujoco.camera import FrameDelay
    from rtb.mujoco.eye import Drawing

    class StubCamera:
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
    assert camera.latency_s == 0.1 and not camera.stamped
    ep = episode(robot, camera={"hz": 5})  # a camera, but no renderer: the stand-in draws
    ep.plant.eyes["robot"]._to(Drawing(StubCamera()))
    ticks(ep, 0.06)
    assert "camera" not in ep.solver.obs  # the frame of t = 0 is 0.06 s old: still on its way
    ticks(ep, 0.06)
    assert ep.solver.obs["camera"]["t"] == 0.0
    taken = ep.t
    ep.plant.camera.draw(taken)
    ticks(ep, 0.06)
    assert ep.solver.obs["camera"]["t"] == 0.0  # the new one is on its way: the last one delivered is still served
    ticks(ep, 0.06)
    assert ep.solver.obs["camera"]["t"] == pytest.approx(taken)  # the harness knows when it was taken
    seen = ep.plant.agent_obs(ep.solver.obs)["camera"]
    assert "t" not in seen and seen["data"] == "AAAA" and (seen["width"], seen["height"]) == (640, 480)


class _Idle:
    """A camera that draws at once: every request is taken."""

    def __init__(self):
        self.asked: list[float] = []

    def refuses(self, t):
        return False

    def request(self, t, cam, **shown):
        self.asked.append(t)
        return object()

    def latest(self, now):
        return None

    def close(self):
        pass


def _asked_for(robot: str, look: str, hz: float, seconds: float) -> tuple[list[float], float]:
    """The times of the pictures the plant asks a camera that is always idle for, and the physics step."""
    from rtb.mujoco.eye import Drawing

    _plants.append(MujocoPlant())
    case = relayed(house_case(robot, camera={"hz": hz}).model_copy(update={"look": look}))
    ep = Episode(_plants[-1], case, 0)
    camera = _Idle()
    ep.plant.eyes["robot"]._to(Drawing(camera))
    ticks(ep, seconds)
    return camera.asked, ep.plant.model.opt.timestep


@pytest.mark.host  # the plant's own schedule: LeKiwi's body held still here, no stack (held_lekiwi)
@pytest.mark.parametrize("robot", ["lekiwi"])
def test_a_camera_is_asked_for_its_rate_whatever_the_physics_step_and_on_a_whole_step_rate_when_it_always_was(
        robot, held_lekiwi):
    """30 a second on LeKiwi's 5 ms steps is 30 a second, each picture at the first step at or past its slot: until 30
    November 2026 a slot was counted from the last picture taken, so every one came 35 ms after the last, 28.6 a
    second. At 5 a second, every shipped case's rate, which falls on whole steps, each is when it always was."""
    asked, step = _asked_for(robot, "basic", 30.0, 2.0)
    assert step == 0.005 and len(asked) == 61, (step, asked)  # the slot of t = 0 to the one at 2 s
    late = [t - n / 30 for n, t in enumerate(asked)]
    assert -1e-6 < min(late) and max(late) < step, late
    assert _asked_for(robot, "basic", 5.0, 1.0)[0] == pytest.approx([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])


def test_under_look_calibrated_the_plant_asks_the_crazyflies_camera_for_the_60_pictures_a_second_its_datasheet_says():
    """A robot with no gate and no kit of its own to ask: the plant asks at its physics steps, not at its 50 ms ticks
    alone, which gave 20 a second until 30 November 2026."""
    asked, step = _asked_for("crazyflie", "calibrated", 5.0, 1.0)  # calibrated is the product's own rate, whatever the case's
    assert step == 0.001 and len(asked) == 61, (step, asked)
    assert max(t - n / 60 for n, t in enumerate(asked)) < step + 1e-6, asked


@pytest.mark.host  # each kit's pilot and its sheet, no stack
@pytest.mark.parametrize("kit, cmd", [("turtlebot3", {"verb": "land"}), ("pupper", {"verb": "land"}),
                                      ("turtlebot3", {"verb": "grip", "close": True}),
                                      ("crazyflie", {"verb": "move_hand_to", "x": 0, "y": 0, "z": 0.5})])
def test_a_kits_pilot_refuses_a_verb_its_body_cannot_carry_and_says_why(kit, cmd):
    """As any other body refuses it (`commands.refuse_reason`): `land` on a ground robot was taken and did nothing, so
    one told to drive and then to land drove on at its last speed, and `grip` on a body with no gripper did nothing
    and said nothing. The kit's datasheet says what it has, as the case names it, so a pilot on a plant with no body
    to reach (the kinematic plant's) is held to it too."""
    pilot = kit_module(kit).Pilot(Agent(), plant=None)
    pilot.case = house_case(kit)  # what `reset` takes: the pilot is asked nothing of its plant here
    with pytest.raises(ValueError, match=f"the {kit} pilot cannot carry it: {cmd['verb']} needs one of"):
        pilot.accept(cmd)


@pytest.mark.host  # LeKiwi's pilot and its IK, on its body held still here, no stack (held_lekiwi)
@pytest.mark.parametrize("robot", ["lekiwi"])
def test_lekiwis_pilot_hands_its_ik_the_commanded_point_itself(robot, held_lekiwi):
    """A plain `move_hand_to` (no `line`) has the arm's IK solve for the point the agent sent, to the bit, as before the
    straight-line move came in (versus step 7), and a `line: true` one ends on it: the line's last point is the point
    itself, not `here + (p - here)`, which differs from it by an ulp on about a fifth of points. A command's points as an
    agent sends them, to the millimetre, about the arm's base, some of them points that sum moves."""
    sent: list[dict] = []

    class Inner(Agent):
        def reset(self, case, world, obs):
            pass

        def act(self, obs, truth=None):
            out, sent[:] = list(sent), []
            return out

    ep = episode(robot)
    pilot = kit_module(robot).Pilot(Inner(), ep.plant)
    pilot.reset(ep.case, ep.world, ep.plant.observe())
    arm = pilot.kit.arm
    solved: list[np.ndarray] = []
    solve = arm.solve
    answers: list = []

    def spy(p, *a, **k):
        solved.append(np.array(p, dtype=float))
        answers.append(solve(p, *a, **k))
        return answers[-1]

    arm.solve = spy
    arm.sync()
    (bx, by, _), base_yaw = arm.base()
    here = ep.plant.data.site_xpos[arm.tcp].copy()
    rng = np.random.default_rng(11)
    moved = lines = 0
    for n in range(30):
        reach, ang = float(rng.uniform(0.15, 0.35)), base_yaw + float(rng.uniform(-1.0, 1.0))
        p = np.round([bx + reach * math.cos(ang), by + reach * math.sin(ang), float(rng.uniform(0.0, 0.3))], 3)
        moved += bool((here + (p - here) != p).any())
        line = n % 3 == 2
        sent.append({"verb": "move_hand_to", "x": float(p[0]), "y": float(p[1]), "z": float(p[2]),
                     **({"line": True} if line else {})})
        solved.clear()
        answers.clear()
        pilot.act({"t": ep.t}, ep.plant.truth())
        assert solved and (line or len(solved) == 1), (n, len(solved))
        if line and answers[-1] is None:
            continue  # a line the IK broke on before its end: refused, its point never asked for
        lines += line
        assert solved[-1].tobytes() == p.tobytes(), (n, line, p, solved[-1], solved[-1] - p)
    assert moved > 0 and lines > 0, (moved, lines)  # points `here + (p - here)` changes; lines solved to their end


@pytest.mark.host  # LeKiwi's pilot, on its body held still here, no stack (held_lekiwi)
@pytest.mark.parametrize("robot", ["lekiwi"])
def test_lekiwis_pilot_given_an_unreachable_hand_point_where_a_goal_was_reached_is_active_on_it_and_not_arrived(
        robot, held_lekiwi):
    """An unreachable `move_hand_to` given where a goal had been reached (rtb/robots/lekiwi/kit.py's `Refused`): the
    inner agent sees the pilot active on `move_hand_to`, the verb it was given, and not arrived, so an agent waiting on
    that verb is not told its point was reached; nothing is sent."""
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
    x, y = (float(v) for v in ep.plant.truth().pos["robot"][:2])
    given.append({"verb": "move_to_point", "x": x, "y": y})  # where it stands: the drive arrives at once
    pilot.act({"t": ep.t}, ep.plant.truth())
    seen = pilot.inner_obs({"t": ep.t})
    assert (seen["active"], seen["arrived"]) == ("move_to_point", True), seen
    given.append({"verb": "move_hand_to", "x": 5.0, "y": 5.0, "z": 3.0})  # metres past the arm's reach
    assert pilot.act({"t": ep.t}, ep.plant.truth()) == []
    seen = pilot.inner_obs({"t": ep.t})
    assert (seen["active"], seen["arrived"]) == ("move_hand_to", False), seen


@pytest.mark.host  # LeKiwi's pilot, on its body held still here, no stack (held_lekiwi)
@pytest.mark.parametrize("robot", ["lekiwi"])
def test_lekiwis_pilot_given_an_unreachable_hand_point_after_an_arm_move_arrived_is_not_arrived(robot, held_lekiwi):
    """An unreachable `move_hand_to` given once an arm move has arrived is refused as one given where any goal had been
    reached (rtb/robots/lekiwi/kit.py's `Refused`): active on `move_hand_to`, not arrived, so the inner agent is not
    told a point it never reached was reached. The held arm stays where it is, so the move to the hand's own point
    arrives."""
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
    h = pilot.kit.hand_pose()
    given.append({"verb": "move_hand_to", "x": h["x"], "y": h["y"], "z": h["z"]})  # where the hand is
    for t in (ep.t, ep.t + 2.0):  # the move's profile done
        pilot.act({"t": t}, ep.plant.truth())
    seen = pilot.inner_obs({"t": ep.t + 2.0})
    assert (seen["active"], seen["arrived"]) == ("move_hand_to", True), seen
    given.append({"verb": "move_hand_to", "x": 5.0, "y": 5.0, "z": 3.0})  # metres past the arm's reach
    assert pilot.act({"t": ep.t + 2.05}, ep.plant.truth()) == []
    seen = pilot.inner_obs({"t": ep.t + 2.05})
    assert (seen["active"], seen["arrived"]) == ("move_hand_to", False), seen


LEKIWI_ARM = [f"arm_{n}.pos" for n in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll",
                                         "gripper")]


def cf_up(height: float = 1.0, **kw) -> Episode:
    """A Crazyflie that has taken off with the high-level commander and is hovering (its firmware booted before 0)."""
    ep = episode("crazyflie", **kw)
    assert ep.solver.command({"verb": "takeoff", "absolute_height_m": height, "duration_s": 2.0})["ok"]
    ticks(ep, 3.5)
    return ep


def cf_stream(ep: Episode, seconds: float, every: float = 0.2, **sp) -> None:
    """Hover setpoints renewed every `every` seconds, as cflib's MotionCommander thread renews them."""
    setpoint = {"verb": "send_hover_setpoint", "vx": 0.0, "vy": 0.0, "yawrate": 0.0, "zdistance": 1.0, **sp}
    n = round(every / ep.control_dt)
    for i in range(round(seconds / ep.control_dt)):
        if i % n == 0:
            ep.solver.command(setpoint)
        ep.tick()


def cf_z(ep: Episode) -> float:
    return ep.truth().pos["robot"][2]


def cf_info(ep: Episode) -> int:
    """The supervisor's bitfield as the drone last logged it (every 100 ms)."""
    return ep.solver.obs["state"]["supervisor.info"]


def cf_set_down(ep: Episode, upside_down: bool) -> None:
    """The drone set down at rest on the floor where it is, upside down (as a crash leaves it) or upright (as a person
    rights it): the test's hand, not a command."""
    kit = ep.plant.adapter
    q, d = kit.view.qadr, kit.data
    d.qpos[q + 2] = 0.03 if upside_down else FOOT
    d.qpos[q + 3:q + 7] = [0.0, 1.0, 0.0, 0.0] if upside_down else [1.0, 0.0, 0.0, 0.0]
    d.qvel[kit.view.dadr:kit.view.dadr + 6] = 0.0
    mujoco.mj_forward(kit.model, d)


def _exchange_fds() -> int:
    """This process's open firmware exchanges' files: their memfds and eventfds."""
    import os

    names = []
    for fd in os.listdir("/proc/self/fd"):
        try:
            names.append(os.readlink(f"/proc/self/fd/{fd}"))
        except OSError:
            continue  # the listing's own
    return sum(n.startswith("/memfd:rtb-firmware") or n == "anon_inode:[eventfd]" for n in names)


def _running(path: Path) -> list[int]:
    """The processes whose command line names `path`."""
    import os

    pids = []
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            argv = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
        except OSError:
            continue  # ended while listed
        if str(path).encode() in argv:
            pids.append(int(pid))
    return pids


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")
def test_a_crazyflie_whose_firmware_tables_cannot_be_read_leaves_no_firmware_process_or_exchange(tmp_path, monkeypatch):
    """A firmware program with no tables (`toc*.json`) beside it: its start fails, and once the plant is closed neither
    the program's process nor its exchange is left, as the kit owns the board from the moment it powers it on."""
    import shutil

    from rtb.robots.crazyflie.build import program
    from rtb.kits.firmware_build import FirmwareBuild

    copy = tmp_path / program().name
    shutil.copy2(program(), copy)  # the program alone, its tables left behind
    monkeypatch.setattr(FirmwareBuild, "program", lambda build: copy)
    before = _exchange_fds()
    with pytest.raises(FileNotFoundError):
        episode("crazyflie")
    _plants.pop().close()
    assert _running(copy) == [], "the firmware's process is left running"
    assert _exchange_fds() == before, "the firmware's exchange is left open"


def test_crazyflie_takes_off_and_hovers_through_the_high_level_commander_with_no_streaming():
    """Bitcraze's firmware, booted at rest before the episode: armed by its auto-arm, able to fly, no trajectory (info
    0x20e). A take-off by the high-level commander flies its trajectory, then hovers on the planner's own setpoints,
    which need no renewal: no watchdog."""
    ep = episode("crazyflie")
    st = ep.solver.obs["state"]
    assert st["supervisor.info"] == BIT_ARMED | BIT_AUTO_ARMED | BIT_CAN_FLY | BIT_HL_FINISHED, hex(cf_info(ep))
    assert st["sys.canfly"] == 1 and st["sys.isFlying"] == 0
    assert st["range.zrange"] < 40 and abs(cf_z(ep) - FOOT) < 0.003  # standing on its motor mounts
    assert abs(st["baro.asl"] - cf_z(ep)) > 10.0  # an altitude above sea level from the pressure, not the height
    assert ep.solver.command({"verb": "takeoff", "absolute_height_m": 1.0, "duration_s": 2.0})["ok"]
    ticks(ep, 1.0)
    assert cf_info(ep) & BIT_FLYING and cf_info(ep) & BIT_HL_ACTIVE  # flying a trajectory
    ticks(ep, 2.5)
    st = ep.solver.obs["state"]
    # 1.5 s after its 2 s trajectory the drone is still high: 2026.08's z position integrator ends a take-off wound up
    # and unwinds over some 10 s (tests/test_crazyflie_firmware.py's SETTLE_S). Measured 3 November over seeds 0-7,
    # 3.5 s after the command: the truth +5.4 to +8.0 cm above 1 m, the estimate +7.1 to +8.5 cm; 10 s later both are
    # within 1.3 cm, which the 5 cm checks below hold it to.
    assert st["supervisor.info"] & BIT_HL_FINISHED and abs(cf_z(ep) - 1.0) < 0.1
    assert abs(st["range.zrange"] - 1000 * cf_z(ep)) < 60 and 1500 < st["range.up"] < 1700  # the ceiling, 1.6 m up
    assert st["range.front"] == 32766  # the corridor runs on past the rangers' reach (multiranger.c's 32767 mm, via m)
    ticks(ep, 10.0)  # the planner needs no renewal: no watchdog
    assert cf_info(ep) & BIT_FLYING and not cf_info(ep) & BIT_LOCKED
    assert abs(cf_z(ep) - 1.0) < 0.05 and abs(ep.solver.obs["state"]["stateEstimate.z"] - 1.0) < 0.05


@contract
def test_crazyflie_estimate_starts_at_zero_along_the_switch_on_heading_and_drifts():
    ep = cf_up(spawn="hall", yaw=0.8)  # switched on turned: its frame is that heading, not the world's
    st = ep.solver.obs["state"]
    assert abs(st["stateEstimate.x"]) < 0.05 and abs(st["stateEstimate.y"]) < 0.05 and abs(st["stateEstimate.yaw"]) < 1.0
    ep = cf_up()
    p0 = ep.truth().pos["robot"].copy()
    cf_stream(ep, 5.5, vx=1.0)  # about 5 m east
    flown = float(ep.truth().pos["robot"][0] - p0[0])
    assert flown > 4.0
    st = ep.solver.obs["state"]
    assert abs(st["stateEstimate.x"] - flown) < 0.1 * flown and abs(st["stateEstimate.y"]) < 0.3
    assert abs(st["stateEstimate.x"] - flown) > 0.005, "an estimate that equals the truth exactly does not drift"
    ticks(ep, 1.0)  # its yaw is the gyro's: a seeded bias, not the truth
    assert abs(ep.solver.obs["state"]["stateEstimate.yaw"] - math.degrees(ep.truth().robot("robot", "yaw"))) > 0.0005


def test_crazyflie_flow_quality_follows_the_floor_and_a_reset_starts_the_whole_filter_again():
    """The flow sensor's surface quality (`motion.squal`, the PMW3901's register as the firmware logs it) is what the
    floor allows: high over parquet, lower over the kitchen's glossy tiles, nearly none in the lens's blind last
    centimetres and over the plain orange pad, where the firmware's estimate, seeing no motion, lets the drone drift
    off it as it takes off. And `kalman.resetEstimation` restarts the filter, in flight too: the origin is where the
    drone is, and the firmware clears the parameter."""
    kitchen = cf_up(spawn="kitchen").solver.obs["state"]["motion.squal"]
    seen, eps = {}, {}
    for spot in ("mat", "living_w"):
        ep = eps[spot] = episode("crazyflie", spawn=spot)
        if spot == "living_w":  # standing on its mounts, 1 cm from the parquet
            assert ep.solver.obs["state"]["motion.squal"] <= 1, ep.solver.obs["state"]["motion.squal"]
        p0 = ep.truth().pos["robot"][:2].copy()
        assert ep.solver.command({"verb": "takeoff", "absolute_height_m": 1.0, "duration_s": 2.0})["ok"]
        ticks(ep, 1.2)
        best = 0
        for _ in range(round(0.8 / ep.control_dt)):  # climbing through 0.2 to 0.9 m, over the pad still if on it
            ep.tick()
            best = max(best, ep.solver.obs["state"]["motion.squal"])
        ticks(ep, 1.5)  # 3.5 s after the take-off, as `cf_up` leaves it
        seen[spot] = best, float(np.hypot(*(ep.truth().pos["robot"][:2] - p0)))
    squal = {"living_w": eps["living_w"].solver.obs["state"]["motion.squal"], "kitchen": kitchen}
    assert squal["living_w"] > 45 and squal["kitchen"] < squal["living_w"] - 15, squal
    assert seen["mat"][0] < 15 and seen["living_w"][0] > 45, seen
    assert seen["mat"][1] > 0.2 and seen["living_w"][1] < 0.1, seen  # over the pad the estimate holds it nowhere
    ep = eps["living_w"]  # hovering by 1 m over the parquet
    cf_stream(ep, 2.5, vx=0.5)
    assert ep.solver.obs["state"]["stateEstimate.x"] > 0.8
    # read and written in one tick: the read's answer (0) comes down first, and `param` waits for the write's echo
    assert ep.solver.command({"verb": "get_param", "name": "kalman.resetEstimation"})["ok"]
    assert ep.solver.command({"verb": "set_param", "name": "kalman.resetEstimation", "value": 1})["ok"]
    ticks(ep, 0.05)
    st = ep.solver.obs["state"]
    assert max(abs(st["stateEstimate.x"]), abs(st["stateEstimate.y"])) < 0.02 and abs(st["stateEstimate.yaw"]) < 1.0
    assert st["param"] == {"name": "kalman.resetEstimation", "value": 1}  # the write's echo
    assert ep.solver.command({"verb": "get_param", "name": "kalman.resetEstimation"})["ok"]
    ticks(ep, 0.05)
    assert ep.solver.obs["state"]["param"]["value"] == 0  # cleared by the firmware
    cf_stream(ep, 1.0)
    assert abs(ep.solver.obs["state"]["stateEstimate.z"] - 1.0) < 0.1  # the ToF has the height back


def test_crazyflie_streaming_setpoints_level_out_after_half_a_second_and_hover_after_two():
    """supervisor.c's watchdog on a low-level setpoint: 0.5 s old, the drone levels out (roll and pitch 0, so it no
    longer brakes or holds its place, and "keeps Z as it is"). 2 s old, where 2026.08 stops the motors and locks the
    supervisor until a restart, RTB's firmware renews the setpoint as a hover where the drone is
    (firmware/crazyflie/deviation/hover.c, a stated deviation): it brakes and stays up at the height the stream asked
    for, never locked, until the next setpoint, which it follows."""
    ep = cf_up()
    cf_stream(ep, 1.0, vx=0.5)  # its last setpoint 0.2 s before the stream ends
    assert ep.solver.obs["state"]["stateEstimate.vx"] > 0.4
    z0 = cf_z(ep)
    ticks(ep, 1.0)  # the setpoint is 1.2 s old: levelled out
    st = ep.solver.obs["state"]
    assert st["supervisor.info"] & BIT_FLYING and not st["supervisor.info"] & BIT_LOCKED and st["stateEstimate.vx"] > 0.35
    # It keeps the height it had when the setpoint went stale, not 1 m: the stream took over from the planner, and
    # 2026.08's PID controller restarts its integrators on that change of setpoint mode, so the stream holds the drone
    # low when the level-out begins. Measured 3 November over seeds 0-7: z0 11 to 14 cm under 1 m, and the level-out
    # 0.2 to 1.2 cm under z0 a second on.
    assert abs(cf_z(ep) - z0) < 0.03
    ticks(ep, 1.1)  # 2.3 s old: hovering on its own setpoint, where 2026.08 has stopped the motors and locked
    assert cf_info(ep) & BIT_FLYING and not cf_info(ep) & BIT_LOCKED, hex(cf_info(ep))
    assert not ep.plant.adapter.motors_stopped()
    ticks(ep, 3.0)
    st = ep.solver.obs["state"]
    # Braked and at the height the stream asked for (1 m on the estimate): measured 28 November over seeds 0-7, 5.3 s
    # old, 0.2 to 2.1 cm above z0 and -0.03 to +0.01 m/s, never more than 1.5 cm under z0 as it braked.
    assert abs(st["stateEstimate.vx"]) < 0.1 and abs(cf_z(ep) - z0) < 0.05, (st["stateEstimate.vx"], z0, cf_z(ep))
    assert cf_info(ep) & BIT_FLYING and not cf_info(ep) & BIT_LOCKED, hex(cf_info(ep))
    cf_stream(ep, 1.0, vx=-0.5)  # a setpoint again: the hover gives way to it
    assert ep.solver.obs["state"]["stateEstimate.vx"] < -0.3


def test_crazyflie_holds_its_height_on_its_owners_saved_thrust_base_and_levelled_out_keeps_a_vertical_velocity():
    """The owner who fitted the camera deck saved posCtlPid.thrustBase in the drone's EEPROM (crazyflie.firmware's
    `owner_eeprom`), so the firmware loads it at boot and RTB sets no parameter: velocity setpoints from a hover hold
    the height. Measured 16 November, seeds 0 and 1: within 6 mm of the hover over 3 s, where the default 36,000 sank
    this 37.9 g drone from 1 m to 0.22 m.

    Then supervisor.c's level-out, which overrides roll, pitch and yaw rate and "keeps Z as it is": the mode as well as
    the value, so a drone told to climb keeps climbing until the setpoint is 2 s old. There 2026.08 locks it, and RTB's
    firmware hovers it at the height it has reached (firmware/crazyflie/deviation/hover.c). 2026.08's PID controller
    restarts its integrators whenever the setpoint's modes change, as levelling out does; the height loop's base is the
    owner's saved 51,000 (crazyflie.firmware.SAVED_PARAMS), what this 37.9 g drone hovers on, so the restart costs it
    nothing. (At 32.9 g on the default base of 36,000 it stalled for a few tenths of a second, then climbed again; at
    37.9 g on that base it sank to the floor.)"""
    ep = episode("crazyflie")
    assert ep.solver.command({"verb": "get_param", "name": "posCtlPid.thrustBase"})["ok"]
    ticks(ep, 0.1)
    assert ep.solver.obs["state"]["param"] == {"name": "posCtlPid.thrustBase", "value": 51000}
    for value in (50000, 51000):  # two writes in one tick: `param` waits for the second's echo, past the first's
        assert ep.solver.command({"verb": "set_param", "name": "posCtlPid.thrustBase", "value": value})["ok"]
    ticks(ep, 0.1)
    assert ep.solver.obs["state"]["param"] == {"name": "posCtlPid.thrustBase", "value": 51000}
    assert ep.solver.command({"verb": "takeoff", "absolute_height_m": 1.0, "duration_s": 2.0})["ok"]
    ticks(ep, 3.5)
    z0 = cf_z(ep)
    still = {"verb": "send_velocity_world_setpoint", "vx": 0.0, "vy": 0.0, "vz": 0.0, "yawrate": 0.0}
    ticks(ep, 3.0, [still])  # in velocity mode long enough for its integrators to carry the hover
    assert abs(cf_z(ep) - z0) < 0.03, (z0, cf_z(ep))
    assert ep.solver.command({**still, "vz": 0.3})["ok"]
    ticks(ep, 0.4)
    assert 0.2 < ep.solver.obs["state"]["stateEstimate.vz"] < 0.4 and not cf_info(ep) & BIT_LOCKED  # in force
    ticks(ep, 0.6)  # 1.0 s old: levelled out
    z0 = cf_z(ep)
    ticks(ep, 0.9)  # 1.9 s old, just before the hover
    # climbing still at the commanded 0.3 m/s: measured 16 November over seeds 0-7, 25.2 to 26.6 cm in these 0.9 s and
    # 0.26 to 0.32 m/s at their end, where a drone told to hold moved under 1 cm
    assert cf_info(ep) & BIT_FLYING and 0.2 < cf_z(ep) - z0 < 0.32, "it stopped climbing when levelled out"
    assert ep.solver.obs["state"]["stateEstimate.vz"] > 0.2
    ticks(ep, 0.6)  # 2.5 s old: hovering on its own setpoint
    z1 = cf_z(ep)
    ticks(ep, 1.5)
    # It holds about the height it reached, where climbing on it would have gone 45 cm higher: measured 28 November over
    # seeds 0-7, 2.7 to 4.0 cm under z1 at 4.0 s old (4.6 to 6.4 cm at the lowest, as the hover's change of modes
    # restarts the PID's integrators) and at most 0.05 m/s up or down.
    assert -0.08 < cf_z(ep) - z1 < 0.02 and abs(ep.solver.obs["state"]["stateEstimate.vz"]) < 0.1, (z1, cf_z(ep))
    assert cf_info(ep) & BIT_FLYING and not cf_info(ep) & BIT_LOCKED, hex(cf_info(ep))


def test_crazyflie_a_tumble_in_flight_is_a_crash_that_the_recovery_request_clears_once_upright():
    """supervisor.c's tumble check: upside down (acc.z under -0.2 g) for 0.1 s, or tilted past 60 degrees for 1 s. A
    drone flying on fresh setpoints that ends up upside down on the floor has crashed: its motors stop, and
    `send_crash_recovery_request` clears the crash once it is upright, not before. Hovering on the setpoint RTB's
    firmware renews once its own is 2 s old (firmware/crazyflie/deviation/hover.c), it crashes the same, where 2026.08
    has locked it by then. Levelling out on a setpoint 0.5 s to 2 s old, the same tumble locks it instead (2026.08's
    level-out state goes through free fall to locked)."""
    ep = cf_up()  # the planner's setpoints are fresh
    cf_set_down(ep, upside_down=True)
    ticks(ep, 0.4)
    assert cf_info(ep) & BIT_CRASHED and cf_info(ep) & BIT_TUMBLED and not cf_info(ep) & BIT_CAN_FLY, hex(cf_info(ep))
    assert ep.plant.adapter.motors_stopped() and ep.solver.obs["state"]["sys.isTumbled"] == 1
    assert ep.solver.command({"verb": "send_crash_recovery_request"})["ok"]
    ticks(ep, 0.2)
    assert cf_info(ep) & BIT_CRASHED  # refused while it lies upside down
    cf_set_down(ep, upside_down=False)
    ticks(ep, 0.2)
    assert cf_info(ep) & BIT_CRASHED and not cf_info(ep) & BIT_TUMBLED  # upright is not enough: it needs the request
    assert ep.solver.command({"verb": "send_crash_recovery_request"})["ok"]
    ticks(ep, 0.3)  # through the pre-flight checks again
    assert not cf_info(ep) & BIT_CRASHED and cf_info(ep) & BIT_CAN_FLY, hex(cf_info(ep))
    assert ep.solver.command({"verb": "takeoff", "absolute_height_m": 0.6, "duration_s": 1.5})["ok"]
    ticks(ep, 2.5)
    assert abs(cf_z(ep) - 0.6) < 0.06
    cf_stream(ep, 0.4, zdistance=0.6)
    ticks(ep, 2.5)  # the stream's last setpoint is 2.7 s old: hovering on its own
    cf_set_down(ep, upside_down=True)
    ticks(ep, 0.4)
    assert cf_info(ep) & BIT_CRASHED and not cf_info(ep) & BIT_LOCKED, hex(cf_info(ep))
    ep = cf_up()
    cf_stream(ep, 0.4)
    ticks(ep, 0.8)  # the setpoint is 1 s old: levelling out
    cf_set_down(ep, upside_down=True)
    ticks(ep, 0.4)
    assert cf_info(ep) & BIT_LOCKED and not cf_info(ep) & BIT_CRASHED, hex(cf_info(ep))


def test_crazyflie_a_stop_setpoint_drops_it_and_a_notify_alone_leaves_the_planner_idle():
    """A stop setpoint drops the drone, and left alone it stays down but not locked: 2026.08 locks it once the stop is
    2 s old, while its supervisor still counts it as flying (for 2 s after its motors last ran), and RTB's firmware
    renews the stop there instead (firmware/crazyflie/deviation/hover.c), so a notify and a take-off fly it again."""
    ep = cf_up()
    assert ep.solver.command({"verb": "send_stop_setpoint"})["ok"]
    ticks(ep, 3.0)
    assert cf_z(ep) < 0.05 and not cf_info(ep) & BIT_LOCKED, hex(cf_info(ep))  # it fell, and is not locked
    assert ep.solver.command({"verb": "send_notify_setpoint_stop"})["ok"]  # the low-level priority is released
    assert ep.solver.command({"verb": "takeoff", "absolute_height_m": 0.6, "duration_s": 1.5})["ok"]
    ticks(ep, 3.0)
    assert abs(cf_z(ep) - 0.6) < 0.06 and not cf_info(ep) & BIT_LOCKED  # flying again, never locked
    cf_stream(ep, 0.4, zdistance=0.6)  # a low-level setpoint stops the planner ...
    assert not cf_info(ep) & BIT_HL_ACTIVE
    assert ep.solver.command({"verb": "send_notify_setpoint_stop"})["ok"]  # ... and with no high-level command after the notify
    ticks(ep, 1.5)  # the idle planner feeds zero thrust
    assert cf_z(ep) < 0.05


def test_crazyflie_land_stops_the_motors_at_the_end_and_a_take_off_in_flight_is_dropped():
    ep = episode("crazyflie")
    assert ep.solver.command({"verb": "takeoff", "absolute_height_m": 1.0, "duration_s": 2.0})["ok"]
    ticks(ep, 0.6)
    assert ep.solver.command({"verb": "takeoff", "absolute_height_m": 2.0, "duration_s": 2.0})["ok"]  # no reply, no effect
    ticks(ep, 3.0)
    # the planner rejects a take-off unless it is idle: the drone stays by 1 m, not 2, as high as the first take-off's
    # wound-up integrator leaves it (the hover test above; measured 3 November over seeds 0-7: +5.2 to +8.1 cm)
    assert abs(cf_z(ep) - 1.0) < 0.1
    assert ep.solver.command({"verb": "land", "absolute_height_m": 0.0, "duration_s": 3.0})["ok"]
    ticks(ep, 1.5)
    assert 0.3 < cf_z(ep) < 0.9 and cf_info(ep) & BIT_HL_ACTIVE  # a smooth descent (0.83 to 0.85 m, seeds 0-7)
    ticks(ep, 2.5)
    st = ep.solver.obs["state"]
    assert cf_z(ep) < 0.03 and not st["supervisor.info"] & BIT_HL_ACTIVE and ep.plant.adapter.motors_stopped()
    assert st["supervisor.info"] & BIT_FLYING  # still "flying" for the supervisor's 2 s without thrust
    ticks(ep, 2.5)
    assert not cf_info(ep) & BIT_FLYING and ep.solver.obs["state"]["sys.isFlying"] == 0
    seen = []  # landed, then 3 s on the supervisor resets and goes through its pre-flight checks to ready again
    for _ in range(round(3.5 / ep.control_dt)):
        ep.tick()
        seen.append(cf_info(ep))
    assert any(not i & BIT_CAN_FLY for i in seen) and seen[-1] & BIT_CAN_FLY, [hex(i) for i in seen]
    assert ep.solver.command({"verb": "takeoff", "absolute_height_m": 0.5, "duration_s": 1.5})["ok"]  # idle: it takes
    ticks(ep, 2.5)
    assert abs(cf_z(ep) - 0.5) < 0.06


# ---------------------------------------------------------------- a live agent's view: the bridge and the MCP tools


def test_a_pinned_file_reaches_the_cache_only_when_its_bytes_match(tmp_path):
    """`cachefile.fetch_pinned`, each kit's one way to fill `assets/cache`: nothing is written on a wrong hash, a failure
    to fetch says what to run on a networked host, and a cached file that no longer matches is refused."""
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


@contract
def test_the_turtlebot3s_scan_for_its_viewers_lands_on_the_walls_its_lidar_measured():
    """The Burger's senses (rtb/record/senses.py) carry the LDS-03's newest ring as its packets do, and their index says
    where each sample points: drawn from the robot's pose (`hits`), every return of a ring measured exactly lands on the
    bench room's walls (rtb/robots/turtlebot3/realtime.py's ROOM, analytic), at the origin and moved and turned. The kit
    and the head are built and bound in MuJoCo with no robot's programs: the ring is the device's alone."""
    import mujoco
    from types import SimpleNamespace

    from rtb.hosts.realtime.kit import Episode
    from rtb.robots.turtlebot3 import kit as tb
    from rtb.robots.turtlebot3 import realtime as tr
    from rtb.kits.lds03 import COMMAND_NS, LDS03, N, SAMPLE_NS, START, Raycaster
    from rtb.record.senses import hits

    scene = mujoco.MjSpec.from_string(tr.room_xml())
    kit = tb.Kit({"relay": True})
    kit.build(scene, "tb3/", (0.0, 0.0, 0.0), 0.0)
    model = scene.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    kit.bind(model, data, "tb3/", np.random.default_rng(0))
    index = {"streams": kit.senses_index()}
    # what `start` gives it beside the robot's programs, the head measuring exactly (a bench's)
    kit.lidar = LDS03(Raycaster(model, data, "tb3/lidar", kit.base_id), lambda at, packet: None)
    kit.servos, kit.phase = {i: SimpleNamespace(value=lambda register: 0) for i in (1, 2)}, Episode(SimpleNamespace(), 0)
    kit.lidar.command(0, START)
    x0, x1, y0, y1 = tr.ROOM
    free = model.joint("tb3/base_joint").qposadr[0]
    for t_ns, (x, y, yaw) in ((300_000_000, (0.0, 0.0, 0.0)), (500_000_000, (0.7, -0.4, 0.6))):
        data.qpos[free:free + 2] = x, y
        data.qpos[free + 3:free + 7] = math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)
        mujoco.mj_forward(model, data)
        kit.lidar.measure(t_ns)
        line = kit.senses()
        # the newest whole ring's: rings of N samples from the start command's arrival, its last sample's time
        newest = COMMAND_NS + (t_ns - COMMAND_NS) // (N * SAMPLE_NS) * N * SAMPLE_NS
        assert len(line["scan"]["mm"]) == N and line["scan"]["t"] == round(newest / 1e9, 3), line["scan"]["t"]
        points = hits(index, line, [x, y, 0.0, yaw])
        assert len(points) == N, "every sample is a return: the walls are within its range"
        off = max(min(abs(px - x0), abs(px - x1), abs(py - y0), abs(py - y1)) for px, py in points)
        assert off < 0.002, f"a return {off * 1000:.1f} mm off the walls (the packet's mm rounds by 0.5)"


def test_a_burgers_second_lidar_stall_while_one_is_still_to_come_is_refused_by_name():
    """The kit's `stall` fault stalls the LDS-03's head at a time to come; a second one before the first has fallen is
    refused by name, where it used to drop the first, and the faults made say only the first. The kit is bound in MuJoCo
    with no robot's programs: the head is the plant's."""
    import mujoco

    from rtb.robots.turtlebot3 import kit as tb
    from rtb.robots.turtlebot3 import realtime as tr

    scene = mujoco.MjSpec.from_string(tr.room_xml())
    kit = tb.Kit({"relay": True})
    kit.build(scene, "tb3/", (0.0, 0.0, 0.0), 0.0)
    model = scene.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    kit.bind(model, data, "tb3/", np.random.default_rng(0))
    kit.fault("stall", 1_000_000_000)
    with pytest.raises(RuntimeError, match=r"^LDS03\.stall: refused while StallComing$"):
        kit.fault("stall", 2_000_000_000)
    assert kit.faults == ["stall@1000000000"]


# ---------------------------------------------------------------- the Burger's two sides of the tables
# (rtb/robots/turtlebot3/devices.py) Run over a buffer with a `Tables` view for each side, as the physics process and
# the devices process hold them.


@contract
def test_a_burger_fault_fired_twice_is_refused_by_name_in_the_answer_and_the_process_serves_on():
    """A fault the OpenCR refuses (a second `late` while one is held, a second cut, a second unlink, a cut after an
    unlink) comes back as the devices process's error answer to the client's `fault` ask, which `HostClient` raises at
    the kit's `fault`, where it used to raise out of `serve` and end the process. What the first fault made stands. A
    fault asked before the host serves is refused too. The OpenCR's board is not run: its faults are its own moves."""
    from types import SimpleNamespace

    from rtb.hosts.realtime import devices
    from rtb.hosts.realtime.world import HostPhase
    from rtb.robots.turtlebot3 import devices as td

    opencr = td.OpenCR(SimpleNamespace(), td.FIRMWARE_LEAD_NS, False)
    models = SimpleNamespace(opencr=opencr, bus=None)
    models.fault = lambda kind, t_ns: td.Devices.fault(models, kind, t_ns)  # the Burger's, over this board
    serving = SimpleNamespace(phase=HostPhase.SERVING)
    n = iter(range(1, 100))

    def ask(kind: str, t_ns: int, host=serving) -> dict:
        answer = devices._answered(host, models, {"ask": (i := next(n)), "do": "fault", "kind": kind, "t_ns": t_ns})
        assert answer.pop("answer") == i
        return answer

    assert ask("late5", 10) == {"ok": True} and opencr.hold == td.Armed(5_000_000)
    assert ask("late7", 20) == {"error": "RuntimeError: OpenCR.hold: no move from Armed to Armed"}
    assert opencr.hold == td.Armed(5_000_000), "the first late's hold stands"
    assert ask("cut", 30) == {"ok": True}
    assert ask("cut", 40) == {"error": "RuntimeError: OpenCR.link: no move from Cut to Cut"}
    assert ask("unlink", 50) == {"ok": True} and opencr.link == td.Unlinked(out_ns=30, in_ns=50)
    assert ask("unlink", 60) == {"error": "RuntimeError: OpenCR.link: no move from Unlinked to Unlinked"}
    assert ask("cut", 70) == {"error": "RuntimeError: OpenCR.link: no move from Unlinked to Cut"}
    assert opencr.link == td.Unlinked(out_ns=30, in_ns=50), "a fault never undoes one before it"
    assert ask("cut", 80, SimpleNamespace(phase=HostPhase.POWERED)) == {
        "error": "RuntimeError: Host.fault: refused while POWERED"}


@contract
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="a pty and the launcher's socket are Linux's")
def test_turtlebot3_nodes_exit_as_the_launcher_says_it_reaches_the_opencrs_port_and_closes_it_at_the_next_tick(tmp_path):
    """The host (world.py's `Host`), told by the launcher that turtlebot3_node has exited, calls the models' `exited`
    hook (`Models`), which is the Burger's (`Devices.exited`): the OpenCR's port, which the node had opened, owes its
    close, and the next tick makes it at the exit's time, its modem lines dropped. The launcher's word again moves
    nothing; another unit's exit does not reach the port."""
    import json
    import socket
    import time
    from types import SimpleNamespace

    from rtb.hosts.links import PROGRAM, Tty
    from rtb.hosts.realtime import world
    from rtb.robots.turtlebot3 import devices as td
    from rtb.robots.turtlebot3 import realtime as tr

    port = td.AcmPort(Tty(str(tmp_path / "ttyACM0")))
    models = SimpleNamespace(opencr=SimpleNamespace(usb=port))
    models.exited = lambda name, t_ns: td.Devices.exited(models, name, t_ns)  # the Burger's hook, over this port
    host = world.Host(tr.realtime(), models, root=str(tmp_path))
    launcher, host._control = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    client, host._channel = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    host.t0 = time.monotonic_ns()  # the power-on: now
    try:
        port.write(PROGRAM, 1_000, b"\xff")  # the node's first write opens the port, 1 µs after the power-on
        assert port.state is td.AcmPhase.OPEN and port.lines.opens == 1
        gone: list[int] = []
        for unit in ("turtlebot3_node", "turtlebot3_node", "coin_d4_driver"):
            launcher.send(json.dumps({"exit": unit, "code": 0}).encode())
            host._on_control()
            gone.append(host.exit_ns[unit])
        gone_ns = gone[0]
        assert port.state == td.Exited(gone_ns), "the second word and the lidar's exit move nothing"
        port.requests(1, gone_ns + 1_000_000)  # the next tick
        assert port.state is td.AcmPhase.CLOSED and port.lines.opens == 0
    finally:
        for sock in (launcher, client, host._control, host._channel):
            sock.close()
        port.tty.close()


def _burger_tables():
    from rtb.hosts.realtime.tables import DEVICES, PLANT, Tables
    from rtb.robots.turtlebot3 import devices as td

    memory = bytearray(td.layout().size)
    return Tables(td.layout(), memory, PLANT), Tables(td.layout(), memory, DEVICES)


@contract
def test_a_wheels_goal_the_firmware_wrote_is_the_physics_and_a_power_up_keeps_what_the_physics_wrote():
    """A servo made over the plant's side of a register file and opened over the devices' (`Wheel.over`): the firmware's WRITE
    of Goal Velocity is what the physics reads, in its direction (wheel 2 is in reverse Drive Mode: the register's sign is the
    opposite); a write the servo refuses (past its Velocity Limit of 265) leaves the goal as it was; and a power-up resets the
    firmware's items and leaves the physics' Present items, which a servo made over no shared file zeroes."""
    from rtb.robots.turtlebot3 import devices as td
    from rtb.kits.dynamixel import DATA_LIMIT
    from rtb.kits.xseries import XL430W250

    plant_side, devices_side = _burger_tables()
    plant = td.wheels(plant_side)
    devices = [td.Wheel.over(devices_side.registers(td.wheel_file(i))) for i in (1, 2)]
    for servo in devices:
        assert servo.write(104, (100).to_bytes(4, "little", signed=True)) == 0  # Goal Velocity
    assert [w.value("GOAL_VELOCITY") for w in plant] == [100, 100]
    assert [w.goal_velocity for w in plant] == [100, -100]
    assert devices[0].write(104, (300).to_bytes(4, "little", signed=True)) == DATA_LIMIT
    assert plant[0].value("GOAL_VELOCITY") == 100
    plant[0].sense(position=5, velocity=7, load=1, voltage=120, temperature=25)
    devices[0].power_up()
    assert (plant[0].value("PRESENT_POSITION"), plant[0].value("PRESENT_VELOCITY")) == (5, 7)
    assert plant[0].value("GOAL_VELOCITY") == 0 and devices[0].turn_resets == 1
    alone = XL430W250(1, BAUD_RATE=3)
    alone.sense(position=5, velocity=7, load=1, voltage=120, temperature=25)
    alone.power_up()
    assert alone.value("PRESENT_POSITION") == 0


@contract
def test_the_lidars_packets_and_commands_cross_the_tables_as_the_head_made_and_the_driver_wrote_them():
    """The head (`LDS03`) with its sink on the port's stream gives the driver, through `Port`, the packets and stamps a head
    with a plain sink was given; the driver's start through the port starts the head at the stamp it was written at plus
    `COMMAND_NS`, which the head's own `command` does for the same write; a byte string that is no command is the driver's
    fault, refused, and no command reaches the head."""
    from rtb.hosts.links import Refusal
    from rtb.robots.turtlebot3 import devices as td
    from rtb.kits.lds03 import COMMAND, COMMAND_NS, LDS03, START, Port, Spinning, stream_sink

    plant_side, devices_side = _burger_tables()
    port = Port(devices_side.stream(td.SCAN), devices_side.stream(td.LIDAR_COMMANDS))
    cast = lambda angles: 2.0 + 0.5 * np.sin(3 * angles)  # noqa: E731 (a room the head sees: the same for both)
    made = []
    head = LDS03(cast, stream_sink(plant_side.stream(td.SCAN)))
    plain = LDS03(cast, lambda at, data: made.append((at, data)))
    assert port.command(0, bytes.fromhex("AA55F00E")) == [Refusal("the LDS-03 has no command aa55f00e")]
    assert plant_side.stream(td.LIDAR_COMMANDS).take() is None
    port.command(1_000, START)
    record = COMMAND.unpack(plant_side.stream(td.LIDAR_COMMANDS).take())
    assert record == (1_000, START)
    head.command(*record)
    plain.command(1_000, START)
    for lidar in (head, plain):
        lidar.measure(400_000_000)
    assert head.head == plain.head == Spinning(1_000 + COMMAND_NS)
    assert len(made) > 10 and port.next_ns() == made[0][0]
    assert port.due(made[0][0] - 1) == []
    got = port.due(10**9)
    assert got == made and port.next_ns() is None and plant_side.stream(td.SCAN).dropped == 0


@contract
def test_a_stalled_lidar_head_is_silent_until_a_start_command_restarts_it_alone_or_after_a_stop():
    """The `stall` fault's head (lds03.py's text; rtb/robots/turtlebot3/kit.py's `FAULTS`): from the stall's time it
    sends nothing, and a start command that reaches it, alone or after a stop (the pinned driver's restart), starts a
    ring afresh."""
    from rtb.kits.lds03 import COMMAND_NS, START, STOP, LDS03

    for restart in ((START,), (STOP, START)):
        made = []
        head = LDS03(lambda angles: np.full(len(angles), 2.0), lambda at, data: made.append((at, data)))
        head.command(0, START)
        head.measure(300_000_000)
        assert made
        head.stall(300_000_000)
        head.measure(600_000_000)
        silent_from = made[-1][0]
        assert silent_from < 310_000_000, (restart, silent_from)
        for cmd in restart:
            head.command(600_000_000, cmd)
        head.measure(800_000_000)
        after = [(at, data) for at, data in made if at > silent_from]
        assert after and after[0][0] > 600_000_000 + COMMAND_NS, restart
        assert after[0][1][2] & 1 and len(after) >= 30, (restart, len(after))  # a ring's start packet first


@contract
def test_the_imus_noise_the_devices_process_draws_is_the_stream_the_kit_spawned_for_it():
    """The kit sends the devices process its noise generator as a seed sequence (`devices_config`); the one rebuilt there
    draws what the kit's own spawned child draws, from the same state, for a seed and for a seed sequence of entropy
    that is a list. The kit gives every key the process takes, and a key it does not take is refused by name: misspelt,
    a default would stand in for it in silence."""
    import mujoco

    from rtb.hosts.realtime.tables import generator
    from rtb.robots.turtlebot3 import devices as td
    from rtb.robots.turtlebot3 import kit as tb
    from rtb.robots.turtlebot3 import realtime as tr

    scene = mujoco.MjSpec.from_string(tr.room_xml())
    tb.Kit({"relay": True}).build(scene, "tb3/", (0.0, 0.0, 0.0), 0.0)
    model = scene.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    for rng in (np.random.default_rng(3), np.random.Generator(np.random.PCG64(np.random.SeedSequence([5, 6, 7])))):
        kit = tb.Kit({"relay": True})
        kit.bind(model, data, "tb3/", rng)
        config = json.loads(json.dumps(kit.devices_config(0)))  # as it crosses to the process
        rebuilt = generator(config["noise"])
        assert (rebuilt.standard_normal(9) == kit.noise.standard_normal(9)).all()
        assert config["gyro_offset"] == kit.gyro_offset.tolist() and config["gyro_scale"] == kit.gyro_scale.tolist()
        assert set(config) == set(td.CONFIG)
    with pytest.raises(ValueError, match="in their config, not nosie"):
        td.make(td.layout(), None, {**config, "nosie": config["noise"]})


# ---------------------------------------------------------------- the Microduck's two sides of the tables
# (rtb/robots/microduck/devices.py)


def _duck_tables():
    from rtb.hosts.realtime.tables import DEVICES, PLANT, Tables
    from rtb.robots.microduck import body as mb
    from rtb.robots.microduck import devices as md

    layout = md.layout(mb.JOINT_IDS)
    memory = bytearray(layout.size)
    return layout, Tables(layout, memory, PLANT), Tables(layout, memory, DEVICES)


@contract
def test_the_ducks_bus_answers_with_the_present_values_the_physics_wrote_and_its_writes_are_the_physics_goals():
    """The servos and the IMU board made over the plant's side of the tables (as the kit's `bind` does) and the devices
    process's models over its side (`Devices`): a power-up as the bus is powered leaves the physics' Present items, a READ of the
    board's block over the bus gives the sample the physics latched in one group, and a WRITE of a goal over the bus is what the
    physics reads of the servo (`torque`, `value`); the wall tick turns the system bus and the head chip every 10 ms."""
    from rtb.robots.microduck import body as mb
    from rtb.robots.microduck import devices as md
    from rtb.kits.dynamixel import BROADCAST, READ, SYNC_READ, WRITE, decode, packet

    layout, plant_side, devices_side = _duck_tables()
    servos = {sid: md.Servo(sid, mem=plant_side.registers(md.servo_file(sid)), RETURN_DELAY_TIME=0, BAUD_RATE=3,
                            HOMING_OFFSET=mb.BUILT_HOMING.get(sid, 0)) for sid in mb.JOINT_IDS}
    board = md.ImuBoard(mem=plant_side.registers(md.IMU_BOARD))
    for sid, servo in servos.items():
        servo.set("PRESENT_POSITION", 2000 + sid)
    board.sample(np.array([0.1, -0.2, 0.3]), np.array([1.0, 0.0, 0.0, 0.0]))
    devices = md.Devices(devices_side, layout, {})
    assert devices.bus.powered and devices.serial.keys() == {md.BUS_PORT}
    assert servos[23].value("PRESENT_POSITION") == 2023 and servos[23].value("TORQUE_ENABLE") == 0

    def asked(raw):  # (error, parameters) of each status, in order
        return [decode(status)[2] for _, status in devices.bus.feed(0, raw)]

    sync = (132).to_bytes(2, "little") + (4).to_bytes(2, "little") + bytes([20, 34, 10])
    got = [int.from_bytes(p[1:5], "little") for p in asked(packet(BROADCAST, SYNC_READ, sync))]
    assert got == [2020, 2034, 2010], "a SYNC READ gives the Present Position the physics wrote, servo by servo"
    block = asked(packet(md.IMU_ID, READ, md.BLOCK.to_bytes(2, "little") + (12).to_bytes(2, "little")))[0]
    assert block[1:] == bytes(board.mem[md.BLOCK:md.BLOCK + 12]), "the board's sample, as the physics latched it"

    assert asked(packet(22, WRITE, (64).to_bytes(2, "little") + b"\x01"))[0][0] == 0  # Torque Enable on
    assert asked(packet(22, WRITE, (116).to_bytes(2, "little") + (1234).to_bytes(4, "little", signed=True)))[0][0] == 0
    assert servos[22].torque and servos[22].value("GOAL_POSITION") == 1234
    assert servos[22].value("PRESENT_POSITION") == 2022, "the physics' item is the physics' alone"

    assert devices.tick(0) == md.TURN_NS and devices.tick(md.TURN_NS - 1) == md.TURN_NS
    assert devices.tick(md.TURN_NS + 7) == 2 * md.TURN_NS
    assert devices.asked({"report": True}) == {}, "no system bus in this one"
    with pytest.raises(ValueError, match="asked for a report"):
        devices.asked({"save": "x"})


@contract
def test_the_ducks_system_bus_answers_each_peers_auth_lines_in_the_specifications_order_and_drops_one_out_of_it(tmp_path):
    """The system bus's stand-in on its socket (`RealtimeBus`, turned as the devices process's wall tick turns it): a peer
    that sends its NUL and all its auth lines at once, as zbus does, then `Hello` in the same write, gets dbus-daemon's
    answers in order and then its unique name; one that sends DATA for its identity gets DATA first; one that sends
    BEGIN before any AUTH is dropped by name and the bus serves on (rtb/robots/microduck/os.py's `_SASL`)."""
    import socket

    from jeepney.bus_messages import message_bus
    from jeepney.low_level import Parser

    from rtb.robots.microduck import devices as md
    from rtb.robots.microduck import os as mos

    bus = md.RealtimeBus(tmp_path / "bus.sock", [])
    peers = [socket.socket(socket.AF_UNIX) for _ in range(3)]
    try:
        for peer in peers:
            peer.connect(str(tmp_path / "bus.sock"))
            peer.settimeout(2.0)
        bus.turn()  # each connection taken
        hello = message_bus.Hello().serialise(serial=1)
        peers[0].sendall(b"\0AUTH EXTERNAL 30\r\nNEGOTIATE_UNIX_FD\r\nBEGIN\r\n" + hello)
        peers[1].sendall(b"\0AUTH EXTERNAL\r\n")
        peers[2].sendall(b"\0BEGIN\r\n")
        bus.turn()
        ok = f"OK {mos.GUID}\r\n".encode()
        got = peers[0].recv(4096)
        assert got.startswith(ok + b"AGREE_UNIX_FD\r\n"), got
        (answer,) = Parser().feed(got[len(ok + b"AGREE_UNIX_FD\r\n"):])
        assert answer.body == (":1.2",), answer
        assert peers[1].recv(4096) == b"DATA\r\n"
        peers[1].sendall(b"DATA\r\nBEGIN\r\n")
        bus.turn()
        assert peers[1].recv(4096) == ok
        assert peers[2].recv(4096) == b"" and bus.dropped == 1 and len(bus.peers) == 2, "BEGIN before AUTH: dropped"
    finally:
        for peer in peers:
            peer.close()
        bus.close()


@contract
def test_the_devices_process_of_the_duck_imports_no_mujoco_and_none_of_the_kit():
    """`python -I` in the world's image: the module the process makes its models from needs neither the physics' engine nor the
    kit that holds it, which the process never has."""
    import subprocess
    import sys

    code = ("import sys, rtb.robots.microduck.devices\n"
            "print([m for m in ('mujoco', 'rtb.robots.microduck.kit', 'rtb.robots.microduck.body', 'rtb.kits.xl330')"
            " if m in sys.modules])")
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, check=True).stdout.strip()
    assert out == "[]", out
