"""The Microduck on the real-time host, end to end (rtb/robots/microduck/kit.py): its
daemons, unmodified, on the real clock in the robot's own container, and a stock WebRTC client in the agent's
container on the episode's network, sealed as a solver's run is, so RTB's relay isn't on the robot.

- It boots on the world's word, with `mediad`'s producer listed, and the client's session, video and `control`
  channel come up as an owner's would.
- `robot.init`, `robot.enable` and a twist stand it up and walk it, and it doesn't fall once it has stood.
- `tof.stream` over the same channel gives `tofd`'s frames at the sensor's 15 Hz, none missed, as a solver gets them.
- Nothing the maker's stack does is refused by the device layer, no unit dies, and the system bus's stand-in drops no
  peer.
- What a solver may send through the API voids nothing on a healthy host: `system.reboot`, which logind's stand-in
  refuses, then `robot.move` at 1000 a second (the final review's F9).
- The devices process answers the bus, the ToF and the head's chip whatever the physics thread does: an episode whose physics thread is held 200 ms mid-walk, a stack of its own, has every answer out
  in time, `robotd` missing nothing, and no mark on the run but its lag.

A run its host voided runs again (`until_counted`), each in a folder of its own: the verdict's limits are the kit's.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from rtb.core.runner import refuse_void, until_counted
from rtb.hosts import docker_cli
from rtb.trial import trial as seal


REPO = Path(__file__).resolve().parents[1]
H1_GO = REPO / "cases" / "h1-go.yaml"  # any case's house: the world's only use of it here
LIMIT_S = 60.0  # of the world's clock: the client ends at about 25 s
WALK = ("--vx", "0.3", "--walk-s", "6", "--end-after-s", "2", "--tof")
REBOOT_FLOOD = ("--vx", "0.3", "--walk-s", "10", "--end-after-s", "2", "--reboot-after-s", "10", "--move-hz", "1000")
TOF_HZ = (14.5, 15.5)  # tofd's frames at the client, first to last: the 15 Hz tofd sets the sensor to
TOF_S = 10.0  # of them at least: the stream runs from before `robot.init` to the client's end
WALKED_M = (0.3, 1.0)  # in a line over the twist's 6 s: 0.083 to 0.102 m/s over 10 s measured, turning as it goes
FRAMES_PER_S = 15.0  # at least, from the first frame to the client's end: the feed's 30 less what a loaded host drops
THEN_CLOSE = """
print("===LOG===")
print(Path("/tmp/s/solver.log").read_text())
print("===END===")
import os, subprocess
print(subprocess.run(["rtb-task", "close"], capture_output=True, text=True).stdout.strip(), flush=True)
"""


@pytest.fixture(scope="module")
def images():
    if not docker_cli.docker_ready():
        pytest.skip("no Docker")
    run_id = os.environ.get("PYTEST_XDIST_TESTRUNUID")
    seal.build("world", "agent", "proxy", once=run_id)
    seal.build("microduck", once=run_id)  # from the world image's daemons


def counted(tmp_path: Path, args: tuple[str, ...]) -> tuple[list[list[str]], dict, Path]:
    """The stock client's run with `args`, from a run that counts: (its log's rows, the world's result, the run's
    folder)."""
    client = (REPO / "rtb" / "robots" / "microduck" / "solver.py").read_text(encoding="utf-8") + THEN_CLOSE
    tries = iter(range(1, 100))

    def once() -> tuple[list[list[str]], dict, Path]:
        out = tmp_path / f"try{next(tries)}"
        out.mkdir()
        with seal.Trial(H1_GO, 0, out, robot="microduck", camera=False, limit_s=LIMIT_S, linger_s=5.0) as episode:
            run = episode.run(["python3", "-", "--host", episode.robot_ip, "--out", "/tmp/s", *args],
                                    stdin=client, timeout_s=180.0)
            result = episode.result(wait_s=60.0)
        assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-3000:]
        assert result is not None
        log = run.stdout.split("===LOG===")[1].split("===END===")[0]
        return [ln.split(" ", 2) for ln in log.splitlines() if " " in ln], refuse_void(result), out

    return until_counted(once)


HELD_S = 0.2  # the physics thread's hold: the Windows host's worst step on 5 November was about this, and the gate's limit is 75 ms
SYNC_READ_MS = 2.64  # the sync read's statuses on the wire (rtb/robots/microduck/kit.py's LIMITS text): a row's longest answer has it in
# the words of robotd's log (0.18.3) that mean a lost read or a servo it cannot find
ROBOTD_TROUBLE = (b"bus read failed", b"Incorrect id", b"missing", b"did not come back")
WALKED_M = 0.2  # in the 4 s after the hold, at the 0.4 m/s asked: a quarter of the 0.2 m/s the duck walks there (rtb/robots/microduck/kit.py's Pilot)


@pytest.mark.manual  # a slow real-time stack: `rtb dev test --manual` alone runs it (rtb/testing/suite.py)
@pytest.mark.parametrize("robot", ["microduck"])  # no `host` or `linux` mark: the world lane runs it, a stack of its own
def test_a_physics_thread_held_200_ms_leaves_every_answer_on_time_and_the_duck_walking(robot):
    """The devices process answers `robotd`'s bus, `tofd` and the head's chip from the tables, so a physics step that stops for
    200 ms mid-walk makes the servos' Present values, the ToF's frames and the head's samples old and no answer late: in the
    seconds around the hold every answer takes under 5 ms beyond the sync read's own time on the wire, the loop keeps its rate
    (75 writes a second), `robotd` logs no lost read and no missing servo, `tofd` does not take the sensor for lost, the duck
    walks on, and the run's only mark is the lag, which the gate voids it for at the robot's limit and not at a looser one."""
    from dataclasses import replace

    import numpy as np
    from test_kits import house_case, ticks

    from rtb.core.episode import Episode
    from rtb.hosts.realtime import gate
    from rtb.hosts.realtime.kit import Stall
    from rtb.robots.microduck.kit import LIMITS
    from rtb.kits.wire import relayed
    from rtb.mujoco.plant import MujocoPlant

    plant = MujocoPlant()
    try:
        ep = Episode(plant, relayed(house_case("microduck")), 0)
        kit = ep.plant.adapter

        def trouble() -> int:
            return sum(any(w in line for w in ROBOTD_TROUBLE) for line in kit.host.log("robotd").splitlines())

        move = lambda: [{"verb": "robot.move", "vx": 0.4, "vy": 0.0, "vyaw": 0.0}]  # noqa: E731 (the pilot's, resent every tick)
        ep.solver.command({"verb": "robot.init"})
        ticks(ep, 3.0)  # the pilot's ENABLE_AFTER_S and WALK_AFTER_S
        ep.solver.command({"verb": "robot.enable", "on": True})
        ticks(ep, 3.0)
        ticks(ep, 3.0, move)
        before = trouble()
        kit.stall = Stall(HELD_S * 1000, (kit.data.time,))  # held at the next step: this thread is the physics', nothing steps meanwhile
        at = kit.trunk()[0]
        ticks(ep, 4.0, move)
        (held_at, held_ms), = kit.stall.made
        assert held_at >= kit.stall.at_s[0] and held_ms >= HELD_S * 1000, kit.stall.made
        began = kit.phase.anchor_ns + round(held_at * 1e9)
        ended = began + round(held_ms * 1e6)
        report = kit.host.report()
        around = [r for r in report["seconds"] if began // 10**9 <= r[0] <= ended // 10**9 + 1]
        assert max(r[1] for r in around) >= 190.0, around  # the hold was seen, as lag
        for r in around:
            assert r[9] < SYNC_READ_MS + 5.0 and r[9] < LIMITS.wait_ms, r  # the longest answer, ms
            assert r[8] == 0 and r[10] == r[12] == 0, r  # none late, none refused, none failed
            assert r[7][0] >= LIMITS.loop_hz, r  # robotd's writes to its bus: each of these seconds is whole
        assert kit.host.exits == {} and kit.host.failed is None and report["refused"] == {}
        assert trouble() == before, kit.host.log("robotd")[-2000:].decode("utf-8", "replace")
        assert kit.tof.starts == 1, "tofd took the sensor for lost and started it again"
        assert kit.stood and not kit.fallen()
        assert np.linalg.norm(kit.trunk()[0][:2] - at[:2]) >= WALKED_M, (at, kit.trunk()[0])
        verdict = gate.judge(report, kit.REALTIME, kit.phase.anchor_ns)
        assert verdict["void"]["failure"] == "world_late" and verdict["scored"] == [], verdict
        assert kit.report()["stall"]["made"] == [(held_at, held_ms)]
        assert kit.judged(replace(kit.REALTIME.limits, lag_ms=1000.0))["void"] is None
    finally:
        plant.close()


@pytest.mark.manual
@pytest.mark.parametrize("robot", ["microduck"])
@pytest.mark.parametrize("number,seed", [(20, 0), (22, 1)])
def test_seated_duck_can_initialize_but_a_fall_after_standing_disqualifies(robot, number, seed):
    """Use the shipped floor, seat, controller and fall rules throughout the home ramp."""
    from test_kits import ticks

    from rtb.core.case import load_case
    from rtb.core.episode import Episode
    from rtb.kits.wire import relayed
    from rtb.mujoco.plant import MujocoPlant

    case = load_case(next((REPO / "suites/standard/cases").glob(f"task-{number}-*.yaml")))
    plant = MujocoPlant()
    try:
        ep = Episode(plant, relayed(case), seed)
        kit = plant.adapter
        ticks(ep, 1.0)
        assert not kit.stood and ep.running
        assert ep.solver.command({"verb": "robot.init"})["ok"]
        ticks(ep, 3.0)
        assert not kit.stood and ep.running
        assert ep.solver.command({"verb": "robot.enable", "on": True})["ok"]
        ticks(ep, 4.0)
        assert kit.stood and ep.running and kit.view.up_z() > .9
        # A physical tip after standing must still end the entire chain.
        kit.data.qvel[kit.view.dadr + 3] = 25.
        for _ in range(round(1.0 / ep.control_dt)):
            ep.tick()
            if not ep.running:
                break
        assert not ep.running
        result = refuse_void(ep.result("test"))
        assert result["safety"]["disqualified_by"]["event"] == "fall"
        assert not result["success"] and result["score"]["value"] == 0
    finally:
        plant.close()
