"""Explicit finite state machine transition and refusal tests (`rtb/moves.py` conventions)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from rtb.author.skills import (
    AuthorReference,
    _CmdPending,
    _CmdSent,
    _DoneSkill,
    _WaitSkill,
    skills,
)
from rtb.author.trait_skills import FlightPhase, FlightSkill
from rtb.bench.bench import Planned
from rtb.bench.machine import PlayPhase, _Playing
from rtb.bench.run import RUN_NEXT, RunActive, RunDraining, RunFinished, RunMade, RunStopping
from rtb.core.agents import (
    AutoAgent,
    _AutoActuateJoint,
    _AutoApproachJoint,
    _AutoDrivePending,
    _AutoDriving,
    _AutoGraspApproach,
    _AutoGrasping,
    _AutoHold,
)
from rtb.core.case import load_case
from rtb.core.world import WorldMap
from rtb.mujoco.fast_camera import (
    FastMuJoCoCamera,
    _ClassicBackend,
)
from rtb.mujoco.place_camera import MujocoPlaceCamera
from rtb.mujoco.robots.direct_dev import DirectDevKit, _DevGoto, _DevHold, _DevRotate, _DevVel
from rtb.mujoco.robots.imported import FlightPhase as ImportedFlightPhase
from rtb.mujoco.robots.imported import ImportedRobot, _ImpHold, _ImpLand
from rtb.render.camera import Drawing, Ticket
from rtb.render.camera import Phase as CamPhase
from rtb.render.camera import Stopped as CamStopped
from rtb.render.filament import (
    _SERVICE_NEXT,
    _SESSION_NEXT,
    FilamentModelSession,
    FilamentWorldSession,
    _ServiceClosed,
    _ServiceFailed,
    _ServiceRunning,
    _ServiceStarting,
    _SessionPhase,
)
from rtb.robots.traits import LocomotionTrait, RobotTraits
from rtb.trial.slot import StandingSlot, _SlotClosed, _SlotIdle, _SlotMade, _SlotPlaying
from rtb.trial.slot_world import SlotWorld, _SlotDone, _SlotRunning, _SlotStopping
from rtb.trial.slot_world import _SlotIdle as _WorldSlotIdle
from rtb.trial.watch import Watch, WatchPhase
from rtb.trial.world import _Phase as WorldPhase
from rtb.trial.world import _Signals


def test_watch_failed_is_frozen(tmp_path: Path) -> None:
    """A watch that already failed must not be overwritten by a late void_by()."""
    w = Watch(lambda _: None, tmp_path)
    w._phase = WatchPhase.FAILED
    w._error = RuntimeError("world crashed")
    w.void_by({"failure": "late_void", "why": "should be ignored"})
    assert not (tmp_path / "void.json").exists()
    assert w._phase is WatchPhase.FAILED
    assert w.void is None
    with pytest.raises(RuntimeError, match="the trial's watch failed"):
        w.last_look()


def test_place_camera_fsm() -> None:
    """MujocoPlaceCamera enforces typed Phase | Drawing | Stopped moves and refuses calls after close."""
    cam = MujocoPlaceCamera.__new__(MujocoPlaceCamera)
    cam.state = CamPhase.STARTING

    with pytest.raises(RuntimeError, match="no move from STARTING to Drawing"):
        cam._to(Drawing({"t": 0.0}, Ticket(0.0)))
    cam._to(CamPhase.IDLE)
    cam._to(Drawing({"t": 0.0}, Ticket(0.0)))
    err = RuntimeError("boom")
    cam._to(CamStopped(err, 1.0))
    assert cam.error is err
    assert isinstance(cam.state, CamStopped) and cam.state.t == 1.0
    with pytest.raises(RuntimeError, match="no move from Stopped to IDLE"):
        cam._to(CamPhase.IDLE)


def test_flight_skill_fsm() -> None:
    traits = RobotTraits(name="drone", locomotion=LocomotionTrait(kind="rotor"))
    sk = FlightSkill((2.0, 0.0, 1.0), traits=traits, tol_m=0.3, land_at_end=True)
    assert sk._phase is FlightPhase.CLIMB
    with pytest.raises(RuntimeError, match="no move from CLIMB to LAND"):
        sk._to(FlightPhase.LAND)  # cannot skip CRUISE
    cmds = sk.act({"pose": [0.0, 0.0, 0.2, 0.0]})
    assert cmds and cmds[0]["verb"] == "move_to_point"
    assert sk._phase is FlightPhase.CLIMB
    sk.act({"pose": [0.0, 0.0, 0.95, 0.0]})
    assert sk._phase is FlightPhase.CRUISE
    cmds = sk.act({"pose": [2.0, 0.0, 1.0, 0.0]})
    assert sk._phase is FlightPhase.LAND
    assert cmds == [{"verb": "land"}]
    with pytest.raises(RuntimeError, match="no move from LAND to CRUISE"):
        sk._to(FlightPhase.CRUISE)  # terminal


def test_author_reference_fsm() -> None:
    class TinyRef(AuthorReference):
        def plan(self, scene):
            yield skills.wait(1.0)
            yield skills.cmd({"verb": "hold"})

    ref = TinyRef()
    case = load_case("house@hall/0: go:kitchen")
    world = WorldMap.load("house")
    ref.reset(case, world, {"t": 0.0})
    assert isinstance(ref._state, _WaitSkill)
    assert ref.act({"t": 0.5}) == []
    assert ref.act({"t": 1.0}) == [{"verb": "hold"}]
    assert isinstance(ref._state, _CmdSent)
    assert ref.act({"t": 1.1}) == []
    assert isinstance(ref._state, _DoneSkill)
    with pytest.raises(RuntimeError, match="no move from _DoneSkill to _CmdPending"):
        ref._to(_CmdPending(skills.cmd({"verb": "hold"})))


def test_signals_request_stop_and_slot_world_fsm() -> None:
    sig = _Signals()
    assert sig.phase is WorldPhase.STARTING
    # Cross-thread request_stop sets stop without raising KeyboardInterrupt even in STARTING
    sig.request_stop()
    assert sig.stop.is_set()
    sig.to(WorldPhase.SERVING)
    sig.to(WorldPhase.CLOSING)
    sig.request_stop()
    assert sig.phase is WorldPhase.CLOSING_ON
    sig.to(WorldPhase.OVER)
    with pytest.raises(RuntimeError, match="no move from OVER to SERVING"):
        sig.to(WorldPhase.SERVING)

    sw = SlotWorld()
    assert isinstance(sw._state, _WorldSlotIdle)
    with pytest.raises(RuntimeError, match="no move from _SlotIdle to _SlotDone"):
        sw._to(_SlotDone(exit=0))  # IDLE cannot jump straight to DONE
    sw._to(_SlotRunning(thread=None, signals=sig))  # type: ignore[arg-type]
    assert sw.clean()["ok"] is False
    assert sw.start([], {})["ok"] is False
    sw._to(_SlotStopping(thread=None, signals=sig))  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match="no move from _SlotStopping to _SlotRunning"):
        sw._to(_SlotRunning(thread=None, signals=sig))  # type: ignore[arg-type]
    sw._to(_SlotDone(exit=0))
    assert sw.status()["done"] is True


def test_fast_camera_close_refuses_render() -> None:
    class DummyRenderer:
        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True

    cam = FastMuJoCoCamera.__new__(FastMuJoCoCamera)
    cam.plant = SimpleNamespace(model=None)
    cam.dr_cfg = None
    cam._orig_light_diffuse = None
    cam._orig_light_specular = None
    cam._orig_geom_rgba = None
    cam._depth_renderer = None
    dummy = DummyRenderer()
    cam._state = _ClassicBackend(dummy)  # type: ignore[arg-type]
    assert cam.backend_name == "classic"
    cam.close()
    assert dummy.closed
    assert cam.closed
    assert cam.backend_name == "closed"
    with pytest.raises(RuntimeError, match="refused while _CameraClosed"):
        cam.render()
    with pytest.raises(RuntimeError, match="no move from _CameraClosed to _ClassicBackend"):
        cam._to(_ClassicBackend(dummy))  # type: ignore[arg-type]


def test_auto_agent_fsm() -> None:
    agent = AutoAgent()
    assert isinstance(agent._state, _AutoHold)
    with pytest.raises(RuntimeError, match="no move from _AutoHold to _AutoDriving"):
        agent._to(_AutoDriving())

    world = WorldMap.load("house")
    base = load_case("house@hall/0: go:kitchen").model_copy(update={"reference": None, "tasks": []})
    case = base.model_copy(update={"success": {"inside": {"entity": "robot", "region": "kitchen"}}})
    agent.reset(case, world, {"t": 0.0})
    assert isinstance(agent._state, _AutoDrivePending)
    cmds = agent.act({"t": 0.1})
    assert cmds and cmds[0]["verb"] == "move_to_point"
    assert isinstance(agent._state, _AutoDriving)
    assert agent.act({"t": 0.2}) == []
    with pytest.raises(RuntimeError, match="no move from _AutoDriving to _AutoActuateJoint"):
        agent._to(_AutoActuateJoint(entity="door", t0=0.0))

    # Joint-state approach -> actuate
    jcase = base.model_copy(update={"success": {"joint_state": {"entity": "drawer", "joint": "slide", "min": 0.1}}})
    agent.reset(jcase, world, {"t": 0.0})
    assert isinstance(agent._state, _AutoApproachJoint)
    agent.act({"t": 0.0, "arrived": True})
    assert isinstance(agent._state, _AutoActuateJoint)

    # Held approach -> grasping
    hcase = base.model_copy(update={"success": {"held": {"by": "robot", "entity": "cup"}}})
    agent.reset(hcase, world, {"t": 0.0})
    assert isinstance(agent._state, _AutoGraspApproach)
    truth = SimpleNamespace(pos={"cup": np.array([0.1, 0.0, 0.2])})
    cmds = agent.act({"t": 0.0, "pose": [0.0, 0.0, 0.0, 0.0]}, truth=truth)
    assert any(c["verb"] == "grip" for c in cmds)
    assert isinstance(agent._state, _AutoGrasping)


def test_standing_slot_fsm() -> None:
    slot = StandingSlot("turtlebot3", camera=False, link=False)
    assert isinstance(slot._state, _SlotMade)
    assert not slot.healthy()
    with pytest.raises(RuntimeError, match="no move from _SlotMade to _SlotPlaying"):
        slot._to(_SlotPlaying(tag="a", boot_s=0.1))  # MADE cannot jump straight to PLAYING
    slot._to(_SlotIdle())
    with pytest.raises(RuntimeError, match="no move from _SlotIdle to _SlotPlaying"):
        slot._to(_SlotPlaying(tag="a", boot_s=0.1))  # IDLE must warm before PLAYING
    slot._to(_SlotClosed())
    with pytest.raises(RuntimeError, match="refused while _SlotClosed"):
        slot.start()
    with pytest.raises(RuntimeError, match="refused while _SlotClosed"):
        slot.warm("house@hall/0: go:kitchen", 0)
    with pytest.raises(RuntimeError, match="refused while _SlotClosed"):
        slot.play("house@hall/0: go:kitchen", 0, "house", Path("/tmp/unused"))
    with pytest.raises(RuntimeError, match="no move from _SlotClosed to _SlotIdle"):
        slot._to(_SlotIdle())


def test_playing_and_run_fsms() -> None:
    trial = Planned(id="t1", entry=1, case="h1-go", label="h1-go", robot="turtlebot3", seed=0, repeat=1,
                    players=(("robot", "house"),))
    playing = _Playing(trial=trial, try_=1, folder=Path("/tmp/x"), word="r/t1", ask=None)  # type: ignore[arg-type]
    assert playing.phase is PlayPhase.RUNNING
    playing.to(PlayPhase.ENDED)
    with pytest.raises(RuntimeError, match="no move from ENDED to TAKEN_BACK"):
        playing.to(PlayPhase.TAKEN_BACK)  # terminal: no race back to taken_back

    playing2 = _Playing(trial=trial, try_=1, folder=Path("/tmp/y"), word="r/t1", ask=None)  # type: ignore[arg-type]
    playing2.to(PlayPhase.TAKEN_BACK)
    with pytest.raises(RuntimeError, match="no move from TAKEN_BACK to ENDED"):
        playing2.to(PlayPhase.ENDED)

    # Verify RunState transition graph allows clean forward flow and blocks exiting RunFinished
    assert RunActive in RUN_NEXT[RunMade]
    assert RunDraining in RUN_NEXT[RunActive]
    assert RunStopping in RUN_NEXT[RunDraining]
    assert RunFinished in RUN_NEXT[RunStopping]
    assert RUN_NEXT[RunFinished] == frozenset()


def test_direct_dev_and_imported_robot_fsms() -> None:
    dev = DirectDevKit.__new__(DirectDevKit)
    dev._cmd = _DevHold()
    dev.command({"verb": "move_to_point", "x": 1.0, "y": 2.0}, t=0.0)
    assert isinstance(dev._cmd, _DevGoto)
    dev.command({"verb": "rotate", "yaw": 1.0}, t=0.1)
    assert isinstance(dev._cmd, _DevRotate)
    dev.command({"verb": "move_by_speed", "vx": 0.2, "seconds": 0.5}, t=0.2)
    assert isinstance(dev._cmd, _DevVel)
    dev.command({"verb": "stop"}, t=0.3)
    assert isinstance(dev._cmd, _DevHold)

    imp = ImportedRobot.__new__(ImportedRobot)
    imp._cmd = _ImpHold()
    imp._flight = ImportedFlightPhase.GROUNDED
    with pytest.raises(RuntimeError, match="no move from GROUNDED to CRUISING"):
        imp._flight_to(ImportedFlightPhase.CRUISING)  # cannot cruise straight from ground
    imp._flight_to(ImportedFlightPhase.HOVERING)
    imp._flight_to(ImportedFlightPhase.CRUISING)
    imp._flight_to(ImportedFlightPhase.LANDING)
    imp._flight_to(ImportedFlightPhase.GROUNDED)
    imp._cmd_to(_ImpLand())
    assert imp._mode_name == "land"


def test_filament_service_and_session_fsms() -> None:
    assert _ServiceRunning in _SERVICE_NEXT[_ServiceStarting]
    assert _ServiceFailed in _SERVICE_NEXT[_ServiceStarting]
    assert _ServiceClosed in _SERVICE_NEXT[_ServiceRunning]
    assert _SERVICE_NEXT[_ServiceFailed] == frozenset()
    assert _SERVICE_NEXT[_ServiceClosed] == frozenset()
    assert _SESSION_NEXT[_SessionPhase.OPEN] == frozenset({_SessionPhase.CLOSED})
    assert _SESSION_NEXT[_SessionPhase.CLOSED] == frozenset()

    ws = FilamentWorldSession.__new__(FilamentWorldSession)
    ws._phase = _SessionPhase.CLOSED
    with pytest.raises(RuntimeError, match="refused while CLOSED"):
        ws.render_rgb(width=32, height=32)

    ms = FilamentModelSession.__new__(FilamentModelSession)
    ms._phase = _SessionPhase.CLOSED
    with pytest.raises(RuntimeError, match="refused while CLOSED"):
        ms.render_rgb(None, width=32, height=32)  # type: ignore[arg-type]
