"""Standing slots, in-slot soft reset (`launcher.py --standing`), warm world server, and standby pool."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import pytest

from rtb.box import presets
from rtb.box.network import WayOut
from rtb.trial import slot as S
from rtb.trial import slot_world as SW


def _load_launcher():
    path = Path(__file__).resolve().parents[1] / "rtb" / "hosts" / "realtime" / "launcher.py"
    spec = importlib.util.spec_from_file_location("rtb_launcher_mod", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("already_requested", [True, False])
def test_operator_stop_reaches_world_after_solver_exits(tmp_path, monkeypatch, already_requested):
    from rtb.core import stopping

    stop = stopping.Stop()
    result = tmp_path / "result.json"
    calls = []

    def rpc(path, message, timeout_s):
        calls.append(message["op"])
        if message["op"] == "stop":
            result.write_text('{"ended_by":"owner","ended_t":1.25}')
            return {"done": True, "exit": 0}
        assert calls == ["status"]
        stop.ask()
        return {"done": False}

    monkeypatch.setattr(S, "_rpc", rpc)
    if already_requested:
        stop.ask()
    with stopping.under(stop):
        status = S._wait_for_world(tmp_path / "socket", result, 300)
    assert calls == (["stop"] if already_requested else ["status", "stop"])
    assert status["done"] and json.loads(result.read_text())["ended_by"] == "owner"


def test_operator_cancellation_preserves_live_transcript_without_reporting_a_launch_error(tmp_path):
    from rtb.core import stopping
    from rtb.trial import play

    transcript = tmp_path / "transcript.jsonl"
    transcript.write_text("last observation")
    record = {"problems": []}
    play._kept((None, stopping.Stopped(), 12.5), record, tmp_path)
    assert record == {"agent_wall_s": 12.5, "problems": ["the operator stopped the run"]}
    assert transcript.read_text() == "last observation"


def test_wipe_dir_clears_contents_while_preserving_keep_mount_point(tmp_path):
    root = tmp_path / "rtb"
    cam = root / "camera"
    cam.mkdir(parents=True)
    (root / "devices.sock").write_text("sock")
    (root / "logs").mkdir()
    (root / "logs" / "a.log").write_text("log")
    (cam / "pictures").write_text("ring")

    SW._wipe_dir(root, keep=frozenset({"camera"}))

    assert not (root / "devices.sock").exists()
    assert not (root / "logs").exists()
    assert cam.is_dir()  # mount point preserved
    assert list(cam.iterdir()) == []  # contents inside mount point cleared


def test_launcher_clean_standing_removes_created_dev_nodes_and_preload(tmp_path):
    launcher = _load_launcher()
    fake_dev = tmp_path / "dev_node"
    fake_preload = tmp_path / "ld.so.preload"
    fake_shm = tmp_path / "shm"
    fake_tmp = tmp_path / "tmp"
    fake_shm.mkdir()
    fake_tmp.mkdir()
    fake_dev.write_text("node")
    fake_preload.write_text("/opt/rtb/realtime/rtdev.so\n")
    (fake_shm / "fastdds_port").write_text("x")
    (fake_tmp / "ros2.tmp").write_text("y")

    launcher._clean_standing([str(fake_dev)], preload_path=str(fake_preload),
                             scratch_dirs=(str(fake_shm), str(fake_tmp)))

    assert not fake_dev.exists()
    assert not fake_preload.exists()
    assert list(fake_shm.iterdir()) == []
    assert list(fake_tmp.iterdir()) == []


def test_slot_pool_idle_only_prewarm_skips_when_pool_empty():
    pool = S.SlotPool(max_standby=1)
    try:
        fut = pool.prewarm("house@hall/0: go:kitchen", "turtlebot3", 0, idle_only=True)
        assert fut is None
    finally:
        pool.close()


def test_warm_spec_equality_and_hashing():
    a = S.WarmSpec("house@hall/0: go:kitchen", 0, "solver", False, 10.0)
    b = S.WarmSpec("house@hall/0: go:kitchen", 0, "solver", False, 10.0)
    c = S.WarmSpec("house@hall/0: go:kitchen", 1, "solver", False, 10.0)
    assert a == b
    assert hash(a) == hash(b)
    assert a != c


@pytest.mark.manual
@pytest.mark.stack(lane="seal", robots=("turtlebot3",))
def test_standing_slot_turtlebot3_soft_reset_and_prewarmed_boxed_solver(tmp_path):
    """End-to-end live Docker proof: back-to-back pre-warmed boxed TurtleBot3 trials in ONE StandingSlot
    achieve ~1 s warm start latency, zero cross-trial /work leakage, clean cut verdict, and valid real-time gate."""
    sdir = tmp_path / "solver"
    sdir.mkdir()
    (sdir / "solve.py").write_text(
        'import os, sys\n'
        'marker = "/work/leak.txt"\n'
        'leaked = os.path.exists(marker)\n'
        'open(marker, "w").write("secret")\n'
        'print(f"leaked={leaked}", flush=True)\n'
        'print("standing-slot-stderr", file=sys.stderr, flush=True)\n',
        encoding="utf-8",
    )
    solver = presets.resolve(str(sdir), dev=True)
    case = "house@hall/0: go:kitchen"
    pool = S.SlotPool(max_standby=1)
    try:
        fut1 = pool.prewarm(case, "turtlebot3", 0, way_out=solver.way_out, camera=False,
                            player_is_house=False, limit_s=8.0)
        assert fut1 is not None
        fut1.result(timeout=120.0)

        rec1 = pool.play(case, "turtlebot3", 0, solver, tmp_path / "run1", camera=False, limit_s=8.0)
        assert rec1["valid"], f"Trial 1 invalid: {rec1['problems']}"
        assert rec1["slot"]["warm_hit"] is True
        assert rec1["slot"]["start_s"] < 3.0
        assert "leaked=False" in (tmp_path / "run1" / "solver" / "transcript.jsonl").read_text(encoding="utf-8")
        assert "standing-slot-stderr" in (tmp_path / "run1" / "solver" / "agent_stderr.txt").read_text(encoding="utf-8")

        # Pre-warm trial 2 on the SAME standing slot (verifying `launcher.py --standing` soft reset)
        fut2 = pool.prewarm(case, "turtlebot3", 1, way_out=solver.way_out, camera=False,
                            player_is_house=False, limit_s=8.0, idle_only=True)
        assert fut2 is not None
        fut2.result(timeout=120.0)

        rec2 = pool.play(case, "turtlebot3", 1, solver, tmp_path / "run2", camera=False, limit_s=8.0)
        assert rec2["valid"], f"Trial 2 invalid: {rec2['problems']}"
        assert rec2["slot"]["id"] == rec1["slot"]["id"]
        assert rec2["slot"]["warm_hit"] is True
        assert rec2["slot"]["start_s"] < 3.0
        assert "leaked=False" in (tmp_path / "run2" / "solver" / "transcript.jsonl").read_text(encoding="utf-8")
        assert rec2["result"]["cut_delay_s"] is not None
    finally:
        pool.close()


@pytest.mark.host
@pytest.mark.parametrize("robot, gate, problem, expected", [
    ("crazyflie", None, None, "counted"),
    ("crazyflie", None, "camera_late", "camera_late"),
    ("crazyflie", None, "camera_failed", "camera_failed"),
    ("lekiwi", "before-reset", None, "other"),
    ("lekiwi", "now", "camera_late", "camera_late"),
    ("lekiwi", "now", None, "counted"),
])
def test_standing_and_ordinary_completion_agree(tmp_path, monkeypatch, keeper_here, robot, gate, problem, expected):
    """No container. Real warm claim, copies, classification, pool, keeper line and ordinary completion."""
    from rtb.hosts.realtime import JUDGED
    from rtb.trial.stack import Stack

    case = "house@hall/0: go:kitchen"
    current = S.case_for(S.load_case(case), robot)
    camera = {"hz": 10, "draw_ms_median": 7.5, "seconds": [[0, 10, 10, 20], [1, 1, 1, 20]]}
    if problem == "camera_late":
        camera["seconds"][0][2] = 7
    if problem == "camera_failed":
        camera.update(error="closed", error_t=1.0)
    result = {"status": "ok", "case": current.id, "robot": robot, "seed": 0, "success": False,
              "clock": {"mode": "realtime"}, "plant": {"camera": camera}}
    slot = S.StandingSlot(robot, camera=True, device="cpu")
    slot.out = tmp_path / "out"
    S.prepare_record(slot.out)
    if gate:
        result["plant"]["gate"] = {"void": None}
        (slot.out / JUDGED).write_text(json.dumps({"stack": gate, "case": current.id,
            "judged": {"cause": None, "void": None, "faulted": False, "draw_s": 0.07}}))
    S.result_file(slot.out).write_text(json.dumps(result))
    S.ready_file(slot.out).touch()
    slot._state = S._SlotWarmed(S.WarmSpec(case, 0, "house:idle", True, None),
                                S.CaseArg.of(case).content_digest(robot=slot.robot), "now", 1)
    monkeypatch.setattr(S, "_rpc", lambda *a, **kw: {"done": True})
    monkeypatch.setattr(S.gpus, "candidates", lambda: [])
    monkeypatch.setattr(slot, "_apply_keeper_cpus", lambda *a, **kw: None)
    pool = S.SlotPool()
    monkeypatch.setattr(pool, "acquire", lambda *a, **kw: slot)
    monkeypatch.setattr(pool, "release", lambda s: None)
    told = []
    end = keeper_here.keeper.ended

    def ended(ident, what, draw_s):
        told.append((what, draw_s))
        return end(ident, what, draw_s)

    monkeypatch.setattr(keeper_here.keeper, "ended", ended)
    try:
        saved = pool.play(case, robot, 0, "idle", tmp_path / "saved", camera=True)
    finally:
        slot._state = S._SlotClosed()
        pool.close()
    ordinary = S.T.Trial(case, 0, tmp_path / "saved", robot=robot, camera=True)
    ordinary.life.state = S.T.L.Judged(result)
    if gate:
        ordinary._made = [(S.T.Made.STACK, "now")]
        ordinary.up = S.T.Booting(Stack(ordinary.realtime, slot.out, []))
        ordinary.stack.tag = "now"
    assert saved["valid"] is (problem is None)
    assert not keeper_here.trials
    assert told == [ordinary._what()] == [(expected, 0.075)]


def test_slot_cannot_reuse_an_uncleared_result(tmp_path, monkeypatch):
    path = S.result_file(tmp_path)
    path.parent.mkdir()
    path.write_text('{"status":"ok"}')

    def fail(folder, *, ignore_errors=False):
        if not ignore_errors:
            raise PermissionError("busy")

    monkeypatch.setattr(SW.shutil, "rmtree", fail)
    with pytest.raises(PermissionError):
        SW._wipe_dir(tmp_path)


@pytest.mark.parametrize("changed", ["robot", "network", "device"])
def test_warm_future_must_match_requested_stack_and_keeper_device(monkeypatch, changed):
    case = "house@hall/0: go:kitchen"
    robot = "turtlebot3"
    monkeypatch.setattr(S.gpus, "chosen", lambda: "gpu:0")
    monkeypatch.setattr(S.StandingSlot, "start", lambda self: self)
    monkeypatch.setattr(S.StandingSlot, "healthy", lambda self: True)
    closed = []
    monkeypatch.setattr(S.StandingSlot, "close", lambda self: closed.append(self))
    monkeypatch.setattr(S.SlotPool, "_do_warm", lambda *args: None)
    pool = S.SlotPool()
    try:
        pool.prewarm(case, robot, 0, camera=True).result()
        slot = pool._all[0]
        want = "lekiwi" if changed == "robot" else robot
        network = S.WayOut(internet=changed != "network")
        args = {"device": "gpu:1"} if changed == "device" else {}
        chosen = pool.acquire(case, want, 0, camera=True, way_out=network, **args)
        assert chosen is not slot
        assert chosen.robot == want and chosen.way_out == network
        assert chosen.device == args.get("device", "gpu:0")
        assert closed == [slot] and slot not in pool._all
    finally:
        pool.close()


def test_reset_never_follows_a_symlink_in_place_of_a_mount(tmp_path):
    root, outside = tmp_path / "slot", tmp_path / "another"
    root.mkdir()
    outside.mkdir()
    (outside / "proof").touch()
    (root / "camera").symlink_to(outside)
    with pytest.raises(RuntimeError, match="camera"):
        SW._wipe_dir(root, keep=frozenset({"camera"}))
    assert (outside / "proof").exists()


def test_server_restores_environment_before_done_and_requires_successful_clean(tmp_path, monkeypatch):
    monkeypatch.setattr(SW, "WORLD_OUT", str(tmp_path))
    world = SW.SlotWorld()
    monkeypatch.setenv(S.STACK, "original")
    seen = []
    move = world._to

    def observe(state):
        if isinstance(state, SW._SlotDone):
            seen.append(SW.os.environ[S.STACK])
        move(state)

    def fail():
        raise RuntimeError("interrupted")

    monkeypatch.setattr(world, "_to", observe)
    monkeypatch.setattr(SW.W, "parser", fail)
    monkeypatch.setattr(SW, "_clean_slot_dirs", fail)
    assert world.start([], {S.STACK: "next"})["ok"]
    assert world.stop()["done"]
    assert seen == ["original"]
    with pytest.raises(RuntimeError):
        world.clean()
    assert not world.start([], {})["ok"]
    assert world.status()["done"]


def test_house_slot_preserves_host_clock_and_run_identity():
    slot = S.StandingSlot("lekiwi", camera=False)
    try:
        args = slot._build_serve_argv("house@hall/0: go:kitchen, dock", 0, player_is_house=True,
                                     house_level="idle", limit_s=1.5)
        assert "--sealed" in args  # only standalone worlds may write their own trial.json
        assert args[args.index("--limit-s") + 1] == "1.5"
        scaled = slot._build_serve_argv("house@hall/0: go:kitchen, dock", 0, player_is_house=True,
                                       house_level="idle", limit_s=None, time_scale=2)
        assert "--limit-s" not in scaled and scaled[scaled.index("--time-scale") + 1] == "2"
    finally:
        slot.close()


def test_replaced_renderer_rejoins_before_parked_camera_is_claimed(tmp_path, monkeypatch, keeper_here):
    case = "house@hall/0: go:kitchen"
    slot = S.StandingSlot("turtlebot3", camera=True, device="cpu")
    slot._state = S._SlotWarmed(S.WarmSpec(case, 0, "house:idle", True, None),
                                S.CaseArg.of(case).content_digest(robot=slot.robot), "old", 1)
    slot._shared_renderer = True
    slot._socket_created_ns = -1
    # Use the fixture's renderer. Patching the module can restore an expired keeper after teardown.
    S.renderer.ensure("cpu").touch()
    keeper_here.renderers.clear()
    monkeypatch.setattr(slot, "_apply_keeper_cpus", lambda *a, **kw: None)

    def rejoin(*a, **kw):
        raise RuntimeError("rejoining replacement")

    monkeypatch.setattr(slot, "warm", rejoin)
    slot.out = tmp_path
    try:
        with pytest.raises(RuntimeError, match="rejoining replacement"):
            slot.play(case, 0, "idle", tmp_path / "trial", use_keeper=False)
        assert keeper_here.renderers == ["cpu"] and not (slot.out / S.AGENT_SET).exists()
    finally:
        slot._state = S._SlotClosed()


@pytest.mark.parametrize("when", ["admission", "boot", "hold"])
def test_slot_preserves_a_machine_startup_void_and_its_retry(tmp_path, monkeypatch, when):
    from rtb.bench.queue import runs_again
    from rtb.core.ending import MachineUnready, tell

    case = "house@hall/0: go:kitchen"
    folder = tmp_path / "attempt"
    slot = S.StandingSlot("turtlebot3", camera=False)
    slot.out = tmp_path / "slot"
    slot.machine = tmp_path / "machine"
    slot._state = S._SlotIdle()
    fault = MachineUnready("renderer stopped before its first picture", "camera_failed")
    pool = S.SlotPool()
    monkeypatch.setattr(slot, "_apply_keeper_cpus", lambda *a, **kw: None)
    monkeypatch.setattr(slot, "_tick_canary", lambda: None)
    monkeypatch.setattr(slot, "_tick_cgroups", lambda: None)
    monkeypatch.setattr(pool, "release", lambda slot: None)

    def acquire(*a, **kw):
        if when == "admission":
            raise fault
        return slot

    def rpc(path, message, **kw):
        if message["op"] == "start":
            tell(slot.out, fault.ending())
            if when == "hold":
                (slot.out / S.BOOTED).touch()
        return {"ok": True, "done": True, "exit": 2, "error": str(fault)}

    monkeypatch.setattr(pool, "acquire", acquire)
    monkeypatch.setattr(S, "_rpc", rpc)
    try:
        record = pool.play(case, slot.robot, 0, "idle", folder, camera=False, use_keeper=False)
    finally:
        slot._state = S._SlotClosed()
        pool.close()
    assert record["cost"]["source"] == "not_started" and not record["valid"]
    assert record["result"]["void"]["failure"] == "camera_failed" and runs_again(record)
    assert (folder / "trial.json").exists()
    assert json.loads((folder / "result.json").read_text())["result"] == record["result"]
    if when != "admission":
        assert (folder / "world" / "ended.json").exists()


def test_slot_reports_published_camera_void_while_solver_is_still_running(tmp_path, monkeypatch):
    import threading

    case = "house@hall/0: go:kitchen"
    slot = S.StandingSlot("turtlebot3", camera=False)
    slot.out = tmp_path / "private-slot"
    slot._state = S._SlotWarmed(S.WarmSpec(case, 0, "solver", False, None),
                                S.CaseArg.of(case).content_digest(robot=slot.robot), "current", 1)
    S.prepare_record(slot.out)
    S.ready_file(slot.out).touch()
    solver = S.Solver(name="local", command=["placeholder"])
    saved = tmp_path / "archive"
    notice = threading.Event()
    received = []

    def run(*args):
        result = {"plant": {"camera": {"hz": 10, "seconds": [[0, 10, 7, 390], [1, 1, 1, 18]]}}}
        temp = slot.out / "pending"
        temp.write_text(json.dumps(result))
        temp.replace(S.result_file(slot.out))
        if notice.wait(2):
            received.append(not S.result_file(saved).exists())
        raise S.stopping.Stopped()

    monkeypatch.setattr(S.box, "version", lambda solver: "local")
    monkeypatch.setattr(S.box, "run", run)
    monkeypatch.setattr(S.box, "end_programs", lambda name: None)
    monkeypatch.setattr(S, "first_task", lambda *args: "test")
    monkeypatch.setattr(S, "_rpc", lambda *a, **kw: {"done": S.result_file(slot.out).exists()})
    monkeypatch.setattr(S.docker_cli, "docker", lambda *a, **kw: "")
    monkeypatch.setattr(slot, "_start_box", lambda *a, **kw: ("box", None, S.login.Lent("box", {})))
    try:
        with S.P.observing_voids(lambda v: notice.set() if v["failure"] == "camera_late" else None):
            record = slot.play(case, 0, solver, saved, use_keeper=False)
    finally:
        slot._state = S._SlotClosed()
    assert received == [True] and S.result_file(saved).is_file()
    assert not record["valid"] and S.P.void_of(record["result"])["failure"] == "camera_late"


def test_interrupted_slot_scrubs_work_and_refreshed_logins_before_archival(tmp_path, monkeypatch):
    from rtb.core.ending import MachineUnready

    case = "house@hall/0: go:kitchen"
    folder = tmp_path / "trial"
    slot = S.StandingSlot("turtlebot3", camera=False)
    slot.out = tmp_path / "slot"
    slot._state = S._SlotWarmed(S.WarmSpec(case, 0, "solver", False, None),
                                S.CaseArg.of(case).content_digest(robot=slot.robot), "current", 1)
    S.prepare_record(slot.out)
    S.ready_file(slot.out).touch()
    tokens = ["trial-secret-for-unit-test", "login-before-refresh", "login-after-refresh"]
    monkeypatch.setenv("EXAMPLE_SECRET", tokens[0])
    solver = S.Solver(name="local", secrets=["EXAMPLE_SECRET"], command=["placeholder"])
    lent = S.login.Lent("box", {"account": ("account.json", json.dumps({"key": tokens[1]}).encode())})
    log = S.solver_folder(folder) / "work" / "notes"
    cleanups = []

    def finish(login):
        cleanups.append("return")
        login.back["account"] = [json.dumps({"key": tokens[2]}).encode()]
        return []

    def interrupted(*args, **kwargs):
        log.parent.mkdir()
        log.write_text("evidence " + " ".join(tokens))
        raise MachineUnready("lost after launch", "camera_failed")

    monkeypatch.setattr(S.box, "version", lambda solver: "local")
    monkeypatch.setattr(S.box, "run", lambda *args: None)
    monkeypatch.setattr(S.box, "end_programs", lambda name: cleanups.append("stop"))
    monkeypatch.setattr(S, "first_task", lambda *args: "test")
    monkeypatch.setattr(S, "_rpc", lambda *a, **kw: {"done": True})
    monkeypatch.setattr(S, "_wait_for_world", interrupted)
    monkeypatch.setattr(S.login, "give_back", finish)
    monkeypatch.setattr(S.docker_cli, "docker", lambda *a, **kw: cleanups.append("remove"))
    monkeypatch.setattr(slot, "_start_box", lambda *a, **kw: ("box", None, lent))
    try:
        with pytest.raises(MachineUnready, match="lost after launch"):
            slot.play(case, 0, solver, folder, use_keeper=False)
    finally:
        slot._state = S._SlotClosed()
    assert log.read_text() == "evidence [secret] [secret] [secret]"
    assert cleanups == ["stop", "return", "remove"]


def test_editing_a_parked_case_in_place_requires_a_new_boot(tmp_path, monkeypatch):
    case = tmp_path / "park.yaml"
    case.write_text(Path("cases/h1-pickup-b.yaml").read_text())
    slot = S.StandingSlot("b601", camera=True)
    spec = S.WarmSpec(str(case), 0, "house:idle", True, None)
    slot._state = S._SlotWarmed(spec,
                                S.CaseArg.of(case).content_digest(robot=slot.robot), "old", 1)
    case.write_text(case.read_text() + "\nphysics: calibrated\n")
    monkeypatch.setattr(slot, "_apply_keeper_cpus", lambda *a, **kw: None)
    def boot(*args, **kw):
        raise RuntimeError("fresh boot")

    monkeypatch.setattr(slot, "warm", boot)
    slot.out = tmp_path
    monkeypatch.setattr(slot, "_check_start", lambda *args: pytest.fail("released old episode"))
    try:
        with pytest.raises(RuntimeError, match="fresh boot"):
            slot.play(case, 0, "idle", tmp_path / "trial", use_keeper=False)
    finally:
        slot._state = S._SlotClosed()
