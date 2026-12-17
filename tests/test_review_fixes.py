"""Regression tests locking in architectural fixes, explicit FSMs, and eliminated bug classes from the code review."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest


def test_trial_record_normalizes_boxed_and_raw_trials(tmp_path: Path):
    from rtb.record.autopsy import autopsy
    from rtb.record.card import generate_card
    from rtb.record.reader import TrialRecord

    # Boxed trial: outer result.json wrapper + inner world/result.json + trial.json with `robots` dict
    tdir = tmp_path / "boxed_trial"
    (tdir / "world").mkdir(parents=True)
    (tdir / "eyes" / "front").mkdir(parents=True)
    (tdir / "eyes" / "front" / "0001.jpg").write_bytes(b"\xff\xd8\xff\xd9")
    (tdir / "trial.json").write_text(json.dumps({
        "case": {"id": "h1-go", "say": "Go to kitchen."},
        "robots": {"robot": "turtlebot3"},
        "seed": 3,
    }), encoding="utf-8")
    (tdir / "world" / "result.json").write_text(json.dumps({
        "success": False,
        "time_s": 42.5,
        "score": {"value": 0.4, "progress": 0.4},
        "metrics": {"path_length_m": 4.2, "mean_speed_mps": 0.15},
        "safety": {"disqualified_by": "person_contact", "time_near_person_s": 1.25, "factor": 0.0},
    }), encoding="utf-8")
    (tdir / "result.json").write_text(json.dumps({
        "valid": True,
        "case": "h1-go",
        "robot": "turtlebot3",
        "seed": 3,
        "metrics": {},
        "result": {"success": False, "time_s": 42.5},
    }), encoding="utf-8")

    rec = TrialRecord.load(tdir)
    assert rec.case_id == "h1-go"
    assert rec.robot_name == "turtlebot3"
    assert rec.seed == 3
    assert rec.valid is True
    assert rec.disqualified_by == "person_contact"
    assert rec.near_miss_s == pytest.approx(1.25)
    assert rec.metrics["path_length_m"] == pytest.approx(4.2)
    assert len(rec.eye_images()) == 1 and rec.eye_images()[0].suffix == ".jpg"

    rep = autopsy(tdir)
    assert rep["verdict"] == "failed"
    assert rep["diagnosis"] == "safety_disqualified"
    assert rep["robot"] == "turtlebot3"
    assert rep["safety"]["disqualified"] == "person_contact"
    assert rep["safety"]["near_miss_s"] == pytest.approx(1.25)

    card_res = generate_card(tdir, tmp_path / "CARD.md", out_html=tmp_path / "card.html", title="Test <script>")
    html_text = Path(card_res["html"]).read_text(encoding="utf-8")
    assert "<script>" not in html_text and "&lt;script&gt;" in html_text


def test_studio_server_and_mock_vla_close_before_start_never_deadlock(tmp_path: Path):
    from rtb.integrations.vla import MockVLAServer
    from rtb.record.studio import StudioPhase, StudioServer, export_mcap

    tdir = tmp_path / "trial"
    (tdir / "world").mkdir(parents=True)
    (tdir / "result.json").write_text(json.dumps({"success": True, "sim_time_s": 1.0, "score": {"value": 1.0}}))

    srv = StudioServer(tdir, port=0)
    assert srv.phase is StudioPhase.IDLE
    srv.close()  # must not deadlock even without start()
    assert srv.phase is StudioPhase.CLOSED
    srv.close()  # idempotent
    with pytest.raises(RuntimeError):
        srv.start()

    # export_mcap falls back cleanly ONLY on NoMcap when poses & senses are absent
    res = export_mcap(tdir, tmp_path / "out.mcap")
    assert res["mode"] == "mcap_fallback"

    # MockVLAServer explicit FSM
    vla = MockVLAServer()
    with pytest.raises(RuntimeError):
        _ = vla.url
    vla.close()  # safe before start
    vla.close()  # idempotent


def test_keyframe_tape_and_wire_tap_explicit_open_closed_fsm(tmp_path: Path):
    import mujoco

    from rtb.record.capture import KeyframeTape
    from rtb.record.wire_tap import WireTapLogger, summarize_wire_log

    m = mujoco.MjModel.from_xml_string("<mujoco><worldbody><body name='b'><freejoint/><geom size='0.1'/></body></worldbody></mujoco>")
    d = mujoco.MjData(m)
    with KeyframeTape(tmp_path / "kf.mjstate", m) as tape:
        assert tape.maybe_capture(m, d, force=True) is True
    with pytest.raises(RuntimeError):
        tape.maybe_capture(m, d, force=True)

    wpath = tmp_path / "wire.jsonl"
    with WireTapLogger(wpath) as log:
        log.record_frame(0.1, "tx", "zmq", {"k": 1})
    with pytest.raises(RuntimeError):
        log.record_frame(0.2, "tx", "zmq", {"k": 2})

    # Torn trailing line does not crash summarize_wire_log
    with wpath.open("a", encoding="utf-8") as fh:
        fh.write("{broken json\n")
    summary = summarize_wire_log(wpath)
    assert summary["packets"] == 1


def test_robot_traits_supports_block_and_b601_manifest():
    from rtb.robots.traits import BUILTIN_TRAITS

    so101 = BUILTIN_TRAITS["so101"]
    b601 = BUILTIN_TRAITS["b601"]
    tb3 = BUILTIN_TRAITS["turtlebot3"]
    lekiwi = BUILTIN_TRAITS["lekiwi"]

    assert b601.bridge == "lerobot"
    for arm in (so101, b601):
        assert arm.supports_block("find") is True
        assert arm.supports_block("pickup") is True
        assert arm.supports_block("place") is True
        assert arm.supports_block("go") is False
        assert arm.supports_block("dock") is False
        assert arm.supports_block("carry") is False

    assert tb3.supports_block("go") is True
    assert tb3.supports_block("dock") is True
    assert tb3.supports_block("push") is True
    assert tb3.supports_block("carry") is False
    assert tb3.supports_block("pickup") is False

    assert lekiwi.supports_block("carry") is True
    assert lekiwi.supports_block("pickup") is True
    assert lekiwi.supports_block("go") is True


def test_realism_zero_override_and_partial_no_motion_gate():
    import numpy as np

    from rtb.core.case import Realism
    from rtb.core.checks import State, compile_check
    from rtb.core.partial import MilestoneSpec, PartialScoreTracker
    from rtb.core.world import WorldMap

    r = Realism(profile="harsh", control_delay_ms=0.0, battery_sag_pct=0.0)
    cfg = r.resolved()
    assert cfg["control_delay_ms"] == 0.0
    assert cfg["battery_sag_pct"] == 0.0
    assert cfg["pose_noise_m"] > 0.0  # inherited from harsh profile

    world = WorldMap.load("house")
    ctx: dict = {}
    spec = MilestoneSpec(name="m1", check={"inside": {"entity": "robot", "region": "hall"}}, weight=1.0, latch=True)
    pt = PartialScoreTracker([spec], compile_check(spec.check, world, ctx), world, ctx)
    s = State(t=0.5, pos={"robot": np.array(world.spot("hall"), dtype=float)})
    pt.update(s, dt=0.5, moved=False, met=False)
    assert pt.milestone_progress(moved=False) == 0.0
    assert pt.summary(final_progress=1.0, moved=False)["milestones"][0]["achieved"] is False


def test_api_robot_emits_valid_robot_schema():
    from rtb.api import Robot
    from rtb.core.schemas import _robot_schema

    schema = _robot_schema()
    allowed = set(schema["properties"])
    data = Robot("custom_bot", link_level="l0", computer={"image": "ubuntu:24.04"}).to_dict()
    assert set(data).issubset(allowed)
    assert data["name"] == "custom_bot"
    assert data["link"] == {"level": "l0"}


def test_rtb_env_explicit_fsm_and_vec_env_short_seeds():
    from rtb.gym import RTBEnv, RTBVecEnv

    env = RTBEnv("tests/fixtures/f01.yaml", obs_mode="state", max_steps=3)
    with pytest.raises(RuntimeError):
        env.step([0.0, 0.0, 0.0])  # before reset
    obs, _ = env.reset(seed=0)
    assert obs.shape == (16,)
    env.close()
    with pytest.raises(RuntimeError):
        env.reset(seed=0)  # after close

    with RTBVecEnv("tests/fixtures/f01.yaml", num_envs=3, obs_mode="state", max_steps=1, auto_reset=True) as venv:
        venv.reset(seeds=[7])  # shorter than num_envs — previously raised IndexError on auto-reset!
        _, _, term, trunc, infos = venv.step([[0.0, 0.0, 0.0]] * 3)
        assert len(infos) == 3 and all(bool(t or tr) for t, tr in zip(term, trunc))


def _flat_case(tmp_path: Path, **changes) -> str:
    """f01 on a copy of its flat with a bedroom region, changed by `changes`: the file's path."""
    import yaml

    fixtures = Path("tests/fixtures").resolve()
    world = yaml.safe_load((fixtures / "flat.yaml").read_text(encoding="utf-8"))
    world["regions"]["bedroom"] = {"min": [2, 3], "max": [4, 5]}
    (tmp_path / "flat.yaml").write_text(yaml.safe_dump(world), encoding="utf-8")
    case = {**yaml.safe_load((fixtures / "f01.yaml").read_text(encoding="utf-8")), "movers": [], **changes,
            "world": str(tmp_path / "flat.yaml")}
    (tmp_path / "case.yaml").write_text(yaml.safe_dump(case), encoding="utf-8")
    return str(tmp_path / "case.yaml")


def _drive(env, *via, steps: int = 1500):
    """Step `env`'s point robot straight to each of `via` in turn until the episode is over: the last step's info and
    reward. A place is a point, or the name of someone to walk up to, wherever they step (the pilot is the test's, and
    sees the truth as a reference does)."""
    import numpy as np

    env.reset(seed=0)
    legs = list(via)
    for _ in range(steps):
        truth = env._ep.truth()
        at = truth.pos["robot"][:2]
        to = truth.pos[legs[0]][:2] if isinstance(legs[0], str) else np.array(legs[0])
        if len(legs) > 1 and np.linalg.norm(to - at) < 0.05:
            legs.pop(0)
            continue
        _, reward, terminated, truncated, info = env.step([*((to - at) / max(1e-6, np.linalg.norm(to - at))), 0.0])
        if terminated or truncated:
            return info, reward
    raise AssertionError("the episode never ended")


def test_rtb_env_reads_the_referees_progress_and_verdict(tmp_path: Path):
    """What a policy is rewarded by is what the referee scores by. At the goal by a way that skipped a milestone, the
    step's progress is full, as the result's is (until 15 December 2026 the env worked it out again from the
    milestones: 0.5 beside a success). And a run disqualified has not succeeded, though its check held: the env said
    it had."""
    from rtb.gym import RTBEnv

    kitchen = {"inside": {"entity": "robot", "region": "kitchen"}}
    skipped = _flat_case(tmp_path, success=kitchen, milestones=[
        {"name": "by_the_bedroom", "weight": 0.5, "check": {"inside": {"entity": "robot", "region": "bedroom"}},
         "latch": True},
        {"name": "in_the_kitchen", "weight": 0.5, "check": kitchen, "latch": True}])
    with RTBEnv(skipped, obs_mode="state", max_steps=1500) as env:
        info, _ = _drive(env, (6.0, 0.0), (6.0, 4.0))
    assert info["success"] and info["result"]["success"]
    assert info["progress"] == info["result"]["score"]["progress"] == 1.0
    assert info["partial"]["peak_progress"] == 1.0
    assert [m["achieved"] for m in info["partial"]["milestones"]] == [False, True]

    (tmp_path / "met").mkdir()
    met = _flat_case(tmp_path / "met", success={"contact": {"a": "robot", "b": "resident"}},
                     movers=[{"name": "resident", "kind": "person", "speed": 1.0, "schedule": [[0, "living"]]}])
    with RTBEnv(met, obs_mode="state", reward_mode="sparse", max_steps=1500) as env:
        info, reward = _drive(env, "resident")
    assert info["disqualified"] and info["result"]["success_reached"]  # it touched the person, as its goal asked
    assert not info["success"] and not info["result"]["success"] and info["score"] == 0.0 and reward == -1.0


def test_lerobot_export_handles_list_poses_and_honors_copy_images_false(tmp_path: Path):
    from rtb.integrations.lerobot import export_lerobot_dataset

    tdir = tmp_path / "trial"
    (tdir / "world" / "eyes" / "front").mkdir(parents=True)
    (tdir / "world" / "eyes" / "front" / "0001.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (tdir / "result.json").write_text(json.dumps({"valid": True, "result": {"success": True, "score": {"value": 1.0}}}))
    (tdir / "world" / "poses.jsonl").write_text(
        json.dumps({"t": 0.0, "robot": [1.0, 2.0, 0.1, 0.0], "bodies": [[1.0, 2.0, 0.1, 1, 0, 0, 0]]}) + "\n"
        + json.dumps({"t": 0.1, "robot": [1.1, 2.0, 0.1, 0.0], "bodies": [[1.1, 2.0, 0.1, 1, 0, 0, 0]]}) + "\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "ds_no_img"
    res = export_lerobot_dataset([tdir], out_dir, copy_images=False)
    assert res["episodes"] == 1
    assert res["frames"] == 2
    assert not (out_dir / "images").exists()


def test_copilot_word_boundary_carry_does_not_match_car(tmp_path: Path):
    from rtb.author.copilot import compile_intent

    res = compile_intent("Carry the red mug to the marble counter", tmp_path / "out", robot="so101", render_preview=False)
    world_yaml = Path(res["world_yaml"]).read_text(encoding="utf-8")
    assert "avenue" not in world_yaml  # did NOT falsely match "car" in "carry"!


def test_mcp_schema_alignment_and_malformed_json_error():
    from rtb.mcp.server import TOOLS, serve_stdio

    by_name = {t["name"]: t["inputSchema"]["properties"] for t in TOOLS}
    assert {"robot", "realism"}.issubset(by_name["rtb_create"])
    assert {"robot", "baseline"}.issubset(by_name["rtb_stress"])
    assert "robot" in by_name["rtb_sweep"]

    inp = io.BytesIO(b"not valid json\n" + json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"}).encode() + b"\n")
    out = io.BytesIO()
    assert serve_stdio(stdin=inp, stdout=out) == 0
    lines = [json.loads(ln) for ln in out.getvalue().decode("utf-8").splitlines() if ln.strip()]
    assert lines[0]["error"]["code"] == -32700
    assert lines[1] == {"jsonrpc": "2.0", "id": 1, "result": {}}


def test_host_health_fsm_no_flag_leak():
    from rtb.bench.queue import HostHalfOpen, HostHealth, HostHealthy, HostQuarantined

    hh = HostHealth()
    for i in range(3):
        hh.note_infra_void("h1", "boot_failed", now=float(i), active_peers=1)
    assert isinstance(hh.state("h1"), HostQuarantined)
    # After quarantine expires, lease_cap returns 1 (probe) WITHOUT setting probe_launched until note_launch
    cap, _ = hh.lease_cap("h1", in_flight=0, now=500.0)
    assert cap == 1
    st = hh.state("h1")
    assert isinstance(st, HostHalfOpen)
    assert st.probe_launched is False
    hh.note_launch("h1")
    st2 = hh.state("h1")
    assert isinstance(st2, HostHalfOpen) and st2.probe_launched is True
    cap2, _ = hh.lease_cap("h1", in_flight=0, now=501.0)
    assert cap2 == 0
    hh.note_success("h1")
    assert isinstance(hh.state("h1"), HostHealthy)


def test_linux_cgroup_zero_limit_not_overwritten():
    from rtb.hosts.machine.linux import Linux

    class _FakeFiles:
        def __init__(self, data: dict[str, str]):
            self.data = data

        def text(self, path: str) -> str | None:
            return self.data.get(path)

        def exists(self, path: str) -> bool:
            return path in self.data

        def names(self, path: str) -> list[str]:
            return []

    files = _FakeFiles({
        "/sys/fs/cgroup/cgroup.controllers": "cpu memory",
        "/proc/self/cgroup": "0::/sub\n",
        "/sys/fs/cgroup/sub/cpu.max": "0 100000\n",
        "/sys/fs/cgroup/cpu.max": "200000 100000\n",
        "/sys/fs/cgroup/sub/memory.max": "0\n",
        "/sys/fs/cgroup/memory.max": "1073741824\n",
    })
    lim = Linux(files)._cgroup()
    assert lim["quota"] == 0.0
    assert lim["memory"] == 0


@pytest.mark.host  # capability refusal must work even where the robot stack is unavailable
@pytest.mark.parametrize("instruction,kit", [
    ("house@hall/0: pickup:red_cup", "turtlebot3"),
    ("house@hall/0: carry:red_cup>kitchen", "turtlebot3"),
    ("house@hall/0: place:red_cup>kitchen", "turtlebot3"),
    ("house@hall/0: go:study, pickup:red_cup", "turtlebot3"),
    ("house@hall/0: go:kitchen", "so101"),
])
def test_impossible_pair_is_refused_before_any_dispatch(tmp_path, instruction, kit):
    from rtb.core.case_arg import resolve_case
    from rtb.exits import Refused
    from rtb.trial.fast_batch import BatchJob, run_fast_batch
    from rtb.trial.step_locked import run_step_locked

    case = resolve_case(instruction, robot=kit)
    why = "part 2" if "," in instruction else "arm|gripper|base|station"
    with pytest.raises(Refused, match=why):
        run_step_locked(instruction, robot=kit, out_dir=tmp_path / "trial")
    assert not (tmp_path / "trial").exists()
    with pytest.raises(Refused, match=why):
        run_fast_batch([BatchJob("invalid", case)], lambda job: pytest.fail("solver started"))


def test_copilot_keeps_order_objects_and_destinations(tmp_path):
    from rtb.author.copilot import compile_intent
    from rtb.exits import Refused

    def compile(text, robot=None):
        return compile_intent(text, tmp_path, render_preview=False, robot=robot)["grading"]

    mug, = compile("Sort the red mug on the wooden desk into the open bin under lab realism")
    checks = mug["success"]["held_for"]["check"]["all"]
    assert {"inside": {"entity": "red_mug", "region": "bin_interior"}} in checks
    assert any("joint_state" in leaf for leaf in checks)
    assert mug["milestones"][-1]["check"] == mug["success"]
    route = compile("Go to the kitchen and return to the hall.")
    assert [leg["success"]["held_for"]["check"]["inside"]["region"] for leg in route] == ["kitchen", "hall"]
    request = "Go to the kitchen, pick up a red cup, deliver it to the dining room, then return to the hall."
    delivery = compile(request, "lekiwi")
    assert len(delivery) == 4 and "red_cup" in str(delivery[1]["success"])
    assert "dining" in str(delivery[2]["success"]) and "hall" in str(delivery[3]["success"])
    with pytest.raises(Refused, match="part 2"):
        compile(request, "turtlebot3")
    with pytest.raises(ValueError, match="layout"):
        compile("Place the red block beside the tray")
    with pytest.raises(ValueError):
        compile("Go to the study then wash the dishes")


def test_navigation_proof_requires_an_actual_random_rollout(monkeypatch):
    from rtb.author.prove import prove
    from rtb.core.agents import RandomAgent
    from rtb.core.case_arg import resolve_case

    route = resolve_case("house@hall/0: go:kitchen, go:study, go:hall", robot="turtlebot3")
    # The regression is at controller initialization. Exercise all three assignments without
    # waiting for 900 simulated seconds of idle physics in each negative control.
    legs = [leg.model_copy(update={"limit_s": 1.}) for leg in route.tasks]
    short = route.model_copy(update={"tasks": legs, "limit_s": 3.})

    def check():
        return prove(short, seeds=[0], require_reference=False)

    assert check().passed

    def broken(*args, **kwargs):
        raise RuntimeError("controller failed during act")

    monkeypatch.setattr(RandomAgent, "act", broken)
    proof = check()
    gate = proof.gates["random_fails"]
    assert not proof.passed and not gate.passed and "controller failed during act" in gate.detail


def test_recording_matches_portable_assets_even_after_source_disappears(tmp_path):
    from rtb.author.copilot import compile_intent
    from rtb.core.case import load_case
    from rtb.exits import Refused
    from rtb.record.inputs import fingerprint, for_video
    from rtb.share.bundle import export_bundle
    import yaml

    project = tmp_path / "author"
    built = compile_intent("Use a B601 DM arm to set the placemat with silverware for dinner", project,
                           render_preview=False)
    original = load_case(built["case_yaml"])
    meta = dict(case=original.model_dump(mode="json"), seed=0, replay_sha256=fingerprint(original))
    bundle = tmp_path / "project.rtb"
    export_bundle(built["bench_yaml"], bundle)
    world = Path(original.world)
    body = yaml.safe_load(world.read_text())
    body["place"]["exposure"] += .1
    world.write_text(yaml.safe_dump(body))
    with pytest.raises(Refused, match="changed"):
        for_video(meta, None)
    bad = tmp_path / "changed.rtb"
    export_bundle(built["bench_yaml"], bad)
    project.rename(tmp_path / "gone")
    with pytest.raises(FileNotFoundError, match="--bundle"):
        for_video(meta, None)
    with pytest.raises(Refused, match="does not match"):
        for_video(meta, bad)
    restored = for_video(meta, bundle)
    assert restored.world != original.world and fingerprint(restored) == meta["replay_sha256"]
    del meta["replay_sha256"]
    with pytest.warns(UserWarning, match="Legacy"):
        assert for_video(meta, bundle).id == original.id
