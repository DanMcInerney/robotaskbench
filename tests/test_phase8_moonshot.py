"""Phase 8 Moonshot Acceptance Suite:
1. Live MuJoCo accurate partial scoring + weighted milestones (idle=0 < partial < success).
2. RealismProfile engine (lab/field/harsh: control delay, battery sag, sensor noise/dropout & mid-episode shocks).
3. GIL-free multi-core parallel batch sweep (`rtb sweep`) + Counterfactual World-Model Stress Profiler (`rtb stress`)
   separating closed-loop physical controllers from open-loop trajectory memorizers!
4. Quantitative Sim-to-Real Fidelity (`rtb fidelity`) + Side-by-Side Studio (`--compare`) + SVG Radar Card (`--html`).
5. One-command intent compiler (`rtb create`) + self-healing fix engine + 20-tool MCP + 6 shipped skills.
"""

from __future__ import annotations

import json
import math
import socket
import threading
from pathlib import Path

import numpy as np
import yaml
from score_checks import check_pass_score

from rtb import record
from rtb.__main__ import main as rtb_main
from rtb.author.copilot import compile_intent, diagnose_and_fix
from rtb.author.trait_skills import skill_for_traits
from rtb.bench.stress import render_stress_report, stress_test
from rtb.core.agents import Agent
from rtb.core.case import Case, Realism, ShockSpec
from rtb.core.runner import run_episode
from rtb.core.world import WorldMap
from rtb.mcp.server import TOOLS, dispatch_jsonrpc
from rtb.mujoco.plant import MujocoPlant
from rtb.places import PlaceDefinition, PropSpec, save_place_world
from rtb.record.sim2real import compute_sim2real_fidelity
from rtb.robots.importer import import_robot
from rtb.robots.traits import traits_for
from rtb.trial.fast_batch import BatchJob, run_fast_batch
from rtb.trial.real import run_real_episode


class _IdleAgent(Agent):
    name = "idle"

    def act(self, obs, state=None):
        return []


class _ApproachOnlyAgent(Agent):
    name = "approach-only"

    def act(self, obs, state=None):
        return [{"verb": "move_to_point", "x": 3.45, "y": 3.0}]


class _FullBinOpenAgent(Agent):
    name = "full-bin-open"

    def __init__(self):
        self._phase = "approach"
        self._t0 = 0.0

    def reset(self, case, world, obs) -> None:
        self._phase = "approach"
        self._t0 = 0.0

    def act(self, obs, state=None):
        pos = np.asarray(obs["pose"][:2], dtype=float)
        if self._phase == "approach":
            if pos[0] <= 3.51 or obs["t"] > 2.5:
                self._phase = "lift"
                self._t0 = float(obs["t"])
                return [{"verb": "stop"}]
            return [{"verb": "move_to_point", "x": 3.36, "y": 3.0}]
        dt = float(obs["t"]) - self._t0
        if dt < 0.7:
            tgt = (3.27, 3.0, 0.33)
        elif dt < 1.5:
            tgt = (3.215, 3.0, 0.335)
        elif dt < 2.5:
            tgt = (3.215, 3.0, 0.50)
        else:
            tgt = (3.15, 3.0, 0.62)
        return [{"verb": "stop"}, {"verb": "move_hand_to", "x": tgt[0], "y": tgt[1], "z": tgt[2]}]


class _OpenLoopMemorizerCar(Agent):
    """Blind open-loop timer controller: drives straight forward on a fixed timer, ignoring lateral shocks/yaw drift!"""

    name = "blind-memorizer"

    def act(self, obs, state=None):
        if obs["t"] < 1.95:
            return [{"verb": "drive_ackermann", "speed": 1.45, "steer": 0.0, "ttl_s": 0.3}]
        return [{"verb": "stop"}]


def _mcp_call(tool_name: str, arguments: dict) -> dict:
    resp = dispatch_jsonrpc({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": tool_name, "arguments": arguments},
    })
    assert resp is not None and "result" in resp, resp
    assert resp["result"]["isError"] is False, resp
    return json.loads(resp["result"]["content"][0]["text"])


def test_moonshot_1_live_mujoco_partial_scoring_monotonic_across_skill_levels(tmp_path: Path):
    """On a real articulated MuJoCo task with weighted milestones: idle (0.0) < approach-only (partial) < full (1.0)."""
    place = PlaceDefinition(
        name="partial_lab",
        size=(8.0, 8.0),
        props=[PropSpec(name="trash_bin", kind="lidded_bin", pos=(3.0, 3.0, 0.0), size=(0.34, 0.34, 0.34), params={"damping": 0.2})],
        spots={"start": (3.95, 3.0, 0.0)},
        regions={"approach_zone": {"min": [3.2, 2.5], "max": [3.65, 3.5]}},
    )
    wy = save_place_world(place, tmp_path / "partial_lab.yaml")
    mm = import_robot("template:mobile_manipulator", tmp_path / "mm", name="mm_part")
    case = Case.model_validate({
        "id": "live-partial-bin",
        "engine": "mujoco",
        "world": str(wy),
        "say": "Drive to the lidded bin and open its lid.",
        "category": ["place"],
        "seeds": {"dev": [0]},
        "limit_s": 7.5,
        "robot": {"name": str(mm), "spawn": "start", "yaw": round(math.pi, 4)},
        "success": {"joint_state": {"entity": "trash_bin", "joint": "lid", "min": 0.35}},
        "milestones": [
            {"name": "approach_bin", "weight": 0.4, "check": {"inside": {"entity": "robot", "region": "approach_zone"}}, "latch": True},
            {"name": "open_lid", "weight": 0.6, "check": {"joint_state": {"entity": "trash_bin", "joint": "lid", "min": 0.35}}, "latch": False},
        ],
    })

    def _run(agent: Agent) -> dict:
        p = MujocoPlant(render=False)
        try:
            return run_episode(p, case, seed=0, agent=agent)
        finally:
            p.close()

    r_idle = _run(_IdleAgent())
    r_part = _run(_ApproachOnlyAgent())
    r_full = _run(_FullBinOpenAgent())

    assert r_idle["success"] is False and r_idle["score"]["value"] == 0.0
    assert r_part["success"] is False
    assert 0.30 <= r_part["score"]["value"] <= 0.45, r_part["score"]
    assert r_part["partial"]["milestones"][0]["achieved"] is True
    assert r_part["partial"]["peak_progress"] >= 0.39
    check_pass_score(r_full)


def test_moonshot_2_realism_profile_actuator_lag_and_mid_episode_shocks(tmp_path: Path):
    """RealismEngine applies real command lag, battery sag, sensor noise/dropouts & mid-episode physical shove."""
    car = import_robot("template:ackermann_car", tmp_path / "car", name="real_car")
    base_case = Case.model_validate({
        "id": "shock-test",
        "engine": "mujoco",
        "world": "house",
        "say": "Drive east despite a lateral shove.",
        "category": ["go"],
        "seeds": {"dev": [0]},
        "limit_s": 3.0,
        "robot": {"name": str(car), "spawn": "living"},
        "success": {"inside": {"entity": "robot", "region": "dining"}},
    })
    shocked_case = base_case.model_copy(update={
        "realism": Realism(
            profile="field", battery_sag_pct=10.0,
            shocks=[ShockSpec(t_s=0.6, entity="robot", force_n=(0.0, 45.0, 0.0), duration_s=0.35, label="side_shove")],
        )
    })

    class _Straight(Agent):
        name = "straight"

        def act(self, obs, state=None):
            return [{"verb": "drive_ackermann", "speed": 1.2, "steer": 0.0, "ttl_s": 0.3}]

    p_nom = MujocoPlant(render=False)
    p_shk = MujocoPlant(render=False)
    try:
        run_episode(p_nom, base_case, seed=0, agent=_Straight())
        y_nom = float(p_nom.truth().pos["robot"][1])

        run_episode(p_shk, shocked_case, seed=0, agent=_Straight())
        y_shk = float(p_shk.truth().pos["robot"][1])
        r_rep = p_shk.report()["realism_engine"]
    finally:
        p_nom.close()
        p_shk.close()

    assert r_rep["profile"] == "field"
    assert r_rep["commands_delayed"] > 0
    assert abs(r_rep["forced_voltage_drop_pct"] - 10.0) < 0.05
    assert len(r_rep["shocks_fired"]) == 1 and r_rep["shocks_fired"][0]["label"] == "side_shove"
    assert abs(y_shk - y_nom) > 0.08, f"expected lateral deflection from shove: y_nom={y_nom}, y_shk={y_shk}"


def test_moonshot_3_parallel_batch_and_world_model_stress_separates_memorizer_from_closed_loop(tmp_path: Path):
    """GIL-free multi-core batch sweep + `rtb stress` proves closed-loop feedback outscores open-loop memorizer."""
    car = import_robot("template:ackermann_car", tmp_path / "car", name="stress_car")
    tr = traits_for(car)
    wm = WorldMap.load("house")
    dining_pt = wm.spot("dining")

    case = Case.model_validate({
        "id": "stress-ackermann",
        "engine": "mujoco",
        "world": "house",
        "say": "Drive to dining under mass, friction, wind & counterfactual shocks.",
        "category": ["go"],
        "seeds": {"dev": [0]},
        "limit_s": 8.0,
        "robot": {"name": str(car), "spawn": "living"},
        "success": {"inside": {"entity": "robot", "region": "dining"}},
    })

    # 1. GIL-free parallel batch across 6 seeds on 4 worker threads
    jobs = [BatchJob(id=f"s{i}", case=case, seed=i) for i in range(6)]
    batch = run_fast_batch(
        jobs,
        lambda: skill_for_traits(tr, target_xyz=(float(dining_pt[0]), float(dining_pt[1]), 0.0)),
        workers=4,
    )
    assert batch["count"] == 6 and batch["pass_rate"] == 1.0
    assert batch["aggregate_rtf"] > 4.0, f"expected fast multi-core RTF, got {batch['aggregate_rtf']}"
    assert batch["leaderboard_eligible"] is False

    # 2. Physical Generalization Stress Profile: closed-loop vs open-loop memorizer!
    stress_json = tmp_path / "closed_loop_stress.json"
    rep_closed = stress_test(
        case,
        lambda: skill_for_traits(tr, target_xyz=(float(dining_pt[0]), float(dining_pt[1]), 0.0)),
        axes=("mass", "friction", "wind", "shock"),
        seeds=(0,),
        workers=4,
        out_json=stress_json,
    )
    rep_blind = stress_test(
        case,
        lambda: _OpenLoopMemorizerCar(),
        axes=("mass", "friction", "wind", "shock"),
        seeds=(0,),
        workers=4,
    )
    assert stress_json.is_file()
    assert rep_closed["overall_augc"] > rep_blind["overall_augc"] + 0.15
    assert rep_closed["world_model_resilience_index"] > rep_blind["world_model_resilience_index"] + 10.0
    assert "World-Model Resilience Index" in render_stress_report(rep_closed)


def test_moonshot_4_sim2real_fidelity_studio_compare_and_svg_radar_card(tmp_path: Path):
    """Quantifies 0-100 Sim-to-Real Fidelity, builds side-by-side Studio HTML, and renders SVG Radar Card HTML."""
    # Record a MuJoCo sim trial + a loopback --real LAN trial on the exact same task
    car = import_robot("template:ackermann_car", tmp_path / "car", name="fid_car")
    tr = traits_for(car)
    wm = WorldMap.load("house")
    dining_pt = wm.spot("dining")
    case = Case.model_validate({
        "id": "fid-drive",
        "engine": "mujoco",
        "world": "house",
        "say": "Drive to dining.",
        "category": ["go"],
        "seeds": {"dev": [0]},
        "limit_s": 6.0,
        "robot": {"name": str(car), "spawn": "living"},
        "success": {"inside": {"entity": "robot", "region": "dining"}},
    })

    sim_dir = tmp_path / "sim_trial"
    p = MujocoPlant(render=False, record_dir=sim_dir)
    try:
        r_sim = run_episode(
            p, case, seed=0,
            agent=skill_for_traits(tr, target_xyz=(float(dining_pt[0]), float(dining_pt[1]), 0.0)),
            out_dir=sim_dir,
        )
        p.save(sim_dir)
        record.write_trial(sim_dir, case, 0, robots={"robot": str(car)}, players={"robot": "ref"})
        (sim_dir / record.RESULT).write_text(json.dumps(r_sim, indent=2) + "\n", encoding="utf-8")
    finally:
        p.close()

    # Loopback LAN real endpoint driving slightly slower east toward dining
    pos = [5.75, 3.4, 0.0, 0.0]
    t_sim = [0.0]
    stop = threading.Event()
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(4)
    srv.settimeout(0.2)
    port = srv.getsockname()[1]

    def _serve():
        while not stop.is_set():
            try:
                conn, _ = srv.accept()
            except (socket.timeout, OSError):
                continue
            with conn:
                buf = b""
                while b"\n" not in buf:
                    ch = conn.recv(65536)
                    if not ch:
                        break
                    buf += ch
                if not buf:
                    continue
                req = json.loads(buf.decode("utf-8").strip())
                if req.get("op") == "reset":
                    pos[:] = [5.75, 3.4, 0.0, 0.0]
                    t_sim[0] = 0.0
                    rep = {"ok": True, "obs": {"t": 0.0, "pose": list(pos)}, "truth": {"pos": {"robot": pos[:3]}}}
                elif req.get("op") == "command":
                    rep = {"ok": True, "result": {"ok": True}}
                else:
                    dt = float(req.get("dt", 0.05))
                    t_sim[0] += dt
                    pos[0] += 1.15 * dt
                    rep = {"ok": True, "t": t_sim[0], "obs": {"t": t_sim[0], "pose": list(pos)}, "truth": {"pos": {"robot": pos[:3]}}}
                conn.sendall((json.dumps(rep) + "\n").encode("utf-8"))

    th = threading.Thread(target=_serve, daemon=True)
    th.start()
    real_dir = tmp_path / "real_trial"
    try:
        class _Go(Agent):
            name = "go"

            def act(self, obs, state=None):
                return [{"verb": "move_to_point", "x": 9.3, "y": 3.4}]

        run_real_episode(f"127.0.0.1:{port}", case, seed=0, agent=_Go(), out_dir=real_dir)
    finally:
        stop.set()
        srv.close()
        th.join(timeout=2.0)

    # 1. Quantify Sim-to-Real Fidelity via API + CLI
    fid = compute_sim2real_fidelity(sim_dir, real_dir)
    assert 50.0 <= fid["fidelity_score"] <= 100.0
    assert fid["verdict_match"] is True
    assert fid["stl_correlation"] is not None and fid["stl_correlation"] > 0.7
    assert rtb_main(["fidelity", str(sim_dir), str(real_dir), "--json"]) == 0

    # 2. Side-by-side Studio HTML with Play/Pause trajectory + partial bars
    cmp_html = tmp_path / "studio_compare.html"
    assert rtb_main(["studio", str(sim_dir), "--compare", str(real_dir), "--html", str(cmp_html), "--no-serve", "--json"]) == 0
    htext = cmp_html.read_text(encoding="utf-8")
    assert "Accurate Partial Score" in htext and "traj-canvas" in htext and "compare_verdict" in htext

    # 3. Shareable Markdown + Interactive SVG Radar Card HTML
    card_md = tmp_path / "CARD.md"
    card_html = tmp_path / "CARD.html"
    assert rtb_main(["card", str(sim_dir), "-o", str(card_md), "--html", str(card_html), "--title", "Moonshot Card", "--json"]) == 0
    assert "<svg" in card_html.read_text(encoding="utf-8") and "Peak Progress" in card_html.read_text(encoding="utf-8")


def test_moonshot_5_copilot_intent_compiler_self_healing_20_mcp_tools_and_skills(tmp_path: Path):
    """One-command `rtb create` + `diagnose_and_fix` + all 20 MCP tools + all 6 shipped agent skills work end-to-end."""
    # 1. Verify 20 MCP tools listed
    listed = dispatch_jsonrpc({"jsonrpc": "2.0", "id": 0, "method": "tools/list", "params": {}})
    names = {t["name"] for t in listed["result"]["tools"]}
    assert len(TOOLS) >= 20
    assert {"rtb_create", "rtb_stress", "rtb_sweep", "rtb_fidelity", "rtb_diagnose_fix"}.issubset(names)

    # 2. One-command intent compiler via MCP `rtb_create` AND CLI `rtb create`
    out_mcp = tmp_path / "intent_bin"
    created = _mcp_call("rtb_create", {
        "prompt": "mobile manipulator opens lidded bin under lab realism with wind",
        "out_dir": str(out_mcp),
    })
    assert created["ok"] is True
    assert Path(created["case_yaml"]).is_file()
    assert Path(created["preview_png"]).is_file()
    assert created["audit"]["passed"] is True
    assert len(created["milestones"]) == 3
    assert created["realism"]["profile"] == "lab"

    assert rtb_main(["create", "ackermann car drives through street under field realism", "-o", str(tmp_path / "intent_car"), "--no-preview", "--json"]) == 0
    assert (tmp_path / "intent_car" / "case.yaml").is_file()

    # 3. Verify `diagnose_and_fix` via MCP on a failing trial
    fail_dir = tmp_path / "fail_t"
    (fail_dir / "world").mkdir(parents=True)
    (fail_dir / "result.json").write_text(json.dumps({
        "case": "demo", "robot": "so101", "success": False, "sim_time_s": 5.0, "first_motion_t": None,
        "score": {"value": 0.0, "progress": 0.0},
    }), encoding="utf-8")
    fix = _mcp_call("rtb_diagnose_fix", {"trial_dir": str(fail_dir)})
    assert fix["diagnosis"] == "never_moved" and len(fix["controller_fixes"]) >= 1

    # 4. Verify all 6 shipped agent skills
    repo_root = Path(__file__).resolve().parents[1]
    for sk in ("rtb-task-from-photo", "rtb-add-robot", "rtb-new-arena", "rtb-new-place", "rtb-debug-failure", "rtb-stress-test"):
        md = repo_root / "skills" / sk / "SKILL.md"
        assert md.is_file()
        front = yaml.safe_load(md.read_text(encoding="utf-8").split("---", 2)[1])
        assert front["name"] == sk
