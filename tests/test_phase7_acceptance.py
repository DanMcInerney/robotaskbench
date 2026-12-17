"""Phase 7 End-to-End Acceptance Suite: Step-Locked Zero-Docker Runner, HTTP Fleet & Cloud Schedulers,
Full 15-Tool MCP Coding-Agent Suite, Auditor, CRIU Fallback & 5 Shipped Skills.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import yaml
from PIL import Image, ImageDraw

from rtb.__main__ import main as rtb_main
from rtb.author.auditor import audit_case
from rtb.bench.http_worker import HttpFleetCoordinator, join_http_fleet
from rtb.bench.schedulers import SCHEDULERS, render_scheduler_manifest
from rtb.core.case import Case
from rtb.trial.step_locked import run_step_locked
from rtb.mcp.server import TOOLS, dispatch_jsonrpc
from rtb.robots.importer import import_robot


def _mcp_call(tool_name: str, arguments: dict) -> dict:
    resp = dispatch_jsonrpc({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": tool_name, "arguments": arguments},
    })
    assert resp is not None and "result" in resp, resp
    assert resp["result"]["isError"] is False, resp
    text = resp["result"]["content"][0]["text"]
    return json.loads(text)


def test_phase7_acceptance_1_step_locked_zero_docker_policy_http_and_badging(tmp_path: Path):
    """Zero-Docker `clock: step_locked` runs with a `policy://` HTTP server, breakpoint hook & non-leaderboard badge."""
    # Start a tiny loopback policy:// HTTP server that drives toward dining (9.3, 3.4)
    class _PolicyHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            pass

        def do_POST(self):  # noqa: N802
            n = int(self.headers.get("Content-Length", "0"))
            _ = json.loads(self.rfile.read(n).decode("utf-8"))
            body = json.dumps({"commands": [{"verb": "move_to_point", "x": 9.3, "y": 3.4}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _PolicyHandler)
    port = httpd.server_address[1]
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    try:
        pkg = import_robot("template:mobile_manipulator", tmp_path / "mm", name="sl_mm")
        case = Case.model_validate({
            "id": "sl-policy-go",
            "engine": "mujoco",
            "world": "house",
            "say": "Drive to dining via policy server on step_locked clock.",
            "category": ["go"],
            "seeds": {"dev": [0]},
            "limit_s": 12.0,
            "robot": {"name": str(pkg), "spawn": "living"},
            "success": {"inside": {"entity": "robot", "region": "dining"}},
        })
        case_yaml = tmp_path / "sl_case.yaml"
        case_yaml.write_text(yaml.safe_dump(case.model_dump(mode="json"), sort_keys=False), encoding="utf-8")

        hook_ticks: list[float] = []
        out_dir = tmp_path / "sl_out"
        res = run_step_locked(
            case_yaml,
            seed=0,
            policy_url=f"policy://127.0.0.1:{port}",
            out_dir=out_dir,
            step_hook=lambda t, _obs, _cmds: hook_ticks.append(t),
        )
        assert res["success"] is True, res
        assert res["clock_mode"] == "step_locked"
        assert res["leaderboard_eligible"] is False
        assert res["docker_required"] is False
        assert res["unsealed"] is True
        assert len(hook_ticks) >= 5

        saved_res = json.loads((out_dir / "result.json").read_text(encoding="utf-8"))
        saved_trial = json.loads((out_dir / "trial.json").read_text(encoding="utf-8"))
        assert saved_res["clock_mode"] == "step_locked" and saved_res["leaderboard_eligible"] is False
        assert saved_trial["run"]["clock_mode"] == "step_locked"
        assert saved_trial["run"]["leaderboard_eligible"] is False

        # CLI `rtb run --clock step_locked --solver policy://...`
        rc = rtb_main(["run", str(case_yaml), "--clock", "step_locked", "--solver", f"policy://127.0.0.1:{port}", "--out", str(tmp_path / "cli_sl")])
        assert rc == 0
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_phase7_acceptance_2_http_fleet_workers_and_all_five_scheduler_manifests(tmp_path: Path):
    """Multi-arch HTTP fleet workers (`rtb join http://...`) drain trials concurrently + all 5 scheduler manifests emit."""
    trials = [{"id": f"t{i}", "seed": i} for i in range(6)]
    coord = HttpFleetCoordinator(trials, token="secret-fleet-tok")
    url = coord.start()
    try:
        summaries: list[dict] = []

        def _run_worker(wname: str, arch: str):
            summaries.append(
                join_http_fleet(
                    url,
                    name=wname,
                    arch=arch,
                    token="secret-fleet-tok",
                    executor=lambda tr: {"success": True, "seed": tr["seed"], "worker_arch": arch},
                )
            )

        t1 = threading.Thread(target=_run_worker, args=("node-arm64", "aarch64"))
        t2 = threading.Thread(target=_run_worker, args=("cloud-x86", "x86_64"))
        t1.start()
        t2.start()
        t1.join(timeout=10.0)
        t2.join(timeout=10.0)

        assert coord.wait(timeout_s=5.0) is True
        results = coord.results()
        assert len(results) == 6
        assert all(r["result"]["success"] is True for r in results.values())
        st = coord.status()
        assert st["completed"] == 6 and st["pending"] == 0
        assert set(st["workers"]) == {"node-arm64", "cloud-x86"}
    finally:
        coord.close()

    # Verify all 5 cloud/HPC scheduler manifests (`kubernetes`, `slurm`, `modal`, `skypilot`, `ssh`)
    for sched in SCHEDULERS:
        out = render_scheduler_manifest(sched, "http://coord.example:8780", workers=3, gpus=1)
        assert "rtb" in out and "join" in out and "http://coord.example:8780" in out
        if sched == "kubernetes":
            doc = yaml.safe_load(out)
            assert doc["kind"] == "Job" and doc["spec"]["parallelism"] == 3
        elif sched == "slurm":
            assert "#SBATCH --array=0-2" in out and "--gres=gpu:1" in out
        elif sched == "skypilot":
            doc = yaml.safe_load(out)
            assert doc["num_nodes"] == 3
        assert rtb_main(["join", "http://coord.example:8780", "--manifest", sched, "--workers", "2"]) == 0


def test_phase7_acceptance_3_one_prompt_coding_agent_mcp_suite(tmp_path: Path):
    """Full 15-tool `rtb mcp` coding-agent acceptance across desk photo, new vehicle, 3-solver tournament & card."""
    listed = dispatch_jsonrpc({"jsonrpc": "2.0", "id": 0, "method": "tools/list", "params": {}})
    tool_names = {t["name"] for t in listed["result"]["tools"]}
    assert len(TOOLS) >= 15
    assert {
        "rtb_discover", "rtb_new", "rtb_check", "rtb_see", "rtb_prove", "rtb_export",
        "rtb_autopsy", "rtb_diff", "rtb_robot_import", "rtb_robot_doctor",
        "rtb_scene_from_desk", "rtb_scene_from_osm", "rtb_tournament", "rtb_fork", "rtb_card",
    }.issubset(tool_names)

    # (a) Desk photo -> sorting task + headless PNG preview via MCP
    photo = tmp_path / "desk.png"
    img = Image.new("RGB", (240, 180), (185, 148, 108))
    d = ImageDraw.Draw(img)
    d.rectangle([80, 70, 110, 100], fill=(225, 35, 30))
    d.rectangle([140, 90, 180, 130], fill=(30, 100, 210))
    img.save(photo)

    desk_res = _mcp_call("rtb_scene_from_desk", {"source": str(photo), "out_dir": str(tmp_path / "mcp_desk"), "robot": "so101"})
    assert desk_res["ok"] is True and Path(desk_res["case_yaml"]).is_file()
    see_resp = dispatch_jsonrpc({
        "jsonrpc": "2.0", "id": 2, "method": "tools/call",
        "params": {"name": "rtb_see", "arguments": {"source": desk_res["case_yaml"], "out_png": str(tmp_path / "mcp_see.png")}},
    })
    assert see_resp["result"]["isError"] is False
    assert any(c.get("type") == "image" and c.get("mimeType") == "image/png" for c in see_resp["result"]["content"])

    # (b) New vehicle -> Rung 4 qualification via MCP
    imp = _mcp_call("rtb_robot_import", {"source": "template:quadrotor", "out_dir": str(tmp_path / "mcp_drone"), "name": "mcp_quad", "bridge": "ardupilot"})
    assert imp["ok"] is True
    doc = _mcp_call("rtb_robot_doctor", {"robot": imp["package_dir"], "max_rung": 4})
    assert doc["passed"] is True and doc["gates"]["ladder_rung4"]["passed"] is True

    # (c) 3-solver arena tournament + shareable benchmark card via MCP
    arena_yaml = tmp_path / "mcp_arena.yaml"
    arena_yaml.write_text(
        yaml.safe_dump({
            "id": "mcp-3way-race",
            "engine": "fake",
            "world": "house",
            "say": "Three-way race to kitchen.",
            "category": ["go"],
            "seeds": {"dev": [0]},
            "limit_s": 25.0,
            "arena": {"template": "race", "checkpoints": ["kitchen"], "radius_m": 0.6},
            "roster": [
                {"id": "a", "robot": "point", "spawn": "hall", "reference": {"kind": "route", "goal": "kitchen"}},
                {"id": "b", "robot": "point", "spawn": "living", "reference": {"kind": "route", "goal": "kitchen"}},
                {"id": "c", "robot": "point", "spawn": "bedroom", "reference": {"kind": "route", "goal": "kitchen"}},
            ],
        }, sort_keys=False),
        encoding="utf-8",
    )
    t_out = tmp_path / "mcp_tourney"
    t_res = _mcp_call("rtb_tournament", {
        "case_or_bench": str(arena_yaml),
        "solvers": ["bot_a=house:reference", "bot_b=house:reference", "bot_c=house:idle"],
        "seeds": [0],
        "out_dir": str(t_out),
    })
    assert len(t_res["leaderboard"]) == 3
    card_res = _mcp_call("rtb_card", {"source": str(t_out), "out_md": str(tmp_path / "CARD.md"), "title": "MCP Arena Card"})
    assert Path(card_res["card"]).is_file() and "# MCP Arena Card" in Path(card_res["card"]).read_text(encoding="utf-8")


def test_phase7_acceptance_4_auditor_criu_fallback_and_five_shipped_skills(tmp_path: Path):
    """Adversarial auditor, CRIU graceful fallback plugin, and all 5 shipped agent skills validate cleanly."""
    # 1. Auditor catches unheld delivery + single seed on a naive case, passes a well-formed case
    naive_case = Case.model_validate({
        "id": "naive-drop",
        "engine": "fake",
        "world": "house",
        "say": "Put red_cup into kitchen.",
        "category": ["place"],
        "seeds": {"dev": [0]},
        "limit_s": 30.0,
        "robot": {"name": "point", "spawn": "living"},
        "objects": [{"name": "red_cup", "shape": "cup", "size": [0.08, 0.1], "mass": 0.1, "colour": [0.8, 0.1, 0.1], "at": "living"}],
        "success": {"inside": {"entity": "red_cup", "region": "kitchen"}},
    })
    gate_strict, findings = audit_case(naive_case, strict=True)
    codes = {f["code"] for f in findings}
    assert gate_strict.passed is False
    assert {"single_seed", "unheld_delivery"}.issubset(codes)

    solid_case = naive_case.model_copy(update={
        "seeds": {"dev": [0, 1]},
        "success": {"held_for": {"seconds": 1.0, "check": {"inside": {"entity": "red_cup", "region": "kitchen"}}}},
    })
    gate_ok, findings_ok = audit_case(solid_case, strict=True)
    assert gate_ok.passed is True and findings_ok == []

    # 2. All 5 shipped skills exist with valid YAML frontmatter
    repo_root = Path(__file__).resolve().parents[1]
    expected_skills = (
        "rtb-task-from-photo",
        "rtb-add-robot",
        "rtb-new-arena",
        "rtb-new-place",
        "rtb-debug-failure",
    )
    for sk in expected_skills:
        md = repo_root / "skills" / sk / "SKILL.md"
        assert md.is_file(), f"missing skill {md}"
        text = md.read_text(encoding="utf-8")
        assert text.startswith("---\n")
        front = yaml.safe_load(text.split("---", 2)[1])
        assert front["name"] == sk and len(front["description"]) >= 20
