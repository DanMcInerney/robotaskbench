"""Thin zero-dependency JSON-RPC 2.0 MCP server over stdio (`rtb mcp`).

Exposes RTB's authoring, validation, preview, proof, export, autopsy, and diff capabilities to any MCP-compatible
coding agent (Claude Code, Codex, Cursor, Antigravity):
- `rtb_discover`: query worlds, robots, or JSON Schemas
- `rtb_new`: scaffold a task, bench, or package YAML (+ optional AuthorReference stub)
- `rtb_check`: validate a bench, case, chain, or package -> structured JSON
- `rtb_see`: render a Blender-free PNG preview (returns base64 PNG image content + metadata)
- `rtb_prove`: run fast-clock soundness gates -> ProofRecord + `proof.json`
- `rtb_export`: bundle a bench into a portable `.rtb` archive (and optional `bench.lock`)
- `rtb_autopsy`: root-cause diagnose a trial folder
- `rtb_diff`: compare two runs with bootstrap 95% CIs and regression links
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Any, BinaryIO

import yaml

from ..core.provenance import current_tree

PROTOCOL_VERSION = "2024-11-05"

TOOLS: list[dict[str, Any]] = [
    {
        "name": "rtb_discover",
        "description": "Discover RTB worlds (starts, places, things, stations), robots capability matrix, PBR material presets, cached 3D PBR models, lighting presets, or JSON Schema.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "what": {"type": "string", "enum": ["worlds", "robots", "schema", "materials", "models", "lighting"], "default": "worlds"},
                "world": {"type": "string", "description": "Optional world filter (e.g. 'house')"},
                "robot": {"type": "string", "description": "Optional robot filter (e.g. 'so101', 'lekiwi')"},
                "kind": {"type": "string", "description": "Schema kind when what='schema' (omit to list all kinds)"},
            },
            "required": ["what"],
        },
    },
    {
        "name": "rtb_new",
        "description": "Scaffold a valid RTB task, bench, or package YAML file (and optional ~10-line AuthorReference).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "kind": {"type": "string", "enum": ["task", "bench", "package"]},
                "id": {"type": "string"},
                "out_dir": {"type": "string", "description": "Directory to write scaffolded files"},
                "world": {"type": "string", "default": "house"},
                "robot": {"type": "string", "default": "lekiwi"},
                "chain": {"type": "string", "description": "Optional 1-line chain text for bench scaffolding"},
            },
            "required": ["kind", "id", "out_dir"],
        },
    },
    {
        "name": "rtb_check",
        "description": "Validate a bench file, case YAML, 1-line chain, or package directory and return structured JSON.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "target": {"type": "string", "description": "Path to bench/case/package/bundle, or 1-line chain string"},
            },
            "required": ["target"],
        },
    },
    {
        "name": "rtb_see",
        "description": "Render a headless Blender-free Filament PBR PNG preview of any world, case, or chain (supports overhead, camera, iso, front, side, and 2x2 contact `sheet`), with optional mobile-robot `pose` teleport and live `eval_checks` predicate probing.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "source": {"type": "string", "description": "World name, case YAML path, task id, or chain string"},
                "out_png": {"type": "string", "description": "Optional output PNG path"},
                "seed": {"type": "integer", "default": 0},
                "robot": {"type": "string"},
                "view": {"type": "string", "enum": ["overhead", "camera", "iso", "front", "side", "sheet"], "default": "overhead"},
                "width": {"type": "integer", "default": 640},
                "height": {"type": "integer", "default": 480},
                "azimuth": {"type": "number"},
                "elevation": {"type": "number"},
                "distance": {"type": "number"},
                "lookat": {"type": "array", "items": {"type": "number"}, "description": "Optional `[x, y, z]` camera focus"},
                "pose": {"type": "array", "items": {"type": "number"}, "description": "Optional `[x, y, yaw_deg]` or `[x, y, z, yaw_deg]` to teleport mobile/aerial robot before rendering"},
                "entity": {"type": "string", "description": "Optional robot entity name in multi-robot scenes"},
                "camera": {"type": "string", "description": "Optional onboard camera name on multi-camera robots"},
                "eval_checks": {"type": "boolean", "default": False, "description": "Evaluate live Referee leaves & in_view rays at rendered state"},
            },
            "required": ["source"],
        },
    },
    {
        "name": "rtb_prove",
        "description": "Run fast-clock soundness gates (schema, auditor, settling, non-trivial start, inaction, random, cheaters, optional reference) and emit proof.json.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "source": {"type": "string", "description": "Case YAML path, task id, or chain string"},
                "robot": {"type": "string"},
                "seeds": {"type": "array", "items": {"type": "integer"}},
                "proven_by": {"type": "string", "enum": ["soundness", "reference", "demonstration", "solver"], "default": "reference"},
                "soundness_only": {"type": "boolean", "default": False, "description": "Skip reference_passes for newly authored tasks without a custom reference controller"},
                "out_path": {"type": "string", "description": "Optional path to write proof.json"},
            },
            "required": ["source"],
        },
    },
    {
        "name": "rtb_export",
        "description": "Export a bench YAML and external dependencies into a portable .rtb archive (plus optional bench.lock).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "bench": {"type": "string", "description": "Path to bench.yaml"},
                "out_rtb": {"type": "string", "description": "Output .rtb file path"},
                "offline": {"type": "boolean", "default": False},
                "freeze": {"type": "boolean", "default": False},
            },
            "required": ["bench", "out_rtb"],
        },
    },
    {
        "name": "rtb_autopsy",
        "description": "Run root-cause failure autopsy on a trial folder (verdict, STL margins, safety, stderr tail, hints).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "trial_dir": {"type": "string", "description": "Path to trial folder"},
            },
            "required": ["trial_dir"],
        },
    },
    {
        "name": "rtb_diff",
        "description": "Compare two rtb run folders side by side with bootstrap 95% CIs, metric deltas, and regression autopsy commands.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "run_a": {"type": "string"},
                "run_b": {"type": "string"},
            },
            "required": ["run_a", "run_b"],
        },
    },
    {
        "name": "rtb_robot_import",
        "description": "Import a URDF, MJCF, or built-in template (template:ackermann_car|quadrotor|vtol|arm6dof|mobile_manipulator|boat) into a portable RTB robot package.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "source": {"type": "string"},
                "out_dir": {"type": "string"},
                "name": {"type": "string"},
                "bridge": {"type": "string", "default": "direct"},
            },
            "required": ["source", "out_dir"],
        },
    },
    {
        "name": "rtb_robot_doctor",
        "description": "Run Qualification Ladder Rungs 0..4 on a robot package or kit and emit proof.json with ladder_rung4 gate.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "robot": {"type": "string"},
                "max_rung": {"type": "integer", "default": 4},
                "out_proof": {"type": "string"},
            },
            "required": ["robot"],
        },
    },
    {
        "name": "rtb_scene_from_desk",
        "description": "Build a fitted tabletop sorting Place world + Case YAML directly from a desk photo PNG/JPG or layout spec (zero Blender).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "source": {"type": "string"},
                "out_dir": {"type": "string"},
                "name": {"type": "string", "default": "desk_sort"},
                "robot": {"type": "string", "default": "so101"},
            },
            "required": ["source", "out_dir"],
        },
    },
    {
        "name": "rtb_scene_from_osm",
        "description": "Build a drivable street Place world YAML from an OpenStreetMap Overpass JSON file.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "source": {"type": "string"},
                "out_yaml": {"type": "string"},
                "name": {"type": "string", "default": "osm_street"},
            },
            "required": ["source", "out_yaml"],
        },
    },
    {
        "name": "rtb_tournament",
        "description": "Run a rotated N-solver arena tournament with Plackett-Luce OpenSkill standings and cross-play matrix.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "case_or_bench": {"type": "string"},
                "solvers": {"type": "array", "items": {"type": "string"}},
                "seeds": {"type": "array", "items": {"type": "integer"}},
                "out_dir": {"type": "string"},
            },
            "required": ["case_or_bench", "solvers"],
        },
    },
    {
        "name": "rtb_fork",
        "description": "Time-travel replay a recorded trial from an exact mjState checkpoint (`trial_dir` at `at_s`) with a new/repaired solver.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "trial_dir": {"type": "string"},
                "at_s": {"type": "number"},
                "solver": {"type": "string", "default": "reference"},
                "out_dir": {"type": "string"},
            },
            "required": ["trial_dir", "at_s"],
        },
    },
    {
        "name": "rtb_card",
        "description": "Generate a shareable markdown benchmark card (and optional interactive SVG radar HTML card) from a run, tournament, trial, or bench file.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "source": {"type": "string"},
                "out_md": {"type": "string"},
                "out_html": {"type": "string"},
                "stress_json": {"type": "string"},
                "title": {"type": "string"},
            },
            "required": ["source", "out_md"],
        },
    },
    {
        "name": "rtb_create",
        "description": "Compile a plain-English task description into an audited Place + Case + weighted milestones + headless preview PNG.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string"},
                "out_dir": {"type": "string"},
                "name": {"type": "string"},
                "robot": {"type": "string"},
                "realism": {"type": "string", "enum": ["ideal", "lab", "field", "harsh"]},
                "render_preview": {"type": "boolean", "default": True},
            },
            "required": ["prompt", "out_dir"],
        },
    },
    {
        "name": "rtb_stress",
        "description": "Run a parallel multi-axis physical stress profile (mass, friction, wind, shocks) -> AUGC & World-Model Resilience Index.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "case": {"type": "string"},
                "robot": {"type": "string"},
                "solver": {"type": "string", "default": "auto"},
                "axes": {"type": "array", "items": {"type": "string"}},
                "seeds": {"type": "array", "items": {"type": "integer"}},
                "baseline": {"type": "string", "enum": ["ideal", "case"], "default": "ideal"},
                "workers": {"type": "integer"},
                "out_json": {"type": "string"},
            },
            "required": ["case"],
        },
    },
    {
        "name": "rtb_sweep",
        "description": "Run a GIL-free multi-core parallel batch sweep across seeds and return aggregate RTF throughput + accurate partial scores.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "case": {"type": "string"},
                "robot": {"type": "string"},
                "solver": {"type": "string", "default": "auto"},
                "seeds": {"type": "array", "items": {"type": "integer"}},
                "workers": {"type": "integer"},
            },
            "required": ["case"],
        },
    },
    {
        "name": "rtb_fidelity",
        "description": "Compute 0-100 Sim-to-Real Fidelity Score (trajectory RMSE/DTW, STL correlation, calibration hints) between a sim trial and a --real hardware trial.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "sim_trial": {"type": "string"},
                "real_trial": {"type": "string"},
            },
            "required": ["sim_trial", "real_trial"],
        },
    },
    {
        "name": "rtb_diagnose_fix",
        "description": "Analyze a failing trial folder and return machine-actionable self-healing repair recipes, fork timestamp, and YAML patches.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "trial_dir": {"type": "string"},
            },
            "required": ["trial_dir"],
        },
    },
    {
        "name": "rtb_export_dataset",
        "description": "Export one or more RTB trial or run directories into a HuggingFace / LeRobot v2.1 training dataset.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "sources": {"type": "array", "items": {"type": "string"}},
                "out_dir": {"type": "string"},
                "repo_id": {"type": "string", "default": "local/rtb-dataset"},
                "success_only": {"type": "boolean", "default": False},
            },
            "required": ["sources", "out_dir"],
        },
    },
    {
        "name": "rtb_worldmodel_eval",
        "description": "Evaluate a physical world model / JEPA predictor against ground-truth MuJoCo rollouts under nominal and counterfactual interventions (mass, friction, wind, shock), optionally including visual RGB PSNR & visual counterfactual sensitivity.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "case": {"type": "string"},
                "robot": {"type": "string"},
                "predictor": {"type": "string", "default": "constant_velocity"},
                "interventions": {"type": "array", "items": {"type": "string"}},
                "horizon_s": {"type": "number", "default": 3.5},
                "seed": {"type": "integer", "default": 0},
                "visual": {"type": "boolean", "default": False},
                "camera_view": {"type": "string", "default": "third_person"},
            },
            "required": ["case"],
        },
    },
    {
        "name": "rtb_suite_info",
        "description": "List available official RTB benchmark suites or inspect a named suite's tasks, robots, worlds, difficulty tiers, milestones, and SHA-256 fingerprint (e.g. 'standard', 'standard-mini').",
        "inputSchema": {
            "type": "object",
            "properties": {
                "suite": {"type": "string", "description": "Suite name (e.g. 'standard'). Omit to list all suites."},
            },
        },
    },
    {
        "name": "rtb_suite_audit",
        "description": "Audit a named RTB benchmark suite (e.g. 'standard-mini') for MuJoCo compilation, zero-NaN stability, strict DoNothing ungameability (inaction_score==0.0), milestone structure, and GPU RGB camera visibility.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "suite": {"type": "string", "default": "standard-mini"},
                "check_cameras": {"type": "boolean", "default": True},
            },
        },
    },
    {
        "name": "rtb_media_inspect",
        "description": "Inspect one or more uploaded photos, a directory of photos, or a video: returns dimensions, dominant RGB palette, PBR material hints, and a labeled storyboard.png contact sheet for videos or multi-photo batches.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to an image, video, or directory of media"},
                "paths": {"type": "array", "items": {"type": "string"}, "description": "Optional list of multiple photo/video paths to inspect as one labeled contact sheet"},
                "out_dir": {"type": "string", "description": "Optional directory to write extracted keyframes and storyboard.png"},
                "max_frames": {"type": "integer", "default": 6},
            },
        },
    },
    {
        "name": "rtb_robot_match",
        "description": "Match a free-text or visual robot description (e.g. 'b601 dm arm', '4-wheel delivery rover', 'quadruped') against RTB's built-in kits, Rung-4 suite robots, procedural templates, and MuJoCo Menagerie.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "limit": {"type": "integer", "default": 5},
            },
            "required": ["query"],
        },
    },
    {
        "name": "rtb_robot_workspace",
        "description": "Query exact tabletop IK reachability and workspace bounds for a robot mounted at `(x,y,z)` facing `yaw_deg`, optionally checking candidate world `[x,y,z]` object/goal points.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "robot": {"type": "string"},
                "mount": {"type": "array", "items": {"type": "number"}, "default": [0.0, 0.0, 0.76]},
                "yaw_deg": {"type": "number", "default": 0.0},
                "points": {"type": "object", "description": "Optional mapping of `{label: [x, y, z]}` world coordinates to verify reachability"},
            },
            "required": ["robot"],
        },
    },
    {
        "name": "rtb_task_register",
        "description": "Validate, soundness-prove, render a 2x2 preview sheet, and register a newly authored RTB task bundle into `cases/custom/<id>/` (and optionally a suite YAML) so `rtb tasks`, `rtb see`, `rtb prove`, and `rtb run` discover it by id.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "case_path": {"type": "string"},
                "task_id": {"type": "string"},
                "dest_root": {"type": "string"},
                "suite": {"type": "string"},
                "verify": {"type": "boolean", "default": True},
                "render_sheet": {"type": "boolean", "default": True},
            },
            "required": ["case_path"],
        },
    },
    {
        "name": "rtb_video",
        "description": "Render a Filament PBR H.264 MP4 video (with synced live robot-camera PiP, live check HUD, adaptive speed, and optional 2x3 storyboard PNG) from any RTB trial folder.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "trial_dir": {"type": "string"},
                "out_mp4": {"type": "string"},
                "view": {"type": "string", "default": "iso", "enum": ["iso", "overhead", "front", "side"]},
                "width": {"type": "integer", "default": 1280},
                "height": {"type": "integer", "default": 720},
                "fps": {"type": "integer", "default": 24},
                "speed": {"type": "number", "default": 0.0},
                "azimuth": {"type": "number"},
                "elevation": {"type": "number"},
                "distance": {"type": "number"},
                "lookat": {"type": "array", "items": {"type": "number"}, "description": "Optional `[x, y, z]` camera focus"},
                "title": {"type": "string"},
                "solver_label": {"type": "string"},
                "storyboard_png": {"type": "string"},
            },
            "required": ["trial_dir", "out_mp4"],
        },
    },
    {
        "name": "rtb_assets_search",
        "description": "Search RTB's 110+ cached CC0 Poly Haven 3D PBR glTF models (furniture, lighting, decor, kitchen, office, industrial, outdoor), 53+ PBR materials, HDRIs, and lighting presets for building production-quality Place worlds & Case objects.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Keyword or domain query (e.g. 'dining chair', 'kitchen', 'warehouse', 'lamp', 'plant')"},
                "kind": {"type": "string", "enum": ["all", "models", "materials", "hdris", "lighting"], "default": "all"},
                "limit": {"type": "integer", "default": 20},
                "online": {"type": "boolean", "default": False, "description": "If true, also search Poly Haven's online CC0 API"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "rtb_scene_audit",
        "description": "Run fast static, wire, sensor (camera + 360 LiDAR), 2D navigation/doorway clearance, `in_view` sight-line occlusion, multi-room wall overlap, and arm IK reachability audits on any authored Case YAML before running Docker trials.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "source": {"type": "string", "description": "Case YAML path, task id, or chain string"},
                "seed": {"type": "integer", "default": 0},
                "robot": {"type": "string"},
                "check_camera": {"type": "boolean", "default": True},
            },
            "required": ["source"],
        },
    },
]


def _text_content(payload: Any) -> list[dict[str, Any]]:
    return [{"type": "text", "text": json.dumps(payload, indent=2)}]


def _call_tool(name: str, args: dict[str, Any]) -> tuple[list[dict[str, Any]], bool]:
    try:
        if name == "rtb_discover":
            what = args.get("what", "worlds")
            if what == "worlds":
                from ..core.catalog import worlds

                found = worlds([args["world"]] if args.get("world") else None)
                return _text_content([w.said() for w in found]), False
            if what == "robots":
                from ..core.abilities import table

                ws = [args["world"]] if args.get("world") else None
                rs = [args["robot"]] if args.get("robot") else None
                t = table(ws, rs, True)
                out = {w: {r: {b: {"verdict": x.verdict, "why": x.why} for b, x in row.items()}
                           for r, row in rows.items()} for w, rows in t.items()}
                return _text_content(out), False
            if what == "schema":
                from ..core.schemas import kinds, schema_of

                if args.get("kind"):
                    return _text_content(schema_of(args["kind"])), False
                return _text_content({"kinds": list(kinds())}), False
            if what == "materials":
                from ..places.pbr_materials import list_material_presets

                return _text_content(list_material_presets()), False
            if what == "models":
                from ..places.assets import list_local_models

                return _text_content([{k: v for k, v in m.items() if k != "gltf_path"} for m in list_local_models()]), False
            if what == "lighting":
                from ..places.assets import list_local_hdris
                from ..places.pbr_materials import LIGHTING_PRESETS

                return _text_content({
                    "lighting_presets": {k: {"outdoor": v["outdoor"], "description": v["description"]} for k, v in LIGHTING_PRESETS.items()},
                    "hdris": [{k: v for k, v in h.items() if k != "path"} for h in list_local_hdris()],
                }), False
            return _text_content({"ok": False, "error": f"unknown discover target {what!r}"}), True

        if name == "rtb_new":
            kind = args["kind"]
            item_id = args["id"]
            out_dir = Path(args["out_dir"])
            out_dir.mkdir(parents=True, exist_ok=True)
            world = args.get("world", "house")
            robot = args.get("robot", "lekiwi")
            created: list[str] = []
            if kind == "bench":
                chain = args.get("chain") or "house@hall/0: go:kitchen, dock"
                bpath = out_dir / f"{item_id}.yaml"
                bpath.write_text(yaml.safe_dump({
                    "name": item_id,
                    "robots": [robot],
                    "trials": [{"case": chain, "seeds": [0]}],
                }, sort_keys=False), encoding="utf-8")
                created.append(str(bpath))
            elif kind == "task":
                spawn_spot, goal_region = "hall", "kitchen"
                try:
                    wmap = WorldMap.load(world)
                    spots = list(wmap.spots)
                    regs = list(wmap.regions)
                    if spots:
                        spawn_spot = spots[0]
                    if regs:
                        goal_region = next((r for r in regs if r != spawn_spot), regs[0])
                except Exception:
                    pass
                ref_path = out_dir / f"{item_id}_ref.py"
                ref_path.write_text(
                    "from rtb.author import AuthorReference, skills\n\n"
                    "class CustomReference(AuthorReference):\n"
                    "    def plan(self, scene):\n"
                    f"        yield skills.go({goal_region!r}, hold_s=1.5)\n",
                    encoding="utf-8",
                )
                cpath = out_dir / f"{item_id}.yaml"
                cpath.write_text(yaml.safe_dump({
                    "id": item_id,
                    "engine": "mujoco",
                    "world": world,
                    "robot": {"name": robot, "spawn": spawn_spot, "yaw": 0.0},
                    "say": f"Complete {item_id}.",
                    "category": ["go"],
                    "mission": {
                        "goal": {"stage": "goal", "check": {"inside": {"entity": "robot", "region": goal_region}}, "hold_s": 1},
                    },
                    "limit_s": 120,
                    "seeds": {"dev": [0, 1], "test": [2, 3]},
                    "reference": {"kind": "python", "module": f"./{ref_path.name}"},
                }, sort_keys=False), encoding="utf-8")
                created.extend([str(cpath), str(ref_path)])
            else:  # package
                ppath = out_dir / "package.yaml"
                ppath.write_text(yaml.safe_dump({
                    "kind": "task",
                    "id": item_id,
                    "summary": f"RTB package {item_id}",
                }, sort_keys=False), encoding="utf-8")
                created.append(str(ppath))
            return _text_content({"ok": True, "created": created}), False

        if name == "rtb_check":
            target = str(args["target"])
            from ..core import compose
            from ..packages import validate_package

            p = Path(target)
            if p.is_dir():
                rep = validate_package(p)
                return _text_content(rep), not rep["ok"]
            if compose.is_chain(target):
                from ..core.case import load_case

                case = load_case(target)
                return _text_content({"ok": True, "kind": "chain", "id": case.id, "world": case.world,
                                      "category": case.category}), False
            # Try bench first, then case YAML
            try:
                from ..bench import bench as B

                loaded = B.load(target)
                planned = B.plan(loaded)
                return _text_content({"ok": True, "kind": "bench", "name": loaded.name, "hash": loaded.hash,
                                      "trials": len(planned), "na": sum(1 for t in planned if t.na)}), False
            except Exception as bench_err:
                try:
                    from ..core.case import load_case

                    case = load_case(target)
                    return _text_content({"ok": True, "kind": "case", "id": case.id, "world": case.world,
                                          "robot": case.kit, "category": case.category}), False
                except Exception:
                    return _text_content({"ok": False, "error": str(bench_err)}), True

        if name == "rtb_see":
            from ..author.see import see

            lookat = tuple(float(x) for x in args["lookat"]) if args.get("lookat") else None
            pose = tuple(float(x) for x in args["pose"]) if args.get("pose") else None
            explicit_out = args.get("out_png")
            tmp_ctx = None if explicit_out else tempfile.TemporaryDirectory(prefix="rtb-mcp-see-")
            try:
                out_png = explicit_out or str(Path(tmp_ctx.name) / "see.png")
                res = see(
                    args["source"],
                    out_png=out_png,
                    seed=int(args.get("seed", 0)),
                    robot=args.get("robot"),
                    view=str(args.get("view", "overhead")),
                    width=int(args.get("width", 640)),
                    height=int(args.get("height", 480)),
                    azimuth=args.get("azimuth"),
                    elevation=args.get("elevation"),
                    distance=args.get("distance"),
                    lookat=lookat,
                    pose=pose,
                    entity=args.get("entity"),
                    camera=args.get("camera"),
                    eval_checks=bool(args.get("eval_checks", False)),
                    include_base64=True,
                )
                b64 = res.pop("png_base64")
            finally:
                if tmp_ctx is not None:
                    tmp_ctx.cleanup()
            return [
                {"type": "text", "text": json.dumps(res, indent=2)},
                {"type": "image", "data": b64, "mimeType": "image/png"},
            ], False

        if name == "rtb_prove":
            from ..author.prove import prove

            rec = prove(
                args["source"],
                robot=args.get("robot"),
                seeds=args.get("seeds"),
                proven_by=args.get("proven_by", "reference"),
                out_path=args.get("out_path"),
                require_reference=not bool(args.get("soundness_only", False)),
            )
            return _text_content(rec.model_dump(mode="json")), not rec.passed

        if name == "rtb_export":
            from ..share.bundle import export_bundle
            from ..share.freeze import freeze_bench

            res = export_bundle(args["bench"], args["out_rtb"], offline=bool(args.get("offline", False)))
            if args.get("freeze"):
                res["lock"] = freeze_bench(args["bench"])
            return _text_content(res), False

        if name == "rtb_autopsy":
            from ..record.autopsy import autopsy

            return _text_content(autopsy(args["trial_dir"])), False

        if name == "rtb_diff":
            from ..bench.diff import diff_runs

            return _text_content(diff_runs(args["run_a"], args["run_b"])), False

        if name == "rtb_robot_import":
            from ..robots.importer import import_robot

            pkg = import_robot(
                args["source"],
                args["out_dir"],
                name=args.get("name"),
                bridge=args.get("bridge", "direct"),
            )
            return _text_content({"ok": True, "package_dir": str(pkg)}), False

        if name == "rtb_robot_doctor":
            from ..robots.ladder import qualify_robot

            rec = qualify_robot(
                args["robot"],
                max_rung=int(args.get("max_rung", 4)),
                out_proof=args.get("out_proof"),
            )
            return _text_content(rec.model_dump(mode="json")), not rec.passed

        if name == "rtb_scene_from_desk":
            from ..places.importers import import_desk_photo

            res = import_desk_photo(
                args["source"],
                args["out_dir"],
                name=args.get("name", "desk_sort"),
                robot=args.get("robot", "so101"),
            )
            return _text_content({
                **{key: res[key] for key in ("ok", "warnings", "mount", "layout", "fitted_items")},
                **{key: str(res[key]) for key in ("world_yaml", "case_yaml", "bench_yaml")},
                "robot": res["case_dict"]["robot"],
                "success": res["case_dict"].get("success"),
            }), not res["ok"]

        if name == "rtb_scene_from_osm":
            from ..places.importers import import_osm_street

            out_yaml, pl = import_osm_street(args["source"], args["out_yaml"], name=args.get("name", "osm_street"))
            return _text_content({
                "ok": True,
                "world_yaml": str(out_yaml),
                "roads": len(pl.roads),
                "buildings": len(pl.props),
            }), False

        if name == "rtb_tournament":
            from ..bench.tournament import _house_factory, run_tournament

            solvers_in = list(args["solvers"])
            factories = {}
            for s in solvers_in:
                label, spec = s.split("=", 1) if "=" in s else (s, s)
                level = spec.split(":", 1)[1] if ":" in spec else spec
                factories[label] = _house_factory(level)
            out_p = Path(args["out_dir"]) if args.get("out_dir") else None
            res = run_tournament(
                [args["case_or_bench"]],
                factories,
                seeds=list(args.get("seeds") or [0]),
                out_dir=out_p,
            )
            return _text_content(res), False

        if name == "rtb_fork":
            from ..record.fork import fork_trial

            res = fork_trial(
                args["trial_dir"],
                float(args["at_s"]),
                agent=args.get("solver", "reference"),
                out_dir=args.get("out_dir"),
            )
            return _text_content(res), False

        if name == "rtb_card":
            from ..record.card import generate_card

            res = generate_card(
                args["source"],
                args["out_md"],
                title=args.get("title"),
                out_html=args.get("out_html"),
                stress_json=args.get("stress_json"),
            )
            return _text_content(res), False

        if name == "rtb_create":
            from ..author.copilot import compile_intent

            res = compile_intent(
                args["prompt"],
                args["out_dir"],
                name=args.get("name"),
                robot=args.get("robot"),
                realism=args.get("realism"),
                render_preview=bool(args.get("render_preview", True)),
            )
            return _text_content(res), False

        if name == "rtb_stress":
            from ..bench.stress import stress_test

            res = stress_test(
                args["case"],
                robot=args.get("robot"),
                solver=str(args.get("solver", "auto")),
                axes=tuple(args.get("axes") or ("mass", "friction", "wind", "shock")),
                seeds=tuple(args.get("seeds") or (0,)),
                baseline=str(args.get("baseline", "ideal")),
                workers=args.get("workers"),
                out_json=args.get("out_json"),
            )
            return _text_content(res), False

        if name == "rtb_sweep":
            from ..core.case_arg import resolve_case
            from ..trial.fast_batch import BatchJob, make_agent_factory, run_fast_batch

            case = resolve_case(args["case"], robot=args.get("robot"))
            seeds = list(args.get("seeds") or [0, 1, 2, 3])
            jobs = [BatchJob(id=f"{case.id}:s{s}", case=case, seed=int(s)) for s in seeds]
            res = run_fast_batch(jobs, make_agent_factory(args.get("solver", "auto")), workers=args.get("workers"))
            return _text_content(res), False

        if name == "rtb_fidelity":
            from ..record.sim2real import compute_sim2real_fidelity

            return _text_content(compute_sim2real_fidelity(args["sim_trial"], args["real_trial"])), False

        if name == "rtb_diagnose_fix":
            from ..author.copilot import diagnose_and_fix

            return _text_content(diagnose_and_fix(args["trial_dir"])), False

        if name == "rtb_export_dataset":
            from ..integrations.lerobot import export_lerobot_dataset

            return _text_content(
                export_lerobot_dataset(
                    args["sources"],
                    args["out_dir"],
                    repo_id=str(args.get("repo_id", "local/rtb-dataset")),
                    success_only=bool(args.get("success_only", False)),
                )
            ), False

        if name == "rtb_worldmodel_eval":
            from ..bench.worldmodel import evaluate_world_model

            return _text_content(
                evaluate_world_model(
                    args["case"],
                    predictor=str(args.get("predictor", "constant_velocity")),
                    robot=args.get("robot"),
                    seed=int(args.get("seed", 0)),
                    horizon_s=float(args.get("horizon_s", 3.5)),
                    interventions=tuple(args.get("interventions") or ("mass", "friction", "shock")),
                    visual=bool(args.get("visual", False)),
                    camera_view=str(args.get("camera_view", "third_person")),
                )
            ), False

        if name == "rtb_suite_info":
            from ..bench.suites import list_suites, suite_info

            sname = args.get("suite")
            if not sname:
                return _text_content({"suites": list_suites()}), False
            return _text_content(suite_info(str(sname))), False

        if name == "rtb_suite_audit":
            from ..bench.suites import audit_suite

            return _text_content(
                audit_suite(
                    str(args.get("suite", "standard-mini")),
                    check_cameras=bool(args.get("check_cameras", True)),
                )
            ), False

        if name == "rtb_media_inspect":
            import base64 as _b64

            from ..author.multimodal import inspect_media

            src = args.get("paths") or args.get("path")
            if not src:
                return _text_content({"ok": False, "error": "rtb_media_inspect requires `path` or `paths`"}), True
            res = inspect_media(
                src,
                out_dir=args.get("out_dir"),
                max_frames=int(args.get("max_frames", 6)),
            )
            content: list[dict[str, Any]] = [{"type": "text", "text": json.dumps(res, indent=2)}]
            if res.get("storyboard_png") and Path(res["storyboard_png"]).is_file():
                b64 = _b64.b64encode(Path(res["storyboard_png"]).read_bytes()).decode("ascii")
                content.append({"type": "image", "data": b64, "mimeType": "image/png"})
            return content, False

        if name == "rtb_robot_match":
            from ..author.multimodal import match_robot

            return _text_content(match_robot(str(args["query"]), limit=int(args.get("limit", 5)))), False

        if name == "rtb_robot_workspace":
            from ..author.multimodal import probe_robot_workspace

            mount = tuple(float(x) for x in (args.get("mount") or [0.0, 0.0, 0.76]))
            res = probe_robot_workspace(
                str(args["robot"]),
                mount=mount,
                yaw_deg=float(args.get("yaw_deg", 0.0)),
                points=args.get("points"),
            )
            return _text_content(res), not res.get("all_reachable", True)

        if name == "rtb_task_register":
            from ..author.multimodal import register_task

            res = register_task(
                args["case_path"],
                dest_root=args.get("dest_root"),
                task_id=args.get("task_id"),
                suite=args.get("suite"),
                verify=bool(args.get("verify", True)),
                render_sheet=bool(args.get("render_sheet", True)),
            )
            return _text_content(res), not bool(res.get("ok"))

        if name == "rtb_video":
            from ..record.video import VideoOptions, render_trial_video

            opts = VideoOptions(
                width=int(args.get("width", 1280)),
                height=int(args.get("height", 720)),
                fps=int(args.get("fps", 24)),
                view=str(args.get("view", "iso")),
                speed=float(args.get("speed", 0.0)),
                azimuth=args.get("azimuth"),
                elevation=args.get("elevation"),
                distance=args.get("distance"),
                lookat=tuple(float(x) for x in args["lookat"]) if args.get("lookat") else None,
                title=args.get("title"),
                solver_label=args.get("solver_label"),
                storyboard=Path(args["storyboard_png"]) if args.get("storyboard_png") else None,
            )
            res = render_trial_video(args["trial_dir"], args["out_mp4"], opts)
            return _text_content(res), not bool(res.get("ok"))

        if name == "rtb_assets_search":
            from ..places.assets import search_local_assets, search_online_polyhaven

            res = search_local_assets(
                args.get("query", ""),
                kind=str(args.get("kind", "all")),
                limit=int(args.get("limit", 20)),
            )
            if args.get("online"):
                online_kind = "models" if args.get("kind", "all") == "all" else str(args["kind"])
                res["online"] = search_online_polyhaven(
                    args.get("query", ""),
                    kind=online_kind,
                    limit=int(args.get("limit", 20)),
                )
            return _text_content(res), False

        if name == "rtb_scene_audit":
            from ..author.audit_scene import audit_scene

            rep = audit_scene(
                args["source"],
                seed=int(args.get("seed", 0)),
                robot=args.get("robot"),
                check_camera=bool(args.get("check_camera", True)),
            )
            return _text_content(rep), not bool(rep.get("ok"))

        return _text_content({"ok": False, "error": f"unknown tool {name!r}"}), True
    except Exception as e:
        return _text_content({"ok": False, "error": str(e)}), True


def dispatch_jsonrpc(req: dict[str, Any]) -> dict[str, Any] | None:
    """Handle one JSON-RPC 2.0 MCP request; returns None for notifications (requests without `id`)."""
    method = req.get("method")
    req_id = req.get("id")
    params = req.get("params") or {}

    if method == "notifications/initialized":
        return None
    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}
    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "rtb-mcp", "version": current_tree() or "local"},
            },
        }
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}
    if method == "tools/call":
        tname = params.get("name")
        targs = params.get("arguments") or {}
        if not isinstance(tname, str):
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": "missing tool name"}}
        content, is_error = _call_tool(tname, targs)
        return {"jsonrpc": "2.0", "id": req_id, "result": {"content": content, "isError": is_error}}

    if req_id is None:
        return None
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"method not found: {method!r}"}}


def _read_exact(stream: BinaryIO, length: int) -> bytes:
    buf = bytearray()
    while len(buf) < length:
        chunk = stream.read(length - len(buf))
        if not chunk:
            break
        buf.extend(chunk)
    return bytes(buf)


def _read_message(stream: BinaryIO) -> tuple[dict[str, Any] | None, bool]:
    """Read one JSON-RPC message (supports both newline-delimited JSON and Content-Length framing)."""
    while True:
        line = stream.readline()
        if not line:
            return None, False
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.lower().startswith(b"content-length:"):
            length = int(stripped.split(b":", 1)[1].strip())
            if length < 0:
                raise ValueError(f"negative Content-Length: {length}")
            while True:
                hdr = stream.readline()
                if not hdr or hdr.strip() == b"":
                    break
            body = _read_exact(stream, length)
            if len(body) < length:
                return None, True
            return json.loads(body.decode("utf-8")), True
        return json.loads(stripped.decode("utf-8")), False


def _write_message(stream: BinaryIO, payload: dict[str, Any], *, framed: bool) -> None:
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    if framed:
        header = f"Content-Length: {len(raw)}\r\n\r\n".encode("ascii")
        stream.write(header + raw)
    else:
        stream.write(raw + b"\n")
    stream.flush()


def serve_stdio(stdin: BinaryIO | None = None, stdout: BinaryIO | None = None) -> int:
    """Run the MCP JSON-RPC loop over stdio until EOF."""
    inp = stdin or sys.stdin.buffer
    out = stdout or sys.stdout.buffer
    framed_last = False
    while True:
        try:
            msg, framed = _read_message(inp)
            framed_last = framed
        except (ValueError, UnicodeDecodeError) as exc:
            _write_message(
                out,
                {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"parse error: {exc}"}},
                framed=framed_last,
            )
            continue
        if msg is None:
            return 0
        resp = dispatch_jsonrpc(msg)
        if resp is not None:
            _write_message(out, resp, framed=framed)
