"""Agent & Human Copilot: One-Prompt Intent-to-Task Compiler (`rtb create`) & Self-Healing Fix Engine (Phase 8.4).

- `compile_intent(prompt, out_dir)`: turns a plain-English task description (e.g. "mobile manipulator opens
  lidded bin under lab realism with wind" or "ackermann car drives through street under field realism") into
  a complete, audited, ready-to-run RTB bundle (`world.yaml`, `case.yaml`, `bench.yaml`, optional robot package,
  weighted `milestones:` for accurate partial scoring, headless PNG preview, and exact next CLI commands).
- `diagnose_and_fix(trial_dir)`: synthesizes `autopsy`, `partial` breakdown, `physics` stalls, and `wire` logs
  into concrete machine-actionable repair recipes (`recommended_fork_t`, `yaml_patches`, `controller_fixes`,
  `next_commands`) so coding agents self-heal failing controllers or benchmarks in one turn.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import yaml

from ..author.auditor import audit_case
from ..author.see import see
from ..core.case import Case, load_case
from ..core.pairs import require_attempt
from ..places.placement import placement
from ..places import (
    LightSpec,
    PlaceDefinition,
    PolygonRoom,
    PropSpec,
    RoadSegment,
    SurfaceSpec,
    WallOpening,
    WindSpec,
    save_place_world,
)
from ..record.autopsy import autopsy
from ..robots.importer import import_robot


class _NoAliasDumper(yaml.SafeDumper):
    """YAML dumper that never emits `&id001`/`*id001` anchors so generated Case/Bench YAML stays clean & editable."""

    def ignore_aliases(self, data):
        return True


def _dump_yaml(data: Any) -> str:
    return yaml.dump(data, Dumper=_NoAliasDumper, sort_keys=False)


def _slugify(text: str, max_len: int = 32) -> str:
    words = [w for w in re.split(r"[^a-z0-9]+", text.lower()) if w]
    if not words:
        return "custom_task"
    out: list[str] = []
    total = 0
    for w in words:
        add = len(w) + (1 if out else 0)
        if out and total + add > max_len:
            break
        out.append(w)
        total += add
    return "_".join(out)[:max_len].strip("_") or "custom_task"


_COLOR_MAP: dict[str, list[float]] = {
    "red": [0.85, 0.18, 0.16],
    "blue": [0.18, 0.44, 0.82],
    "green": [0.18, 0.68, 0.30],
    "yellow": [0.90, 0.78, 0.15],
    "orange": [0.92, 0.48, 0.12],
    "white": [0.92, 0.92, 0.92],
}


def _extract_object_from_prompt(low: str) -> dict[str, Any]:
    """Extract a named color + object noun (e.g. 'red mug' -> red_mug cylinder) from a plain-English prompt."""
    color_name = next((c for c in _COLOR_MAP if re.search(rf"\b{c}\b", low)), "red")
    noun = next((n for n in ("mug", "cup", "tin", "can", "bottle", "block", "cube", "box", "toy", "parcel") if re.search(rf"\b{n}\b", low)), "block")
    shape = "cylinder" if noun in ("mug", "cup", "tin", "can", "bottle") else "box"
    size = [0.052, 0.075] if shape == "cylinder" else [0.044, 0.044, 0.044]
    return {
        "name": f"{color_name}_{noun}",
        "shape": shape,
        "size": size,
        "mass": 0.06,
        "colour": _COLOR_MAP[color_name],
    }


def _house_chain(text: str, out: Path) -> list[str]:
    """Parse whole clauses, leaving task semantics and validation to the chain composer."""
    from ..core.world import WORLDS_DIR

    clauses = re.split(r"\s*(?:,\s*(?:then\s+)?|\band then\b|\band\b|\bthen\b)\s*", text.strip(" ."))
    tasks = []
    held = None
    for clause in clauses:
        if move := re.fullmatch(r"(?:go|return|come back|go back) to (?:the )?([a-z ]+)", clause):
            tasks.append("go:" + move[1].removesuffix(" room").replace(" ", "_"))
        elif re.fullmatch(r"pick up (?:a |the )?red cup", clause):
            held = "red_cup"
            tasks.append("pickup:" + held)
        elif held and (put := re.fullmatch(r"(?:deliver|place) (?:it|the red cup) (?:to|in) (?:the )?([a-z ]+)", clause)):
            tasks.append(f"place:{held}>" + put[1].removesuffix(" room").replace(" ", "_"))
            held = None
        else:
            raise ValueError(f"Cannot translate chain assignment {clause!r}. Specify each leg with WORLD@SPOT: BLOCK, ...")
    # Give the project its own drop area on the clear dining floor. Keep the shipped map and proofs intact.
    world = yaml.safe_load((WORLDS_DIR / "house.yaml").read_text())
    if "place:red_cup>dining" in tasks:
        world["regions"]["dining_drop"] = {"min": [10.1, 3.95], "max": [10.7, 4.55]}
        world["vocabulary"]["places"]["dining"]["drop"] = {"region": "dining_drop", "via": "kitchen", "face": -90}
    if any(a == "go:kitchen" and b == "pickup:red_cup" for a, b in zip(tasks, tasks[1:])):
        cup = world["vocabulary"]["things"]["red_cup"]
        cup["at"] = {"kitchen_w": {"via": "kitchen", "face": 180}}
    (out / "world.yaml").write_text(_dump_yaml(world), encoding="utf-8")
    return tasks


def compile_intent(
    prompt: str,
    out_dir: str | Path,
    *,
    name: str | None = None,
    robot: str | None = None,
    realism: str | None = None,
    render_preview: bool = True,
) -> dict[str, Any]:
    """Compile a plain-English robotics task description into a complete, portable, audited RTB Place + Case + Bench."""
    import copy

    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    low = prompt.lower()
    task_id = _slugify(name or prompt)

    def _has_word(*words: str) -> bool:
        return any(re.search(rf"\b{re.escape(w)}\b", low) for w in words)

    # 1. Detect realism tier + mass-normalized shocks + wind from prompt or explicit override
    realism_dict: dict[str, Any] = {}
    if realism and realism in ("ideal", "lab", "field", "harsh"):
        if realism != "ideal":
            realism_dict["profile"] = realism
    else:
        for tier in ("harsh", "field", "lab"):
            if _has_word(tier):
                realism_dict["profile"] = tier
                break
    if _has_word("shove", "shock", "push_disturbance", "disturbance", "perturbation"):
        realism_dict["shocks"] = [{
            "t_s": 1.0,
            "entity": "robot",
            "accel_g": [0.0, 0.45, 0.0],
            "duration_s": 0.25,
            "label": "mid_episode_shove",
        }]
    wind = WindSpec(velocity_mps=(4.0, -1.5, 0.0)) if _has_word("wind", "windy") else None

    # 2. Detect robot family & build matching Place + Weighted Milestones + Success Check
    world_yaml: Path
    robot_ref: str
    robot_portable: str
    milestones: list[dict[str, Any]] = []
    objects_spec: list[dict[str, Any]] = []
    spawn_spot = "start"
    spawn_yaw = 0.0
    category = ["go"]

    has_articulated = _has_word("bin", "lid", "drawer", "cabinet", "articulated", "door")
    has_item = _has_word("mug", "cup", "tin", "can", "bottle", "block", "cube", "toy", "parcel")
    has_desk = _has_word("desk", "table", "counter", "bench")

    def _pick_robot(default_template: str, suffix: str, bridge: str) -> tuple[str, str]:
        if robot:
            return robot, robot
        pkg = import_robot(default_template, out / "robot_pkg", name=f"{task_id}_{suffix}", bridge=bridge)
        return str(pkg), "./robot_pkg"

    chain = dinner = None
    reference = None
    if re.match(r"(go|return|come back|pick up)\b", low) and not _has_word("tray", "desk", "bin"):
        chain = _house_chain(low, out)
        robot_ref = robot_portable = robot or ("lekiwi" if any("pickup:" in leg for leg in chain) else "turtlebot3")
        world_yaml = out / "world.yaml"
    elif _has_word("silverware", "cutlery", "fork", "spoon", "knife", "placemat"):
        from ..places.dinner import dinner_setting

        if not (_has_word("silverware", "cutlery") or all(_has_word(k) for k in ("fork", "knife", "spoon"))):
            raise ValueError("The dinner setting requires a fork, knife and spoon. Describe other arrangements in a layout.")
        if _has_word("right", "left", "between", "above", "below", "then", "first", "before", "after", "beside"):
            raise ValueError("Use a reviewed dinner layout for explicit positions or a chain for ordered assignments.")
        if not robot and _has_word("turtlebot3", "turtlebot", "lekiwi", "so101", "so-101"):
            raise ValueError("Provide --robot to select the requested robot for this dinner setting.")
        robot_ref = robot_portable = robot or "b601"
        dinner = dinner_setting(out, robot_ref)
        world_yaml = out / "world.yaml"
    elif re.search(r"\b(then|afterwards|first|before|after)\b", low):
        raise ValueError("Cannot represent all requested assignments. Specify a chain as WORLD@SPOT: BLOCK, ...")
    elif has_articulated:
        if _has_word("door", "close", "shut", "beside", "behind", "between", "left", "right", "underneath") or (
            has_item and (not _has_word("bin") or _has_word("drawer", "cabinet"))
        ):
            raise ValueError("Specify the fixture and destination explicitly in a layout. Only opening or bin sorting is supported.")
        if not has_item and not _has_word("open", "opens", "opening", "lift", "lifts", "lifting", "pull", "pulls", "pulling"):
            raise ValueError("Specify which item to place in the bin or ask to open the fixture.")
        if has_item and not re.search(r"\b(?:in|into|to) (?:the |a )?(?:open )?(?:trash )?bin\b", low):
            raise ValueError("Specify which object to put into the bin or ask to open the fixture alone.")
        robot_ref, robot_portable = _pick_robot("template:mobile_manipulator", "mm", "ros2")
        use_drawer = "drawer" in low or "cabinet" in low
        prop_kind = "drawer_cabinet" if use_drawer else "lidded_bin"
        prop_name = "cabinet" if use_drawer else "trash_bin"
        jname = "drawer" if use_drawer else "lid"
        jmin = 0.14 if use_drawer else 0.35

        surfaces: list[SurfaceSpec] = []
        spots: dict[str, tuple[float, float, float]] = {"start": (4.0, 3.0, 0.0), "approach": (3.55, 3.0, 0.0)}
        regions: dict[str, dict[str, Any]] = {"approach_zone": {"min": [3.2, 2.5], "max": [3.8, 3.5]}}
        edges = [("start", "approach")]

        if has_desk or has_item:
            # Place a wooden desk beside the articulated fixture holding the named object!
            surfaces.append(SurfaceSpec(name="desk", pos=(3.4, 4.15, 0.62), size=(0.80, 0.55, 0.04)))
            obj = _extract_object_from_prompt(low)
            spots["item_spot"] = (3.4, 4.05, 0.62)
            if has_item:
                objects_spec = [{**obj, "at": "item_spot"}]
                # Inset the region from the 20 mm walls and keep the centre below the rim.
                regions["bin_interior"] = {"min": [2.89, 2.89, 0.02], "max": [3.11, 3.11, 0.30]}

        # Choose prompt-matched PBR room aesthetics & keep tasteful visual-only corner details clear of robot paths
        floor_mat = (
            "floor_tile" if any(k in low for k in ("kitchen", "cafe", "bakery", "tile"))
            else "concrete_worn" if any(k in low for k in ("workshop", "garage", "lab", "warehouse", "factory"))
            else "ceramic_tile" if any(k in low for k in ("hospital", "clinic", "ward", "pharmacy"))
            else "wood_plank"
        )
        wall_mat = (
            "brick" if "brick" in low
            else "painted_plaster" if any(k in low for k in ("workshop", "garage", "warehouse"))
            else "white_plaster"
        )
        surf_mat = (
            "marble" if any(k in low for k in ("marble", "kitchen", "counter"))
            else "esd_mat" if any(k in low for k in ("esd", "workshop", "bench"))
            else "oak_wood"
        )
        if surfaces:
            surfaces[0] = surfaces[0].model_copy(update={"material": surf_mat, "leg_material": "dark_steel"})

        place = PlaceDefinition(
            name=f"{task_id}_place",
            size=(8.0, 8.0),
            floor_material=floor_mat,
            outdoor=False,
            rooms=[
                PolygonRoom(
                    name="room",
                    vertices=[(0.0, 0.0), (8.0, 0.0), (8.0, 8.0), (0.0, 8.0)],
                    height_m=2.8,
                    wall_material=wall_mat,
                    baseboard=True,
                    openings=[WallOpening(edge_index=0, width_m=1.4, height_m=2.1, name="entry")],
                )
            ],
            surfaces=surfaces,
            props=[
                PropSpec(
                    name=prop_name,
                    kind=prop_kind,
                    pos=(3.0, 3.0, 0.0),
                    size=(0.42, 0.50, 0.55) if use_drawer else (0.34, 0.34, 0.34),
                    material="oak_wood" if use_drawer else "matte_plastic",
                    params={"damping": 0.3},
                ),
                PropSpec(
                    name="room_window_glass",
                    kind="box",
                    pos=(0.08, 4.2, 1.15),
                    size=(0.04, 1.8, 1.1),
                    color=(0.68, 0.84, 0.96, 1.0),
                    material="glass_tinted",
                    visual_only=True,
                ),
                PropSpec(
                    name="room_shelf",
                    kind="box",
                    pos=(1.2, 7.65, 0.0),
                    size=(1.4, 0.45, 1.65),
                    color=(0.56, 0.44, 0.32, 1.0),
                    material="kitchen_wood",
                    visual_only=True,
                ),
                PropSpec(
                    name="ceiling_led_panel",
                    kind="box",
                    pos=(3.6, 3.4, 2.74),
                    size=(1.4, 0.42, 0.03),
                    color=(0.98, 0.99, 1.0, 1.0),
                    material="led_panel",
                    emission=0.55,
                    visual_only=True,
                ),
            ],
            lights=[
                LightSpec(
                    name="room_key",
                    pos=(3.8, 3.2, 2.65),
                    dir=(-0.22, -0.18, -0.96),
                    diffuse=(0.96, 0.94, 0.90),
                    castshadow=True,
                )
            ],
            wind=wind,
            spots=spots,
            regions=regions,
            edges=edges,
        )
        world_yaml = save_place_world(place, out / "world.yaml")
        spawn_yaw = round(math.pi, 4)
        category = ["place"]
        success = {"joint_state": {"entity": prop_name, "joint": jname, "min": jmin}}
        milestones = [
            {"name": "approach_fixture", "weight": 0.35, "check": {"inside": {"entity": "robot", "region": "approach_zone"}}, "latch": True},
            {"name": f"crack_{jname}", "weight": 0.25, "check": {"joint_state": {"entity": prop_name, "joint": jname, "min": round(jmin * 0.35, 3)}}, "latch": True},
            {"name": f"open_{jname}", "weight": 0.40, "check": copy.deepcopy(success), "latch": False},
        ]
        if has_item:
            success = placement([(obj["name"], "bin_interior")], extra=[success])
            milestones[-1].update(name="settled_in_open_bin", check=copy.deepcopy(success))
    elif _has_word("ackermann", "car", "street", "road", "highway", "drive"):
        robot_ref, robot_portable = _pick_robot("template:ackermann_car", "car", "ardupilot")
        place = PlaceDefinition(
            name=f"{task_id}_street",
            size=(22.0, 12.0),
            floor_material="concrete_pavement",
            outdoor=True,
            roads=[RoadSegment(name="avenue", points=[(2.0, 6.0), (10.0, 6.0), (18.0, 6.0)], width_m=4.4, curb_height_m=0.08, material="asphalt")],
            props=[
                PropSpec(name="building_n1", kind="box", pos=(6.0, 10.6, 0.0), size=(6.0, 2.4, 5.5), material="brick", visual_only=True),
                PropSpec(name="building_n2", kind="box", pos=(14.5, 10.6, 0.0), size=(6.5, 2.4, 6.2), material="white_stucco", visual_only=True),
            ],
            wind=wind,
            spots={"start": (2.5, 6.0, 0.0), "midpoint": (10.0, 6.0, 0.0), "finish": (17.5, 6.0, 0.0)},
            regions={
                "midpoint": {"min": [8.5, 4.0], "max": [11.5, 8.0]},
                "finish": {"min": [16.0, 4.0], "max": [19.0, 8.0]},
            },
            edges=[("start", "midpoint"), ("midpoint", "finish")],
        )
        world_yaml = save_place_world(place, out / "world.yaml")
        success = {"inside": {"entity": "robot", "region": "finish"}}
        milestones = [
            {"name": "reach_midpoint", "weight": 0.45, "check": {"inside": {"entity": "robot", "region": "midpoint"}}, "latch": True},
            {"name": "reach_finish", "weight": 0.55, "check": copy.deepcopy(success), "latch": False},
        ]
    elif _has_word("drone", "quadrotor", "vtol", "fly", "aerial", "uav"):
        tpl = "template:vtol" if _has_word("vtol") else "template:quadrotor"
        bridge = "px4" if _has_word("vtol") else "ardupilot"
        robot_ref, robot_portable = _pick_robot(tpl, "uav", bridge)
        place = PlaceDefinition(
            name=f"{task_id}_airfield",
            size=(14.0, 10.0),
            floor_material="concrete_pavement",
            outdoor=True,
            props=[
                PropSpec(name="goal_pad_mark", kind="box", pos=(11.0, 5.0, 0.0), size=(1.8, 1.8, 0.008), material="safety_yellow", visual_only=True),
                PropSpec(name="pad_cone_1", kind="cylinder", pos=(9.8, 3.8, 0.0), size=(0.22, 0.22, 0.55), material="safety_orange", visual_only=True),
                PropSpec(name="pad_cone_2", kind="cylinder", pos=(12.2, 6.2, 0.0), size=(0.22, 0.22, 0.55), material="safety_orange", visual_only=True),
            ],
            wind=wind,
            spots={"start": (2.5, 5.0, 0.0), "mid": (7.0, 5.0, 1.0), "goal": (11.0, 5.0, 0.0)},
            regions={
                "takeoff_zone": {"min": [1.5, 4.0, 0.45], "max": [4.0, 6.0, 2.5]},
                "goal_pad": {"min": [10.0, 4.0], "max": [12.0, 6.0]},
            },
            edges=[("start", "mid"), ("mid", "goal")],
        )
        world_yaml = save_place_world(place, out / "world.yaml")
        success = {"inside": {"entity": "robot", "region": "goal_pad"}}
        milestones = [
            {"name": "climb_to_cruise", "weight": 0.35, "check": {"inside": {"entity": "robot", "region": "takeoff_zone"}}, "latch": True},
            {"name": "reach_goal_pad", "weight": 0.65, "check": copy.deepcopy(success), "latch": False},
        ]
    elif _has_word("boat", "marine", "asv", "vessel"):
        robot_ref, robot_portable = _pick_robot("template:boat", "boat", "ardupilot")
        place = PlaceDefinition(
            name=f"{task_id}_basin",
            size=(16.0, 10.0),
            outdoor=True,
            wind=wind,
            spots={"start": (2.5, 5.0, 0.0), "buoy": (7.5, 5.0, 0.0), "dock": (12.5, 5.0, 0.0)},
            regions={
                "buoy": {"min": [6.5, 4.0], "max": [8.5, 6.0]},
                "dock": {"min": [11.5, 4.0], "max": [13.5, 6.0]},
            },
            edges=[("start", "buoy"), ("buoy", "dock")],
        )
        world_yaml = save_place_world(place, out / "world.yaml")
        success = {"inside": {"entity": "robot", "region": "dock"}}
        milestones = [
            {"name": "pass_buoy", "weight": 0.45, "check": {"inside": {"entity": "robot", "region": "buoy"}}, "latch": True},
            {"name": "reach_dock", "weight": 0.55, "check": copy.deepcopy(success), "latch": False},
        ]
    else:
        if not has_item or not _has_word("tray", "counter"):
            raise ValueError("Unsupported object or destination. Specify a coloured item and tray, or author a layout.")
        if _has_word("left", "right", "underneath", "beside", "between", "behind", "above", "and"):
            raise ValueError("Specify spatial relations and multiple items in a reviewed layout.")
        from ..core.abilities import STATION, setting_of

        robot_ref, robot_portable = _pick_robot("template:arm6dof", "arm", "lerobot")
        if setting_of(robot_ref) != STATION:
            raise ValueError(f"{robot_ref}: tabletop placement needs a fixed arm and gripper at a station")
        counter = not _has_word("tray")
        obj = _extract_object_from_prompt(low)
        obj_name = obj["name"]
        surf_mat = "marble" if any(k in low for k in ("marble", "kitchen", "counter")) else "esd_mat" if "esd" in low else "oak_wood"
        place = PlaceDefinition(
            name=f"{task_id}_desk",
            size=(4.0, 4.0),
            floor_material="wood_plank",
            outdoor=False,
            rooms=[
                PolygonRoom(
                    name="studio_room",
                    vertices=[(0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)],
                    height_m=2.7,
                    wall_material="white_plaster",
                    baseboard=True,
                    openings=[WallOpening(edge_index=0, width_m=1.2, height_m=2.1, name="entry")],
                )
            ],
            surfaces=[
                SurfaceSpec(
                    name="desk",
                    pos=(2.0, 2.0, 0.78),
                    size=(0.95, 0.72, 0.04),
                    material=surf_mat,
                    leg_material="dark_steel",
                    tray_pos=None if counter else (0.075, -0.118),
                )
            ],
            props=[
                PropSpec(
                    name="studio_led_bar",
                    kind="box",
                    pos=(2.0, 2.0, 2.58),
                    size=(1.1, 0.14, 0.03),
                    color=(0.98, 0.99, 1.0, 1.0),
                    material="led_panel",
                    emission=0.55,
                    visual_only=True,
                ),
            ],
            lights=[
                LightSpec(
                    name="desk_key",
                    pos=(2.3, 1.5, 2.52),
                    dir=(-0.18, 0.22, -0.96),
                    diffuse=(0.96, 0.94, 0.90),
                    castshadow=True,
                )
            ],
            wind=wind,
            spots={"item_spot": (2.05, 2.106, 0.78)},
            stations={"start": {"say": "the desk", "robots": [robot_portable], "mount": [2.29, 2.0],
                                "yaw": 180.0, "surface": 0.78}},
            regions={"counter": {"min": [1.99, 1.80, .78], "max": [2.16, 1.96, .90]}} if counter else {},
            edges=[],
        )
        world_yaml = save_place_world(place, out / "world.yaml")
        spawn_yaw = round(math.pi, 4)
        category = ["place"]
        objects_spec = [{**obj, "at": "item_spot"}]
        destination = "counter" if counter else "desk_tray"
        success = placement([(obj_name, destination)])
        if robot_ref in ("so101", "b601"):
            reference = {"kind": "station", "place": obj_name, "tray": destination}
        milestones = [
            {"name": f"contact_{obj_name}", "weight": 0.30, "check": {"contact": {"a": "robot", "b": obj_name}}, "latch": True},
            {"name": f"move_to_{destination}", "weight": 0.50, "check": {"inside": {"entity": obj_name, "region": destination}}, "latch": False},
            {"name": f"settle_in_{destination}", "weight": 0.20, "check": copy.deepcopy(success), "latch": False},
        ]

    case_dict: dict[str, Any] = {
        "id": task_id, "engine": "mujoco", "world": "./world.yaml", "seeds": {"dev": [0, 1]},
        "robot": {"name": robot_portable, "spawn": spawn_spot, "yaw": spawn_yaw},
    }
    if chain:
        case_dict["robot"]["spawn"] = "hall"
        case_dict["tasks"] = chain
    elif dinner:
        case_dict.update(dinner)
        milestones = dinner["milestones"]
    else:
        case_dict.update(say=prompt.strip() if len(prompt.strip()) >= 8 else f"Complete task: {prompt.strip()}",
                         category=category, limit_s=30.0 if category == ["place"] else 15.0,
                         success=success, milestones=milestones)
        if reference:
            case_dict["reference"] = reference
    if objects_spec:
        case_dict["objects"] = objects_spec
    if realism_dict:
        case_dict["realism"] = realism_dict

    case_yaml = out / "case.yaml"
    case_yaml.write_text(_dump_yaml(case_dict), encoding="utf-8")

    # Validate Case model + run adversarial auditor!
    case_obj = load_case(case_yaml)
    require_attempt(case_obj)
    audit_gate, audit_findings = audit_case(case_obj, strict=False)

    bench_yaml = out / "bench.yaml"
    bench_yaml.write_text(
        _dump_yaml({"name": task_id, "robots": [robot_portable], "trials": [{"case": "./case.yaml", "seeds": [0, 1]}]}),
        encoding="utf-8",
    )

    preview_path: str | None = None
    if render_preview:
        prev = out / "preview.png"
        see(str(case_yaml), out_png=prev)
        preview_path = str(prev)

    return {
        "ok": True,
        "id": task_id,
        "out_dir": str(out),
        "world_yaml": str(world_yaml),
        "case_yaml": str(case_yaml),
        "bench_yaml": str(bench_yaml),
        "robot": robot_ref,
        "milestones": [m["name"] for m in milestones],
        "grading": [{"say": leg.say, "success": leg.success, "milestones": [m.model_dump(mode="json") for m in leg.milestones]}
                    for leg in case_obj.legs()],
        "realism": realism_dict or None,
        "audit": {"passed": audit_gate.passed, "detail": audit_gate.detail, "findings": audit_findings},
        "preview_png": preview_path,
        "next_commands": [
            f"rtb check {bench_yaml}",
            f"rtb run {case_yaml} --clock step_locked",
            f"rtb stress {case_yaml} --axes mass,friction --json",
            f"rtb card {bench_yaml} -o {out / 'README.md'} --html {out / 'card.html'}",
        ],
    }


def diagnose_and_fix(trial_dir: str | Path) -> dict[str, Any]:
    """Turn any failing trial folder into concrete self-healing fix recipes + fork command + YAML patches."""
    rep = autopsy(trial_dir)
    diag = rep["diagnosis"]
    root = Path(trial_dir).resolve()
    fixes: list[str] = []
    yaml_patches: list[dict[str, Any]] = []
    next_cmds: list[str] = []

    kf_times = (rep.get("keyframes") or {}).get("times_s") or []
    fork_t = 0.0
    if diag == "contact_stall" and rep.get("physics"):
        ph = rep["physics"]
        st_t = float(ph.get("stall_t") or 0.0)
        fork_t = max(0.0, round(st_t - 0.5, 1))
        pair = ph.get("stall_pair") or ["robot", "surface"]
        fixes.append(
            f"Raise end-effector/chassis clearance above {pair[1]!r} before commanding closing/driving motion at t={st_t}s."
        )
        fixes.append(
            f"Add torque/effort limit guard on actuator {ph.get('stall_actuator')!r} to back off when |qd| < 0.05 rad/s."
        )
        next_cmds.append(f"rtb fork {root}@{fork_t} --solver reference")
    elif diag == "near_miss" and rep.get("stl"):
        stl = rep["stl"]
        peak_t = float(stl.get("peak_t") or 0.0)
        fork_t = max(0.0, round(peak_t - 0.5, 1))
        worst = (stl.get("lowest_final_leaves") or [{}])[0]
        fixes.append(
            f"Tighten final settling tolerance around leaf {worst.get('name', '?')} (final margin {worst.get('margin', '?')}) "
            f"and hold position after t={peak_t}s."
        )
        next_cmds.append(f"rtb fork {root}@{fork_t} --solver reference")
    elif diag == "never_moved":
        fixes.append("Verify robot link connectivity, bridge socket address, and solver startup command (`solver/agent_stderr.txt`).")
        next_cmds.append(f"rtb studio {root} --html {root / 'studio.html'} --no-serve")
    elif diag == "chain_stopped":
        fixes.append("Keep the solver working until the chain is over: when a task ends, read the task given "
                     "(`rtb-task status`) and act on it.")
        next_cmds.append(f"rtb studio {root} --html {root / 'studio.html'} --no-serve")
    elif diag == "claim_unmet":
        fixes.append("Check the goal with the robot's own sensors before closing: the claim is judged where the "
                     "robot is.")
        next_cmds.append(f"rtb studio {root} --html {root / 'studio.html'} --no-serve")
    elif diag == "safety_disqualified":
        fixes.append("Add predictive obstacle/mover separation buffer (>= 0.6 m) or slow down near people/pets.")
        if kf_times:
            fork_t = kf_times[max(0, len(kf_times) // 2 - 1)]
            next_cmds.append(f"rtb fork {root}@{fork_t} --solver reference")
    elif diag in ("shock_divergence", "trajectory_regression"):
        stl = rep.get("stl") or {}
        shocks = (rep.get("realism_engine") or {}).get("shocks_fired") or []
        peak_t = float(stl.get("peak_t") or 0.0)
        shock_t = float(shocks[0].get("t_s", peak_t)) if shocks else peak_t
        fork_t = max(0.0, round(min(peak_t or shock_t, shock_t) - 0.5, 1))
        if shocks:
            fixes.append(
                f"Add closed-loop disturbance rejection / velocity damping to recover after "
                f"shock '{shocks[0].get('label', 'shove')}' at t={shocks[0].get('t_s')}s."
            )
        else:
            fixes.append(
                f"Controller regressed after t={peak_t}s (STL peaked at {stl.get('peak_rho')} -> final {stl.get('final_rho')}); "
                "replan from live state rather than open-loop tracking."
            )
        next_cmds.append(f"rtb fork {root}@{fork_t} --solver auto --out {root.parent / (root.name + '_fork')}")
        next_cmds.append(f"rtb studio {root} --html {root / 'studio.html'}")
    elif diag == "limit_reached":
        stl = rep.get("stl") or {}
        peak_t = float(stl.get("peak_t") or 0.0)
        if kf_times:
            fork_t = max(0.0, round(peak_t - 1.0, 1)) if peak_t > 1.0 else kf_times[min(len(kf_times) - 1, max(0, len(kf_times) // 3))]
        fixes.append("Increase cruise velocity / reduce idle pauses, or inspect per-milestone progress in `result['partial']`.")
        yaml_patches.append({"field": "limit_s", "suggestion": "verify task time band against `rtb prove`"})
        if kf_times:
            next_cmds.append(f"rtb fork {root}@{fork_t} --solver auto --out {root.parent / (root.name + '_fork')}")
        next_cmds.append(f"rtb studio {root} --html {root / 'studio.html'}")
    elif diag == "passed":
        fixes.append("Trial passed! Run `rtb stress` to verify physical resilience under mass, friction, wind & mid-episode shocks.")
        next_cmds.append(f"rtb studio {root} --html {root / 'studio.html'}")

    return {
        "trial": str(root),
        "verdict": rep["verdict"],
        "diagnosis": diag,
        "recommended_fork_t": fork_t if kf_times else None,
        "controller_fixes": fixes,
        "yaml_patches": yaml_patches,
        "next_commands": next_cmds,
        "autopsy": rep,
    }
