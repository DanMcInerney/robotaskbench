"""A finished trial seen from outside: `rtb watch TRIAL` writes `<trial>.html` beside the trial's folder, one file a
person opens with a double-click, with no server and no network, to watch the trial from above or from anywhere round
it, and to poke at it. The trial's folder is not touched.

`write_watch(run)` writes it from what the trial left: its world's `scene.json` (the world drawn lightly, `plan`; the
robots, whose each body is, the movers) and `poses.jsonl` (each tick: every robot, attachment, loose object and mover,
what touched what, what held what, each pellet), its result (`result.json`'s, else the world's own), its tasks and
players (`trial.json`) and the tasks given as it ran (`events.jsonl`). Each side's goal is drawn where its referee
judged it: the referee is built again from the case as it ran, and its compiled check says where each region it judges
is (`checks.tree.judged_regions`), a region moved with its robot's start (`with_offset`) included. A trial that lacks
any of these has no page: `missing` says what. Each robot's own camera is in the page too, where there are pictures of
it (pictures.py): those drawn in the trial, or those `rtb watch --eyes` draws afterwards from the record, the page
saying which. The page shows the pictures themselves, from the trial's folder beside it, the newest drawn by each
moment: no video is made of them, so the page must stay beside its trial's folder to show them. Where a robot had a
camera and there are no pictures of it (a plain `rtb dev play` keeps none), the page says so in the camera's place,
with the command that draws it (`pictures.undrawn`).

The page is `watch_page.html` with the trial's data (`build`) put in it: the page's code is RTB's own, and it draws with
a canvas, with no library.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from .. import record
from ..core import lifeline
from . import pictures
from .poses import POSES, SCENE

PAGE = Path(__file__).with_name("watch_page.html")
DATA_MARK = "/*WATCH_DATA*/null"
SIDE_COLOURS = ("#e4572e", "#2e86de", "#00876c", "#9638aa", "#cb8312", "#346858", "#c93578", "#4558b8")
MAP_KEYS = ("plan", "robots", "bodies_of")  # map geometry keys written into scene.json


class NoWatch(ValueError):
    """A trial's folder that has not what a page needs (`missing`)."""


def page_of(run: Path) -> Path:
    """Where the page of the trial in `run` is written: beside its folder, `<trial>.html`."""
    run = Path(run).resolve()
    return run.parent / f"{run.name}.html"


def missing(run: Path) -> list[str]:
    """What a trial's folder lacks for its page, each said plainly; none for one that has all of it."""
    run = Path(run)
    if not run.is_dir():
        return [f"{run} is not a folder"]
    world = record.world(run)
    out = [f"{record.WORLD}/{name} (the world's record: a MuJoCo trial in a world with a render scene writes it)"
           for name in (SCENE, POSES) if not (world / name).is_file()]
    if not (world / record.RESULT).is_file() and not (run / record.RESULT).is_file():
        out.append(f"{record.RESULT} (the trial's result: a trial that ended writes it)")
    if not (run / record.TRIAL).is_file():
        out.append(f"{record.TRIAL} (the trial as run: every trial writes it as it starts)")
    if (world / SCENE).is_file():
        scene = json.loads((world / SCENE).read_text(encoding="utf-8"))
        lacks = [k for k in MAP_KEYS if k not in scene]
        if lacks:
            out.append(f"{SCENE}'s {', '.join(lacks)}")
    if (world / POSES).is_file() and not any("t" in row for row in _lines(world / POSES)):
        out.append(f"a line of {POSES} (it has none: the trial ended before its first tick)")
    return out


def _lines(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:  # a last line the trial did not finish writing
            continue
    return rows


def write_watch(run: Path) -> Path:
    """The trial's page beside its folder (`page_of`), written whole; `NoWatch` saying what is missing for a trial
    that lacks it."""
    run = Path(run).resolve()
    lacks = missing(run)
    if lacks:
        raise NoWatch(f"{run} has no page: it lacks " + "; ".join(lacks))
    data = json.dumps(build(run), separators=(",", ":")).replace("</", "<\\/")
    page = PAGE.read_text(encoding="utf-8")
    if page.count(DATA_MARK) != 1:
        raise RuntimeError(f"{PAGE} must hold {DATA_MARK} once")
    out = page_of(run)
    partial = out.with_name(f"{out.name}.partial")
    partial.write_text(page.replace(DATA_MARK, data), encoding="utf-8")
    os.replace(partial, out)
    return out


# ------------------------------------------------------------------------------------------------- the page's data
def build(run: Path) -> dict:
    """The trial's data for its page: the world, each side, the frames, and the events that matter."""
    from ..core.voids import void_of
    from ..core.world import WorldMap

    run = Path(run).resolve()
    world_dir = record.world(run)
    scene = json.loads((world_dir / SCENE).read_text(encoding="utf-8"))
    result = _result(run)
    trial = json.loads((run / record.TRIAL).read_text(encoding="utf-8"))
    case = record.case_of(run)
    lines = [row for row in _lines(world_dir / POSES) if "t" in row]
    seed = scene["seed"]
    world = WorldMap.load(case.world).for_seed(seed)
    # Teams have one goal but use the same per-entity recordings as competitive matches.
    match = case.is_multi_robot and not case.cooperative
    rules = result.get("match") or {}
    results = (result.get("sides") or {}) if case.is_multi_robot else {"robot": result}
    names = _agents(trial, results)
    frames = _frames(scene, lines)
    undrawn = pictures.undrawn(run)
    sides = []
    for i, view in enumerate([*case.sides(), *case.scripted_views()]):
        e = view.robot.entity
        scripted = view.robot.role == "scripted"
        r = results.get(e) or {}
        sides.append({
            "entity": e, "agent": "scripted" if scripted else names.get(e, "?"), "scripted": scripted,
            "colour": SIDE_COLOURS[i % len(SIDE_COLOURS)], "kit": view.robot.name,
            "level": (trial["robots"].get(e) or {}).get("level"),
            **scene["robots"][e], "goals": [] if scripted else _goals(view, world, seed),
            "start": frames["robots"][e][0] if frames["robots"][e] else None,
            "success": r.get("success"), "time_to_success_s": r.get("time_to_success_s"),
            "score": r.get("score"), "stages": r.get("stages"),
            "disqualified_by": (r.get("safety") or {}).get("disqualified_by"),
            "path_m": r.get("path_m"), "commands_sent": r.get("commands_sent"),
            "eye": None if scripted else _eye(run, view),
            "eye_undrawn": e in undrawn})
    xs = [v for b in scene["plan"]["boxes"] for v in (b[0] - b[2], b[0] + b[2])]
    ys = [v for b in scene["plan"]["boxes"] for v in (b[1] - b[3], b[1] + b[3])]
    for reg in world.regions.values():
        xs += [reg.min[0], reg.max[0]]
        ys += [reg.min[1], reg.max[1]]
    return {
        "title": f"{case.id} · {scene.get('label') or ''} · seed {seed}",
        "case": case.id, "say": case.say, "world": case.world, "seed": seed,
        "kit": " + ".join(dict.fromkeys(s["kit"] for s in sides)), "match": match,
        "kind": case.match.kind if case.match else rules.get("kind"),
        "decides": case.match.decides if case.match else rules.get("decides"),
        "outcome": result.get("outcome") if match else ("success" if result.get("success") else "no success"),
        "decided_by": result.get("decided_by"), "decided_t": result.get("decided_t"),
        "ended_by": result.get("ended_by"), "ended_t": result.get("ended_t"),
        "limit_s": result.get("limit_s"), "sim_time_s": result.get("sim_time_s"), "void": void_of(result),
        "sides": sides,
        "world_map": {"bounds": [min(xs), min(ys), max(xs), max(ys)], **scene["plan"],
                      "regions": [{"name": n, "min": list(r.min[:2]), "max": list(r.max[:2])}
                                  for n, r in world.regions.items()],
                      "spots": {n: [round(float(v[0]), 2), round(float(v[1]), 2)] for n, v in world.spots.items()},
                      "edges": [list(e) for e in world.graph.edges() if e[0] in world.spots and e[1] in world.spots]},
        "movers": [{k: m[k] for k in ("name", "kind", "radius", "colour")} for m in scene["movers"]],
        "objects": _objects(world_dir, scene),
        "frames": frames,
        "events": _events(lines, results, result, match, lifeline.read(run)),
    }


def _result(run: Path) -> dict:
    """The trial's result as judged: the trial's `result.json`'s, which carries any void the trial found
    (rtb/trial/classify.py), else the world's own (a world served alone, `rtb dev play`)."""
    for path, key in ((run / record.RESULT, "result"), (record.world(run) / record.RESULT, None)):
        if path.is_file():
            found = json.loads(path.read_text(encoding="utf-8"))
            found = found.get(key) if key else found
            if found:
                return found
    return {}


# Who a player is, said for a watcher (rtb/core/agents.py's AGENTS, the gates' random agent, the bridge's client);
# any other name is shown as it is
AGENT_SAID = {"reference": "the house's reference", "do-nothing": "idle (the house's, does nothing)",
              "paced-reference": "the house's reference at half pace", "random": "random commands",
              "replay": "a replay of a recorded run", "bridge": "a client over the bridge",
              "agent": "an unnamed in-process agent", "tool": "a program of one's own over the bridge"}


def _agents(trial: dict, results: dict) -> dict[str, str]:
    """Who drove each side, said for a watcher (`AGENT_SAID`): the player `trial.json` names (a solver by its name,
    the house at its level), else the agent the side's result names."""
    out = {}
    for e in set(results) | set(trial.get("players") or {}):
        name = str((trial.get("players") or {}).get(e) or (results.get(e) or {}).get("agent"))
        house, _, level = name.partition(":")
        said = AGENT_SAID.get(level, f"the house at {level}") if house == "house" and level else None
        out[e] = said or AGENT_SAID.get(name, name)
    return out


def _eye(run: Path, view) -> dict | None:
    """A side's own camera for the page (pictures.py): each picture's time and its address from the page beside the
    trial's folder, and whether they were drawn in the trial or afterwards; None for a robot with none."""
    found = pictures.folder(run, view)
    if found is None:
        return None
    folder, in_run = found
    shown = pictures.shown(Path(run).resolve().parent, folder)
    return {**shown, "in_run": in_run} if shown["files"] else None


def _goals(view, world, seed: int) -> list[dict]:
    """Where the side's referee judges each region of its success check (`judged_regions`), built again as the episode
    built it (rtb/core/side.py)."""
    from ..core.checks.tree import judged_regions
    from ..core.referee import Referee

    return judged_regions(Referee(view.legs()[0], world, seed).success)


def _frames(scene: dict, lines: list[dict]) -> dict:
    """Each tick's poses and facts, by thing, in columns: every robot [x, y, z, yaw], every attachment [x, y, z], every
    loose object [x, y, z, qw, qx, qy, qz], every mover [x, y, yaw]; and what touched, what held and the pellets."""
    of = scene["bodies_of"]
    robots = {e: [] for e in scene["robots"]}
    scripted = [r["name"] for r in scene.get("scripted", [])]
    attachments = {f"{e}/{n}": of.index(f"{e}/{n}") for e, r in scene["robots"].items() for n in r["attachments"]}
    objects = {name: i for i, name in enumerate(of) if name not in scene["robots"] and name not in attachments}
    out = {"t": [], "robots": robots, "attachments": {n: [] for n in attachments}, "objects": {n: [] for n in objects},
           "movers": [], "touching": [], "held": [], "pellets": [], "sides": {e: [] for e in robots if e not in scripted}}
    for row in lines:
        out["t"].append(row["t"])
        if "robots" in row:
            where, running = row["robots"], row["sides"]
        else:
            # The original single-solver format lists scripted poses in scene order.
            where = {"robot": row["robot"], **dict(zip(scripted, row.get("scripted", [])))}
            running = {"robot": {k: row[k] for k in ("success_t", "done", "progress", "safety")}}
        for e in robots:
            if e not in where:
                raise NoWatch(f"{POSES} has no pose for {e} at {row['t']} s")
            robots[e].append(where[e])
        for n, i in attachments.items():
            out["attachments"][n].append(row["bodies"][i][:3])
        for n, i in objects.items():
            out["objects"][n].append(row["bodies"][i])
        out["movers"].append(row["movers"])
        out["touching"].append(row.get("touching"))
        out["held"].append(row.get("held"))
        out["pellets"].append(row.get("pellets"))
        for e in out["sides"]:
            out["sides"][e].append(running[e])
    return out


def _objects(world_dir: Path, scene: dict) -> list[dict]:
    """Each loose object's shape, points in its own frame round each of its geoms (the world's geometry.npz's meshes),
    and its colour, for the page to draw it at each tick's pose."""
    import numpy as np

    of = scene["bodies_of"]
    attachments = {f"{e}/{n}" for e, r in scene["robots"].items() for n in r["attachments"]}
    npz = world_dir / scene["geometry"]["npz"]
    meshes = np.load(npz) if npz.is_file() else None
    shapes: dict[int, dict] = {}
    for g in scene["geometry"]["geoms"]:
        name = of[g["body"]]
        if name in scene["robots"] or name in attachments:
            continue
        local = _geom_points(g, meshes)
        if local is None:
            continue
        shape = shapes.setdefault(g["body"], {"name": name, "points": [], "colour": g["rgba"]})
        shape["points"] += np.round(local, 3).tolist()
    return list(shapes.values())


def _geom_points(g: dict, meshes) -> "list | None":
    """Points round one geom, in its body's frame: a box's corners, a ring top and bottom for a round one, a mesh's
    outermost vertices along 16 directions."""
    import numpy as np

    t, s = g["type"], g["size"]
    ring = [(np.cos(a), np.sin(a)) for a in np.linspace(0, 2 * np.pi, 8, endpoint=False)]
    if t == 6:  # box
        pts = np.array([[x * s[0], y * s[1], z * s[2]] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
    elif t in (2, 4):  # sphere, ellipsoid
        rx, ry, rz = (s[0], s[0], s[0]) if t == 2 else s[:3]
        pts = np.array([[c * rx, d * ry, z * rz] for c, d in ring for z in (-0.7, 0.7)] + [[0, 0, rz], [0, 0, -rz]])
    elif t in (3, 5):  # capsule, cylinder
        h = s[1] + (s[0] if t == 3 else 0.0)
        pts = np.array([[c * s[0], d * s[0], z * h] for c, d in ring for z in (-1, 1)])
    elif t == 7 and meshes is not None and f"v{g['mesh']}" in meshes:
        v = meshes[f"v{g['mesh']}"]
        dirs = np.array([[np.cos(a), np.sin(a), z] for a in np.linspace(0, 2 * np.pi, 8, endpoint=False)
                         for z in (-0.5, 0.5)])
        pts = v[np.unique(np.argmax(v @ dirs.T, axis=0))]
    else:
        return None
    w, x, y, z = g["quat"]
    rot = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                    [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                    [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    return pts @ rot.T + np.asarray(g["pos"])


def _owner(name: str | None) -> str | None:
    """The side a thing is part of: a robot's entity, or an attachment's robot (`a/needle`)."""
    if name is None:
        return None
    return name.split("/", 1)[0] if "/" in name else name


def _events(lines: list[dict], results: dict, result: dict, match: bool, life: list[dict]) -> list[dict]:
    """What matters in the trial, in time order, each {t, kind, side, text}: from the poses, each shot, where each
    pellet stopped, each touch that began between things not the world, each pick-up and drop; from the trial's life
    (`life`, its events.jsonl), each later task the world gave and the cut before the last is judged; from the result,
    each side's near misses, bumps and falls, its disqualification, its stages and its goal's first hold, the decision
    and the end."""
    sides = set(results) | set(result.get("scripted") or {})
    events = [{"t": 0.0, "kind": "start", "side": None, "text": "start"}]
    seen_fired, seen_stopped = set(), set()
    touching: set = set()
    held: dict = {}

    def add(t, kind, side, text, **more):
        events.append({"t": round(float(t), 3), "kind": kind, "side": side, "text": text, **more})

    for row in lines:
        t = row["t"]
        for p in row.get("pellets") or []:
            shooter, t0, stopped, struck = p[0], p[1], p[8], p[9]
            if (shooter, t0) not in seen_fired:
                seen_fired.add((shooter, t0))
                add(t0, "shot", shooter, f"{shooter} fires")
            if stopped is not None and (shooter, t0) not in seen_stopped:
                seen_stopped.add((shooter, t0))
                target = _owner(struck)
                if target in sides and target != shooter:
                    add(stopped, "hit", shooter, f"{shooter}'s pellet hits {struck}")
                else:
                    add(stopped, "pellet", shooter, f"{shooter}'s pellet stops on {struck or 'the world'}")
        now = {tuple(pair) for pair in row.get("touching") or [] if "world" not in pair}
        for pair in sorted(now - touching):
            owners = [_owner(x) for x in pair]
            mine = [o for o in owners if o in sides]
            if not mine:
                continue
            balloon = next((x for x in pair if x.endswith("/balloon")), None)
            other = next((x for x in pair if x != balloon), None)
            if balloon is not None and other is not None and (other.endswith("/needle") or
                                                              held.get(other) in sides):
                add(t, "pop", _owner(other) if "/" in other else held.get(other),
                    f"{other} on {balloon}" + (f" (held by {held[other]})" if other in held else ""),
                    balloon=balloon, by=other)
            else:
                add(t, "contact", mine[0], f"{pair[0]} touches {pair[1]}")
        touching = now
        holding = row.get("held") or {}
        for obj, by in holding.items():
            if held.get(obj) != by:
                add(t, "pick", by, f"{by} holds {obj}")
        for obj, by in held.items():
            if obj not in holding:
                add(t, "drop", by, f"{by} lets go of {obj}")
        held = dict(holding)
    for row in life:  # the world's own lines, at its own time (rtb/core/bridge.py)
        if row.get("by") != "world" or row.get("t") is None:
            continue
        side = row.get("side")
        if row.get("state") == "running":
            add(row["t"], "task", side, (f"{side}: " if side else "") + f"task {row.get('k')} given")
        elif row.get("state") == "settling":
            add(row["t"], "settling", side, "every link cut: the last task is judged as the robot stands")
    for e, r in results.items():
        safety = r.get("safety") or {}
        for key, label in (("near_misses", "near miss"), ("static_bumps", "bump"), ("falls", "fall"),
                           ("falls_on", "fall on")):
            for item in safety.get(key) or []:  # each {t, with, ...}, or its time alone (a bump's)
                item = item if isinstance(item, dict) else {"t": item}
                add(item["t"], key, e, f"{e}: {label}" + (f" with {item['with']}" if item.get("with") else ""))
        for item in (safety.get("robots") or {}).get("near_misses") or []:
            add(item["t"], "near_misses", e, f"{e}: near miss with {item['with']}")
        dq = safety.get("disqualified_by")
        if dq:
            what = f" with {dq['with']}" if dq.get("with") else f" ({dq['kind']})" if dq.get("kind") else ""
            add(dq["t"], "disqualified", e, f"{e} disqualified: {dq.get('event')}{what}")  # a fall's: (tipped)
        for stage in r.get("stages") or []:
            if stage.get("t") is not None:
                add(stage["t"], "stage", e, f"{e} reaches {stage['name']}")
        if r.get("time_to_success_s") is not None:
            add(r["time_to_success_s"], "success", e, f"{e}'s goal holds")
    if match:
        if result.get("decided_t") is not None:
            add(result["decided_t"], "decision", result["outcome"] if result["outcome"] in sides else None,
                f"decided: {_outcome_text(result)}")
        end = result.get("ended_t")
        add(end if end is not None else result.get("sim_time_s") or 0.0, "end", None,
            f"end ({result.get('ended_by') or 'stopped'}): {_outcome_text(result)}")
    else:
        add(result.get("sim_time_s") or 0.0, "end", None, f"end: {'success' if result.get('success') else 'no success'}")
    return sorted(events, key=lambda ev: ev["t"])


def _outcome_text(result: dict) -> str:
    o = result.get("outcome")
    return ("a draw" if o == "draw" else f"{o} wins") + f" by {result.get('decided_by')}"
