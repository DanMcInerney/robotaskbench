"""Release qualification: official missions run with an offline client of each robot, and each trial's record
audited."""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
import time
import uuid
from collections import Counter
from contextlib import contextmanager
from itertools import pairwise
from pathlib import Path
from statistics import mean

import yaml

from ..bench import bench as B
from ..bench.run import run
from ..bench.suites import content_sha256, resolve_suite_bench
from ..box.solver import Solver
from ..box.task import product_of
from ..core.case import load_case
from ..core.categories import has_camera
from ..core.voids import camera_minimum, voids_of
from ..exits import Refused
from ..hosts.realtime.asks import CameraAsk
from ..robots import KITS, is_kit, kit_module
from ..render.camera import RAW_RECORD_HZ


# Each robot's client. One in plain ROS shows that the robot answers at that boundary, not that its vendor's SDK works.
CLIENTS = {
    "so101": "LeRobot follower over SSH", "b601": "LeRobot follower over SSH",
    "lekiwi": "LeKiwiClient", "microduck": "aiortc", "aloha": "Interbotix's API over SSH",
    "dexi3": "rclpy", "holybro_x500": "MAVSDK",
    "turtlebot3": "rclpy", "stretch3": "rclpy", "franka_fr3": "Franka's messages",
    "hunter_se": "rclpy", "unitree_go2": "rclpy", "unitree_g1": "rclpy",
}


def products() -> dict[str, str]:
    """Each robot by what its brief calls it, which is all that the client knows of it."""
    return {product: kit for kit in {*KITS, *CLIENTS} if (product := product_of(kit)) is not None}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def official(suite, missions=(), copies=1):
    path = resolve_suite_bench(suite)
    require(path is not None, f"cannot resolve the official suite {suite}")
    content = content_sha256(path.parent)
    require(content == "f5803553a61df7c14d25a58692014a89e228f6278368a2a8918676ecffd4d508", f"review changed suite content {content}")
    bench = B.load(path)
    plan = B.plan(bench)
    identity = (bench.hash, len({t.case for t in plan}), {t.seed for t in plan},
                len(plan), sum(len(t.players) for t in plan))
    require(identity == ("71ae7e55f678a294", 40, {0, 1}, 80, 88), f"review changed suite identity {identity}")
    if not missions and copies == 1:
        return bench
    # A part of the suite, or copies of it, measures the machine and qualifies nothing.
    known = {int(Path(entry.case).name.split("-")[1]): entry for entry in bench.trials}
    require(set(missions) <= set(known), f"no mission {sorted(set(missions) - set(known))} in {suite}")
    trials = [dict(case=str((path.parent / known[n].case).resolve()), seeds=[0, 1], repeats=copies)
              for n in missions or sorted(known)]
    return B.of(dict(name=f"{suite}-part", trials=trials))


def lateness(result):
    """The latest any physics step of the trial was, in ms."""
    gates = [side["plant"].get("gate") for side in (result.get("sides") or {"": result}).values() if side.get("plant")]
    worst = [g["worst"]["lag_ms"] for g in gates if g and (g.get("worst") or {}).get("lag_ms") is not None]
    return round(max([1e3 * result["clock"]["max_lag_s"], *worst]), 1)


def controls(directory):
    """Two canaries outside the published suite, one that acts and one that idles, each beside a moving peer."""
    trials = []
    for name, say in (("drive", "Drive to the bakery door."), ("idle", "Stay parked.")):
        path = directory / f"{name}.yaml"
        case = dict(id=name, engine="mujoco", world="street", say=say, category=["go"],
                    limit_s=30, seeds={"dev": [0]}, topology="per_robot", roster=[
                        dict(id="lead", robot="lekiwi", spawn="s_bakery", offset=[-.36, 0.], yaw=-1.5708),
                        dict(id="courier", robot="lekiwi", spawn="s_bakery", offset=[.36, 0.], yaw=0.,
                             role="scripted", script={"kind": "route", "goal": "s_cross"})],
                    success={"inside": {"entity": "lead", "region": "bakery_door"}})
        path.write_text(yaml.safe_dump(case))
        trials.append({"case": str(path.resolve())})
    trials.append(dict(match="cases/versus/sv-race.yaml", sides={"a": "solver", "b": "solver"}, seeds=[1]))
    return B.of(dict(name="controls", trials=trials))


def lines(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def replay(folder, duration):
    for name in ("scene.json", "geometry.npz", "physics.bin", "keyframes.mjstate"):
        require((folder / name).stat().st_size, f"empty {name}")
    poses = lines(folder / "poses.jsonl")
    end = poses.pop()
    require(end["over"] and end["lines"] == len(poses) and not end["dropped"], "incomplete pose log")
    times = [p["t"] for p in poses if p["bodies"]]
    require(len(times) == len(poses) and times[0] <= .1 and abs(times[-1] - duration) <= .1
            and all(0 < b - a <= .101 for a, b in pairwise(times)), "gap in replay")
    return [row["pos"] for row in lines(folder / "trace.jsonl")]


def keeps_a_few(robot: str) -> bool:
    """Whether a record keeps RAW_RECORD_HZ of `robot`'s pictures a second, not all of them."""
    return is_kit(robot) and kit_module(robot).Kit.PICTURES_RAW


def camera(view, result, directory, duration):
    cam = result["plant"].get("camera")
    if not has_camera(view):
        require(not cam, "unexpected camera")
        return None
    spec = CameraAsk.of(view)
    require(cam and cam["hz"] == spec.hz and cam["device"].startswith("gpu:"), "wrong camera or device")
    seconds = cam["seconds"]
    require([r[0] for r in seconds] == list(range(len(seconds))) and len(seconds) >= int(duration)
            and all(row[2] >= camera_minimum(spec.hz) for row in seconds[:int(duration)])
            and sum(row[2] for row in seconds) == cam["frames"], "missing camera coverage")
    from PIL import Image

    stamps = None
    for name in spec.views:
        label, width, _, height, *_ = name.split()
        folder = directory / "eyes" / label
        index = lines(folder / "index.jsonl")
        ts = [row["t"] for row in index]
        require(ts and ts[0] == 0 and all(a < b for a, b in pairwise(ts))
                and (stamps is None or ts == stamps), f"misaligned replay {name}")
        if keeps_a_few(view.robot.name):
            require(duration - ts[-1] < .5 and len(ts) >= int(duration * RAW_RECORD_HZ), "short raw replay")
        else:
            require(len(ts) == cam["frames"], f"missing replay frames {name}")
        first = None
        changed = False
        for n, row in enumerate(index):
            path = folder / row["file"]
            require(path.parent == folder and path.stem == f"{n:05d}" and path.stat().st_size > 0,
                    f"missing picture {path.name}")
            data = path.read_bytes()
            require(data.endswith(b"\xff\xd9"), f"truncated JPEG {path.name}")
            if n == 0:
                first = data
            if data != first:
                changed = True
            if n in (0, len(index) // 2, len(index) - 1):
                with Image.open(path) as picture:
                    require(picture.size == (int(width), int(height)), f"wrong resolution {name}")
                    picture.load()
        require(changed, f"frozen replay {name}")
        stamps = ts
    return dict(frames=cam["frames"], skipped=cam["skipped_requests"], hz=spec.hz,
                p95_ms=cam["latency_ms_p95"], peak_ms=cam["slowest"]["latency_ms"])


def seat(view, record, result, directory, trace, duration):
    require(record["network"] == "none" and record["valid"] and record["agent_exit"] == 0
            and not record["problems"], f"{view.side or 'robot'} client failed")
    require(result["status"] == "ok" and result["client_connected"] and result["robot"] == view.robot.name
            and isinstance(result["success"], bool) and 0 <= result["score"]["value"] <= 1, "missing verdict")
    start, read, *claims = lines(directory / "solver/transcript.jsonl")
    require(read["observed"]["samples"] >= 3 and read["t"] >= start["t"] + .8, "sensor or thinking probe failed")
    require(record["agent_wall_s"] > .8 and 0 <= start["t"] < read["t"] <= duration, "client timing")
    require(len(claims) == len(view.legs()) and all(c["ok"] and c["close"] == i + 1 and
            bool(c.get("more")) == (i + 1 < len(claims)) for i, c in enumerate(claims))
            and all(a["next_t"] <= b["t"] for a, b in pairwise(claims)), "incomplete claims or handoff")
    entity = view.robot.entity
    name = view.robot.name
    require(read["observed"].get("client") == CLIENTS[name], f"{name} missing {CLIENTS[name]} evidence")
    if name == "aloha":
        require(read["observed"].get("views") == 4, "ALOHA must deliver four color cameras")
    drawn, arrived = camera(view, result, directory, duration), read["observed"].get("hz")
    if drawn and arrived is not None:
        require(arrived >= camera_minimum(drawn["hz"]), f"of its camera's {drawn['hz']:g} pictures a second, {entity}'s "
                f"solver got {arrived:.1f}")
    commands = result["commands_sent"]
    if name in {"so101", "b601", "franka_fr3", "aloha"}:
        require(any(math.dist(p["hand"], trace[0]["hand"]) > .001 for p in trace), "stationary arm")
    if name in {"lekiwi", "turtlebot3", "hunter_se", "stretch3", "unitree_g1", "unitree_go2"}:
        if view.id != "idle":
            require(result["path_m"] > .02, f"{entity} did not move")
    return dict(identity=start["identity"], robot=name, observed=read["observed"], claims=len(claims),
                commands=commands, path_m=result["path_m"], score=result["score"]["value"],
                start=record["agent_started_at"], end=record["agent_started_at"] + record["agent_wall_s"],
                camera=drawn)


def check_long_chain(limits, tasks):
    """Each task by its own times: a long total can hide an early claim or an expired task."""
    require(tasks and len(tasks) == len(limits), "incomplete long chain")
    for n, (limit, task) in enumerate(zip(limits, tasks), 1):
        require(task["success_basis"] == "claim" and task["limit_s"] == limit
                and limit - 5 <= task["ended_t"] - task["given_t"] <= limit,
                f"task {n} was not claimed in the last five seconds")


def audit(trial, folder, bench_hash, *, long_chains=False):
    record = json.loads((folder / "result.json").read_text())
    manifest = json.loads((folder / "trial.json").read_text())
    job = manifest["run"]
    require(job["bench"]["hash"] == bench_hash and job["trial"] == trial.id and
            job["try"] == record["try"] == 1 and not record.get("void_tries"), "wrong plan or retry")
    require(record["valid"], f"not judged: {'; '.join(record['problems'])[:200]}")  # one that was stopped says no more
    config = record["config"]
    require(config["name"] == "offline" and not any(config[k] for k in (
        "internet", "reach", "env", "secrets", "logins", "unsealed", "mount")), "unexpected solver access")
    world = folder / "world"
    raw = json.loads((world / "result.json").read_text())
    result = record["result"]
    case = load_case(trial.case)
    require(not record["problems"] and not record.get("void")
            and result["status"] == "ok" and not voids_of(result), "invalid or unjudged")
    require(raw["seed"] == result["seed"] == trial.seed and raw["case"] == result["case"] == case.id
            and raw["limit_s"] == result["limit_s"] == case.limit() and raw.get("score") == result.get("score"),
            "trial or score mismatch")
    clock = result["clock"]
    require(clock["mode"] == "realtime" and .95 <= clock["rtf"] <= 1.05 and not clock["lag_flagged"], "clock")
    duration = result["sim_time_s"]
    trace = replay(world, duration)
    ready = json.loads((world / "ready.json").read_text())
    players = dict(trial.players)
    require(set(manifest["solvers"]) == set(players) and all(ready.values()), "missing interface")
    if "sides" in result:
        channels = ready["tasks"]
        require(set(channels) == set(players) and len(set(channels.values())) == len(players), "tasks")
        require(set(result["sides"]) == set(record["sides"]) == set(players), "incomplete sides")
    seats = {}
    for view in case.sides():
        side = view.robot.entity
        outcome = result["sides"][side] if view.side else result
        if long_chains and view.tasks:
            check_long_chain(view.limits(), outcome.get("tasks"))
        seats[side] = seat(view, record["sides"][side] if view.side else record,
                           outcome, folder / (view.side or ""),
                           trace, duration)
    require(len({s["identity"] for s in seats.values()}) == len(players), "duplicate client")
    if case.id in ("drive", "idle"):
        drive = case.id == "drive"
        require(result["success"] is drive and (not drive or result["decided_t"] is not None),
                "scripted control verdict failed")
        expected = round(1 - 0.05 * (result["decided_t"] / result["limit_s"]), 4) if drive else 0
        require(result["score"]["value"] == expected
                and (seats["lead"]["path_m"] > 1 if drive else seats["lead"]["path_m"] < .02)
                and math.dist(trace[0]["courier"], trace[-1]["courier"]) > .5, "scripted control failed")
    elif case.id == "sv-race":
        require(result["outcome"] == "draw" and result["decided_by"] == "no_success", "race control failed")
    elif len(players) > 1:
        require(result["radio"]["sent"] == len(players), "missing radio send")
    return dict(trial=trial.id, run=job["id"], seats=seats,
                rtf=clock["rtf"], lag_ms=lateness(result), duration=duration, success=result.get("success"))


@contextmanager
def measure(folder, report):
    path = folder / "host.jsonl"
    with path.open("w") as stream:
        proc = subprocess.Popen([sys.executable, "-m", "rtb.testing.qualification_host"], stdin=subprocess.PIPE,
                                stdout=stream, start_new_session=True)
    try:
        deadline = time.monotonic() + 60
        while not path.stat().st_size and proc.poll() is None and time.monotonic() < deadline:
            time.sleep(.1)
        require(path.stat().st_size and not lines(path)[0]["before"], f"this machine is busy ({path})")
        yield
    finally:
        proc.stdin.close()
        try:
            require(proc.wait(timeout=90) == 0, "observer failed")
            _, *samples, after = lines(path)
            require(not after["after"], f"leaked resources {after}")
            require(samples and all(s["gpu"] for s in samples), "missing GPU measurements")
            report["host"] = dict(
                samples=len(samples), cpu_pct=max(s["cpu_pct"] for s in samples),
                memory_gb=max(s["memory_gb"] for s in samples), gpu_pct=max(s["gpu"]["util"] for s in samples),
                gpu_mb=max(s["gpu"]["used_mb"] for s in samples), temp_c=max(s["gpu"]["temp_c"] for s in samples),
                admission=admission(samples, report["at_once"]))
        except Exception as exc:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            report["errors"].append(f"{path.name}: {exc}")


def admission(samples, cap):
    """What the keeper let run of `cap`. `short_s`: the seconds in which fewer ran though a trial waited, by its
    reason."""
    seen = [s for s in samples if s.get("keeper") and s["keeper"]["states"]]
    if not seen:
        return None
    held = [sum(n for state, n in s["keeper"]["states"].items() if state != "Waiting") for s in seen]
    up = [s["keeper"]["states"].get("Up", 0) for s in seen]
    short = Counter()
    seconds = 0
    for s, n in zip(seen, held):
        if n < cap and (why := s["keeper"]["held_back"]):
            seconds += 1
            short.update({re.sub(r"\d+(\.\d+)?", "N", reason) for reason in why.values()})
    return dict(seconds=len(seen), held_mean=round(mean(held), 2), held_most=max(held), up_mean=round(mean(up), 2),
                up_most=max(up), share_last=seen[-1]["keeper"]["share"],
                frame_share=round(max(s["keeper"]["frame_share"] for s in seen), 3),
                cpu_pct_mean=round(mean(s["cpu_pct"] for s in seen), 1),
                gpu_pct_mean=round(mean(s["gpu"]["util"] for s in seen), 1),
                short_s=seconds, short_why=dict(short.most_common(8)))


def summarize(rows):
    """How many solvers' windows overlapped: a lower bound on the worlds live at once."""
    events = []
    cameras = []
    for row in rows:
        seats = row["seats"].values()
        events.extend([(min(s["start"] for s in seats), 1), (max(s["end"] for s in seats), -1)])
        cameras.extend(s["camera"] for s in seats if s["camera"])
    active = peak = 0
    for _, change in sorted(events):
        active += change
        peak = max(peak, active)
    return dict(trials=len(rows), overlap=peak,
                frames=sum(c["frames"] for c in cameras), skipped=sum(c["skipped"] for c in cameras),
                worst_lag_ms=max((r["lag_ms"] for r in rows), default=None),
                worst_p95_ms=max((c["p95_ms"] for c in cameras), default=None),
                peak_ms=max((c["peak_ms"] for c in cameras), default=None))


def qualify(suite, at_once, out, *, long_chains=False, hold_s=0.0, missions=(), copies=1):
    if at_once < 1 or copies < 1 or hold_s < 0:
        raise Refused("--at-once and --copies must be positive, and --hold no less than 0")
    if long_chains and hold_s:
        raise Refused("choose --long-chains or --hold")
    part = bool(missions) or copies > 1
    root = (out or Path("runs", f"qualify-{uuid.uuid4().hex[:10]}")).resolve()
    root.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    errors, rows = [], []
    report = dict(clean=False, at_once=at_once, long_chains=long_chains, hold_s=hold_s, missions=list(missions),
                  copies=copies, host={}, errors=errors, trials=rows)
    print(f"Qualification evidence in {root}", flush=True)
    try:
        bench = official(suite, missions, copies)
        report["hash"] = bench.hash
        report["suite_sha256"] = content_sha256(resolve_suite_bench(suite).parent)
        source = Path(__file__).with_name("qualification_client.py").read_text()
        command = ["python", "-c", source, json.dumps(products())]
        if long_chains:
            command.append("--long-chains")
        # Holding a control on would leave its claims unmade.
        quick = Solver(name="offline", command=[*command], internet=False)
        if hold_s:
            command += ["--hold", str(hold_s)]
        solver = Solver(name="offline", command=command, internet=False)
        with measure(root, report):
            for group in (bench,) if part else (bench, controls(root)):
                def check(trial, path):
                    try:
                        rows.append(audit(trial, path, group.hash, long_chains=long_chains))
                    except Exception as exc:
                        reason = f"{trial.id}: {type(exc).__name__} {exc}"
                        errors.append(reason)
                        return reason

                job = run(group, solver=solver if group is bench else quick, out=root / group.name, tui=False,
                          at_once=at_once, stop_on_void=True, check_record=check)
                report["tree"] = job.tree
                require(not job.drained and not errors, job.drained or "audit failed")
                require(not any((job.folder / "voids").iterdir()), "extra attempts")
                require({t.id for t in job.planned} <= {row["trial"] for row in rows}, "missing planned records")
        require(len(rows) == len({(r["run"], r["trial"]) for r in rows}) == len(B.plan(bench)) + (0 if part else 3),
                "missing or duplicate attempts")
        require(part or any(r["success"] is False for r in rows if r["trial"] in {t.id for t in B.plan(bench)}),
                "no ordinary suite failure")
    except Exception as exc:
        errors.append(f"{type(exc).__name__} {exc}")
    report["host"].update(summarize(rows))
    if not errors and not min(2, at_once) <= report["host"]["overlap"] <= at_once:
        errors.append(f"it had {report['host']['overlap']} overlapping trials at cap {at_once}")
    report["elapsed_s"] = round(time.monotonic() - started, 2)
    if not errors:
        report["clean"] = True
        report["trials_per_machine_hour"] = round(3600 * len(rows) / report["elapsed_s"], 2)
    (root / "qualification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "trials"}, indent=2))
    return 2 if errors else 0
