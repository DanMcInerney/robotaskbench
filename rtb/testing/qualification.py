"""Release qualification. The production run owns all leases, clocks, boxes and verdicts."""

from __future__ import annotations

import hashlib
import json
import math
import shlex
import subprocess
import sys
import time
import uuid
from contextlib import contextmanager
from itertools import pairwise
from pathlib import Path

import yaml

from ..bench import bench as B
from ..bench.hosts import SSH_OPTIONS, hosts_from
from ..bench.run import Left, run
from ..bench.suites import resolve_suite_bench, suite_info
from ..box.solver import Solver
from ..core.case import load_case
from ..core.categories import has_camera
from ..core.voids import camera_minimum, voids_of
from ..exits import Refused
from ..hosts.realtime.asks import CameraAsk
from ..render.camera import RAW_RECORD_HZ


# The client exercised by each standard seat. Generic ROS and ZMQ adapters establish
# interoperability at that boundary only, without asserting vendor SDK parity.
CLIENTS = {
    "so101": "LeRobot follower over SSH", "b601": "LeRobot follower over SSH",
    "lekiwi": "LeKiwiClient", "microduck": "aiortc", "aloha": "pyzmq",
    "dexi3": "MAVSDK", "scout_drone": "MAVSDK",
    "turtlebot3": "rclpy", "stretch3": "rclpy", "franka_panda": "rclpy",
    "delivery_rover": "rclpy", "unitree_go2": "rclpy", "unitree_g1": "rclpy",
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def official(suite):
    path = resolve_suite_bench(suite)
    require(path is not None, f"cannot resolve the official suite {suite}")
    # The bench hash alone cannot detect changed cases or worlds it names.
    digest = hashlib.sha256()
    for member in sorted([*path.parent.rglob("*.yaml"), *path.parent.rglob("*.xml")]):
        digest.update(member.relative_to(path.parent).as_posix().encode() + b"\0" + hashlib.sha256(member.read_bytes()).digest())
    require(digest.hexdigest() == suite_info(suite)["suite_sha256"] ==
            "bce8ce285fd1d31298ea809577ad74568aee123a9d36dd813e66ec35dad3058b",
            f"review changed suite content {digest.hexdigest()}")
    bench = B.load(path)
    plan = B.plan(bench)
    identity = (bench.hash, len({t.case for t in plan}), {t.seed for t in plan},
                len(plan), sum(len(t.players) for t in plan))
    require(identity == ("d75618adb0adf8b2", 40, {0, 1}, 80, 88), f"review changed suite identity {identity}")
    return bench


def controls(directory):
    """Keep canaries outside the published suite. Both have the same grading and a moving peer."""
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


def camera(view, result, directory, duration):
    cam = result["plant"].get("camera")
    if not has_camera(view, sealed=True):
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
        if view.robot.name == "microduck":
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


def seat(view, record, result, directory, trace, duration, actions):
    require(record["network"] == "none" and record["valid"] and record["agent_exit"] == 0
            and not record["solver_faults"] and not record["problems"], f"{view.side or 'robot'} client failed")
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
        require(read["observed"].get("depth") and read["observed"].get("views") == 3,
                "ALOHA must deliver three color cameras and aligned depth")
    commands = result["commands_sent"]
    if name in {"aloha", "franka_panda", "stretch3", "unitree_g1", "unitree_go2", "delivery_rover"}:
        # A radio send and zero-speed stops may be counted even if no motion command arrived.
        verb = "grip" if name in {"aloha", "franka_panda"} else "move_by_speed"
        require(commands and commands >= 5 and any(
            a.get("robot") == entity and a.get("ok") and a.get("cmd", {}).get("verb") == verb
            for a in actions), f"{entity} missing native {verb} commands")
    if name in {"so101", "b601", "franka_panda", "aloha"}:
        require(any(math.dist(p["hand"], trace[0]["hand"]) > .001 for p in trace), "stationary arm")
    if name in {"lekiwi", "turtlebot3", "delivery_rover", "stretch3", "unitree_g1", "unitree_go2"}:
        if view.id != "idle":
            require(result["path_m"] > .02, f"{entity} did not move")
    return dict(identity=start["identity"], robot=name, observed=read["observed"], claims=len(claims),
                commands=commands, path_m=result["path_m"], score=result["score"]["value"],
                start=record["agent_started_at"], end=record["agent_started_at"] + record["agent_wall_s"],
                camera=camera(view, result, directory, duration))


def check_long_chain(limits, tasks):
    """Use the referee's per-task record. A long total duration can hide an early claim or an expired assignment."""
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
    config = record["config"]
    require(config["name"] == "offline" and not any(config[k] for k in (
        "internet", "reach", "env", "secrets", "logins", "unsealed", "mount")), "unexpected solver access")
    world = folder / "world"
    raw = json.loads((world / "result.json").read_text())
    result = record["result"]
    case = load_case(trial.case)
    require(record["valid"] and not record["problems"] and not record.get("void")
            and result["status"] == "ok" and not voids_of(result), "invalid or unjudged")
    require(raw["seed"] == result["seed"] == trial.seed and raw["case"] == result["case"] == case.id
            and raw["limit_s"] == result["limit_s"] == case.limit() and raw.get("score") == result.get("score"),
            "trial or score mismatch")
    clock = result["clock"]
    require(clock["mode"] == "realtime" and .95 <= clock["rtf"] <= 1.05 and not clock["lag_flagged"], "clock")
    duration = result["sim_time_s"]
    trace = replay(world, duration)
    actions = lines(world / "commands.jsonl")
    ready = json.loads((world / "ready.json").read_text())
    players = dict(trial.players)
    require(set(manifest["solvers"]) == set(players) and all(ready.values()), "missing interface")
    if "sides" in result:
        for field in ("tasks", "ready"):
            endpoints = ready[field]
            require(set(endpoints) == set(players) and len(set(endpoints.values())) == len(players), field)
        require(set(result["sides"]) == set(record["sides"]) == set(players), "incomplete sides")
    seats = {}
    for view in case.sides():
        side = view.robot.entity
        outcome = result["sides"][side] if view.side else result
        if long_chains and view.tasks:
            check_long_chain(view.limits(), outcome.get("tasks"))
        seats[side] = seat(view, record["sides"][side] if view.side else record,
                           outcome, folder / (view.side or ""),
                           trace, duration, actions)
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
    return dict(trial=trial.id, machine=record["machine_name"], attempt=record["attempt_id"], seats=seats,
                rtf=clock["rtf"], duration=duration, slot=record.get("slot"), success=result.get("success"))


@contextmanager
def measure(hosts, folder, report):
    """One sampler per selected host. The worker closes its slots before we inventory Docker again."""
    observers = []
    try:
        for i, host in enumerate(hosts):
            module = "rtb.testing.qualification_host"
            command = [sys.executable, "-m", module] if host.here else [
                "ssh", *SSH_OPTIONS, host.name,
                f"cd -- {shlex.quote(host.checkout)} && exec .venv/bin/python -m {module}"]
            path = folder / f"host-{i}.jsonl"
            with path.open("w") as stream:
                proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=stream, start_new_session=True)
            observers.append((proc, path, host))
        deadline = time.monotonic() + 60
        for proc, path, host in observers:
            while not path.stat().st_size and proc.poll() is None and time.monotonic() < deadline:
                time.sleep(.1)
            require(path.stat().st_size and not lines(path)[0]["before"], f"host unavailable or busy ({path})")
        yield
    finally:
        for proc, _, _ in observers:
            proc.stdin.close()
        for proc, path, host in observers:
            try:
                require(proc.wait(timeout=90) == 0, "observer failed")
                before, *samples, after = lines(path)
                require(not after["after"], f"leaked resources {after}")
                require(samples and all(s["gpu"] for s in samples), "missing GPU measurements")
                report["hosts"][before["name"] if host.here else host.name] = dict(
                    clean=True, samples=len(samples), cpu_pct=max(s["cpu_pct"] for s in samples),
                    memory_gb=max(s["memory_gb"] for s in samples), gpu_pct=max(s["gpu"]["util"] for s in samples),
                    gpu_mb=max(s["gpu"]["used_mb"] for s in samples), temp_c=max(s["gpu"]["temp_c"] for s in samples))
            except Exception as exc:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
                report["errors"].append(f"{path.name}: {exc}")


def summarize(rows):
    """Overlap of actual solver windows, a lower bound on simultaneous live worlds."""
    events = []
    cameras = []
    slots = []
    for row in rows:
        seats = row["seats"].values()
        events.extend([(min(s["start"] for s in seats), 1), (max(s["end"] for s in seats), -1)])
        cameras.extend(s["camera"] for s in seats if s["camera"])
        if row["slot"]:
            slots.append(row["slot"]["id"])
    active = peak = 0
    for _, change in sorted(events):
        active += change
        peak = max(peak, active)
    return dict(trials=len(rows), overlap=peak, slots=len(set(slots)), reused=len(slots) - len(set(slots)),
                frames=sum(c["frames"] for c in cameras), skipped=sum(c["skipped"] for c in cameras),
                worst_p95_ms=max((c["p95_ms"] for c in cameras), default=None),
                peak_ms=max((c["peak_ms"] for c in cameras), default=None))


def qualify(suite, on, per_host, out, *, long_chains=False):
    if per_host < 1:
        raise Refused("--per-host must be positive")
    hosts = hosts_from(on)
    root = (out or Path("runs", f"qualify-{uuid.uuid4().hex[:10]}")).resolve()
    root.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    errors, rows = [], []
    report = dict(clean=False, per_host=per_host, long_chains=long_chains, hosts={}, errors=errors, trials=rows)
    print(f"Qualification evidence in {root}", flush=True)
    try:
        bench = official(suite)
        report["hash"] = bench.hash
        report["suite_sha256"] = suite_info(suite)["suite_sha256"]
        source = Path(__file__).with_name("qualification_client.py").read_text()
        command = ["python", "-c", source]
        if long_chains:
            command.append("--long-chains")
        solver = Solver(name="offline", command=command, internet=False)
        with measure(hosts, root, report):
            for group in (bench, controls(root)):
                def check(trial, path):
                    try:
                        rows.append(audit(trial, path, group.hash, long_chains=long_chains))
                    except Exception as exc:
                        reason = f"{trial.id}: {type(exc).__name__} {exc}"
                        errors.append(reason)
                        return reason

                job = run(group, solver=solver, on=on, out=root / group.name, tui=False,
                          per_host=per_host, stop_on_void=True, check_record=check)
                report["tree"] = job.tree
                require(not job.drained and not errors, job.drained or "audit failed")
                require(len(job.machines) == len(hosts) and all(isinstance(m, Left) and m.why == "it said bye"
                        for m in job.machines.values()) and all(p.poll() == 0 for p in job.procs.values())
                        and not (job.here_thread and job.here_thread.is_alive()), "incomplete worker shutdown")
                require(not any((job.folder / "voids").iterdir()), "extra attempts")
                require({t.id for t in job.planned} <= {row["trial"] for row in rows}, "missing planned records")
        require(len(rows) == len({r["attempt"] for r in rows}) == 75, "missing or duplicate attempts")
        require(len(report["hosts"]) == len(hosts) and set(report["hosts"]) == {r["machine"] for r in rows},
                "incomplete fleet")
        require(any(r["success"] is False for r in rows if r["trial"] in {t.id for t in B.plan(bench)}),
                "no ordinary suite failure")
    except Exception as exc:
        errors.append(f"{type(exc).__name__} {exc}")
    for machine, metrics in report["hosts"].items():
        metrics.update(summarize([r for r in rows if r["machine"] == machine]))
        if not errors and not min(2, per_host) <= metrics["overlap"] <= per_host:
            errors.append(f"{machine} had {metrics['overlap']} overlapping trials at cap {per_host}")
    report["elapsed_s"] = round(time.monotonic() - started, 2)
    if not errors:
        report["clean"] = True
        report["trials_per_machine_hour"] = round(3600 * len(rows) / len(hosts) / report["elapsed_s"], 2)
    (root / "qualification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "trials"}, indent=2))
    return 2 if errors else 0
