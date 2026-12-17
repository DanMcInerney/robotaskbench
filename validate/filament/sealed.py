"""Load the ALOHA camera path in solver boxes with native clients, respecting normal admission and scoring."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
import os
from pathlib import Path
from threading import Barrier
import time

from rtb.box.network import WayOut
from rtb.core.voids import voids_of
from rtb.install import images
from rtb.keeper import client as keeper
from rtb.render import start
from rtb.trial import trial as seal

CASE = Path("suites/standard/cases/task-06-kitchen-bimanual-cleanup.yaml")

# Only this client runs inside the solver box. Check the actual images and their exposure times.
CLIENT = r"""
import base64, json, os, subprocess, sys, time
import cv2, numpy as np, zmq

def task(verb):
    return json.loads(subprocess.check_output(["rtb-task", verb]))

host = os.environ["ROBOT_HOST"]
ctx = zmq.Context.instance()
pull = ctx.socket(zmq.PULL)
pull.setsockopt(zmq.RCVTIMEO, 4000)
pull.connect(f"tcp://{host}:5556")
push = ctx.socket(zmq.PUSH)
push.setsockopt(zmq.SNDTIMEO, 3000)
push.connect(f"tcp://{host}:5555")
push.send_json({"stream_depth": True})
t0 = task("status")["t"]
seconds = int(sys.argv[1])
stamps, received, ages = [], [], []
next_command = 0
deadline = time.monotonic() + seconds + 5
while time.monotonic() < deadline:
    state = pull.recv_json()
    if "front_depth" not in state:
        continue
    received.append(time.monotonic())
    t = state["camera_t"]
    assert not stamps or t > stamps[-1]
    stamps.append(t)
    ages.append(state["t"] - t)
    assert 0 <= ages[-1] < 1
    for view in ("front", "wrist_left", "wrist_right", "front_depth"):
        data = base64.b64decode(state[view], validate=True)
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
        assert frame.max() > 0
        if view == "front_depth":
            assert frame.shape == (480, 640) and frame.dtype == np.uint16
        else:
            assert frame.shape == (480, 640, 3) and frame.dtype == np.uint8
    if t - stamps[0] >= next_command:
        position = 25. if next_command % 2 == 0 else 60.
        push.send_json({"left/gripper.pos": position, "right/gripper.pos": position})
        next_command += 1
    if t - stamps[0] >= seconds:
        break
assert stamps and stamps[-1] - stamps[0] >= seconds
assert task("status")["t"] - t0 >= seconds - .5
assert task("close")["ok"]
print(json.dumps(dict(first=received[0], last=received[-1], frames=len(stamps),
                      span=stamps[-1] - stamps[0], max_gap_s=max(np.diff(stamps)),
                      age_p95_ms=float(np.percentile(ages, 95) * 1000), exposures=stamps)))
"""


def kitchen_geometry():
    """Refuse a colour-only fallback before measuring. Compare the GPU scene with the same case on the host."""
    from rtb.core.case import load_case
    from rtb.mujoco.plant import MujocoPlant

    with closing(MujocoPlant(render=False, direct_dev=True)) as plant:
        plant.reset(load_case(CASE), 0)
        model = plant.model
        textures = [model.texture(i).name for i in range(model.ntex)]
        for material in ("floor_tiles_06", "marble_01", "white_stucco", "kitchen_wood", "interior_tiles"):
            if not any(name.startswith(f"pm_{material}_diff_") for name in textures):
                raise RuntimeError(f"Missing {material} in the kitchen. Populate RTB_CACHE/assets first.")
        if not any(name.startswith("ga_t_") for name in textures):
            raise RuntimeError("Missing kitchen prop textures. Check RTB_CACHE/assets.")
        return (model.ntex, model.nmesh)


def run_world(i, folder, gate, seconds):
    try:
        with seal.Trial(CASE, i % 2, folder, robot="aloha", way_out=WayOut(internet=False)) as trial:
            trial.box()
            if trial.line.device != "gpu:0":
                raise RuntimeError(f"Expected gpu:0, got {trial.line.device}")
            gate.wait(timeout=90)
            time.sleep(.1 * i / gate.parties)
            trial.start_clock()
            client = trial.run(["python", "-c", CLIENT, str(seconds)], timeout_s=seconds + 15)
            if client.returncode:
                raise RuntimeError(f"Client {i} exited {client.returncode}: {client.stderr[-1200:]}")
            sample = json.loads(client.stdout)
            result = trial.result(30)
    except BaseException:
        gate.abort()
        raise

    if not result:
        raise RuntimeError(f"Missing result for trial {i}")
    camera, clock = result["plant"]["camera"], result["clock"]
    drawn = {second: frames for second, _, frames, *_ in camera["seconds"]}
    whole = int(result["sim_time_s"])
    short = sum(drawn.get(second, 0) < 10 for second in range(whole))
    errors = voids_of(result)
    sample.update(camera=camera, clock=clock, short_seconds=short, voids=errors,
                  commands=result["commands_sent"], score=result["score"]["value"])
    (folder / "sample.json").write_text(json.dumps(sample, indent=2) + "\n")
    print(i, "client frames", sample["frames"], "age p95 (ms)", round(sample["age_p95_ms"], 1),
          "longest gap (ms)", round(1000 * sample["max_gap_s"]), "short seconds", short,
          "draw median (ms)", camera.get("draw_ms_median"), "RTF", clock["rtf"], "voids", errors, flush=True)
    image = images.filament_image()
    if (errors or clock["mode"] != "realtime" or clock["lag_flagged"] or not .95 <= clock["rtf"] <= 1.05
            or camera["hz"] != 10 or "Filament" not in camera["gl"] or (image and image not in camera["gl"])
            or sample["commands"] < 2 or not result["client_connected"]):
        raise RuntimeError(f"Invalid trial {i}, see {folder}")
    return sample


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for results and recorded frames")
    parser.add_argument("--worlds", nargs="+", required=True, type=int, help="successive concurrent loads")
    parser.add_argument("--seconds", type=int, default=15)
    args = parser.parse_args()
    if not images.TAG or not os.getenv("RTB_CACHE"):
        parser.error("Use a dedicated RTB_SEAL_TAG and RTB_CACHE for this experiment")
    if min(args.worlds) < 1 or args.seconds < 3 or args.seconds > 200:
        parser.error("Use positive world counts and 3 to 200 seconds of client time")
    out = args.output.resolve()
    out.mkdir(parents=True)
    geometry = kitchen_geometry()
    print("Kitchen textures and meshes", geometry, flush=True)
    seal.build()
    ask = seal.Trial(CASE, 0, out / "sample", robot="aloha", way_out=WayOut(internet=False)).ask()
    for index, count in enumerate(args.worlds):
        path = out / f"{index:02d}-{count}"
        path.mkdir()
        capacity = keeper.holds(ask)
        print("Requesting", count, "admission", capacity, flush=True)
        (path / "admission.json").write_text(json.dumps(capacity, indent=2) + "\n")
        if capacity["count"] < count:
            raise SystemExit("Requested concurrency unavailable. No trials started at this level.")
        gate = Barrier(count)
        with ThreadPoolExecutor(count) as workers:
            jobs = [workers.submit(run_world, i, path / str(i), gate, args.seconds) for i in range(count)]
            rows = [job.result() for job in jobs]
        overlap = min(r["last"] for r in rows) - max(r["first"] for r in rows)
        summary = dict(worlds=count, overlap_s=overlap, renderer=start.status("gpu:0"),
                       short_seconds=sum(row["short_seconds"] for row in rows), after=keeper.holds(ask))
        (path / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print("Common client time (s)", round(overlap, 2), "after", summary["after"], flush=True)
        scenes = (summary["renderer"] or {}).get("place_scenes", [])
        if not scenes or any((s["textures"], s["meshes"]) != geometry for s in scenes):
            raise SystemExit("Rendered scene differs from the host kitchen. Check the asset cache.")
        if overlap < args.seconds - 2 or summary["short_seconds"]:
            raise SystemExit("Insufficient overlap or camera rate. See individual samples.")


if __name__ == "__main__":
    main()
