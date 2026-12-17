"""Time the same moving poses across renderer builds and measure raw pixel differences."""

import argparse
from contextlib import closing
import json
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np
from PIL import Image

from probe import load_backend


def capture(number, seed):
    from rtb.core.case import load_case
    from rtb.mujoco.plant import MujocoPlant
    from rtb.render.place_service import model_bytes, scene_key

    case = next(Path("suites/standard/cases").glob(f"task-{number:02d}-*.yaml"))
    with closing(MujocoPlant(render=False, direct_dev=True)) as plant:
        plant.reset(load_case(case), seed)
        eye = plant.eyes["robot"]
        model = model_bytes(plant.model).tobytes()
        hide = sorted(eye.lens_housing())
        key = scene_key(model, hide)
        front = {k: eye.cfg[k] for k in ("width", "height", "fovy", "depth")}
        if number == 6:
            for arm, delta in (("left", [.08, .04, -.06]), ("right", [-.08, -.04, -.04])):
                x, y, z = map(float, np.asarray(plant.observe()["hands"][arm]) + delta)
                for cmd in (dict(verb="move_hand_to", arm=arm, x=x, y=y, z=z),
                            dict(verb="grip", arm=arm, close=arm == "left")):
                    result = plant.command(cmd)
                    if not result["ok"]:
                        raise RuntimeError(result)
        frames = []
        for i in range(12):
            if i:
                plant.step(.1)
            configs = [front, *eye.adapter.camera_views()]
            poses = [eye.pose(), *eye.adapter.view_poses()]
            views = [dict(cfg, pose=list(pose)) for cfg, pose in zip(configs, poses, strict=True)]
            d = plant.data
            frames.append(dict(key=key, views=views, qpos=d.qpos.tolist(), t=float(d.time),
                               mocap_pos=d.mocap_pos.tolist() or None, mocap_quat=d.mocap_quat.tolist() or None))
        return model, hide, frames


def replay(out, module, snapshots):
    service = load_backend(module)
    from rtb.render.place_service import PlacePool

    def measure(name, plan, n):
        ms = []
        for i in range(n + 10):
            frame = plan[i % len(plan)]
            start = time.monotonic_ns()
            pool.draw(**frame)
            ms.append((time.monotonic_ns() - start) / 1e6)
        timings[name] = ms[10:]
        print(out.name, name, "median and p95 (ms)", np.percentile(ms[10:], [50, 95]), flush=True)

    out.mkdir()
    timings = {}
    differences = []
    with closing(PlacePool()) as pool:
        for model, hide, frames in snapshots:
            meta = pool.acquire(frames[0]["key"], model, hide)
            if "Filament" not in meta["gl"]:
                raise RuntimeError(meta)
        a, b, panda = (frames for _, _, frames in snapshots)
        measure("aloha", [f for pair in zip(a, b, strict=True) for f in pair], 100)
        measure("panda", panda, 50)
        measure("mixed", [f for pair in zip(a, panda, strict=True) for f in pair], 50)
        for i, group in enumerate(zip(a, b, panda, strict=True)):
            for rig, frame in zip("ABP", group, strict=True):
                _, planes = pool.draw(**frame)
                if len(planes) != len(frame["views"]) + 1 or not np.isfinite(planes[-1]).all():
                    raise ValueError("Missing planes or invalid depth")
                name = f"{rig}{i}"
                if i in (0, 10):
                    Image.fromarray(np.hstack(planes[:-1])).save(out / f"{name}.png")
                reference = out.parent / "stock" / f"{name}.npz"
                if out.name == "stock":
                    np.savez(reference, *planes)
                    continue
                with np.load(reference) as original:
                    for j, plane in enumerate(planes):
                        ref = original[f"arr_{j}"]
                        if ref.shape != plane.shape or ref.dtype != plane.dtype:
                            raise ValueError("Changed sensor format")
                        rgb = plane.ndim == 3
                        delta = np.abs(ref.astype(np.float32) - plane)
                        differences.append(dict(frame=name, plane=j, rgb=rgb, mae=float(delta.mean()),
                                                maximum=float(delta.max()), samples=delta.size,
                                                outliers=int((delta > (8 if rgb else .001)).sum())))
    for rgb in (True, False):
        rows = [d for d in differences if d["rgb"] == rgb]
        if rows:
            print(out.name, "RGB" if rgb else "depth (m)", "mean absolute error, max, outliers, samples",
                  np.mean([d["mae"] for d in rows]), max(d["maximum"] for d in rows),
                  sum(d["outliers"] for d in rows), sum(d["samples"] for d in rows))
    data = dict(ms=timings, readback_retries=service.readback_retries, differences=differences)
    (out / "results.json").write_text(json.dumps(data, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new result directory")
    parser.add_argument("--module", type=Path, required=True)
    args = parser.parse_args()
    module = args.module.resolve(strict=True)
    args.output.mkdir(parents=True)
    snapshots = [capture(6, 0), capture(6, 1), capture(5, 0)]
    for name, backend in (("stock", None), ("prototype", module), ("repeat", None)):
        child = mp.get_context("spawn").Process(target=replay, args=(args.output / name, backend, snapshots))
        child.start()
        child.join()
        if child.exitcode:
            raise RuntimeError(f"{name} replay failed with exit code {child.exitcode}")


if __name__ == "__main__":
    main()
