"""HuggingFace / LeRobot v2.1 Dataset Exporter (`rtb/integrations/lerobot.py`).

Converts any RTB trial folder, run folder (multiple trials), or list of trials into a standard
LeRobot v2.1 dataset layout ready for ACT, Diffusion Policy, or OpenPI (pi0) training:
  <out_dir>/
    meta/info.json         # schema, fps, robot_type, episode/frame counts, feature shapes
    meta/episodes.jsonl    # per-episode task, length, success, score, peak_partial
    meta/tasks.jsonl       # unique natural-language task instructions (`case.say`)
    meta/stats.json        # per-channel min/max/mean/std normalization statistics
    data/chunk-000/episode_000000.parquet (when pyarrow installed) or .jsonl
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ..exits import Refused


def _discover_trial_dirs(sources: Sequence[str | Path]) -> list[Path]:
    found: list[Path] = []
    for raw in sources:
        p = Path(raw).resolve()
        if not p.is_dir():
            raise Refused(f"no trial or run directory at {p}")
        if (p / "result.json").is_file() or (p / "world" / "result.json").is_file():
            found.append(p)
        else:
            # Batch run directory: collect every child trial folder with a result.json
            subs = sorted(
                d for d in p.iterdir()
                if d.is_dir() and ((d / "result.json").is_file() or (d / "world" / "result.json").is_file())
            )
            found.extend(subs)
    if not found:
        raise Refused(f"no trial folders with result.json found under {[str(s) for s in sources]}")
    return found


def _extract_action_vec(cmd: dict[str, Any], joint_order: list[str] | None = None) -> list[float]:
    """Encode any RTB command dict into a clean numeric vector preserving joint commands, Ackermann, grip & twist."""
    c = cmd.get("command") if isinstance(cmd.get("command"), dict) else cmd
    if not isinstance(c, dict):
        return [0.0] * (len(joint_order) if joint_order else 6)
    verb = str(c.get("verb", ""))
    # Explicit joint commands (`set_joints`)
    if verb == "set_joints" and isinstance(c.get("joints"), dict):
        jmap = c["joints"]
        if joint_order:
            return [float(jmap.get(k, 0.0)) for k in joint_order]
        vals = [float(v) for _, v in sorted(jmap.items())[:6] if isinstance(v, (int, float))]
        while len(vals) < 6:
            vals.append(0.0)
        return vals[:6]
    # LeRobot send_action (joint degrees or base vel)
    if "x.vel" in c or "shoulder_pan.pos" in c or any(k.endswith(".pos") for k in c):
        if joint_order:
            return [float(c.get(f"{k}.pos", c.get(k, 0.0))) for k in joint_order]
        vals = []
        for k in ("x.vel", "y.vel", "theta.vel", "shoulder_pan.pos", "shoulder_lift.pos", "gripper.pos"):
            vals.append(float(c.get(k, 0.0)))
        return vals
    if verb == "drive_ackermann":
        return [float(c.get("speed", 0.0)), float(c.get("steer", 0.0)), 0.0, 0.0, 0.0, 0.0]
    vx = float(c.get("vx", c.get("v", c.get("x", 0.0))))
    vy = float(c.get("vy", c.get("y", 0.0)))
    wz = float(c.get("yaw_rate", c.get("wz", c.get("w", c.get("z", 0.0)))))
    vz = float(c.get("vz", 0.0))
    grip = float(c["amount"]) if "amount" in c else (1.0 if c.get("close") else 0.0)
    return [vx, vy, wz, grip, vz, 0.0]


def export_lerobot_dataset(
    sources: str | Path | Sequence[str | Path],
    out_dir: str | Path,
    *,
    repo_id: str = "local/rtb-dataset",
    fps: int = 20,
    success_only: bool = False,
    copy_images: bool = True,
) -> dict[str, Any]:
    """Export one or more RTB trial/run directories into a LeRobot v2.1 dataset directory."""
    src_list = [sources] if isinstance(sources, (str, Path)) else list(sources)
    trial_dirs = _discover_trial_dirs(src_list)

    out = Path(out_dir).resolve()
    meta_dir = out / "meta"
    data_dir = out / "data" / "chunk-000"
    meta_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    try:
        import pyarrow as pa  # type: ignore[import-not-found]
        import pyarrow.parquet as pq  # type: ignore[import-not-found]

        use_parquet = True
    except Exception:  # noqa: BLE001
        pa = pq = None
        use_parquet = False

    tasks_index: dict[str, int] = {}
    episodes_meta: list[dict[str, Any]] = []
    all_states: list[list[float]] = []
    all_actions: list[list[float]] = []
    camera_shapes: dict[str, tuple[int, int]] = {}  # cam_name -> (H, W)
    camera_pixel_samples: dict[str, list[np.ndarray]] = {}
    robot_type = "unknown"
    total_frames = 0
    written_files: list[str] = []

    from ..record.reader import TrialRecord, read_jsonl

    for ep_idx, tdir in enumerate(trial_dirs):
        rec = TrialRecord.load(tdir)
        world_dir = rec.world_dir()
        res = rec.world_result
        if success_only and not rec.success:
            continue

        trial_meta = rec.trial_meta
        case_meta = trial_meta.get("case") if isinstance(trial_meta.get("case"), dict) else {}
        task_text = str(case_meta.get("say") or rec.case_id or tdir.name)
        if task_text not in tasks_index:
            tasks_index[task_text] = len(tasks_index)
        task_id = tasks_index[task_text]
        robot_type = str(rec.robot_name or robot_type)

        # Build aligned state timeline from trace.jsonl + commands.jsonl + predicates.jsonl
        trace_rows = read_jsonl(world_dir / "trace.jsonl")
        cmd_rows = read_jsonl(world_dir / "commands.jsonl")
        pred_rows = read_jsonl(world_dir / "predicates.jsonl")

        # Fallback: if trace.jsonl is sparse, synthesize from poses.jsonl or single terminal frame
        if not trace_rows:
            pose_rows = [r for r in read_jsonl(world_dir / "poses.jsonl") if "t" in r]
            for pr in pose_rows:
                p: list[Any] | None = None
                if isinstance(pr.get("robot"), (list, tuple)) and len(pr["robot"]) >= 3:
                    p = list(pr["robot"][:3])
                elif isinstance(pr.get("robots"), dict) and pr["robots"]:
                    first_r = next(iter(pr["robots"].values()))
                    if isinstance(first_r, (list, tuple)) and len(first_r) >= 3:
                        p = list(first_r[:3])
                elif isinstance(pr.get("bodies"), list) and pr["bodies"]:
                    first_b = pr["bodies"][0]
                    if isinstance(first_b, (list, tuple)) and len(first_b) >= 3:
                        p = list(first_b[:3])
                elif isinstance(pr.get("bodies"), dict) and pr["bodies"]:
                    first_b = next(iter(pr["bodies"].values()))
                    if isinstance(first_b, (list, tuple)) and len(first_b) >= 3:
                        p = list(first_b[:3])
                trace_rows.append({"t": pr["t"], "pos": {"robot": p or [0.0, 0.0, 0.0]}})
        if not trace_rows:
            trace_rows = [{"t": 0.0, "pos": {"robot": [0.0, 0.0, 0.0]}}]

        pred_by_t = [(float(r.get("t", 0.0)), float(r.get("rho", 0.0))) for r in pred_rows if isinstance(r.get("rho"), (int, float))]
        cmd_by_t = [(float(r.get("t", 0.0)), _extract_action_vec(r)) for r in cmd_rows]

        ep_rows: list[dict[str, Any]] = []
        cmd_ptr = 0
        pred_ptr = 0
        last_act = [0.0] * 6
        prev_pos = [0.0, 0.0, 0.0]
        prev_t = 0.0
        n_frames = len(trace_rows)

        for fi, tr in enumerate(trace_rows):
            t = float(tr.get("t", fi / max(1, fps)))
            pos_map = tr.get("pos") or {}
            p = list(pos_map.get("robot") or next(iter(pos_map.values()), [0.0, 0.0, 0.0]))
            while len(p) < 3:
                p.append(0.0)
            dt = max(1e-3, t - prev_t) if fi > 0 else 1.0 / max(1, fps)
            vel = [(p[j] - prev_pos[j]) / dt for j in range(3)] if fi > 0 else [0.0, 0.0, 0.0]
            prev_pos, prev_t = list(p), t

            while cmd_ptr < len(cmd_by_t) and cmd_by_t[cmd_ptr][0] <= t + 1e-6:
                last_act = cmd_by_t[cmd_ptr][1]
                cmd_ptr += 1

            rho = 0.0
            while pred_ptr < len(pred_by_t) and pred_by_t[pred_ptr][0] <= t + 1e-6:
                rho = pred_by_t[pred_ptr][1]
                pred_ptr += 1

            state_vec = [round(float(x), 5) for x in (*p[:3], *vel[:3])]
            act_vec = [round(float(x), 5) for x in last_act]
            done = fi == n_frames - 1
            reward = float((res.get("score") or {}).get("value", 0.0)) if done else 0.0

            all_states.append(state_vec)
            all_actions.append(act_vec)
            ep_rows.append({
                "observation.state": state_vec,
                "action": act_vec,
                "timestamp": round(t, 4),
                "episode_index": len(episodes_meta),
                "frame_index": fi,
                "index": total_frames + fi,
                "task_index": task_id,
                "next.reward": round(reward, 4),
                "next.done": done,
                "stl_rho": round(rho, 4),
            })

        real_ep_idx = len(episodes_meta)
        if use_parquet and pa is not None and pq is not None:
            out_file = data_dir / f"episode_{real_ep_idx:06d}.parquet"
            pq.write_table(pa.Table.from_pylist(ep_rows), out_file)
        else:
            out_file = data_dir / f"episode_{real_ep_idx:06d}.jsonl"
            out_file.write_text("\n".join(json.dumps(r) for r in ep_rows) + "\n", encoding="utf-8")
        written_files.append(str(out_file.relative_to(out)))

        # Auto-ingest synchronized camera images (.png/.jpg/.jpeg) from eyes/ when copy_images=True
        if copy_images:
            imgs_by_cam: dict[str, list[Path]] = {}
            for img_p in rec.eye_images():
                imgs_by_cam.setdefault(img_p.parent.name, []).append(img_p)
            if imgs_by_cam:
                from PIL import Image

                for cname, imgs in sorted(imgs_by_cam.items()):
                    dest_img = out / "images" / f"observation.images.{cname}" / f"episode_{real_ep_idx:06d}"
                    dest_img.mkdir(parents=True, exist_ok=True)
                    for p_src in imgs:
                        shutil.copy2(p_src, dest_img / p_src.name)
                    stride = max(1, len(imgs) // 16)
                    for p_src in imgs[::stride]:
                        with Image.open(p_src) as im:
                            arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
                            camera_shapes[cname] = (int(arr.shape[0]), int(arr.shape[1]))
                            camera_pixel_samples.setdefault(cname, []).append(arr.reshape(-1, 3))

        total_frames += n_frames
        episodes_meta.append({
            "episode_index": real_ep_idx,
            "tasks": [task_text],
            "length": n_frames,
            "success": bool(res.get("success")),
            "score": float((res.get("score") or {}).get("value", 0.0)),
            "peak_partial": float((res.get("partial") or {}).get("peak_progress", (res.get("score") or {}).get("progress", 0.0))),
            "source_trial": str(tdir),
        })

    # Write LeRobot v2.1 meta files (`tasks.jsonl`, `episodes.jsonl`, `stats.json`, `info.json`)
    (meta_dir / "tasks.jsonl").write_text(
        "\n".join(json.dumps({"task_index": idx, "task": txt}) for txt, idx in tasks_index.items()) + "\n",
        encoding="utf-8",
    )
    (meta_dir / "episodes.jsonl").write_text(
        "\n".join(json.dumps(e) for e in episodes_meta) + "\n",
        encoding="utf-8",
    )

    def _channel_stats(mat: list[list[float]]) -> dict[str, list[float]]:
        if not mat:
            return {"min": [], "max": [], "mean": [], "std": []}
        arr = np.asarray(mat, dtype=float)
        return {
            "min": [round(float(x), 5) for x in arr.min(axis=0)],
            "max": [round(float(x), 5) for x in arr.max(axis=0)],
            "mean": [round(float(x), 5) for x in arr.mean(axis=0)],
            "std": [round(float(x), 5) for x in np.maximum(arr.std(axis=0), 1e-6)],
        }

    stats: dict[str, Any] = {
        "observation.state": _channel_stats(all_states),
        "action": _channel_stats(all_actions),
    }
    for cname, samples in sorted(camera_pixel_samples.items()):
        if samples:
            cat = np.concatenate(samples, axis=0)
            stats[f"observation.images.{cname}"] = {
                "min": [round(float(x), 5) for x in cat.min(axis=0)],
                "max": [round(float(x), 5) for x in cat.max(axis=0)],
                "mean": [round(float(x), 5) for x in cat.mean(axis=0)],
                "std": [round(float(x), 5) for x in np.maximum(cat.std(axis=0), 1e-6)],
            }
    (meta_dir / "stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")

    data_ext = "parquet" if use_parquet else "jsonl"
    features: dict[str, Any] = {
        "observation.state": {"dtype": "float32", "shape": [6], "names": ["x", "y", "z", "vx", "vy", "vz"]},
        "action": {"dtype": "float32", "shape": [6], "names": ["a0", "a1", "a2", "a3", "a4", "a5"]},
        "timestamp": {"dtype": "float32", "shape": [1]},
        "next.reward": {"dtype": "float32", "shape": [1]},
        "next.done": {"dtype": "bool", "shape": [1]},
        "stl_rho": {"dtype": "float32", "shape": [1]},
    }
    for cname, (ch, cw) in sorted(camera_shapes.items()):
        features[f"observation.images.{cname}"] = {
            "dtype": "image",
            "shape": [3, ch, cw],
            "names": ["channel", "height", "width"],
        }
    info = {
        "codebase_version": "v2.1",
        "repo_id": repo_id,
        "robot_type": robot_type,
        "fps": int(fps),
        "total_episodes": len(episodes_meta),
        "total_frames": total_frames,
        "total_tasks": len(tasks_index),
        "data_format": data_ext,
        "data_path": f"data/chunk-{{episode_chunk:03d}}/episode_{{episode_index:06d}}.{data_ext}",
        "cameras": sorted(camera_shapes.keys()),
        "features": features,
    }
    (meta_dir / "info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")

    return {
        "ok": True,
        "out_dir": str(out),
        "format": data_ext,
        "robot_type": robot_type,
        "episodes": len(episodes_meta),
        "frames": total_frames,
        "tasks": len(tasks_index),
        "cameras": sorted(camera_shapes.keys()),
        "files": written_files,
        "info_json": str(meta_dir / "info.json"),
    }
