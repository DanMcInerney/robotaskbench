"""`rtb video TRIAL -o OUT.mp4`: a film of a trial from its record: the scene from outside, the robot's camera, the
checks and the clock, faster where the robot stands and thinks."""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any, Iterator

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from ..bench import bench
from ..core.case import Case
from ..core.case_arg import CaseArg, resolve_case
from ..core.checks.stl import asked, labelled
from ..core.world import _map_file
from ..exits import Refused
from ..render.exposure import AutoExposure
from .inputs import fingerprint, goals_of
from .pictures import camera_folders, pictures
from .reader import TrialRecord
from .replay import Replay

# by its name, how far a view turns from the robot's heading and up, in degrees, and how far off it is
VIEWS = {"iso": (145.0, -40.0, 1.08), "overhead": (-90.0, -88.0, 1.15), "front": (180.0, -24.0, 1.15),
         "side": (-90.0, -22.0, 1.15)}
IDLE_SPEED, ACTIVE_SPEED = 12.0, 2.0  # how much faster than the world a still stretch plays, and one that moves
END_HOLD_S = 2.5  # how long the last picture stays

WHITE, GREY, NIGHT, SLATE = (240, 244, 250), (150, 165, 190), (14, 17, 23), (24, 30, 42)
GREEN, RED = (34, 197, 94), (239, 68, 68)


@dataclass
class VideoOptions:
    width: int = 1280
    height: int = 720
    fps: int = 24
    view: str = "iso"
    storyboard: Path | None = None
    bundle: Path | None = None


def for_video(meta: dict, bundle: Path | None) -> Case:
    """The case a recording was made of, by its fingerprint: never a guess from a name, a case id or a seed."""
    if "case" not in meta or "replay_sha256" not in meta:
        raise Refused("this folder holds no trial: its trial.json is missing or names no case")
    original, expected = Case.model_validate(meta["case"]), meta["replay_sha256"]
    if bundle is None:
        if not _map_file(original.world).is_file():
            raise FileNotFoundError(f"Missing recorded world {original.world}. Supply --bundle ORIGINAL.rtb")
        if fingerprint(original) != expected:
            raise Refused("The recorded case, world or assets changed. Supply --bundle ORIGINAL.rtb")
        return original
    run = meta.get("run") or {}
    for case, robot in {(row.case, None if row.is_multi_robot else row.robot)
                        for row in bench.plan(bench.load(bundle)) if row.seed == meta["seed"]}:
        candidate = resolve_case(CaseArg.from_root(case), robot=robot)
        candidate = candidate.with_limit(run.get("limit_override_s"), time_scale=run.get("time_scale"))
        if fingerprint(candidate) == expected:
            return candidate
    raise Refused(f"{bundle} does not match the recorded case, world and assets for {original.id} seed {meta['seed']}")


class _Camera:
    """The camera outside. It follows a robot that can go about."""

    def __init__(self, plant, case: Case, view: str):
        from ..mujoco.spectator import framing

        self.plant = plant
        self.focus, distance, heading = framing(plant, case)
        turn, up, farther = VIEWS[view]
        self.view = heading + turn, up, distance * farther
        robot = next(iter(plant.adapters.values()))
        self.robot = None if robot.fixed else robot
        self.finds_view = view != "overhead"
        self.held: tuple[float, float, float] | None = None
        self.t: float | None = None

    def pose(self) -> list[float]:
        from ..mujoco.spectator import clear_view, orbit

        view = self.view
        if self.robot is not None:
            t, at = self.plant.data.time, self.plant.data.xpos[self.robot.view.root] + [0.0, 0.0, 0.25]
            # by the trial's clock, whatever the film's speed
            self.focus = at if self.t is None else self.focus + (1 - math.exp((self.t - t) / 0.42)) * (at - self.focus)
            self.t = t
            if self.finds_view:  # it turns, or comes nearer, where a wall would hide the robot
                last, view = self.held, clear_view(self.plant, self.robot, self.focus, *view, self.held)
                if last is not None and last[:2] == view[:2]:  # it draws back slowly, and nears at once
                    view = (*view[:2], min(view[2], 0.85 * last[2] + 0.15 * view[2]))
                self.held = view
        azimuth, elevation, distance = view
        return orbit(self.focus, distance, azimuth, elevation)


def _schedule(replay: Replay, fps: int) -> Iterator[tuple[float, float]]:
    """The trial's time at each picture of the film, and the speed there."""
    times = replay.times
    moved = np.linalg.norm(np.diff(replay.bodies[:, :, :3], axis=0), axis=2).max(axis=1, initial=0.0)
    moving = np.minimum(1.0, moved / np.maximum(1e-3, np.diff(times)) / 0.04)  # at 4 cm/s, the full active speed
    t = times[0]
    while t < times[-1]:
        # the most within 1.5 s, so that the speed does not jump
        lo, hi = np.searchsorted(times, (t - 1.5, t + 1.5))
        busy = moving[max(0, lo - 1):hi].max(initial=0.0)
        speed = IDLE_SPEED + busy * (ACTIVE_SPEED - IDLE_SPEED)
        yield t, speed
        t += speed / fps
    yield times[-1], ACTIVE_SPEED


def checklist(goals: list, row: dict[str, Any]) -> list[tuple[str, bool]]:
    """Each thing that the goal of the row's task asks for or forbids, in words, and whether it was so in that row."""
    goal = goals[row.get("task", 1) - 1]
    wanted = dict(goal.nodes())
    return [(asked(leaf, wanted[leaf]), (row["leaves"][name] >= 0.0) is wanted[leaf])
            for name, leaf in labelled(goal).items() if name in row["leaves"]]


_font = cache(ImageFont.load_default)


def _sidebar(size: tuple[int, int], title: str, who: str, eye: Image.Image | None, checks: list[tuple[str, bool]],
             verdict: tuple[str, tuple[int, int, int]] | None) -> Image.Image:
    width, height = size
    bar = Image.new("RGB", size, NIGHT)
    draw = ImageDraw.Draw(bar)
    draw.text((16, 14), title, fill=WHITE, font=_font(17))
    draw.text((16, 38), who, fill=GREY, font=_font(11))
    inner, y = width - 32, 60
    box = (inner, round(inner * 0.72))
    if eye is not None:
        bar.paste(ImageOps.pad(eye, box, color=SLATE), (16, y))
    else:
        draw.rectangle((16, y, 16 + box[0], y + box[1]), fill=SLATE)
        draw.text((34, y + box[1] // 2 - 8), "No pictures from its camera", fill=GREY, font=_font(12))
    y += box[1] + 14
    draw.text((16, y), f"Checks: {sum(met for _, met in checks)} of {len(checks)}", fill=WHITE, font=_font(13))
    for words, met in checks[:(height - y - 90) // 20]:
        y += 20
        draw.ellipse((18, y + 4, 28, y + 14), fill=GREEN if met else GREY)
        draw.text((36, y + 1), words, fill=WHITE if met else GREY, font=_font(12))
    if verdict is not None:
        draw.rounded_rectangle((16, height - 62, 16 + inner, height - 18), radius=10, fill=SLATE, outline=verdict[1], width=2)
        draw.text((32, height - 50), verdict[0], fill=verdict[1], font=_font(15))
    return bar


def _latest(times: list[float], t: float) -> int:
    return max(0, bisect.bisect_right(times, t) - 1)


def _save_storyboard(path: Path, frames: list[Image.Image]) -> None:
    sheet = Image.new("RGB", (3 * 640, 2 * 360), NIGHT)
    for k, frame in enumerate(frames):
        sheet.paste(frame.resize((640, 360), Image.Resampling.LANCZOS), (k % 3 * 640, k // 3 * 360))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def render_trial_video(trial_dir: str | Path, out_mp4: str | Path, opts: VideoOptions = VideoOptions()) -> dict[str, Any]:
    from ..mujoco.plant import MujocoPlant
    from ..mujoco.spectator import Spectator

    run, out_path = Path(trial_dir).resolve(), Path(out_mp4).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rec = TrialRecord.load(run)
    case, seed = for_video(rec.trial_meta, opts.bundle), rec.trial_meta["seed"]
    success, score = rec.judged or (False, None)
    verdict = ("NOT JUDGED", GREY) if rec.judged is None else (
        f"{'PASSED' if success else 'FAILED'}  ·  score {score or 0.0:.2f}", GREEN if success else RED)
    title = case.id.replace("-", " ").title()
    solver = " + ".join(dict.fromkeys((rec.trial_meta.get("players") or {}).values())) or "solver"
    who = f"{' + '.join(view.robot.name for view in case.sides())}  ·  {solver}"
    side, rows = next(iter(rec.predicates().items()), ("", []))
    row_ts, goals = [row["t"] for row in rows], goals_of(case, seed, side) if rows else []
    # the first robot's that has a camera
    folder, eyes = next(((f, shown) for f in camera_folders(run) if (shown := pictures(f))), (run, []))
    eye_ts, eye, eye_file = [row["t"] for row in eyes], None, None

    plant = MujocoPlant(render=False, direct_dev=True)
    spectator = film = None
    try:
        plant.build(case, seed)
        replay = Replay(plant, run)
        spectator, camera = Spectator(plant), _Camera(plant, case, opts.view)
        exposure = AutoExposure()  # one, as a camera's own over its pictures
        bar = max(320, round(opts.width * 0.285))
        film = imageio_ffmpeg.write_frames(str(out_path), (opts.width, opts.height), fps=opts.fps, quality=None,
                                           macro_block_size=2, output_params=["-crf", "18", "-movflags", "+faststart"])
        film.send(None)
        schedule = list(_schedule(replay, opts.fps))
        picks = {round(k * (len(schedule) - 1) / 5) for k in range(6)} if opts.storyboard else set()
        board = []
        for i, (t, speed) in enumerate(schedule):
            replay.at(t)
            scene = spectator.look(camera.pose(), opts.width - bar, opts.height, exposure=exposure)
            if eyes and (file := folder / eyes[_latest(eye_ts, t)]["file"]) != eye_file:
                eye_file, eye = file, Image.open(file).convert("RGB")
            frame = Image.new("RGB", (opts.width, opts.height))
            frame.paste(Image.fromarray(scene))
            frame.paste(_sidebar((bar, opts.height), title, who, eye,
                                 checklist(goals, rows[_latest(row_ts, t)]) if rows else [],
                                 verdict if i == len(schedule) - 1 else None), (opts.width - bar, 0))
            draw = ImageDraw.Draw(frame)
            draw.rounded_rectangle((16, 14, 256, 46), radius=10, fill=NIGHT)
            draw.text((28, 21), f"{t:.1f} of {case.limit_s:g} s  ·  {speed:.1f}x", fill=WHITE, font=_font(14))
            film.send(frame.tobytes())
            if i in picks:
                board.append(frame)
        held = round(END_HOLD_S * opts.fps)
        for _ in range(held):
            film.send(frame.tobytes())
    finally:
        if film is not None:
            film.close()
        if spectator is not None:
            spectator.close()
        plant.close()
    if opts.storyboard:
        _save_storyboard(opts.storyboard.resolve(), board)
    frames = len(schedule) + held
    return {"ok": True, "video": str(out_path), "storyboard": opts.storyboard and str(opts.storyboard.resolve()),
            "frames": frames, "fps": opts.fps, "video_s": round(frames / opts.fps, 2),
            "sim_s": round(float(replay.times[-1]), 2), "success": success, "score": score}
