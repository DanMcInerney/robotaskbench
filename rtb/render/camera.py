"""A world's live camera, which its device's renderer draws (link.py). The plant asks for a frame with the poses of that
moment, the camera's own thread has it drawn while the world runs on, and `latest` is the newest, stamped with the
simulation time it shows. A request made while another is drawing is refused, not queued.

    cam = Camera(world_picture(world, seed), picture.models, width=640, height=480, fovy=70)   # picture: a TrialPicture
    cam.request(t, cam_pose, picture.poses(data))   # its `Ticket`, or None
    cam.latest()   # {"t", "format": "jpeg", "width", "height", "data": base64} or None

A picture that fails voids the run (`camera_failed`), and so does a wall-clock second with too few (`camera_late`).
"""

from __future__ import annotations

import base64
import copy
import io
import json
import math
import threading
import time
import traceback
from collections.abc import Callable, Sequence
from concurrent import futures
from contextlib import closing
from pathlib import Path
from typing import NamedTuple

import numpy as np

from ..core.rng import rng_stream
from .exposure import AutoExposure
from .link import join
from .pixels import picture_size

READY_TIMEOUT_S = 600.0  # joining the renderer, which may first load the world's scene
MOST_UNWRITTEN = 64 << 20  # bytes of encoded pictures waiting for the disk
RAW_RECORD_HZ = 5  # a raw camera's pictures kept, a second of their time


def _jpeg(rgb: np.ndarray, quality: int) -> bytes:
    from PIL import Image

    out = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(rgb)).save(out, "JPEG", quality=quality)
    return out.getvalue()


# format: (its encoder, its recorded files' suffix)
ENCODINGS = {"jpeg": (_jpeg, ".jpg"), "rgb": (lambda rgb, _q: rgb.tobytes(), ".rgb")}


class Ticket:
    """A request for the picture of time `t`: what it shows, and its own picture or why there is none, so never
    another's."""

    def __init__(self, t: float, cam: list[float], poses: np.ndarray, views: list | None, mounts: dict | None):
        self.t, self.cam, self.poses, self.views, self.mounts = t, cam, poses, views, mounts
        self.sent = time.perf_counter()
        self.stage = "dispatch"  # where it is, for a failure's report
        self.frame: futures.Future = futures.Future()

    def picture(self, timeout: float) -> dict:
        """The frame, waited for. Raises what stopped the camera first, or `TimeoutError`."""
        if not futures.wait([self.frame], timeout).done:
            raise TimeoutError(f"the camera had not drawn its picture of t {self.t:g} s in {timeout:g} s")
        error = self.frame.exception()
        if error is not None:
            raise RuntimeError(f"the camera drew no picture of t {self.t:g} s: {error}") from error
        return copy.deepcopy(self.frame.result())


class Timing(NamedTuple):
    """What a picture took, in ms, but for its time `t` in s."""

    t: float
    latency: float  # from its request to its frame
    render: float  # from the request's taking to the picture's encoding
    draw: float  # the renderer's own drawing: the device's time
    dispatch: float
    wait_and_transfer: float
    depth_process: float
    rgb_process: float
    publish: float


def begin_record(record_dir: Path, names: list[str]) -> None:
    """Make each camera's folder ready, without what an earlier run left there."""
    record_dir.mkdir(parents=True, exist_ok=True)
    for folder in (record_dir / name for name in names):
        index = folder / "index.jsonl"
        try:
            rows = index.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for row in rows:
            try:
                (folder / Path(str(json.loads(row)["file"])).name).unlink(missing_ok=True)
            except (ValueError, KeyError, TypeError, OSError):
                pass
        index.unlink(missing_ok=True)


class Camera:
    """A camera of the world whose picture is at `world`, with a trial's `models` in it.

    - `views`: the robot's further cameras, drawn from the same moment, each turned by `rotate` degrees clockwise, as
      the product's driver does.
    - `lens` (lens.py) is the first camera's fisheye, else it is a pinhole. `depth` (optics.py's `DepthSensor`) is its
      range, in 16-bit PNGs of millimetres.
    - `tap(t, rgb, views)` sees each picture uncompressed on the camera's thread, top row first. With `raw` that is all
      of it: the frame has no `data`, and `RAW_RECORD_HZ` pictures a second are kept.
    - `record_dir` keeps the pictures, with an index.jsonl a camera: {"t", "file", "render_ms"}."""

    def __init__(self, world: Path, models: Sequence[bytes], *, width: int = 640, height: int = 480, fovy: float = 70.0,
                 quality: int = 85, record_dir: Path | None = None, name: str = "front", views: list[dict] | None = None,
                 encoding: str = "jpeg", raw: bool = False,
                 tap: Callable[[float, np.ndarray, dict[str, np.ndarray]], None] | None = None,
                 lens: dict | None = None, noise_std: float = 0.0, blur_radius: float = 0.0,
                 grayscale: bool = False, seed: int = 0, depth: tuple[float, float] | None = None):
        from .optics import DepthSensor, FrameDelay
        from .lens import first_picture

        if encoding not in ENCODINGS:
            raise ValueError(f"camera encoding {encoding!r}: one of {', '.join(ENCODINGS)}")
        self.raw, self.tap = raw, tap
        self.first = first_picture(width, height, fovy, lens, depth=depth is not None)
        self.depth = DepthSensor(depth, seed) if depth else None
        self.tap_depth = getattr(tap, "takes_depth", None)
        if self.tap_depth:  # nothing else reads this camera's depth
            self.depth.png = False
        kept = getattr(tap, "lens", None)
        if kept is not None and "k" not in kept:  # it passes the lens on, and wasn't told which
            from ..kits.ros_camera_feed import lens_fields

            optics = self.first.lens
            tap.lens["camera_info"] = lens_fields(optics.camera_info() if optics else None, width, height, fovy)
        self.width, self.height, self.fovy = width, height, fovy
        self.quality, self.encoding = quality, encoding
        self.exposures: dict[str, AutoExposure] = {}  # by view
        self.noise_std = max(0.0, float(noise_std))
        self.blur_radius = max(0.0, float(blur_radius))
        self.grayscale = bool(grayscale)
        self.seed = seed
        self.views = [dict(v, width=int(v.get("width", v.get("w", width))),
                           height=int(v.get("height", v.get("h", height))), fovy=float(v.get("fovy", fovy)))
                      for v in views or []]
        primary = [dict(v, depth=True) for v in self.first.views] if self.depth else self.first.views
        self.render_views = [*primary, *self.views]
        self.record_dir = Path(record_dir) if record_dir is not None else None
        self.name = name
        self.recorded = 0
        self._unwritten = 0
        self._writer = futures.ThreadPoolExecutor(1, thread_name_prefix="replay") if record_dir else None
        self.next_record_t = 0.0  # a raw camera's
        self.wake = threading.Condition()  # guards what follows
        self.ready = threading.Event()
        self.closed = False
        self.error: BaseException | None = None  # what stopped it, in the picture of `error_t` (None: its start)
        self.error_t: float | None = None
        self.error_stage = "start"
        self.asked: Ticket | None = None  # the newest
        self.drawing: Ticket | None = None  # until its frame is out: no other is taken meanwhile
        self._busy = False  # until its raw recording is queued too
        self.frames = FrameDelay()
        self.live_hz: float | None = None  # set before the first request
        self.timings: list[Timing] = []
        self.skipped = 0
        # by the whole second of the pictures' time: [taken, drawn, the slowest ms from request to frame, refused]
        self.seconds: dict[int, list] = {}
        self.fewest_accepted = math.inf
        self.ready_info: dict = {}
        self._start(world, models)

    def _start(self, world: Path, models: Sequence[bytes]) -> None:
        """Join the renderer on the camera's thread, and wait until it can take requests."""
        if self.record_dir is not None:
            begin_record(self.record_dir, [self.name, *(v["name"] for v in self.views)])
        t = time.perf_counter()
        self.thread = threading.Thread(target=self._run, args=(world, models), name=f"rtb-camera-{self.name}", daemon=True)
        self.thread.start()
        try:
            started = self.ready.wait(READY_TIMEOUT_S)
        except BaseException:
            self.close()
            raise
        if not started or self.error is not None:
            err = self.error or TimeoutError(f"its renderer did not take it in {READY_TIMEOUT_S:g} s")
            self.close()
            raise RuntimeError(f"the camera did not start: {err}") from err
        self.ready_info["warm_ms"] = round(1e3 * (time.perf_counter() - t), 1)

    def _stop(self, error: BaseException, t: float | None, stage: str) -> None:
        """The first error counts. With `wake` held."""
        if self.error is None:
            self.error, self.error_t, self.error_stage = error, t, stage
        self.wake.notify_all()

    def _run(self, world: Path, models: Sequence[bytes]) -> None:
        try:
            with closing(join(world, models, self.render_views)) as link:
                del models
                self.ready_info.update(link.said)
                if self.encoding == "jpeg" or self.record_dir is not None:  # PIL's first: 30 ms more (measured)
                    _jpeg(np.zeros((8, 8, 3), np.uint8), self.quality)
                self.ready.set()
                while ticket := self._next():
                    try:
                        self._draw(link, ticket)
                    except Exception as error:
                        traceback.print_exc()
                        with self.wake:
                            self._stop(error, ticket.t, ticket.stage)
        except BaseException as error:
            with self.wake:
                self._stop(error, None, "start")
        finally:
            self.ready.set()
            if self._writer is not None:
                self._writer.shutdown()
            if self.asked is not None and not self.asked.frame.done():
                self.asked.frame.set_exception(self.error or RuntimeError("the camera was closed first"))

    def _next(self) -> Ticket | None:
        """The next request, waited for, or None once the camera has stopped or is closed."""
        with self.wake:
            self._busy = self.drawing is not None
            self.wake.notify_all()
            self.wake.wait_for(lambda: self.drawing or self.closed or self.error)
            return None if self.closed or self.error else self.drawing

    def _draw(self, link, ticket: Ticket) -> None:
        from .optics import degrade_rgb

        taken = time.perf_counter()
        further = list(ticket.views or [])[:len(self.views)]
        further += [ticket.cam] * (len(self.views) - len(further))
        poses = [*self.first.poses(ticket.cam), *further]
        ticket.stage = "renderer"
        began = time.perf_counter()
        shares = None
        if self.live_hz and len(self.timings) > 1:  # the pre-clock probe's latency doesn't count
            shares = [self.timings[-1].latency * self.live_hz / 1000, self.timings[-1].draw * self.live_hz / 1000]
        draw_ms, pictures = link.draw(ticket.poses, poses, shares)
        returned = time.perf_counter()
        ticket.stage = "process"
        exposure = round(ticket.t * 1e9)
        depth = None
        if self.depth is not None:  # once, before any delay or repeat read: all views share the exposure
            depth = self.depth.capture(self.first, pictures[len(self.render_views):], exposure)
        depth_done = time.perf_counter()

        def developed(img: np.ndarray, name: str) -> np.ndarray:
            return degrade_rgb(self.exposures.setdefault(name, AutoExposure())(img), noise_std=self.noise_std,
                               blur_radius=self.blur_radius, grayscale=self.grayscale,
                               rng=rng_stream(self.seed, "rgb", name, exposure) if self.noise_std else None)

        rgbs = {self.name: developed(self.first.picture(pictures.__getitem__), self.name)}
        for v, rgb in zip(self.views, pictures[len(self.first.views):]):
            rgbs[v["name"]] = developed(np.rot90(rgb, k=-(v.get("rotate", 0) // 90)), v["name"])
        if self.tap is not None:
            views = {v["name"]: rgbs[v["name"]] for v in self.views}
            self.tap(ticket.t, rgbs[self.name], views, **({"depth": depth} if self.tap_depth else {}))
        frame = {"t": ticket.t, "width": self.width, "height": self.height}
        if depth is not None:
            frame["depth"] = depth
        encode, suffix = ENCODINGS[self.encoding]
        data = {} if self.raw else {name: encode(rgb, self.quality) for name, rgb in rgbs.items()}
        processed = time.perf_counter()
        render_ms = round(1e3 * (processed - taken), 2)
        if data and self.record_dir is not None:
            ticket.stage = "record"
            self._queue_record(ticket.t, data, suffix, render_ms)
        ticket.stage = "publish"
        if data:
            frame |= {"format": self.encoding, "data": base64.b64encode(data[self.name]).decode("ascii")}
            if ticket.mounts:
                frame["mounts"] = ticket.mounts
            if self.views:
                frame["views"] = {v["name"]: {"format": self.encoding, **picture_size(v),
                                              "data": base64.b64encode(data[v["name"]]).decode("ascii")}
                                  for v in self.views}
        with self.wake:
            if self.error is not None:
                return  # `settle`'s deadline passed first
            out = time.perf_counter()
            self.timings.append(Timing(
                ticket.t, 1e3 * (out - ticket.sent), render_ms, draw_ms, 1e3 * (began - ticket.sent),
                max(0.0, 1e3 * (returned - began) - draw_ms), 1e3 * (depth_done - returned),
                1e3 * (processed - depth_done), 1e3 * (out - processed)))
            row = self._second(ticket.t)
            row[1] += 1
            row[2] = max(row[2], self.timings[-1].latency)
            self.frames.push(frame)
            self.drawing = None
        ticket.frame.set_result(frame)
        if self.raw and self.record_dir is not None and ticket.t + 1e-6 >= self.next_record_t:
            while self.next_record_t <= ticket.t + 1e-6:
                self.next_record_t += 1.0 / RAW_RECORD_HZ
            ticket.stage = "record"
            self._queue_record(ticket.t, {n: _jpeg(rgb, self.quality) for n, rgb in rgbs.items()}, ".jpg", render_ms)

    def _second(self, t: float) -> list:
        """`seconds`' row for time `t`, with `wake` held."""
        k = int(round(t, 4))
        if k not in self.seconds:
            # until `settle`, the last picture of the second before may still be drawing, and counts as possible
            previous = next(reversed(self.seconds), -1)
            if k > previous + 1:
                self.fewest_accepted = 0
            elif previous >= 0:
                self.fewest_accepted = min(self.fewest_accepted, self.seconds[previous][0])
            self.seconds[k] = [0, 0, 0.0, 0]
        return self.seconds[k]

    def _queue_record(self, t: float, pictures: dict[str, bytes], suffix: str, ms: float) -> None:
        """Off the camera's thread, but for the first picture, which proves the path before the clock starts. A full
        queue or a failed write voids the trial."""
        if not t:
            self._record(t, pictures, suffix, ms)
            return
        size = sum(map(len, pictures.values()))
        with self.wake:
            if self._unwritten + size > MOST_UNWRITTEN:
                raise OSError("camera replay writer fell behind")
            self._unwritten += size

        def save():
            error = None
            try:
                if self.error is None:
                    self._record(t, pictures, suffix, ms)
            except Exception as e:
                traceback.print_exc()
                error = e
            with self.wake:
                self._unwritten -= size
                self.wake.notify_all()
                if error is not None:
                    self._stop(error, t, "record")

        self._writer.submit(save)

    def _record(self, t: float, pictures: dict[str, bytes], suffix: str, ms: float) -> None:
        row = {"t": t, "file": f"{self.recorded:05d}{suffix}", "render_ms": ms}
        for name, data in pictures.items():
            folder = self.record_dir / name
            folder.mkdir(exist_ok=True)
            (folder / row["file"]).write_bytes(data)
            with open(folder / "index.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
        self.recorded += 1

    def refuses(self, t: float) -> bool:
        """Whether `request` would refuse, and counted so. The caller asks before it gathers what a request shows."""
        with self.wake:
            if not (self.drawing or self.closed or self.error):
                return False
            self.skipped += 1
            self._second(float(t))[3] += 1
            return True

    def request(self, t: float, cam: list[float], poses: np.ndarray, views: list | None = None,
                mounts: dict | None = None) -> Ticket | None:
        """Ask for a frame of time t. None, and counted, while another is drawing or once the camera has stopped."""
        with self.wake:
            if self.refuses(t):
                return None
            self.asked = self.drawing = Ticket(round(float(t), 9), [float(v) for v in cam], poses, views, mounts)
            self._busy = True
            self._second(self.asked.t)[0] += 1
            self.wake.notify_all()
            return self.asked

    def draw(self, timeout: float, t: float, cam: list[float], poses: np.ndarray, **shown) -> dict:
        """`request`, waited for. Raises why there is no frame."""
        ticket = self.request(t, cam, poses, **shown)
        if ticket is None:
            why = (f"it stopped ({self.error})" if self.error else "it is closed" if self.closed
                   else "it is drawing another")
            raise RuntimeError(f"the camera took no request for a picture of t {t:g} s: {why}") from self.error
        return ticket.picture(timeout)

    def latest(self, now: float = math.inf) -> dict | None:
        """The newest frame a robot would have by simulation time `now`."""
        with self.wake:
            return self.frames.ready(now)

    def settle(self, deadline: float) -> None:
        """Before scoring: the last picture taken must be drawn and written, or stop the camera."""
        with self.wake:
            if not self.wake.wait_for(lambda: self.error or not (self._busy or self._unwritten),
                                      timeout=deadline - time.monotonic()):
                self._stop(TimeoutError("camera still processing an exposure at the scoring deadline"), self.asked.t,
                           "settle")

    def report(self) -> dict:
        with self.wake:
            out = {"frames": len(self.timings), "skipped_requests": self.skipped,
                   **{k: self.ready_info.get(k) for k in ("warm_ms", "device", "gl")}}
            if self.timings:
                took = {name: np.array(column) for name, column in zip(Timing._fields, zip(*self.timings))}
                mid_high = {name: np.percentile(ms, (50, 95)) for name, ms in took.items()}
                for name, places in (("render", 1), ("latency", 1), ("draw", 2)):
                    out[f"{name}_ms_median"], out[f"{name}_ms_p95"] = (round(float(v), places) for v in mid_high[name])
                out["stages_ms"] = {name: {"median": round(float(mid_high[name][0]), 2),
                                           "p95": round(float(mid_high[name][1]), 2)}
                                    for name in Timing._fields[4:]}
                # the first is drawn before the clock starts, and nothing waits for it
                worst = max(self.timings[1:] or self.timings, key=lambda timing: timing.latency)
                out["slowest"] = {"t": worst.t, **{f"{name}_ms": round(ms, 2) for name, ms in (
                    ("latency", worst.latency), ("dispatch", worst.dispatch), ("draw", worst.draw),
                    ("wait_and_transfer", worst.wait_and_transfer),
                    ("process", worst.depth_process + worst.rgb_process), ("publish", worst.publish))}}
            if self.error is not None:
                out.update({"error": repr(self.error), "error_t": self.error_t, "error_stage": self.error_stage})
            out["seconds"] = [[k, asked, drawn, round(worst, 1), refused]
                              for k, (asked, drawn, worst, refused) in sorted(self.seconds.items())]
            return out

    def close(self) -> None:
        with self.wake:
            self.closed = True
            self.wake.notify_all()
        if self.thread.is_alive():
            self.thread.join(timeout=10)  # the last frame is recorded whole
