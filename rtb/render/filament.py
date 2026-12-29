"""Filament, the renderer of every picture RTB draws (MuJoCo's `mjrf`, over Vulkan): on a GPU, or on the CPU with Mesa's
lavapipe, without shadows, which would make a 640x480 picture take up to 350 ms, too slow for 5 Hz.

`Engine` is the one thread that may touch Filament. MuJoCo shows one scene at a time, and a change of world takes 5 to 8
ms, so a process draws one world well. `Session` is one trial in that world: its models hold what moves, mocap bodies
placed by the poses each picture brings.
"""

from __future__ import annotations

import atexit
import ctypes
import hashlib
import os
import queue
import threading
import time
import weakref
from collections import OrderedDict
from collections.abc import Callable, Sequence
from concurrent.futures import Future
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from ..hosts import gpus, machine

NEAR_M, FAR_M = 0.03, 300.0
CALL_S = 120.0  # for the thread to do a job
MSAA = 4
MOST_TARGETS = 24  # picture sizes kept: making one takes 6 ms
CLEAR = [0.08, 0.10, 0.14]
DEPTH_ROUNDING = 1e-4  # how far past 0 or 1 float32 interpolation may put a depth
DRIVERS = ("/etc/vulkan/icd.d", "/usr/share/vulkan/icd.d", "/usr/local/share/vulkan/icd.d", "/etc/xdg/vulkan/icd.d")
# how the file of a GPU's Vulkan driver begins, by the kernel's driver of it
OF_KERNEL = {"nvidia": "nvidia", "nouveau": "nouveau", "i915": "intel", "xe": "intel", "amdgpu": ("radeon", "amd")}


def drivers(device: str) -> list[Path]:
    """The Vulkan drivers of `device` here, and no other GPU's: with one that finds no GPU of its own, Filament aborts.
    Mesa's `lvp` draws on the CPU."""
    gpu = gpus.named(device)
    named = os.environ.get("VK_DRIVER_FILES") or os.environ.get("VK_ICD_FILENAMES")
    found = [Path(p) for p in named.split(os.pathsep)] if named else [p for d in DRIVERS for p in sorted(Path(d).glob("*.json"))]
    begins = "lvp" if gpu is None else OF_KERNEL.get(gpu.driver, "")
    return [p for p in found if p.is_file() and p.name.startswith(begins)]


@contextmanager
def _unsaid():
    """Without what Filament prints to C's stdout of the driver it took: a command's own output goes there."""
    libc, out, nowhere = ctypes.CDLL(None), os.dup(1), os.open(os.devnull, os.O_WRONLY)
    libc.fflush(None)
    os.dup2(nowhere, 1)
    try:
        yield
    finally:
        libc.fflush(None)
        os.dup2(out, 1)
        os.close(out)
        os.close(nowhere)


class Engine:
    def __init__(self, device: str):
        self.device, self.shadows = device, device != gpus.CPU
        self.gl = f"Filament on {device}{'' if self.shadows else ', without shadows'}"
        self._jobs: queue.Queue[tuple[Callable, Future] | None] = queue.Queue()
        self._targets: OrderedDict[tuple, Any] = OrderedDict()
        self._worlds: dict[Path, _World] = {}
        self._world: _World | None = None  # whose scene is up
        self._shown: Session | None = None  # whose things aren't parked
        self._loading = threading.Lock()
        self._parts: weakref.WeakValueDictionary[bytes, _Part] = weakref.WeakValueDictionary()  # by their bytes' digest
        self.retries = 0
        began: Future = Future()
        self._thread = threading.Thread(target=self._run, args=(began,), name="filament", daemon=True)
        self._thread.start()
        began.result(CALL_S)
        atexit.register(self.close)

    def _run(self, began: Future) -> None:
        try:
            import mujoco.mjrf as mjrf  # before the studio, which registers its own renderer as it loads
            import mujoco.studio.window  # noqa: F401 (its shaders)

            api = mjrf.GraphicsApi.GRAPHICS_API_OPENGL
            if machine.host().linux:
                api, own = mjrf.GraphicsApi.GRAPHICS_API_VULKAN, drivers(self.device)
                if not own:
                    raise RuntimeError(f"no Vulkan driver of {self.device} is installed here"
                                       + (": install Mesa's lavapipe (mesa-vulkan-drivers)" if self.device == gpus.CPU else
                                          f", or no container was given it: {gpus.SETTING}=cpu draws on the CPU"))
                os.environ["VK_DRIVER_FILES"] = os.pathsep.join(map(str, own))
                os.environ["LP_NUM_THREADS"] = str(gpus.cpu_threads())  # else lavapipe takes every core
            with _unsaid() if machine.host().linux else nullcontext():
                self._mjrf, self._ctx = mjrf, mjrf.Context(mjrf.ContextConfig(graphics_api=api))
            self._ctx.set_clear_color(CLEAR)
        except BaseException as error:
            began.set_exception(error)
            return
        began.set_result(None)
        while (job := self._jobs.get()) is not None:
            work, done = job
            try:
                done.set_result(work())
            except BaseException as error:
                done.set_exception(error)
            work = done = None  # so nothing of a scene outlives the thread
        for world in list(self._worlds.values()):  # only this thread may free what is the GPU's
            for session in world.sessions:
                session._unload()
            self._drop(world)
        self._targets.clear()
        del self._ctx

    def call(self, work: Callable[[], Any]) -> Any:
        if not self._thread.is_alive():
            raise RuntimeError("the renderer has ended")
        done: Future = Future()
        self._jobs.put((work, done))
        return done.result(CALL_S)

    def close(self) -> None:
        self._jobs.put(None)
        self._thread.join(5.0)

    def enter(self, session: Session, path: Path) -> _World:
        """Put `session` in the world whose picture is at `path`, read on the caller's thread, so no camera waits."""
        with self._loading:
            if (world := self._worlds.get(path)) is None:
                world = _World(path, mujoco.MjModel.from_binary_path(str(path)))

                def upload() -> None:
                    for old in [w for w in self._worlds.values() if not w.sessions]:
                        self._drop(old)
                    world.resources = self._mjrf.ModelResources(self._ctx, world.model)
                    self._worlds[path] = world

                self.call(upload)
            self.call(lambda: world.sessions.append(session))
            return world

    def _drop(self, world: _World) -> None:
        if self._world is world:
            self._close_scene()
        world.resources = None
        del self._worlds[world.path]

    def _close_scene(self) -> None:
        for session in self._world.sessions if self._world else ():
            session.drawn = None
        self._shown = None
        if self._world is not None:
            self._world.scene = self._world.fixed = None
        self._world = None

    def _show(self, session: Session) -> Any:
        """The world's scene with this session's things alone in it."""
        world, mjrf = session.world, self._mjrf
        if self._world is not world:
            self._close_scene()
            scene = self._ctx.create_scene(mjrf.SceneParams())
            scene.configure_from_model(world.model)
            scene.set_msaa(MSAA)
            data = mujoco.MjData(world.model)
            mujoco.mj_forward(world.model, data)
            world.scene = scene
            world.fixed = mjrf.ModelLights(scene, world.resources), mjrf.ModelRenderables(scene, world.resources)
            for each in world.fixed:
                each.update(data)
            self._world = world
        if self._shown is not session:
            if self._shown is not None:
                self._shown._park()
            self._shown = session
        return world.scene

    def _settle(self, scene: Any) -> None:
        """Draw three small pictures, so that the next camera's needn't wait: the first builds what the scene is drawn
        with, and the next two free what a scene before it held."""
        view = {"width": 32, "height": 32, "fovy": 60.0, "pose": [0.0] * 3 + np.eye(3).ravel().tolist()}
        for _ in range(3):
            self._submit(scene, [view], depth=False)()

    def _draw(self, scene: Any, views: Sequence[dict]) -> list[np.ndarray]:
        """Each view's RGB, then the depth in metres of those that ask for it (0: nothing there), top row first."""
        deep = [v for v in views if v.get("depth")]
        colours = self._submit(scene, views, depth=False)
        try:
            distances = self._submit(scene, deep, depth=True) if deep else list
        except BaseException:
            colours()  # its buffer must outlive the first submission
            raise
        colours, distances = colours(), distances()
        return [*(self._whole(scene, v, tile, depth=False) for v, tile in zip(views, colours)),
                *(self._whole(scene, v, tile, depth=True) for v, tile in zip(deep, distances))]

    def _whole(self, scene: Any, view: dict, tile: np.ndarray, *, depth: bool) -> np.ndarray:
        """`tile` once every pixel is written: Vulkan's readback can lose a band. That view alone is drawn again, and
        two readbacks are never joined."""
        pack = None if depth else getattr(self._ctx, "_rtb_checked_rgb", None)  # docker/render.Dockerfile's
        errors = []
        while True:
            if pack is not None and (rgb := pack(tile)) is not None:
                return rgb
            if depth:  # an unwritten pixel is still NaN
                missing = ~((tile >= -DEPTH_ROUNDING) & (tile <= 1 + DEPTH_ROUNDING))
            else:
                missing = tile[..., 3] != 255
            if not missing.any():
                break
            y, x = np.nonzero(missing)
            errors.append(f"{len(x)} pixels of {missing.size} in ({x.min()},{y.min()})-({x.max()},{y.max()})")
            if len(errors) == 3:
                raise RuntimeError(f"Filament gave three incomplete {'depth' if depth else 'colour'} pictures: {errors}")
            self.retries += 1
            self._ctx.flush()
            self._targets.clear()
            tile, = self._submit(scene, [view], depth=depth)()
        if not depth:
            return np.stack([tile[..., k] for k in range(3)], axis=-1)
        z = np.clip(tile, 0.0, 1.0)  # reversed: 1 at the near plane, 0 at nothing
        return np.divide(NEAR_M * FAR_M, NEAR_M + z * (FAR_M - NEAR_M), out=np.zeros_like(z), where=z > 0)

    def _submit(self, scene: Any, views: Sequence[dict], *, depth: bool) -> Callable[[], list[np.ndarray]]:
        """Draw the views side by side in one picture. The call it returns waits for their pixels."""
        mjrf = self._mjrf
        width, tall = sum(int(v["width"]) for v in views), max(int(v["height"]) for v in views)
        # a readback can lose a band at its top, so the views stand at the bottom of a target twice as tall
        height = 2 * tall if machine.host().linux else tall
        if depth:
            form, mode = mjrf.PixelFormat.PIXEL_FORMAT_R32F, mjrf.DrawMode.DRAW_MODE_DEPTH
            pixels = np.full((height, width), np.nan, np.float32)
        else:
            form, mode = mjrf.PixelFormat.PIXEL_FORMAT_RGBA8, mjrf.DrawMode.DRAW_MODE_DEFAULT
            pixels = np.zeros((height, width, 4), np.uint8)
        target = self._target(width, height, form)
        read = mjrf.ReadRequest(target=target)
        read.set_buffer(pixels)
        requests, tiles, x = [], [], 0
        for v in views:
            w, h = int(v["width"]), int(v["height"])
            requests.append(mjrf.RenderRequest(scene=scene, camera=self._camera(v), viewport=mjrf.Rect(x, tall - h, w, h),
                                               target=target, draw_mode=mode, shadows=not depth and self.shadows, reflections=not depth,
                                               post_processing=not depth))
            tiles.append(pixels[height - tall:height - tall + h, x:x + w])
            x += w
        if depth:
            self._ctx.set_clear_color([0.0] * 3)  # an empty pixel's depth
        try:
            frame = self._ctx.render(requests, [read])
        finally:
            if depth:
                self._ctx.set_clear_color(CLEAR)

        def finish(alive=(read, pixels, target, requests)) -> list[np.ndarray]:
            self._ctx.wait_for_frame(frame)
            return tiles

        return finish

    def _target(self, *size) -> Any:
        if size not in self._targets:
            while len(self._targets) >= MOST_TARGETS:
                self._targets.popitem(last=False)
            width, height, form = size
            self._targets[size] = self._ctx.create_render_target(
                self._mjrf.RenderTargetConfig(width=width, height=height, color_format=form))
        self._targets.move_to_end(size)
        return self._targets[size]

    def _camera(self, view: dict) -> Any:
        """`pose`: the position, then the rotation's rows, its columns right, up and backward (MuJoCo's camera)."""
        pose = np.asarray(view["pose"], np.float32)
        rot = pose[3:].reshape(3, 3)
        top = NEAR_M * float(np.tan(np.radians(view["fovy"]) / 2))
        return self._mjrf.Camera(pos=pose[:3], forward=-rot[:, 2], up=rot[:, 1], frustum_near=NEAR_M, frustum_far=FAR_M,
                                 frustum_top=top, frustum_bottom=-top, frustum_center=0.0,
                                 frustum_width=top * view["width"] / view["height"])


def model_bytes(model: mujoco.MjModel) -> bytes:
    out = np.empty(mujoco.mj_sizeModel(model), np.uint8)
    mujoco.mj_saveModel(model, None, out)
    return out.tobytes()


@dataclass(eq=False)
class _Part:
    """One of a trial's models on the GPU, shared by the trials that have it."""

    model: mujoco.MjModel
    resources: Any = None


@dataclass(eq=False)
class _World:
    path: Path
    model: mujoco.MjModel
    resources: Any = None
    sessions: list[Session] = field(default_factory=list)
    scene: Any = None  # while it is shown
    fixed: Any = None


class Session:
    """A trial's `models` (compiled, as bytes) in the world at `world`, for one camera rig or a spectator."""

    def __init__(self, engine: Engine, world: Path, models: Sequence[bytes]):
        self.engine, self.said = engine, {"device": engine.device, "gl": engine.gl}
        self.world = engine.enter(self, world)
        self.parts: list[tuple[_Part, mujoco.MjData]] = []
        self.drawn: list[Any] | None = None  # in the scene, while it is this world's
        try:
            for model in models:  # one at a time, so the world's other cameras draw in between
                self._take(model)
            engine.call(lambda: engine._settle(self._place(None)))
        except BaseException:
            self.close()
            raise

    def _take(self, model: bytes) -> None:
        key = hashlib.sha256(model).digest()
        if (part := self.engine._parts.get(key)) is None:
            part = _Part(mujoco.MjModel.from_binary_path("part.mjb", {"part.mjb": model}))
        self.parts.append((part, mujoco.MjData(part.model)))
        if part.resources is None:
            part = None  # so only the engine's thread frees it
            self.engine.call(self._upload)
            self.engine._parts[key] = self.parts[-1][0]

    def _upload(self) -> None:
        part = self.parts[-1][0]
        part.resources = self.engine._mjrf.ModelResources(self.engine._ctx, part.model)
        self.engine._ctx.flush()  # until then it borrows the model's textures
        self.engine._settle(self.engine._show(self))

    def _place(self, poses: np.ndarray | None) -> Any:
        """The scene with every body at its pose (x, y, z and a quaternion), in the models' order. None: as they are."""
        scene, at = self.engine._show(self), 0
        if self.drawn is None:
            self.drawn = [self.engine._mjrf.ModelRenderables(scene, part.resources) for part, _ in self.parts]
        for (part, data), drawn in zip(self.parts, self.drawn, strict=True):
            model = part.model
            if poses is not None:
                data.mocap_pos[:], data.mocap_quat[:] = poses[at:at + model.nmocap, :3], poses[at:at + model.nmocap, 3:]
                at += model.nmocap
            mujoco.mj_kinematics(model, data)
            drawn.update(data)
        return scene

    def _park(self) -> None:
        """Take its things out of the other trials' pictures."""
        for (part, data), drawn in zip(self.parts, self.drawn or ()):
            data.mocap_pos[:, 2] = PARK_Z
            mujoco.mj_kinematics(part.model, data)
            drawn.update(data)

    def draw(self, poses: np.ndarray, views: Sequence[dict]) -> tuple[float, list[np.ndarray]]:
        """The ms it took, and the pictures (`Engine._draw`) of `views`: {width, height, fovy, pose, depth?} each."""
        def picture() -> tuple[float, list[np.ndarray]]:
            began = time.perf_counter()
            planes = self.engine._draw(self._place(poses), views)
            return 1e3 * (time.perf_counter() - began), planes

        return self.engine.call(picture)

    def _unload(self) -> None:
        if self.engine._shown is self:
            self.engine._shown = None
        self.drawn = None
        self.parts = []

    def close(self) -> None:
        def leave() -> None:
            self._unload()
            if self in self.world.sessions:
                self.world.sessions.remove(self)

        if self.engine._thread.is_alive():
            self.engine.call(leave)


PARK_Z = -1000.0  # under every world


_ENGINE: Engine | None = None
_ENGINE_LOCK = threading.Lock()


def engine() -> Engine:
    """This process's engine, made on first use on the device the setting chooses, once its GPU is found healthy."""
    global _ENGINE
    with _ENGINE_LOCK:
        if _ENGINE is None or not _ENGINE._thread.is_alive():
            from .health import check_gpu

            device = gpus.chosen()
            if (gpu := gpus.named(device)) is not None:
                check_gpu(smi=gpu.smi)
            _ENGINE = Engine(device)
        return _ENGINE
