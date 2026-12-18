"""A renderer (rtb/render/renderer.py): one for each device a tree's trials draw on, which loads each world's scene once
and draws every camera's part of it.

- **Its scenes' lives**, with OpenGL stood in for (`stand_in_gl`): a picture that stalls drops its scene, its camera
  told at once and every other part on it failing, and the next camera loads a new one; a scene whose first picture
  stalls is made again, `REMAKES` times at the most; a scene no part draws on is dropped after `UNUSED_S`, and kept
  by a part that joins it first.
- **Its door** (rtb/render/serve.py): a camera's part over a socket, its join refused by name, and its going when its
  connection closes.
- **Its pictures**, drawn on the CPU (Mesa's llvmpipe, which every machine has) in a world made here (tests/visuals.py):
  over a renderer's socket the same to the bit as in the process's own renderer; a camera's the same whatever other
  cameras draw in its scene; parts with the same meshes drawing with one context, kept a while after the last goes,
  their pictures the same to the bit; the camera's report naming what drew it; a GPU's context that came up as
  software refused by name; and a picture OpenGL did not draw is an error, never the picture before it, and its scene
  goes.
"""

from __future__ import annotations

import base64
import os
import threading
import time

import numpy as np
import pytest
from visuals import WINDOW, at, box_mesh, drawn, floor_and_box, looking, part, scene, software_or_skip

from rtb.hosts import gpus
from rtb.render import link, lod, renderer, scene as scenes
from rtb.render.renderer import Renderer

POSES = {"cams": [looking((0.0, 0.0, 1.2), 35.0)]}


class _World:
    """A world's scene with no OpenGL (scene.py's `World`): its first picture waits on `stall` where one is given."""

    def __init__(self, made: list, stalls: list):
        self.stall = stalls.pop(0) if stalls else None
        self.hold: threading.Event | None = None  # what its parts' pictures wait on, where set
        self.stats = {"pieces": 1}
        self.freed = False
        made.append(self)

    def upload(self) -> None:
        pass

    def fit(self, width: int, height: int) -> None:
        pass

    def first_picture(self) -> None:
        if self.stall is not None:
            self.stall.wait(30)

    def free(self) -> None:
        self.freed = True


class _Part:
    """A camera's part with no OpenGL (part.py's `Part`): its picture waits on its world's `hold` where set."""

    def __init__(self, world: _World, views: list[dict], **_):
        self.world = world
        self.out = [np.zeros((int(v["height"]), int(v["width"]), 3), np.uint8) for v in views]
        self.stats: dict = {}
        self.meshes_key = "a stand-in's"
        self.freed = False

    def upload(self, con=None):
        return con if con is not None else _Context()

    def pose(self, *poses) -> None:
        pass

    def draw(self) -> None:
        if self.world.hold is not None:
            self.world.hold.wait(30)

    def read(self, i: int) -> np.ndarray:
        return self.out[i][::-1]

    def free(self) -> None:
        self.freed = True


class _Context:
    def make_current(self) -> None:
        pass

    def free(self) -> None:
        pass


@pytest.fixture
def stand_in_gl(monkeypatch, tmp_path):
    """A renderer's worlds, parts and OpenGL contexts stood in for, the watch looking every 10 ms, and two visual
    models' folders in a render cache at `tmp_path`: the worlds made (`made`), and the first pictures that stall
    (`stalls`, each an event that ends its stall)."""
    monkeypatch.setenv("RTB_RENDERER", "classic")
    made, stalls = [], []
    for name in ("one", "two"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "done").write_text("")
    monkeypatch.setattr(renderer, "World", lambda *a, **kw: _World(made, stalls))
    monkeypatch.setattr(renderer, "Part", _Part)
    monkeypatch.setattr(scenes, "context", lambda device: _Context())
    monkeypatch.setattr(scenes, "strings", lambda: {"renderer": "a stand-in", "vendor": "none", "version": "0"})
    monkeypatch.setattr(renderer, "WATCH_S", 0.01)
    yield made, stalls
    for stall in stalls:
        stall.set()


def _scene(name: str = "one") -> dict:
    return {"visual": name, "people": None, "samples": 4}


@pytest.mark.contract
def test_a_stalled_picture_drops_its_scene_and_the_next_camera_loads_a_new_one(stand_in_gl, tmp_path,
                                                                               monkeypatch) -> None:
    """A picture on a GPU not drawn in `STALLED_S` is on a stalled scene (NVIDIA's GB10 has held a context's draw 9 to
    90 s): the renderer drops it, and the camera waiting on that picture is told at once, as is every other camera on
    the scene at its next; a camera that joins after loads a new scene, and draws. What the stalled draw does when it
    returns goes nowhere. Until 1 December 2026 each camera made its own context again."""
    made, _ = stand_in_gl
    monkeypatch.setattr(renderer, "STALLED_S", 0.05)
    r = Renderer("gpu:0", tmp_path, say=lambda text: None)
    try:
        a, b = r.join(_scene(), part()), r.join(_scene(), part())
        assert a.scene is b.scene and len(made) == 1, "two cameras of a world share its scene"
        assert r.draw(a, POSES) >= 0 and a.said["device"] == "gpu:0" and a.said["gl"] == "a stand-in", a.said
        made[0].hold = threading.Event()
        began = time.monotonic()
        with pytest.raises(RuntimeError, match=r"was dropped: a picture took more than 0.05 s"):
            r.draw(a, POSES)
        assert time.monotonic() - began < 5, "the camera waited for the stalled draw"
        with pytest.raises(RuntimeError, match="was dropped: a picture took more than 0.05 s"):
            r.draw(b, POSES)
        c = r.join(_scene(), part())
        assert c.scene is not a.scene and len(made) == 2 and r.draw(c, POSES) >= 0
        made[0].hold.set()
        a.scene.thread.join(5)
        assert made[0].freed and not made[1].freed, "the stalled scene is freed when its draw returns"
        assert [s["state"] for s in r.status()["scenes"]] == ["Loaded"], r.status()
    finally:
        for world in made:
            if world.hold is not None:
                world.hold.set()
        r.close()


@pytest.mark.contract
def test_a_scene_whose_first_picture_stalls_is_made_again_a_few_times_at_the_most(stand_in_gl, tmp_path,
                                                                                  monkeypatch) -> None:
    """A fresh context on NVIDIA's GB10 is now and then slow from its first picture on (scene.py's text): its scene is
    dropped before any camera draws on it and another made, `REMAKES` times at the most, each said; past them the
    camera's join fails by name, its trial the machine's to play again."""
    made, stalls = stand_in_gl
    monkeypatch.setattr(scenes, "FIRST_S", 0.05)
    monkeypatch.setattr(renderer, "FIRST_S", 0.05)
    heard: list[str] = []
    r = Renderer("gpu:0", tmp_path, say=heard.append)
    try:
        stalls.extend([threading.Event(), threading.Event()])
        joined = r.join(_scene(), part())
        assert len(made) == 3 and joined.scene.world is made[2], made
        assert sum("stalled at its first picture" in h for h in heard) == 2, heard
        stalls.extend(threading.Event() for _ in range(renderer.REMAKES + 1))
        with pytest.raises(RuntimeError, match=r"scene of two, 4 samples on gpu:0: its first picture took more than "
                                               r"0.05 s"):
            r.join(_scene("two"), part())
        assert len(made) == 3 + renderer.REMAKES + 1, len(made)
    finally:
        r.close()


@pytest.mark.contract
def test_a_scene_no_camera_draws_on_is_dropped_after_a_while_and_kept_by_one_that_joins(stand_in_gl,
                                                                                        tmp_path) -> None:
    """A world's scene is kept with no part for `UNUSED_S`, for the next trial of its world, then dropped to free its
    memory (the house's is 2 GB); a camera that joins it first keeps it."""
    made, _ = stand_in_gl
    now = [1000.0]
    r = Renderer("gpu:0", tmp_path, say=lambda text: None, clock=lambda: now[0])

    def settled(joined) -> None:  # its scene's thread done with the part's going, before the clock moves
        joined.scene.submit("nothing", 5.0, lambda: None).result(5)

    try:
        a = r.join(_scene(), part())
        r.leave(a)
        settled(a)
        now[0] += renderer.UNUSED_S - 1
        r.look()
        assert [s["state"] for s in r.status()["scenes"]] == ["Unused"], r.status()
        b = r.join(_scene(), part())
        assert b.scene is a.scene and len(made) == 1
        now[0] += renderer.UNUSED_S + 1
        r.look()
        assert [(s["state"], s["parts"]) for s in r.status()["scenes"]] == [("Loaded", 1)], r.status()
        r.leave(b)
        settled(b)
        now[0] += renderer.UNUSED_S + 1
        r.look()
        assert r.status()["scenes"] == [] and a.scene.dropped == f"no part drew on it for {renderer.UNUSED_S:g} s"
        a.scene.thread.join(5)
        assert made[0].freed, "a dropped scene is freed"
    finally:
        r.close()


@pytest.mark.contract
def test_idle_scene_waits_for_place_camera_before_cleanup(stand_in_gl, tmp_path, monkeypatch):
    from contextlib import closing

    import mujoco

    from rtb.render import filament, wire
    from rtb.render.place_service import model_bytes, scene_key
    from rtb.render.serve import Door

    monkeypatch.setattr(filament, "is_available", lambda: False)
    now = [0.]
    sock = tmp_path / "mixed.sock"
    blob = model_bytes(mujoco.MjModel.from_xml_string("<mujoco><worldbody/></mujoco>"))
    with closing(Renderer("gpu:0", tmp_path, clock=lambda: now[0])) as r, closing(Door(r, sock, print)) as door:
        old = r.join(_scene(), part())
        r.leave(old)
        old.scene.submit("settled", 5., lambda: None).result(5)
        with closing(wire.connect(sock)) as camera:
            camera.send({"op": "join_place", "key": scene_key(blob, [])}, [blob])
            assert "joined_place" in camera.receive(5)[0]
            now[0] += renderer.UNUSED_S + 1
            r.look()
            assert not old.scene.dropped and not old.scene.world.freed
        until = time.monotonic() + 3
        while door.open and time.monotonic() < until:
            time.sleep(.01)
        r.look()
        assert old.scene.world.freed
        assert not r.status()["scenes"]


@pytest.mark.contract
@pytest.mark.parametrize("available", [True, False])
def test_renderer_finishes_gpu_setup_before_accepting_cameras(stand_in_gl, tmp_path, monkeypatch, available):
    """A live camera must never pay for GPU initialization, including a retry after failure."""
    import mujoco
    from contextlib import closing

    from rtb.render import filament, wire
    from rtb.render.place_service import model_bytes, scene_key
    from rtb.render.serve import Door

    sock = tmp_path / "startup.sock"
    starts, log = [], []

    def start():
        starts.append(sock.exists())
        if not available:
            raise RuntimeError("test GPU unavailable")

    monkeypatch.setattr(filament, "is_available", lambda: True)
    monkeypatch.setattr(filament, "service", start)
    with closing(Renderer("gpu:0", tmp_path)) as renderer, closing(Door(renderer, sock, log.append)):
        with closing(link.Remote(sock, _scene(), part(WINDOW), None)) as live:
            assert starts == [False]
            live.draw(POSES)
            if not available:
                assert any("test GPU unavailable" in s for s in log)
                for size in (1, 2):
                    xml = f'<mujoco><worldbody><geom size="{size}"/></worldbody></mujoco>'
                    blob = model_bytes(mujoco.MjModel.from_xml_string(xml))
                    with closing(wire.connect(sock)) as camera:
                        camera.send({"op": "join_place", "key": scene_key(blob, [])}, [blob])
                        assert camera.receive(5)[0]["joined_place"]["gl"] == "mujoco.Renderer"
                    live.draw(POSES)
            assert starts == [False]


@pytest.mark.contract
def test_recent_frame_timing_is_per_connection_and_expires_on_silence_or_close(stand_in_gl, tmp_path, monkeypatch):
    from contextlib import closing
    from types import SimpleNamespace

    from rtb.render import serve

    now = [10.]
    monkeypatch.setattr(serve, "time", SimpleNamespace(monotonic=lambda: now[0]))
    sock = tmp_path / "timing.sock"
    with closing(Renderer("gpu:0", tmp_path)) as r, closing(serve.Door(r, sock, print)) as door:
        with closing(link.Remote(sock, _scene(), part(WINDOW), None)) as fast:
            for share in [.1] * 9 + [2.]:
                fast.draw(dict(POSES, frame_timing=[share, .08]))
            assert door.frame_share() == .1
            with closing(link.Remote(sock, _scene(), part(WINDOW), None)) as slow:
                # Staggered arrivals can keep both latencies short while drawing fills the device.
                for _ in range(5):
                    slow.draw(dict(POSES, frame_timing=[.54, .5]))
                assert door.frame_share() == pytest.approx(.58)
                now[0] += 3
                for _ in range(5):
                    fast.draw(dict(POSES, frame_timing=[.1, .08]))
                for share in [.4, .5, .6, .9, 1.2]:
                    slow.draw(dict(POSES, frame_timing=[share, .3]))
                assert door.frame_share() == .9
            deadline = time.monotonic() + 3
            while door.open > 1 and time.monotonic() < deadline:
                time.sleep(.01)
            assert door.frame_share() == .1
            now[0] += 3
            assert door.frame_share() is None


@pytest.mark.contract
def test_a_camera_draws_over_its_renderers_door_and_its_part_goes_when_its_connection_closes(stand_in_gl,
                                                                                             tmp_path) -> None:
    """A world's camera reaches its renderer through its door (serve.py, wire.py): its part joins and draws, each
    picture's pixels coming back view after view; a join the renderer refuses says why; and the part goes when its
    connection closes, however it closes (a world's container stopped closes it), leaving its scene unused."""
    from rtb.render.serve import Door

    r = Renderer("gpu:0", tmp_path, say=lambda text: None)
    door = Door(r, tmp_path / "gpu0.sock", say=lambda text: None)
    try:
        camera = link.Remote(tmp_path / "gpu0.sock", _scene(), part([*WINDOW, {"width": 64, "height": 48,
                                                                               "fovy": 50.0}]), None)
        ms, pictures = camera.draw(POSES)
        assert ms >= 0 and [p.shape for p in pictures] == [(120, 160, 3), (48, 64, 3)], [p.shape for p in pictures]
        assert camera.said["device"] == "gpu:0"
        with pytest.raises(RuntimeError, match=r"took no camera: ValueError: '\.\./elsewhere' is no folder of the "
                                               r"render cache"):
            link.Remote(tmp_path / "gpu0.sock", _scene("../elsewhere"), part(), None)
        assert [s["parts"] for s in r.status()["scenes"]] == [1], r.status()
        camera.close()
        deadline = time.monotonic() + 5
        while (r.status()["scenes"][0]["parts"] or door.open) and time.monotonic() < deadline:
            time.sleep(0.01)
        assert [(s["state"], s["parts"]) for s in r.status()["scenes"]] == [("Unused", 0)], r.status()
        assert not door.close_if_idle(60.0) and door.close_if_idle(0.0), "it ends once no camera has been near it"
    finally:
        door.close()
        r.close()


# ------------------------------------------------------------------------------------------- drawn on the CPU


@pytest.fixture
def cpu_world(tmp_path, monkeypatch):
    """A world made here (tests/visuals.py) in a render cache at `tmp_path`, which the process's own renderers read
    (`RTB_CACHE`), cameras drawing on the CPU (`RTB_CAMERA_DEVICE=cpu`): its scene, as a camera joins it. The
    process's own renderers are closed after."""
    software_or_skip()
    monkeypatch.setenv("RTB_CACHE", str(tmp_path))
    monkeypatch.setenv(gpus.SETTING, gpus.CPU)
    monkeypatch.delenv(link.SOCKET, raising=False)
    link._close_own()
    yield scene(tmp_path, floor_and_box(tmp_path / "visual", sky=False))
    link._close_own()


def test_pictures_over_a_renderers_socket_are_those_of_the_processs_own_to_the_bit(cpu_world, tmp_path) -> None:
    """A trial's world draws with its tree's renderer over a socket (link.py's `Remote`), anything else with a
    renderer of its own process (`Local`): the same pictures to the bit. Two cameras of different sizes draw in one
    scene, and a camera's pictures are the same whatever other cameras draw in it and when they go."""
    from rtb.render.serve import Door

    big, small = part([{"width": 160, "height": 120, "fovy": 60.0}]), part([{"width": 64, "height": 48, "fovy": 70.0}])
    other = {"cams": [looking((1.0, 2.0, 0.8), 10.0)]}
    own = link.Local("cpu", cpu_world, big, None)
    alone = own.draw(POSES)[1][0].copy()
    r = Renderer("cpu", tmp_path, say=lambda text: None)
    door = Door(r, tmp_path / "cpu.sock", say=lambda text: None)
    try:
        far = link.Remote(tmp_path / "cpu.sock", cpu_world, big, None)
        beside = link.Local("cpu", cpu_world, small, None)
        assert beside.joined.scene is own.joined.scene, "two cameras of a world share its scene"
        beside.draw(other)
        _, (remote,) = far.draw(POSES)
        _, (again,) = own.draw(POSES)
        beside.close()
        _, (after,) = own.draw(POSES)
        far.close()
    finally:
        door.close()
        r.close()
        own.close()
    drawn = int((alone.astype(int).sum(2) > 0).sum())
    assert alone.shape == (120, 160, 3) and drawn > 10000, f"the CPU drew no picture of the world ({drawn} pixels)"
    for name, picture in (("over the socket", remote), ("beside another camera", again), ("after it went", after)):
        assert np.array_equal(picture, alone), f"{name}: {np.abs(picture.astype(int) - alone).max()}"


def test_parts_with_the_same_meshes_draw_with_one_context_kept_a_while_after_the_last_goes(cpu_world, tmp_path,
                                                                                           monkeypatch) -> None:
    """A case's trials draw the same robots and people: their parts' meshes are put in the scene's context once, by
    the first part that has them, and kept while a part draws with them and for `KEEP_S` after the last goes; a part
    with other meshes has its own (scene.py's `Meshes`). A robot's meshes are clustered once in a process (part.py's
    `clustered`). A part's pictures are the same to the bit with the context another part made, after that part has
    gone, and with the meshes kept for it."""
    a, a_npz = drawn([box_mesh((-0.2, -0.2, 0.0), (0.2, 0.2, 0.41))])
    b, b_npz = drawn([box_mesh((-0.1, -0.3, 0.0), (0.1, 0.3, 0.61))])
    clusterings, cluster = [], lod.cluster
    monkeypatch.setattr(lod, "cluster", lambda v, f: clusterings.append(len(f)) or cluster(v, f))
    poses = {**POSES, "robot": [at(-1.6, 0.0, 0.0)]}  # in the camera's view
    now = [1000.0]
    r = Renderer("cpu", tmp_path, say=lambda text: None, clock=lambda: now[0])

    def picture(joined) -> np.ndarray:
        r.draw(joined, poses)
        return joined.part.read(0).copy()

    def gone(joined) -> None:  # and its scene's thread done with its going, before the clock moves
        r.leave(joined)
        joined.scene.submit("nothing", 5.0, lambda: None).result(5)

    def meshes() -> int:
        return r.status()["scenes"][0]["meshes"]

    try:
        first = r.join(cpu_world, part(drawn=a), a_npz)
        made, alone = first.part.con, picture(first)
        second, third = r.join(cpu_world, part(drawn=a), a_npz), r.join(cpu_world, part(drawn=b), b_npz)
        assert meshes() == 2 and second.part.con is made and third.part.con is not made
        assert not np.array_equal(picture(third), alone), "another robot's part draws its own meshes"
        gone(first)
        assert np.array_equal(picture(second), alone), "with the context another part made, after it went"
        gone(second)
        now[0] += scenes.KEEP_S - 1
        again = r.join(cpu_world, part(drawn=a), a_npz)
        assert again.part.con is made and np.array_equal(picture(again), alone), "with the meshes kept for it"
        gone(again)
        now[0] += scenes.KEEP_S
        gone(third)  # its meshes kept now; those no part has drawn with for KEEP_S freed
        assert meshes() == 1, r.status()
        assert clusterings == [12, 12], "each robot's mesh clustered once"
    finally:
        r.close()


def test_a_cameras_report_names_what_drew_it_and_a_worlds_camera_asks_nothing_of_a_gpu(cpu_world, tmp_path,
                                                                                       monkeypatch) -> None:
    """A camera's report is the `camera` block of its run's record: the device and the driver's own name for itself,
    and how long the renderer took over each picture. Told its renderer's socket, as a trial's world is, a camera draws
    with that renderer whatever device the setting names, and asks nothing of a GPU: until 1 December 2026 every
    world judged its own."""
    from rtb.render import camera as cameras, health
    from rtb.render.serve import Door

    monkeypatch.setattr(cameras, "scene_of", lambda world, samples, people: cpu_world)

    def frame() -> tuple[bytes, dict]:
        cam = cameras.Camera("a world made here", width=160, height=120, fovy=60.0)
        try:
            drawn = cam.draw(30.0, 0.0, POSES["cams"][0])
            return base64.b64decode(drawn["data"]), cam.report()
        finally:
            cam.close()

    own, said = frame()
    assert said["device"] == "cpu" and "llvmpipe" in said["gl"] and said["frames"] == 1, said
    assert said["draw_ms_median"] > 0 and said["render_ms_median"] >= said["draw_ms_median"], said
    r = Renderer("cpu", tmp_path, say=lambda text: None)
    door = Door(r, tmp_path / "cpu.sock", say=lambda text: None)
    try:
        monkeypatch.setenv(link.SOCKET, str(tmp_path / "cpu.sock"))
        monkeypatch.setenv(gpus.SETTING, "gpu:7")  # a GPU this machine has not: never looked for
        monkeypatch.setattr(health, "check_gpu", lambda *a, **kw: pytest.fail("a world's camera judged a GPU"))
        remote, told = frame()
    finally:
        door.close()
        r.close()
    assert remote == own and told["device"] == "cpu", told


def test_a_gpu_that_comes_up_as_a_software_renderer_is_refused_by_name(tmp_path, monkeypatch) -> None:
    """The fall the rule of 5 November was right about: a renderer that was to draw on a GPU and whose OpenGL context
    turns out to be a software renderer's (WSL2's d3d12 falling back to llvmpipe without a word) loads no scene, and
    the camera's join names the GPU, the renderer that came up and what to do. Here the GPU's EGL device is made to be
    Mesa's software one, so its context really is llvmpipe's. Unfaked, a GPU EGL does not show is no CPU either. The
    CPU asked for by name draws, with the thread count the machine's setting gives llvmpipe."""
    from rtb.render import gl

    software_or_skip()
    visual = scene(tmp_path, floor_and_box(tmp_path / "visual", sky=False))
    monkeypatch.setattr(gpus, "_FOUND", [gpus.Gpu(0, "intel", "a GPU with no driver here", "i915",
                                                  ("/dev/dri/renderD999",), None)])
    monkeypatch.delenv(gpus.GIVEN, raising=False)
    monkeypatch.setenv(gpus.THREADS, "3")
    for name in ("LP_NUM_THREADS", "GALLIUM_DRIVER"):
        monkeypatch.delenv(name, raising=False)  # a renderer on the CPU sets them: as they were, after
    on_cpu = Renderer("cpu", tmp_path, say=lambda text: None)
    try:
        joined = on_cpu.join(visual, part())
        on_cpu.draw(joined, POSES)
        assert joined.said["device"] == "cpu" and gl.software(joined.said["gl"]), joined.said
        assert joined.part.read(0).astype(int).sum() > 0, "the CPU drew nothing"
    finally:
        on_cpu.close()
    assert os.environ["LP_NUM_THREADS"] == "3"
    fell = next(i for i, d in enumerate(gl.egl_devices()) if d["software"])
    for faked, said in ((True, r"on gpu:0: it did not load: CpuRendering: the renderer was to draw on gpu:0 \(a GPU "
                                r"with no driver here, i915\) and its OpenGL came up as a software renderer "
                                r"\(llvmpipe.*RTB_CAMERA_DEVICE=cpu to draw on the CPU by choice"),
                        (False, r"on gpu:0: it did not load: NoContext: EGL shows no device for gpu:0")):
        with monkeypatch.context() as fall:
            if faked:
                fall.setattr(gl, "egl_index", lambda devices, gpu: fell)
            on_gpu = Renderer("gpu:0", tmp_path, say=lambda text: None)
            try:
                with pytest.raises(RuntimeError, match=said):
                    on_gpu.join(visual, part())
            finally:
                on_gpu.close()


def test_a_picture_opengl_did_not_draw_is_an_error_never_the_one_before_it_and_its_scene_goes(tmp_path) -> None:
    """A part reads each view into the same array, so a read that OpenGL refuses would leave the last picture there,
    to go out under a new time. A view drawn to and read from a framebuffer that is not complete raises by GL's own
    name for it, where until 30 November 2026 the picture before it came again as new; the renderer drops the scene,
    whose context may be gone, and the next camera's scene draws the picture as ever."""
    from rtb.render import gl

    software_or_skip()  # before PyOpenGL is imported: it reads which platform as it is (gl.py's `egl_devices`)
    from OpenGL import GL

    visual = scene(tmp_path, floor_and_box(tmp_path / "visual", sky=False))
    r = Renderer("cpu", tmp_path, say=lambda text: None)
    try:
        joined = r.join(visual, part())
        r.draw(joined, POSES)
        first = joined.part.read(0).copy()
        world = joined.scene.world

        def unattached() -> None:  # the world's offscreen framebuffer, with nothing left to draw to or read from
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, world.con.offFBO)
            GL.glFramebufferRenderbuffer(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_RENDERBUFFER, 0)
            GL.glFramebufferRenderbuffer(GL.GL_FRAMEBUFFER, GL.GL_DEPTH_STENCIL_ATTACHMENT, GL.GL_RENDERBUFFER, 0)

        joined.scene.submit("the framebuffer taken apart", 5.0, unattached).result(5)
        with pytest.raises(gl.Lost, match="did not draw view 0: GL_INVALID_FRAMEBUFFER_OPERATION"):
            r.draw(joined, POSES)
        assert joined.scene.dropped.startswith("OpenGL lost a picture"), joined.scene.dropped
        anew = r.join(visual, part())
        assert anew.scene is not joined.scene
        r.draw(anew, POSES)
        assert np.array_equal(anew.part.read(0), first)
    finally:
        r.close()


def test_a_drawn_streak_and_mark_glow_in_the_camera_and_cast_no_shadow(tmp_path) -> None:
    """A camera that draws shots draws a pellet's streak and its mark (part.py's `add_shots`), lit by their own glow,
    and casts no shadow from either, where a box of the robot's in the streak's place darkens the floor under the
    lamp. Seen from above, beside the lamp that casts the shadows."""
    from visuals import drawn, floor_mesh, write

    software_or_skip()
    world = scene(tmp_path, write(tmp_path / "visual", [(*floor_mesh(10.0, 0.5), None)], sky=False))
    eye = {"cams": [looking((2.5, 0.6, 1.6), 90.0)]}  # straight down: the picture's up is -x, its right +y
    shots = {"streaks": [[1.8, 0.6, 0.5, 3.2, 0.6, 0.5]], "marks": [[2.5, 0.3, 0.3]]}
    bar, npz = drawn([[0.7, 0.0225, 0.0225]])  # the streak's size, as a geom of the robot's
    r = Renderer("cpu", tmp_path, say=lambda text: None)
    try:
        def picture(given: dict, poses: dict) -> np.ndarray:
            joined = r.join(world, part(**given), npz if "drawn" in given else None)
            try:
                r.draw(joined, {**eye, **poses})
                return joined.part.read(0).astype(int)
            finally:
                r.leave(joined)

        bare = picture({}, {})
        glowing = picture({"shots": True}, {"shots": shots})
        geom = picture({"drawn": bar}, {"robot": [[2.5, 0.6, 0.5, 1, 0, 0, 0, 1, 0, 0, 0, 1]]})
    finally:
        r.close()

    def changed(img: np.ndarray) -> int:
        return int((np.abs(img - bare).sum(2) > 30).sum())

    def shadow(img: np.ndarray) -> int:  # floor made darker and still grey: the shots themselves are yellow and orange
        return int(((img.sum(2) < bare.sum(2) - 30) & (img.max(2) - img.min(2) < 12)).sum())

    print(f"the shots changed {changed(glowing)} pixels and darkened {shadow(glowing)}; the geom darkened "
          f"{shadow(geom)}")
    assert changed(glowing) > 50, "the streak and the mark are not drawn"
    assert shadow(geom) > 100, "the robot's box casts no shadow: the comparison shows nothing"
    assert shadow(glowing) == 0, f"the drawn shots darken {shadow(glowing)} pixels of the floor: a shadow"


def test_preload_compiles_one_cpu_model_without_opening_a_context(stand_in_gl, tmp_path, monkeypatch):
    made, _ = stand_in_gl
    contexts = []
    monkeypatch.setattr(scenes, "context", lambda device: contexts.append(device) or _Context())
    r = Renderer("gpu:0", tmp_path, say=lambda text: None)
    try:
        one = r.join(_scene(), part())
        assert r.preload(_scene("two"))
        assert not r.preload(_scene("two"))
        assert r._next[1].result(timeout=5) is made[1]
        assert contexts == ["gpu:0"] and len(r.status()["scenes"]) == 1
        r.draw(one, POSES)
        r.leave(one)
        two = r.join(_scene("two"), part())
        assert len(made) == 2 and two.scene.world is made[1] and len(contexts) == 2
        r.leave(two)
        with pytest.raises(ValueError, match="no folder"):
            r.preload(_scene("../other"))
    finally:
        r.close()


@pytest.mark.contract
def test_renderer_image_is_pinned_and_its_draw_history_is_separate(tmp_path, monkeypatch, keeper_here):
    import json

    from rtb.hosts.realtime.asks import ask_of
    from rtb.render import start

    monkeypatch.setenv("RTB_CACHE", str(tmp_path))
    monkeypatch.delenv("RTB_FILAMENT_IMAGE", raising=False)
    monkeypatch.setattr(start.images, "tree", lambda: "tree-a")

    def kind(device):
        return ask_of(None, "aloha", renderers=1, device=device).kind

    keeper_here.real_renderers = True
    default = start.ident(), kind("gpu:0"), kind("cpu")
    monkeypatch.setenv("RTB_FILAMENT_IMAGE", "unversioned:latest")
    with pytest.raises(ValueError, match="sha256"):
        start.ident()
    digest = "sha256:" + "a" * 64
    monkeypatch.setenv("RTB_FILAMENT_IMAGE", digest)
    alternate = start.ident()
    assert alternate != default[0] and kind("gpu:0") != default[1] and kind("cpu") == default[2]
    monkeypatch.setattr(start, "status", lambda _: {"device": "gpu:0"})
    with pytest.raises(start.NoAnswer, match="does not match"):
        start.ensure("gpu:0")
    monkeypatch.setattr(start, "status", lambda _: {"device": "gpu:0", "filament_image": digest})
    assert start.ensure("gpu:0") == start.socket_path("gpu:0")

    world = {"RootFS": {"Layers": ["base", "world"]}}
    candidate = {"Id": digest, "Config": {"Labels": {"robotaskbench.filament": "tree-a"}},
                 "RootFS": {"Layers": ["base", "world", "renderer"]}}
    monkeypatch.setattr(start.docker_cli, "docker", lambda *a, **k: json.dumps([world, candidate]))
    start._check_image(digest)
    candidate["RootFS"]["Layers"][1] = "other-world"
    with pytest.raises(ValueError, match="this tree"):
        start._check_image(digest)
    monkeypatch.setenv("RTB_FILAMENT_IMAGE", "sha256:" + "b" * 64)
    assert start.ident() != alternate


@pytest.mark.contract
def test_worker_count_backend_and_ident_isolation(monkeypatch):
    """`start.worker_count`, `start.backend`, `start.kind_tag`, and `start.ident` own renderer policy cleanly."""
    from rtb.install import images
    from rtb.render import start

    monkeypatch.delenv(start.WORKERS_ENV, raising=False)
    monkeypatch.delenv("RTB_RENDERER", raising=False)
    monkeypatch.delenv("RTB_FILAMENT_IMAGE", raising=False)
    monkeypatch.delenv("RTB_FILAMENT_API", raising=False)
    monkeypatch.delenv("RTB_FILAMENT_SW", raising=False)

    assert start.backend("gpu:0") == "filament"
    assert start.backend("cpu") == "classic"
    assert start.kind_tag(on_gpu=True) == f"filament:{images.render_patch_key()}"
    assert start.kind_tag(on_gpu=False) == ""

    assert start.worker_count("gpu:0") is None
    assert start.worker_count("cpu") == 1

    id_default = start.ident()
    monkeypatch.setenv(start.WORKERS_ENV, "3")
    assert start.worker_count("gpu:0") == 3
    assert start.worker_count("cpu") == 1

    # Switching backend or Filament API isolates container identity so classic and Filament never share a daemon
    monkeypatch.setenv("RTB_RENDERER", "classic")
    assert start.backend("gpu:0") == "classic"
    assert start.kind_tag(on_gpu=True) == "classic"
    assert start.worker_count("gpu:0") == 1
    assert start.ident() != id_default

    monkeypatch.delenv("RTB_RENDERER", raising=False)
    monkeypatch.setenv("RTB_FILAMENT_API", "opengl")
    assert start.ident() != id_default
    monkeypatch.delenv("RTB_FILAMENT_API", raising=False)
    for bad in ("0", "-2", "many"):
        monkeypatch.setenv(start.WORKERS_ENV, bad)
        with pytest.raises(ValueError, match=start.WORKERS_ENV):
            start.worker_count("gpu:0")


@pytest.mark.contract
def test_router_door_shards_worlds_via_scm_rights_isolates_crashes_and_reaps_idle(stand_in_gl, tmp_path, monkeypatch):
    """`RouterDoor` routes distinct worlds via `SCM_RIGHTS` FD handoff with zero sibling socket files on disk,
    keeps same-world cameras on one worker using live loaded affinity, sums GPU draw pressure across workers,
    isolates worker crashes without dropping siblings, and reaps idle secondary workers."""
    import socket
    from contextlib import closing

    from rtb.render import pool, serve

    workers: dict[int, tuple[Renderer, serve.Door]] = {}
    spawned: list[int] = []

    class InProcessWorker:
        def __init__(self, slot_id: int, child_sock: socket.socket):
            self.slot_id = slot_id
            self.rc: int | None = None
            self.r = Renderer("gpu:0", tmp_path, say=lambda _: None)
            self.door = serve.Door(self.r, tmp_path / f"unused-{slot_id}.sock", say=lambda _: None,
                                   control_sock=child_sock)
            workers[slot_id] = (self.r, self.door)
            spawned.append(slot_id)

        def poll(self) -> int | None:
            return self.rc

        def terminate(self) -> None:
            if self.rc is None:
                self.rc = 0
                self.door.close()
                self.r.close()

        kill = terminate

        def wait(self, timeout: float | None = None) -> int:
            self.terminate()
            return 0

    main_sock = tmp_path / "gpu0.sock"
    gpu_tel: list[dict[str, float] | None] = [{"free_mb": 20_000.0, "used_mb": 4_000.0, "util": 20.0}]
    with closing(pool.RouterDoor(
        main_sock, "gpu:0", lambda _: None, max_workers=2, worker_idle_s=0.15,
        spawn_worker=InProcessWorker, gpu_probe=lambda: gpu_tel[0],
    )) as router:
        assert spawned == [0], "worker 0 must pre-start before listening"
        assert router.status()["workers"] == 1 and router.status()["max_workers"] == 2
        assert router.frame_share() is None, "idle router must not report GPU utilization without active cameras"

        # Two cameras on world "one" share worker 0; world "two" spawns and routes to worker 1 via SCM_RIGHTS
        with closing(link.Remote(main_sock, _scene("one"), part(WINDOW), None)) as cam_a1, \
             closing(link.Remote(main_sock, _scene("one"), part(WINDOW), None)) as cam_a2, \
             closing(link.Remote(main_sock, _scene("two"), part(WINDOW), None)) as cam_b:
            assert spawned == [0, 1]
            # Zero sibling .wN.sock files created on disk
            assert [p.name for p in tmp_path.glob("*.sock")] == ["gpu0.sock"]

            for _ in range(5):
                _, (img_a1,) = cam_a1.draw(dict(POSES, frame_timing=[0.12, 0.10]))
                _, (img_b,) = cam_b.draw(dict(POSES, frame_timing=[0.35, 0.30]))
            assert img_a1.shape == (120, 160, 3) and img_b.shape == (120, 160, 3)

            router.poll()
            st = router.status()
            assert st["workers"] == 2
            assert sum(s["parts"] for s in st["scenes"]) == 3
            assert len(workers[0][0].status()["scenes"]) == 1
            assert workers[0][0].status()["scenes"][0]["parts"] == 2
            assert workers[1][0].status()["scenes"][0]["parts"] == 1
            # Parallel workers report max(latency, per_worker_draw, gpu_util) — NOT summed CPU draw across workers
            assert router.frame_share() == pytest.approx(0.35)
            # Whole-GPU saturation via live GPU utilization propagates immediately through frame_share()
            gpu_tel[0] = {"free_mb": 20_000.0, "used_mb": 4_000.0, "util": 68.0}
            router.poll()
            assert router.frame_share() == pytest.approx(0.68)
            gpu_tel[0] = {"free_mb": 20_000.0, "used_mb": 4_000.0, "util": 20.0}

            # Simulate worker 1 dying while world "one" on worker 0 stays unaffected
            router.slots[1].proc.terminate()
            router.poll()
            assert 1 not in router.slots
            _, (still_ok,) = cam_a2.draw(POSES)
            assert still_ok.shape == (120, 160, 3)

        # World "two" respawns worker 1 cleanly after crash, then status() alone never reaps worker 1,
        # while poll() reaps idle secondary worker 1 once worker_idle_s elapses.
        with closing(link.Remote(main_sock, _scene("two"), part(WINDOW), None)) as cam_b2:
            assert 1 in router.slots
            cam_b2.draw(POSES)
        time.sleep(0.20)
        assert router.status()["workers"] == 2, "read-only status() must never reap idle workers"
        assert 1 in router.slots
        deadline = time.monotonic() + 3.0
        while 1 in router.slots and time.monotonic() < deadline:
            time.sleep(0.05)
            router.poll()
        assert 1 not in router.slots and 0 in router.slots

        # Verify basename normalization matches wire "visuals/house-abc" with Filament status key "house-abc"
        assert pool._world_key("join", {"scene": {"visual": "visuals/house-abc"}, "part": {}}) == "layout:house-abc"
        assert pool._loaded_keys_from({"scenes": [{"key": "house-abc"}]}) == {"layout:house-abc"}
        assert pool._loaded_keys_from({"scenes": [{"key": "visuals/house-abc, 4 samples"}]}) == {"layout:house-abc"}

        # After idle eviction clears world "one" from worker 0, live affinity forgets it cleanly
        from rtb.render import renderer as renderer_mod

        monkeypatch.setattr(renderer_mod, "UNUSED_S", 0.0)
        workers[0][0].free_unused()
        router.poll()
        assert router.slots[0].loaded == set()
    assert not main_sock.exists()


@pytest.mark.contract
def test_router_door_memory_gated_spawning_and_hot_world_spill(stand_in_gl, tmp_path):
    """Dynamic `max_workers=None` spawns workers only while live GPU/unified memory has headroom (accounting for
    pending worker allocations), stays at 1 worker when telemetry is tight or unavailable, and spills a saturated
    hot world onto a fresh worker when memory allows."""
    import socket
    from contextlib import closing

    from rtb.render import pool, serve

    def make_factory(spawned: list[int]):
        class InProcessWorker:
            def __init__(self, slot_id: int, child_sock: socket.socket):
                self.rc: int | None = None
                self.r = Renderer("gpu:0", tmp_path, say=lambda _: None)
                self.door = serve.Door(self.r, tmp_path / f"mem-{slot_id}.sock", say=lambda _: None,
                                       control_sock=child_sock)
                spawned.append(slot_id)

            def poll(self) -> int | None:
                return self.rc

            def terminate(self) -> None:
                if self.rc is None:
                    self.rc = 0
                    self.door.close()
                    self.r.close()

            kill = terminate

            def wait(self, timeout: float | None = None) -> int:
                self.terminate()
                return 0

        return InProcessWorker

    # 1. Tight memory (< min_free + WORKER_HEADROOM_MB) or missing telemetry -> stays safely at 1 worker
    for tel in (None, {"free_mb": 5000.0, "used_mb": 3000.0, "util": 10.0}):
        spawned: list[int] = []
        sock = tmp_path / ("none.sock" if tel is None else "tight.sock")
        with closing(pool.RouterDoor(
            sock, "gpu:0", lambda _: None, max_workers=None,
            spawn_worker=make_factory(spawned), gpu_probe=lambda t=tel: t, min_free_mb=lambda: 4000.0,
        )) as router:
            assert router.status()["max_workers"] is None
            with closing(link.Remote(sock, _scene("one"), part(WINDOW), None)), \
                 closing(link.Remote(sock, _scene("two"), part(WINDOW), None)):
                assert spawned == [0]

    # 2. Room for 2 extra workers (8500 MB free -> 2 pending 2000 MB reserves block a 4th in the same burst),
    #    then abundant memory allows spilling a saturated hot world ("one") onto a fresh worker.
    for extra in ("three", "four"):
        (tmp_path / extra).mkdir()
        (tmp_path / extra / "done").write_text("")
    spawned = []
    gpu_tel = [{"free_mb": 8500.0, "used_mb": 4000.0, "util": 15.0}]
    sock = tmp_path / "dynamic.sock"
    with closing(pool.RouterDoor(
        sock, "gpu:0", lambda _: None, max_workers=None,
        spawn_worker=make_factory(spawned), gpu_probe=lambda: gpu_tel[0], min_free_mb=lambda: 4000.0,
    )) as router:
        with closing(link.Remote(sock, _scene("one"), part(WINDOW), None)) as cam_one_a, \
             closing(link.Remote(sock, _scene("two"), part(WINDOW), None)), \
             closing(link.Remote(sock, _scene("three"), part(WINDOW), None)):
            # 8500 >= 4000 + 2000 spawns worker 1 for "two"; pending worker 1 leaves 6500 -> Wait:
            # 8500 - 2000 = 6500 >= 6000 spawns worker 2 for "three"; then 8500 - 4000 = 4500 < 6000 stops!
            assert spawned == [0, 1, 2]
            with closing(link.Remote(sock, _scene("four"), part(WINDOW), None)):
                assert spawned == [0, 1, 2], "pending worker headroom must block overshoot during burst"

            # Now saturate worker 0 on "one" and give ample memory -> next "one" client spills to worker 3!
            gpu_tel[0] = {"free_mb": 40_000.0, "used_mb": 10_000.0, "util": 30.0}
            for _ in range(5):
                cam_one_a.draw(dict(POSES, frame_timing=[0.55, 0.55]))
            router.poll()
            assert router.slots[0].draw_share == pytest.approx(0.55)
            with closing(link.Remote(sock, _scene("one"), part(WINDOW), None)) as cam_one_b:
                assert spawned == [0, 1, 2, 3], "saturated hot world must spill to a new worker when memory allows"
                _, (img,) = cam_one_b.draw(POSES)
                assert img.shape == (120, 160, 3)


@pytest.mark.contract
def test_layout_pool_routes_gpu_filament_gl_scene_and_degrades_on_runtime_error(tmp_path, monkeypatch):
    """`LayoutPool` serves regular GPU Filament views (`bottom_up=False`) and falls back to classic GL for
    `ortho`, `shots`, CPU, `RTB_RENDERER=classic`, or a runtime Filament failure; `CameraAsk.gl_scene` mirrors that."""
    from types import SimpleNamespace

    from rtb.hosts.realtime.asks import CameraAsk
    from rtb.render import filament, serve

    fake_svc = SimpleNamespace(stats=lambda: {"world_entries": []}, evict_unused=lambda *a, **k: None)
    pool_gpu = serve.LayoutPool(SimpleNamespace(device="gpu:0"), fake_svc, filament_image="render:deadbeef")
    pool_cpu = serve.LayoutPool(SimpleNamespace(device="cpu"), fake_svc)

    monkeypatch.delenv("RTB_RENDERER", raising=False)
    monkeypatch.setattr(filament, "is_available", lambda: True)
    assert pool_gpu.can_serve(part())
    assert pool_gpu.can_serve(part([{"width": 160, "height": 120, "fovy": 60.0, "depth": True}]))
    assert not pool_gpu.can_serve(part(ortho=True))
    assert not pool_gpu.can_serve(part(shots=True))
    assert not pool_cpu.can_serve(part())

    cam = CameraAsk("turtlebot3", "house", ("front 640 x 480",), 10.0, samples=4)
    cam_shots = CameraAsk("turtlebot3", "house", ("front 640 x 480",), 10.0, samples=4, shots=True)
    assert cam.gl_scene(on_gpu=True) is None
    assert cam.gl_scene(on_gpu=False) == "house@4"
    assert cam_shots.gl_scene(on_gpu=True) == "house@4"

    monkeypatch.setenv("RTB_RENDERER", "classic")
    assert not pool_gpu.can_serve(part())
    assert cam.gl_scene(on_gpu=True) == "house@4"


@pytest.mark.contract
def test_filament_layout_init_releases_refcount_on_warmup_failure_and_stats_avoids_gpu_thread(monkeypatch, tmp_path):
    """A failing `FilamentLayoutSession` warmup must release its world refcount, and `_FilamentService.stats()`
    reads its lock-guarded snapshot without ever dispatching onto the GPU thread."""
    from collections import OrderedDict
    import threading
    import weakref
    from types import SimpleNamespace
    import mujoco

    from rtb.render import filament

    overlay = mujoco.MjModel.from_xml_string("<mujoco/>")
    data = mujoco.MjData(overlay)
    parked = filament._make_parked_data(overlay)
    entry = SimpleNamespace(meta={}, refcount=0, last_used=0.0)
    calls = []

    class BoomSvc:
        def get_shared_world(self, path):
            entry.refcount += 1
            return entry

        def call(self, fn):
            calls.append(fn.__name__)
            if fn.__name__ == "_warmup":
                raise RuntimeError("vulkan boom")
            return fn()

        _active = None

        def _evict_idle(self):
            pass

    monkeypatch.setattr(
        filament, "_build_overlay_from_drawn",
        lambda *a, **kw: (overlay, data, {"dyn_mocap": [], "movers": {}, "parked_data": parked, "stats": {}}),
    )
    with pytest.raises(RuntimeError, match="vulkan boom"):
        filament.FilamentLayoutSession(
            tmp_path, part={"views": [{"width": 64, "height": 48, "fovy": 60.0}]}, svc=BoomSvc(),
        )
    assert entry.refcount == 0, "failed warmup must decrement shared world refcount"
    assert "_drop" in calls

    # _FilamentService.stats() must never call self.call()
    svc = object.__new__(filament._FilamentService)
    svc._worlds = OrderedDict()
    svc._models = OrderedDict()
    svc._meta_lock = threading.Lock()
    svc._world_inflight = weakref.WeakValueDictionary()
    svc._stats_snap = {"cached_worlds": 0, "cached_models": 0, "worlds": {}, "world_entries": [], "total_world_tex_mb": 0.0}
    svc.readback_retries = 2
    svc.call = lambda fn: pytest.fail("stats() must not dispatch onto the GPU thread")
    st = svc.stats()
    assert st["cached_worlds"] == 0 and st["readback_retries"] == 2


@pytest.mark.contract
def test_router_door_falls_back_to_healthy_worker_when_secondary_spawn_fails(stand_in_gl, tmp_path):
    """If spawning a secondary Filament worker fails (e.g. Vulkan driver context limit), `RouterDoor` cleans up the
    failed slot, enters spawn cooldown, and routes the client onto a healthy ready worker instead of failing the trial."""
    import socket
    from contextlib import closing

    from rtb.render import pool, serve

    (tmp_path / "three").mkdir(exist_ok=True)
    (tmp_path / "three" / "done").write_text("")
    attempts: list[int] = []
    notes: list[str] = []

    class DeadProc:
        def poll(self) -> int:
            return -6

        def terminate(self) -> None:
            pass

        kill = terminate

        def wait(self, timeout: float | None = None) -> int:
            return -6

    class HealthyWorker:
        def __init__(self, slot_id: int, child_sock: socket.socket):
            self.rc: int | None = None
            self.r = Renderer("gpu:0", tmp_path, say=lambda _: None)
            self.door = serve.Door(self.r, tmp_path / f"fb-{slot_id}.sock", say=lambda _: None,
                                   control_sock=child_sock)

        def poll(self) -> int | None:
            return self.rc

        def terminate(self) -> None:
            if self.rc is None:
                self.rc = 0
                self.door.close()
                self.r.close()

        kill = terminate

        def wait(self, timeout: float | None = None) -> int:
            self.terminate()
            return 0

    def spawn(slot_id: int, child_sock: socket.socket):
        attempts.append(slot_id)
        if slot_id == 0:
            return HealthyWorker(slot_id, child_sock)
        child_sock.close()  # simulate worker aborting during FEngine::create before sending "ready"
        return DeadProc()

    sock = tmp_path / "fallback.sock"
    with closing(pool.RouterDoor(
        sock, "gpu:0", notes.append, max_workers=None,
        spawn_worker=spawn, gpu_probe=lambda: {"free_mb": 40_000.0, "used_mb": 2_000.0, "util": 10.0},
        min_free_mb=lambda: 4000.0,
    )) as router:
        with closing(link.Remote(sock, _scene("one"), part(WINDOW), None)) as c1, \
             closing(link.Remote(sock, _scene("two"), part(WINDOW), None)) as c2, \
             closing(link.Remote(sock, _scene("three"), part(WINDOW), None)) as c3:
            # Worker 1 failed on "two" -> fell back to worker 0 and set spawn cooldown so "three" did not re-attempt
            assert attempts == [0, 1]
            assert list(router.slots) == [0]
            assert any("falling back to worker 0" in n for n in notes), notes
            for cam in (c1, c2, c3):
                _, (img,) = cam.draw(POSES)
                assert img.shape == (120, 160, 3)
