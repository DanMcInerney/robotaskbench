"""The Microduck's head camera as `mediad` takes it, the world's side. `mediad --sim-camera` reads frames from a TCP connection it makes to the port its
flag names, in the maker's own format: `[u32 little-endian length][raw UYVY frame]`, again and again, with no handshake
(read: `mediad/src/pipeline.rs`, `read_frames`). The robot's container's own unit, `feed`
(rtb/robots/microduck/feed.py), serves it there at 30 frames a second, `mediad`'s rung, from the newest picture the
world has drawn, and the world draws 30 new pictures a second (the kit's `CAMERA_HZ`), so each frame can be a new
picture.

**The pictures.** The plant's renderer draws the head camera raw, at that rate: each picture's RGB comes to
`RawPictures` on the renderer's own thread (the kit's `camera_config` sets it as the camera's `raw`), which turns it
into UYVY (`uyvy_from_rgb`) and writes it into a ring in the camera's volume. The world's step thread only asks for
pictures (rtb/mujoco/eye.py): it never renders, turns or writes one.

**The colours.** BT.601 limited range, the ISP's convention, which `mediad`'s `GET /frame` turns back with the same
coefficients (read: `uyvy/src/lib.rs`, `rgb_from_uyvy`), with each pixel pair's chroma from the pair's mean, as the
maker's twin does. The twin sends full-range BT.601 (`sim/camera.py`'s `to_uyvy`), so its console's picture is off by
the difference; here `GET /frame` equals the render. Pillow does the colour sums and the level maps, numpy the packing.

**The ring**, `/run/rtb/camera/pictures`, is the kits' shared one (rtb/kits/picture_ring.py has its layout, its writer and
why it is written and never mapped), its pictures already UYVY. The feed reads it with the same module's reader, which lies beside it in the robot's image. Nothing on the
renderer's thread raises: the first error is kept, the kit's start fails by it when the first picture didn't reach the
ring, and the kit's report counts the rest, which makes a trial's record invalid (rtb/trial/classify.py).

**The robot's container** (`DOCKER_ARGS`, its `docker run`): TCP's buffers start larger than a frame, so each of the
feed's frames is in `mediad`'s queue in one send on loopback.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np

from rtb.kits.picture_ring import Crossing, Pictures, raw_parts

WIDTH, HEIGHT, FPS = 1280, 720, 30  # `[media] quality`'s default rung, 720p30 (/etc/robot/robotd.toml)
PORT = 7901  # the port `--sim-camera` names (the maker's own first frame port: scripts/duck-sim), on loopback only
PARTS = raw_parts("head", WIDTH, HEIGHT, 2)  # UYVY's two bytes a pixel
FRAME_BYTES = PARTS[0].room
# What the robot's container asks of its kernel (the module's text), each buffer's minimum, default and maximum in bytes
RECEIVE_BUFFER, SEND_BUFFER = (4096, 8_388_608, 8_388_608), (4096, 4_194_304, 4_194_304)
DOCKER_ARGS = ("--sysctl", "net.ipv4.tcp_rmem=" + " ".join(map(str, RECEIVE_BUFFER)),
               "--sysctl", "net.ipv4.tcp_wmem=" + " ".join(map(str, SEND_BUFFER)))
_LUMA = np.rint(16.0 + np.arange(256) * 219.0 / 255.0).astype(np.uint8)  # full range to limited, per level
_CHROMA = np.rint(128.0 + (np.arange(256) - 128.0) * 224.0 / 255.0).astype(np.uint8)
_LUMA_TABLE = _LUMA.tolist()  # the same, as Pillow's `point` takes them: an L image's, and a YCbCr one's three bands
_CHROMA_TABLES = [*range(256), *_CHROMA.tolist(), *_CHROMA.tolist()]  # (its Y isn't used)

THUMB = 8  # a picture's every 8th pixel each way, kept as drawn: `RawPictures.last`, and in grey `RawPictures.recent`
LAST_PICTURE = "camera_last.png"  # the kit's save of the newest, beside the run's result
# How far back `RawPictures.recent` keeps each picture, past a case's hold window: the run is saved after that window,
# so the pictures drawn as the agent closed are still there to hold its last `GET /frame` to
RECENT_S = 8.0
RECENT_PICTURES = "camera_recent.npz"  # the kit's save of them, beside the run's result: each one's `t` and `grey`
_GREY = np.array([299, 587, 114], np.uint32)  # BT.601's luma weights, in thousandths


def grey(rgb: np.ndarray) -> np.ndarray:
    """An RGB picture's luma, rounded, as uint8."""
    return (((rgb.astype(np.uint32) * _GREY).sum(axis=-1) + 500) // 1000).astype(np.uint8)


def uyvy_from_rgb(rgb: np.ndarray, out: np.ndarray) -> None:
    """A raw picture (height x width x 3 bytes of full-range RGB, top row first) as packed UYVY in `out`, a byte array
    of `FRAME_BYTES`: BT.601 limited range, with each pixel pair's chroma from the pair's mean (the module's text).
    Pillow does the colour sums and the level maps, numpy the packing, both mostly outside the GIL."""
    from PIL import Image

    if rgb.shape != (HEIGHT, WIDTH, 3) or rgb.dtype != np.uint8:
        raise ValueError(f"the head camera's raw picture is {rgb.dtype} {rgb.shape}, not uint8 ({HEIGHT}, {WIDTH}, 3)")
    picture = Image.frombuffer("RGB", (WIDTH, HEIGHT), np.ascontiguousarray(rgb), "raw", "RGB", 0, 1)
    luma = np.asarray(picture.convert("L").point(_LUMA_TABLE))  # Pillow's L is BT.601's luma, as JPEG's Y
    chroma = np.asarray(picture.reduce((2, 1)).convert("YCbCr").point(_CHROMA_TABLES))
    packed = out.reshape(HEIGHT, WIDTH // 2, 4)
    packed[..., 1::2] = luma.reshape(HEIGHT, WIDTH // 2, 2)  # Y0, Y1
    packed[..., 0::2] = chroma[..., 1:3]  # U (Cb), V (Cr)


class RawPictures(Pictures):
    """The renderer's raw output for the head camera: called with each picture's time and RGB on the renderer's thread
    (the module's text). `last` is the newest picture written, its time and every `THUMB`th pixel as the renderer gave it; `recent` is each one written in the last
    `RECENT_S`, its time and the same pixels in grey, which a run's last `GET /frame` is held to
    (tests/test_command_solver.py)."""

    def __init__(self, crossing: Crossing):
        super().__init__(crossing, PARTS, self._uyvy)
        self.out: np.ndarray | None = None
        self.last: tuple[float, np.ndarray] | None = None
        self.recent: deque[tuple[float, np.ndarray]] = deque(maxlen=int(RECENT_S * FPS))

    def _uyvy(self, rgb: np.ndarray, views=None) -> tuple[np.ndarray]:
        if self.out is None:
            self.out = np.empty(FRAME_BYTES, np.uint8)
        uyvy_from_rgb(rgb, self.out)
        return (self.out,)

    def wrote(self, t: float, rgb: np.ndarray) -> None:
        thumb = rgb[::THUMB, ::THUMB].copy()
        self.last = (t, thumb)
        self.recent.append((t, grey(thumb)))

    def save_last(self, out_dir) -> None:
        """The newest picture's `last`, as `LAST_PICTURE` in `out_dir`, and the `recent` ones, as `RECENT_PICTURES`, if
        there are any."""
        with self.lock:  # a picture the renderer finishes meanwhile goes in after
            last, recent = self.last, list(self.recent)
        if last is not None:
            from PIL import Image

            Image.fromarray(last[1]).save(Path(out_dir) / LAST_PICTURE)
        if recent:
            np.savez_compressed(Path(out_dir) / RECENT_PICTURES, t=np.array([t for t, _ in recent]),
                                grey=np.stack([g for _, g in recent]))
