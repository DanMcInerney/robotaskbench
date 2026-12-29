"""The Microduck's head camera as `mediad --sim-camera` takes it: each picture as UYVY into the ring that the robot's
unit `feed` sends on. BT.601 limited range, the ISP's convention, which `mediad`'s `GET /frame` turns back (its
uyvy/src/lib.rs). The maker's own simulator sends full range."""

from __future__ import annotations

import numpy as np

from rtb.kits.picture_ring import Crossing, Pictures

from .feed import FRAME_BYTES, HEIGHT, PARTS, WIDTH

# Each buffer's minimum, default and maximum in bytes: larger than a frame, so that one reaches `mediad` in one send
RECEIVE_BUFFER, SEND_BUFFER = (4096, 8_388_608, 8_388_608), (4096, 4_194_304, 4_194_304)
DOCKER_ARGS = ("--sysctl", "net.ipv4.tcp_rmem=" + " ".join(map(str, RECEIVE_BUFFER)),
               "--sysctl", "net.ipv4.tcp_wmem=" + " ".join(map(str, SEND_BUFFER)))
_LUMA = np.rint(16.0 + np.arange(256) * 219.0 / 255.0).astype(np.uint8)  # full range to limited, per level
_CHROMA = np.rint(128.0 + (np.arange(256) - 128.0) * 224.0 / 255.0).astype(np.uint8)
_LUMA_TABLE = _LUMA.tolist()  # as Pillow's `point` takes them: an L image's, and a YCbCr one's three bands
_CHROMA_TABLES = [*range(256), *_CHROMA.tolist(), *_CHROMA.tolist()]  # (its Y isn't used)


def uyvy_from_rgb(rgb: np.ndarray, out: np.ndarray) -> None:
    """Into `out`, `FRAME_BYTES` long, each pixel pair's chroma from the pair's mean, as the maker's simulator does."""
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
    def __init__(self, crossing: Crossing):
        super().__init__(crossing, PARTS, self._uyvy)
        self.out = np.empty(FRAME_BYTES, np.uint8)

    def _uyvy(self, rgb: np.ndarray, views=None) -> tuple[np.ndarray]:
        uyvy_from_rgb(rgb, self.out)
        return (self.out,)
