"""The Microduck's head camera (rtb/robots/microduck/camera.py and feed.py): what `mediad` gets, and the feed as the
robot's image runs it."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from rtb.core.world import REPO
from rtb.hosts.realtime import PICTURES
from rtb.install.images import robot_files
from rtb.kits import picture_ring
from rtb.robots.microduck import camera as cam

# full-range RGB as BT.601's limited range: (Y, Cb, Cr)
LEVELS = {(255, 255, 255): (235, 128, 128), (0, 0, 0): (16, 128, 128), (255, 0, 0): (81, 90, 240),
          (0, 255, 0): (145, 54, 34), (0, 0, 255): (41, 240, 110)}
RED_BLUE = (165, 81, 175, 41)  # a pair of red then blue: U, Y0, V, Y1


def test_a_raw_picture_reaches_mediad_in_its_levels_and_order() -> None:
    """In BT.601's limited range, as U Y0 V Y1 with each pair's chroma from its mean, which `mediad` turns back."""
    rgb = np.zeros((cam.HEIGHT, cam.WIDTH, 3), np.uint8)
    band = cam.HEIGHT // (len(LEVELS) + 1)
    for i, colour in enumerate(LEVELS):
        rgb[i * band:(i + 1) * band] = colour
    rgb[len(LEVELS) * band:, 0::2], rgb[len(LEVELS) * band:, 1::2] = (255, 0, 0), (0, 0, 255)
    out = np.empty(cam.FRAME_BYTES, np.uint8)
    cam.uyvy_from_rgb(rgb, out)
    pairs = out.reshape(cam.HEIGHT, cam.WIDTH // 2, 4).astype(int)
    for i, (y, u, v) in enumerate(LEVELS.values()):
        assert np.abs(pairs[i * band + band // 2, 100] - (u, y, v, y)).max() <= 1, i
    assert np.abs(pairs[-1, 100] - RED_BLUE).max() <= 1, pairs[-1, 100]


def test_the_feed_runs_as_the_image_runs_it_and_takes_only_the_head_cameras_ring(tmp_path: Path) -> None:
    """`python3 -I` on the files of the robot's layer, with nothing else of RTB's and no package (-S)."""
    image = tmp_path / "microduck"
    image.mkdir()
    for place, source in robot_files("microduck"):
        if place.startswith("/opt/rtb/microduck/") and place.endswith(".py"):
            shutil.copy(REPO / source, image / Path(place).name)
    ring = picture_ring.PictureRing(picture_ring.Crossing(str(tmp_path / "pictures")), cam.PARTS)
    ring.write(0.5, [bytes([7]) * cam.FRAME_BYTES])
    other = picture_ring.PictureRing(picture_ring.Crossing(str(tmp_path / "other")), picture_ring.raw_parts("head", 4, 2))
    script = ("import runpy, sys; m = runpy.run_path(sys.argv[1]); room = [bytearray(m['FRAME_BYTES'])]\n"
              "print(m['Ring'](sys.argv[2], m['PARTS']).next(1 << 62, room).t, room[0][-1], 'rtb' in sys.modules)\n"
              "try: m['Ring'](sys.argv[3], m['PARTS']).next(1 << 62, room)\n"
              "except ValueError as e: print('refused' if 'where this camera' in str(e) else e)\n"
              "print(m['RING'])")
    ran = subprocess.run([sys.executable, "-I", "-S", "-c", script, str(image / "feed.py"), str(tmp_path / "pictures"),
                          str(tmp_path / "other")], capture_output=True, text=True, timeout=60)
    ring.close()
    other.close()
    assert ran.returncode == 0, ran.stderr
    assert ran.stdout.split() == ["0.5", "7", "False", "refused", PICTURES]
