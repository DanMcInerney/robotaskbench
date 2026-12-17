"""The Microduck's head camera, its two contracts (rtb/robots/microduck/camera.py):
- with `mediad`: a raw picture reaches it in BT.601's limited range, as U Y0 V Y1 with each pair's chroma from the
  pair's mean, which its GET /frame turns back (the maker's `uyvy` crate, `rgb_from_uyvy`);
- with the feed in the robot's container (rtb/robots/microduck/feed.py, which can't import RTB): it reads the ring as
  the world writes it, knows a picture that's been written over, and a truncate from the robot's side doesn't stop the
  world writing.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from rtb.robots.microduck import camera as cam
from rtb.robots.microduck import feed

# full-range RGB as BT.601's limited range: (Y, Cb, Cr)
LEVELS = {(255, 255, 255): (235, 128, 128), (0, 0, 0): (16, 128, 128), (255, 0, 0): (81, 90, 240),
          (0, 255, 0): (145, 54, 34), (0, 0, 255): (41, 240, 110)}
RED_BLUE = (165, 81, 175, 41)  # a pair of red then blue: U, Y0, V, Y1


def test_a_raw_picture_reaches_mediad_in_its_levels_and_order() -> None:
    rgb = np.zeros((cam.HEIGHT, cam.WIDTH, 3), np.uint8)
    band = cam.HEIGHT // (len(LEVELS) + 1)
    for i, colour in enumerate(LEVELS):
        rgb[i * band:(i + 1) * band] = colour
    rgb[len(LEVELS) * band:, 0::2], rgb[len(LEVELS) * band:, 1::2] = (255, 0, 0), (0, 0, 255)
    out = np.empty(cam.FRAME_BYTES, np.uint8)
    cam.uyvy_from_rgb(rgb, out)
    pairs = out.reshape(cam.HEIGHT, cam.WIDTH // 2, 4).astype(int)
    for i, (colour, (y, u, v)) in enumerate(LEVELS.items()):
        got = pairs[i * band + band // 2, 100]
        assert np.abs(got - (u, y, v, y)).max() <= 1, (colour, got)
    assert np.abs(pairs[-1, 100] - RED_BLUE).max() <= 1, pairs[-1, 100]


def test_the_feed_reads_the_worlds_ring_with_the_rings_own_reader_at_its_place_in_the_cameras_volume() -> None:
    from rtb.hosts.realtime import PICTURES
    from rtb.kits import picture_ring

    assert feed.Ring is picture_ring.Ring  # no copy of the layout
    assert feed.RING == PICTURES
    assert (feed.PARTS, feed.FPS, feed.PORT) == (cam.PARTS, cam.FPS, cam.PORT)
    # the image holds the reader beside the feed, which runs under `python3 -I` and puts its own folder on its path
    # (RTB's own files are the tree's layer on the image's base, as the robot's manifest names them)
    from rtb.install.images import robot_files

    files = robot_files("microduck")
    assert ("/opt/rtb/microduck/feed.py", "rtb/robots/microduck/feed.py") in files
    assert ("/opt/rtb/microduck/picture_ring.py", "rtb/kits/picture_ring.py") in files


def test_the_feed_runs_as_the_image_runs_it_and_takes_only_the_head_cameras_ring(tmp_path: Path) -> None:
    """As the unit starts it: `python3 -I` on the file, the ring's module beside it and nothing else of RTB's."""
    import shutil
    import subprocess
    import sys

    from rtb.kits import picture_ring

    image = tmp_path / "microduck"
    image.mkdir()
    shutil.copy(feed.__file__, image / "feed.py")
    shutil.copy(picture_ring.__file__, image / "picture_ring.py")
    ring = picture_ring.PictureRing(picture_ring.Crossing(str(tmp_path / "pictures")), cam.PARTS)
    ring.write(0.5, [bytes([7]) * cam.FRAME_BYTES])
    other = picture_ring.PictureRing(picture_ring.Crossing(str(tmp_path / "other")), picture_ring.raw_parts("head", 4, 2))
    script = ("import runpy, sys; m = runpy.run_path(sys.argv[1]); room = [bytearray(m['FRAME_BYTES'])]\n"
              "print(m['Ring'](sys.argv[2], m['PARTS']).next(1 << 62, room).t, room[0][-1], 'rtb' in sys.modules)\n"
              "try: m['Ring'](sys.argv[3], m['PARTS']).next(1 << 62, room)\n"
              "except ValueError as e: print('refused' if 'where this camera' in str(e) else e)")
    ran = subprocess.run([sys.executable, "-I", "-S", "-c", script, str(image / "feed.py"), str(tmp_path / "pictures"),
                          str(tmp_path / "other")], capture_output=True, text=True, timeout=60)
    ring.close()
    other.close()
    assert ran.returncode == 0 and ran.stdout.split() == ["0.5", "7", "False", "refused"], ran.stdout + ran.stderr


@pytest.mark.linux  # the ring in /dev/shm needs Linux, not a running robot: a plain world container elsewhere
@pytest.mark.parametrize("robot", ["microduck"])  # where the Microduck runs: Linux, so the world lane elsewhere
def test_the_feed_reads_the_ring_as_the_world_writes_it(robot: str, tmp_path: Path) -> None:
    from rtb.kits.picture_ring import Crossing, PictureRing

    path, later = tmp_path / "camera" / "pictures", 1 << 62  # `later` on CLOCK_MONOTONIC than any picture is written
    ring, reader = PictureRing(Crossing(str(path)), cam.PARTS), feed.Ring(str(path), feed.PARTS)
    pictures = [bytes([n]) * cam.FRAME_BYTES for n in range(1, 5)]
    for n, picture in enumerate(pictures, 1):
        ring.write(n / 30, [picture])
    got = [bytearray(cam.FRAME_BYTES)]
    assert reader.next(later, got).t == 4 / 30 and got[0] == pictures[3]
    os.truncate(path, 0)  # the robot's side, hacking its own camera's feed
    assert reader.next(later, got) is None
    ring.write(5 / 30, [pictures[0]])  # the world writes on
    assert reader.next(later, got).t == 5 / 30 and got[0] == pictures[0]
    ring.close()
