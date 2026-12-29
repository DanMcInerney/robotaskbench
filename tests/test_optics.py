"""What a camera's sensor makes of what stands before it (rtb/render/optics.py)."""

import numpy as np

from rtb.render.optics import degrade_depth, degrade_rgb


def test_a_grey_cameras_noise_is_grey():
    noisy = degrade_rgb(np.full((64, 64, 3), 120, np.uint8), noise_std=18.0, grayscale=True, rng=np.random.default_rng(7))
    assert np.ptp(noisy, axis=2).max() == 0 and noisy.std() > 5.0


def test_a_depth_camera_reads_nothing_out_of_its_range_and_a_little_wrong_within_it():
    depth = np.full((64, 64), 1.5, np.float32)
    depth[:10], depth[54:], depth[20, :3] = 0.02, 25.0, (np.nan, np.inf, -np.inf)
    read = degrade_depth(depth, min_m=0.10, max_m=6.0, rng=np.random.default_rng(3))
    assert not read[:10].any() and not read[54:].any() and not read[20, :3].any()
    within = read[30:50][read[30:50] > 0]
    assert within.size > 1000 and abs(within.mean() - 1.5) < 0.005
    assert 0.005 < within.std() < 0.010  # 1.5 mm + 2.5 mm/m2 x 1.5 m squared: 7.1 mm
