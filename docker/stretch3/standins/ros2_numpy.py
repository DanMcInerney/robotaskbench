"""RTB's stand-in for the ROS package `ros2_numpy`, which Jazzy's repository doesn't have: a transform's 4 x 4 matrix, the
one conversion hello_helpers asks for."""

import numpy as np


def numpify(transform) -> np.ndarray:
    t, q = transform.translation, transform.rotation
    w, v = q.w, np.array([q.x, q.y, q.z])
    n = w * w + v @ v
    m = np.eye(4)
    m[:3, :3] = ((w * w - v @ v) * np.eye(3) + 2 * np.outer(v, v)
                 + 2 * w * np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])) / n
    m[:3, 3] = t.x, t.y, t.z
    return m
