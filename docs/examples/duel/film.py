"""Record a live RTB spectator camera, including the simulator's shot trails."""

from pathlib import Path

import numpy as np
from imageio_ffmpeg import write_frames

from rtb.mujoco.camera import hidden_models, look_at
from rtb.mujoco.geoms import body_poses, export_geometry, npz_bytes
from rtb.render.camera import Camera


def view(t, a, b):
    """Alternate between the two trailing views and the whole street crossing."""
    up = np.array([0.0, 0.0, 0.04])
    mid = (a + b) / 2 + up
    if t >= 6.75:
        return look_at(mid + [0.25, -1.25, 0.48], mid)
    if t < 2.76 or 3.66 < t < 4.69 or 5.92 < t < 6.75:
        near, far = (a, b) if t < 2.76 else (b, a)
        axis = far - near
        axis[2] = 0.0
        eye = near + up - 0.46 * axis / max(np.linalg.norm(axis), 0.01) + [0.0, -0.31, 0.015]
        # Center the pair in the image even when one drone is much closer.
        directions = [point + up - eye for point in (near, far)]
        return look_at(eye, eye + sum(d / np.linalg.norm(d) for d in directions))
    return look_at(mid + [-0.23, -1.25 * max(np.linalg.norm(a - b), 0.7), -0.065], mid)


class Spectator:
    """Save raw frames from RTB at 50 Hz and play them back at 30 fps."""

    def __init__(self, plant, seed, path: Path, stack):
        self.bodies = [body for drone in plant.adapters.values() for body in sorted(drone.view.bodies)]
        geometry, meshes = export_geometry(plant.model, self.bodies)
        size = (1600, 900)
        self.writer = write_frames(str(path), size, fps=30, quality=None, macro_block_size=1, codec="libx264",
                                   output_params=["-vf", "scale=1280:720:flags=lanczos", "-crf", "21",
                                                  "-preset", "slow", "-threads", "6", "-movflags", "+faststart"])
        self.writer.send(None)
        stack.callback(self.writer.close)
        self.camera = Camera(plant.world, width=size[0], height=size[1], fovy=35, samples=4,
                             hide=hidden_models(plant.world, seed), robot=geometry, npz=npz_bytes(meshes),
                             shots=True, encoding="rgb", raw=self._save)
        stack.callback(self.camera.close)
        self.frame = None

    def _save(self, t, rgb):
        self.frame = rgb.tobytes()
        self.writer.send(self.frame)

    def capture(self, plant):
        t = float(plant.data.time)
        # Skip the idle startup. Always keep the deciding step, even between camera ticks.
        if t < 0.8 or (round(t * 100) % 2 and not plant.pellets.struck):
            return
        a, b = (plant.data.xpos[plant.adapters[side].view.root] for side in ("a", "b"))
        self.camera.draw(60.0, t, view(t, a, b), robot=body_poses(plant.data, self.bodies),
                         shots=plant.pellets.drawn(t))

    def hold(self):
        if self.frame is not None:
            for _ in range(30):
                self.writer.send(self.frame)
