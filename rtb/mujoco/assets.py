"""Where robot files come from, and how a robot spec is attached into a scene.

Menagerie models download through `mujoco-menagerie` into assets/cache/menagerie (gitignored); vendored files live
in third_party/. Attaching keeps the scene's <option>, so `copy_options` copies the robot's options into the scene
first.
"""

from __future__ import annotations

import os

from ..core.world import REPO

THIRD_PARTY = REPO / "third_party"
os.environ.setdefault("MENAGERIE_CACHE_DIR", str(REPO / "assets" / "cache" / "menagerie"))

import mujoco  # noqa: E402
import mujoco_menagerie  # noqa: E402  (reads MENAGERIE_CACHE_DIR on first use)
import numpy as np  # noqa: E402

OPTION_FIELDS = (
    "timestep", "integrator", "cone", "impratio", "iterations", "ls_iterations", "tolerance", "ls_tolerance",
    "noslip_iterations", "noslip_tolerance", "solver", "jacobian", "density", "viscosity", "wind", "gravity",
    "disableflags", "enableflags", "ccd_iterations",
)


def menagerie_spec(robot: str, entry: str | None = None) -> mujoco.MjSpec:
    """A Menagerie robot's spec; `entry` defaults to the robot model, not the scene (the package's default).

    Also checks `/rtb-menagerie` (read-only host cache bind mount inside air-gapped sealed world containers)
    so suite/imported Menagerie robots work inside `--network none` trials with zero Docker base rebuilds.
    """
    from pathlib import Path

    # First check if a read-only mounted Menagerie cache (sealed world container) already holds this model.
    extra_root = Path("/rtb-menagerie") / "models"
    if extra_root.is_dir():
        hits = sorted(extra_root.glob(f"{robot}-*/.complete"))
        if hits:
            folder = hits[-1].parent
            if entry:
                cand = folder / (entry if entry.endswith(".xml") else f"{entry}.xml")
                if cand.is_file():
                    return mujoco.MjSpec.from_file(str(cand))
            xmls = [p for p in sorted(folder.glob("*.xml")) if not p.name.startswith("scene")]
            if xmls:
                return mujoco.MjSpec.from_file(str(xmls[0]))
    r = mujoco_menagerie.get(robot)
    return r.spec(entry or r.default_model)


def copy_options(src: mujoco.MjSpec, dst: mujoco.MjSpec, **override) -> None:
    """Copy src's <option> into dst; overrides go into both, so attaching src raises no option conflict."""
    for name, value in override.items():
        setattr(src.option, name, value)
    for name in OPTION_FIELDS:
        setattr(dst.option, name, getattr(src.option, name))


def attach(scene: mujoco.MjSpec, child: mujoco.MjSpec, prefix: str, pos, yaw: float) -> None:
    """Attach `child` under `prefix` at (pos, yaw). Afterwards the child's own names carry the prefix too."""
    frame = scene.worldbody.add_frame(pos=list(pos), quat=[np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])
    scene.attach(child, prefix=prefix, frame=frame)
