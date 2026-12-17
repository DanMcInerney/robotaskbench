"""Report where a built scene's objects are, for tests that compare the render with MuJoCo. Runs inside Blender:

    blender -b --factory-startup scene.blend --python bl_inspect.py -- payload.json

Payload: {"names": [object names]}. Prints, after RTB_RESULT, for each named object: its world matrix (4 x 4, rows)
and the bounding box, in its own frame, of the vertices of every mesh beneath it: {name: {"matrix": [[...]], "lo":
[x, y, z], "hi": [x, y, z]}} (missing names are left out).
"""

from __future__ import annotations

import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bl_common import emit, payload, world_mesh  # noqa: E402


def descendants(o):
    out = []
    for c in o.children:
        out += [c] + descendants(c)
    return out


def main():
    P = payload()
    out = {}
    for name in P["names"]:
        o = bpy.data.objects.get(name)
        if o is None:
            continue
        meshes = [c for c in [o] + descendants(o) if c.type == "MESH"]
        if not meshes:
            continue
        m = np.array(o.matrix_world)
        v = world_mesh(meshes)[0].astype(float)
        local = (v - m[:3, 3]) @ np.linalg.inv(m[:3, :3]).T
        out[name] = {"matrix": m.tolist(), "lo": local.min(axis=0).tolist(), "hi": local.max(axis=0).tolist()}
    emit(out)


if __name__ == "__main__":
    main()
