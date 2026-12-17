"""What the renderer's MuJoCo models are built of: a world's scene (scene.py) and a trial's part
(part.py) are each a model of their own, drawn together as one picture, so the settings that make a camera's frustum
and its lights are the same in both (`settings`).

- **A visual model's meshes** (`meshes`: rtb/blender/visual.py's files), each a mesh geom with its material (colour,
  base-colour texture, a specular from its roughness), each face corner with its own normal (`mesh_geom`). Window
  glass is drawn faintly see-through.
- **The lights**:
  a spot light under each ceiling panel, its strength from the panel's watts, a headlight's ambient for the light
  Cycles bounces round a room (less under an open sky and in a plan view), and under an open sky a sun (`lamps`).
  MuJoCo's OpenGL renderer draws at most `MAX_LIGHTS`: a picture turns on the nearest its camera, and the nearest
  casts shadows (scene.py's `World.set_lights`).
- **The sky:** a gradient from horizon to zenith.
"""

from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np

PARK_Z = -100.0  # where a body not shown waits, under the floor
SKY = ((0.62, 0.74, 0.88), (0.95, 0.96, 0.98))  # horizon and zenith
MAX_LIGHTS = 8  # MuJoCo's OpenGL renderer draws no more
EXTENT = 30.0  # the model's extent, which MuJoCo's near and far clips are fractions of
NEAR_M = 0.03  # the near clip, as a lens inside a chassis needs (LeKiwi's front)
SHADOW_PX = 4096  # the shadow map's side
# The light levels: the headlight's ambient under a ceiling and its diffuse, a panel's diffuse at its room's watts
# (`panel_diffuse`), the sun's under an open sky, the headlight's diffuse in a plan view, and the ambient under an open
# sky and in a plan view. The ambient under a ceiling, the light Cycles bounces round a room, was raised from 0.32 to
# 0.6 toward Cycles' brightness at six poses in the house; the open sky's and the
# plan view's, measured against nothing, stayed.
LIGHTS = {"ambient": 0.6, "headlight": 0.18, "panel": (0.35, 0.75), "sun": 0.55, "plan": 0.5, "open_ambient": 0.32}
GLASS_RGBA = [0.75, 0.82, 0.88, 0.15]


def upload(m: mujoco.MjModel, font: mujoco.mjtFontScale) -> mujoco.MjrContext:
    """Upload a private drawing model before publishing its scene.

    MjrContext holds the GIL across the entire upload, blocking unrelated
    cameras for hundreds of milliseconds. Reserve each GL slot with one
    triangle or texel, then upload the real payloads with MuJoCo's individual
    calls, which release the GIL. Keep cubemaps in their native layout.
    """
    textures = np.flatnonzero(m.tex_type == mujoco.mjtTexture.mjTEXTURE_2D)
    # Leave the last mesh to the constructor. Re-uploading it in MuJoCo 3.16
    # can overwrite the adjacent GL display list for built-in spheres.
    faces = m.mesh_facenum[:-1].copy()
    width, height = m.tex_width[textures], m.tex_height[textures]
    try:
        m.mesh_facenum[:-1] = np.minimum(faces, 1)
        m.tex_width[textures] = m.tex_height[textures] = 1
        con = mujoco.MjrContext(m, font)
    finally:
        m.mesh_facenum[:-1] = faces
        m.tex_width[textures], m.tex_height[textures] = width, height
    try:
        for i in range(len(faces)):
            mujoco.mjr_uploadMesh(m, con, i)
        for i in textures:
            mujoco.mjr_uploadTexture(m, con, int(i))
        return con
    except BaseException:
        con.free()
        raise


def panel_diffuse(watts: float) -> float:
    lo, hi = LIGHTS["panel"]
    return float(np.clip(0.5 * math.sqrt(watts / 1260.0), lo, hi))


def ambient(open_sky: bool, plan: bool) -> float:
    """The headlight's ambient: under a ceiling, or under an open sky and in a plan view."""
    return LIGHTS["open_ambient" if open_sky or plan else "ambient"]


def settings(spec: mujoco.MjSpec, *, width: int, height: int, samples: int, shadow: int, ambient: float) -> None:
    """A drawing model's visual settings: its offscreen buffer (`width` x `height`, `samples` to a pixel), its shadow
    map's side, its headlight, and the near and far clips."""
    spec.modelname = "camera"
    v = spec.visual
    v.global_.offwidth, v.global_.offheight = int(width), int(height)
    v.quality.shadowsize = int(shadow)
    v.quality.offsamples = int(samples)
    v.headlight.ambient = [ambient] * 3
    v.headlight.diffuse = [LIGHTS["headlight"]] * 3
    v.headlight.specular = [0.05] * 3
    spec.stat.extent = EXTENT
    v.map.znear = NEAR_M / EXTENT
    v.map.zfar = 10.0  # times the extent, 300 m: an open world's ground reaches 150 m out


def sky(spec: mujoco.MjSpec) -> None:
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=list(SKY[1]), rgb2=list(SKY[0]), width=256, height=1536)


def material(spec: mujoco.MjSpec, name: str, m: dict, tex: Path | None, textures: dict[str, str]) -> str:
    """A visual model's material `m` as the model's `name`; its base-colour image, where it has one and `tex` is
    given, as a texture `textures` names once (image: texture)."""
    mat = spec.add_material(name=name)
    rough = float(m["roughness"])
    rgba = GLASS_RGBA if m["kind"] == "glass" else list(m["rgba"])
    if m.get("image") and tex is not None:
        if m["image"] not in textures:
            textures[m["image"]] = texture(spec, f"t{len(textures)}", tex / m["image"])
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = textures[m["image"]]
    mat.rgba = rgba
    mat.specular = 0.35 * (1 - rough) ** 2 + 0.02
    mat.shininess = 0.15 + 0.6 * (1 - rough)
    mat.metallic = float(m["metallic"])
    if m["emission"] > 0:  # the ceiling lamps' discs
        mat.emission = min(1.0, 0.2 * float(m["emission"]))
    return name


def mesh_geom(spec: mujoco.MjSpec, body, name: str, mesh: dict, mat: str, group: int) -> None:
    """The mesh as a geom of `body`, each face corner with its own normal and texture coordinates. MuJoCo (3.16)
    keeps a mesh's normals but not `userfacenormal`, the corners' indices into them: every corner took the mesh's
    first normal, and its renderer a face's own wherever that was far from it, so a mesh was shaded by its first
    normal, and a piece of one (cull.py's `pieces`) by another. So each pair of a vertex and a corner the faces use is
    a vertex here, its normal and coordinates at its own index, which MuJoCo keeps (3% more vertices in the street, 5%
    in the house)."""
    V, N, UV, F, FC = (mesh[k] for k in ("V", "N", "UV", "F", "FC"))
    pairs, faces = np.unique(F.astype(np.int64).ravel() * len(N) + FC.ravel(), return_inverse=True)
    v, c = np.divmod(pairs, len(N))
    me = spec.add_mesh(name=name)
    me.uservert = V[v].ravel()
    me.usernormal = N[c].ravel()
    me.usertexcoord = UV[c].ravel()
    me.userface = faces.astype(np.int32)
    me.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
    body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name, material=mat, contype=0,
                  conaffinity=0, group=group, mass=0.001)


def lamps(spec: mujoco.MjSpec, info: dict) -> np.ndarray:
    """A spot under each ceiling panel, aimed down; a sun under an open sky. Returns the panels' positions."""
    at = []
    for li in info["lights"]:
        x, y, z = li["at"]
        light = spec.worldbody.add_light(name=li["name"], pos=[x, y, z - 0.05], dir=[0, 0, -1],
                                         type=mujoco.mjtLightType.mjLIGHT_SPOT, castshadow=False)
        light.cutoff, light.exponent = 80.0, 2.0
        d = panel_diffuse(float(li["energy"]))
        light.diffuse = [d * c for c in li["color"]]
        light.specular = [0.15] * 3
        light.ambient = [0.0] * 3
        at.append((x, y, z))
    if info.get("open_sky"):
        sun = spec.worldbody.add_light(name="sun", pos=[0, 0, 50], dir=[-0.3, 0.2, -1.0], castshadow=True,
                                       type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
        sun.diffuse = [LIGHTS["sun"]] * 3
        sun.specular = [0.1] * 3
    return np.array(at, float).reshape(-1, 3)


def texture(spec: mujoco.MjSpec, name: str, path: Path) -> str:
    """A base-colour image as the model's texture, read with Pillow (MuJoCo reads no JPEG) and given to MuJoCo as its
    rows of RGB, top first, as its own PNG reader gives them."""
    from PIL import Image

    with Image.open(path) as im:
        rgb = np.asarray(im.convert("RGB"))
    t = spec.add_texture(name=name, type=mujoco.mjtTexture.mjTEXTURE_2D, width=rgb.shape[1], height=rgb.shape[0],
                         nchannel=3)
    t.data = rgb.tobytes()
    return t.name


def trim() -> None:
    """Give the C library's freed heap back to the system. Building a model makes and drops large arrays (the meshes,
    the textures decoded), and glibc keeps what was freed: measured 29 November 2026 in the world's image, the house's
    camera held 1,526 MB once its model was built and 849 MB after `malloc_trim(0)`. Nothing where the C library is not glibc's."""
    try:
        import ctypes

        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


def meshes(visual: Path, keep, with_group: bool = False) -> list:
    """The visual model's meshes whose group `keep(group)` accepts: [(material, mesh)], or [((group, material),
    mesh)]."""
    with np.load(Path(visual) / "model.npz") as z:
        V, N, UV, F, FC = (z[k] for k in ("V", "N", "UV", "F", "FC"))
        out = []
        for grp, m, v0, nv, c0, nc, f0, nf in z["M"]:
            if keep(int(grp)):
                mesh = {"V": V[v0:v0 + nv], "N": N[c0:c0 + nc], "UV": UV[c0:c0 + nc], "F": F[f0:f0 + nf],
                        "FC": FC[f0:f0 + nf]}
                out.append(((int(grp), int(m)) if with_group else int(m), mesh))
    return out
