"""A trial's camera in a renderer: a small MuJoCo model of its own, drawn with its world's scene as one
picture (scene.py), each view's pictures read back for the world.

- **What it holds:** a mocap body for each view (the robot's cameras, or a spectator's), each with its vertical field
  (`ortho` makes the first an orthographic camera that many metres high: a plan view, lit evenly from above by the
  headlight alone, as a floor plan is); the robots and objects (`drawn`, rtb/mujoco/geoms.py's export: mocap bodies
  with their visual geoms, each mesh clustered to half-millimetre cubes, lod.py); and the movers.
- **The movers:** a person or pet is a Rocketbox character (the people's visual model, rtb/blender/people.py): a mocap
  body per pose, the pose for the distance walked shown at the mover's place and the rest parked under the floor
  (`Walker`), so no mesh deforms. Characters are chosen by name (`choose`). Without the people's model, or for other
  kinds, people are capsules with a head, pets low capsules along their heading and objects balls in their colour.
- **The shots** (`shots`, when a robot fires: rtb/mujoco/pellets.py): each picture's streaks, glowing capsules from the
  muzzle to the pellet, and marks, glowing balls where a pellet stopped, as
  `pose` was given them. They are no part of the model: they are added to the picture's scene as decoration
  (`add_shots`), which MuJoCo's renderer draws without a shadow, where a model geom casts one on the floor.
- **Its materials name no image.** A person's image is in the world's scene (scene.py's `World.people`), and a
  person's material is drawn as the world's copy of it; a robot's is drawn as its colour.

**A picture** (`draw`) is one MuJoCo scene for each view: the world's pieces that can change the view (cull.py),
less the objects the seed leaves out (`hidden`), then the part's own geoms that can, each of whose meshes is pointed
at its place among the part's own (`mesh_shift`: the meshes of the part's context, in the world's OpenGL context,
made by the first part whose meshes are the same: scene.py's `Meshes`) and each person's material at the world's;
then the part's camera, then the world's lights, which MuJoCo puts the headlight of at the scene's camera, so the
camera comes first; then the world's context draws it. The world's lamps are turned on and off for the part's camera
(the nearest `MAX_LIGHTS`, the nearest casting shadows), and the headlight set for its sky and its plan view, as each
part's picture starts. Tried against a model of its own for each trial, as cameras were drawn until 1 December 2026:
the same pictures to the bit on the CPU and on a GPU drawn without multisampling.

`pose(cams, movers, robot, t, shots)` puts a moment's poses in, on any thread; `upload`, `draw` and `free` are its
scene's thread's.
"""

from __future__ import annotations

import colorsys
import hashlib
import io
import json
import math
import threading
from pathlib import Path

import mujoco
import numpy as np

from . import cull, lod, model, wire
from .gl import check_drawn
from .model import LIGHTS, PARK_Z

PERSON_HEIGHT = 1.7  # rtb/actors/kinds.py
CLUSTERED_KEPT = 512  # meshes a process keeps clustered (`clustered`): some ten robots' worth
STREAK_RGBA, MARK_RGBA = [1.0, 0.85, 0.35, 1.0], [1.0, 0.35, 0.1, 1.0]  # a tracer's yellow; the mark's orange-red


def _depth_metres(z: np.ndarray, camera) -> None:
    """Invert the active camera's reverse-Z projection in place, before the next view changes it."""
    near, far = camera.frustum_near, camera.frustum_far
    if camera.orthographic:
        z *= near - far
        z += far
    else:
        z *= far - near
        z += near
        np.divide(near * far, z, out=z)


class Part:
    """`views`: the cameras, [{"width", "height", "fovy"}], the first the main one. A view may give `lit_by`, the
    view whose camera its headlight shines from, in place of its own: a lens's faces are lit as the one picture they
    make, by the lens's front face (rtb/mujoco/lens.py), so no face's edge shows in it. `drawn` is rtb/mujoco/geoms.py's
    export of the robots' and objects' geoms, `npz` its meshes; `people` the people's visual model, where the movers
    are drawn as characters (the world's scene then holds their images)."""

    def __init__(self, world, views: list[dict], *, hidden=(), movers: list[dict] | None = None,
                 drawn: dict | None = None, npz: bytes | None = None, people: Path | None = None,
                 ortho: bool = False, shots: bool = False):
        if people is not None and not world.people:
            raise ValueError("a part with people is drawn with a world's scene that holds their images")
        self.world = world
        spec = mujoco.MjSpec()
        model.settings(spec, width=1, height=1, samples=0, shadow=1, ambient=model.ambient(world.open_sky, ortho))
        self.sizes = [(int(v["width"]), int(v["height"])) for v in views]
        self.lit_by = [int(v.get("lit_by", i)) for i, v in enumerate(views)]
        cam_bodies = []
        for i, view in enumerate(views):
            body = spec.worldbody.add_body(name=f"cam{i}", mocap=True)
            cam = body.add_camera(name=f"cam{i}", fovy=float(view["fovy"]))
            if ortho and i == 0:
                cam.proj = mujoco.mjtProjection.mjPROJ_ORTHOGRAPHIC
            cam_bodies.append(body.name)
        self.drawn_triangles = [0, 0]  # the drawn meshes' triangles as exported and as clustered (lod.py)
        self.n_robot = self._drawn(spec, drawn, npz) if drawn else 0
        self.movers = self._movers(spec, movers or [], people)
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        m = self.model
        model.trim()
        self.cam_mocap = [m.body_mocapid[m.body(b).id] for b in cam_bodies]
        self.robot_mocap = [m.body_mocapid[m.body(f"robot{i}").id] for i in range(self.n_robot)]
        for e in self.movers.values():
            e["mocap"] = [m.body_mocapid[m.body(b).id] for b in e["bodies"]]
            e["shown"] = None
        self.draws_shots, self.shots = shots, {}
        self.ortho = ortho
        self.hidden = np.isin(world.objects, list(hidden)) if len(world.objects) else np.zeros(0, bool)
        self.moving = np.flatnonzero((m.geom_group == 1) | (m.geom_group == 2))
        self.moving_group = m.geom_group[self.moving].copy()
        self.cams = [m.camera(c).id for c in cam_bodies]
        self.matid = np.full(max(m.nmat, 1), -1, int)  # each material's in the world's scene: a person's, or none
        for i in range(m.nmat):
            name = m.material(i).name
            if name.startswith("pm"):
                self.matid[i] = world.people_mats[name]
        self.mvcams = []
        for c in self.cams:
            cam = mujoco.MjvCamera()
            cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
            cam.fixedcamid = c
            self.mvcams.append(cam)
        self.rects = [mujoco.MjrRect(0, 0, w, h) for w, h in self.sizes]
        self.out = [np.empty(shape, dtype) for shape, dtype in wire.pixel_layout(views)]
        depths = iter(self.out[len(views):])
        self.depths = [next(depths) if view.get("depth") else None for view in views]
        self.at = np.zeros(3)  # where its first camera is: the lamps nearest it are on
        self.con = None
        self.mesh_shift = 0
        self.meshes_key = meshes_key(m)
        self.drawn_pieces = 0  # the world's pieces the last view drew
        mujoco.mj_kinematics(m, self.data)
        mujoco.mj_camlight(m, self.data)
        self.stats = {"drawn_triangles": self.drawn_triangles, "geoms": int(m.ngeom), "meshes": int(m.nmesh)}

    # ---------------------------------------------------------------------------------------------- building
    def _drawn(self, spec, drawn: dict, npz: bytes | None) -> int:
        """The robots' and objects' visual geoms (geoms.export_geometry), on mocap bodies, group 1, each mesh clustered
        (lod.py)."""
        if npz:
            with np.load(io.BytesIO(npz)) as z:
                arrays = {k: z[k] for k in z.files}
        else:
            arrays = {}
        bodies = [spec.worldbody.add_body(name=f"robot{i}", mocap=True, pos=[0, 0, PARK_Z])
                  for i in range(drawn["bodies"])]
        mats, meshes = {}, set()
        for g in drawn["geoms"]:
            key = (*(round(c, 3) for c in g["rgba"]), round(float(g.get("emission", 0.0)), 3))
            if key not in mats:  # matt plastic: a glossy finish washes small objects out under the lamps
                mats[key] = spec.add_material(name=f"robot_m{len(mats)}", rgba=list(key[:4]), specular=0.2,
                                              shininess=0.3, emission=key[4]).name
            kw = {"pos": g["pos"], "quat": g["quat"], "material": mats[key], "contype": 0, "conaffinity": 0,
                  "group": 1, "mass": 0.001}
            if g["type"] == mujoco.mjtGeom.mjGEOM_MESH:
                name = f"robot_mesh{g['mesh']}"
                if name not in meshes:  # the vertices are in the geom's frame already (the compiled model's)
                    meshes.add(name)
                    me = spec.add_mesh(name=name)
                    faces = arrays[f"f{g['mesh']}"]
                    v, f = clustered(arrays[f"v{g['mesh']}"], faces)
                    self.drawn_triangles[0] += faces.size // 3
                    self.drawn_triangles[1] += len(f)
                    me.uservert = v.ravel()
                    me.userface = f.ravel()
                    me.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
                bodies[g["body"]].add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name, **kw)
            else:
                bodies[g["body"]].add_geom(type=mujoco.mjtGeom(g["type"]), size=g["size"], **kw)
        return len(bodies)

    def _movers(self, spec, movers: list[dict], people: Path | None) -> dict[str, dict]:
        out: dict[str, dict] = {}
        pinfo = json.loads((people / "model.json").read_text(encoding="utf-8")) if people else None
        lib = _people_library() if people else None
        picks = choose(movers, lib["characters"]) if lib else {}
        poses: dict[str, list] = {}
        if picks:
            wanted = {p for c in set(picks.values())
                      for p in lib["characters"][c]["poses"] + [lib["characters"][c]["idle"]]}
            groups = pinfo["groups"]
            for mk, mesh in model.meshes(people, lambda g: groups[g] in wanted, with_group=True):
                poses.setdefault(groups[mk[0]], []).append((mk[1], mesh))
        pmats: dict[int, str] = {}
        car_meshes: dict[str, str] = {}
        car_mats: dict[str, str] = {}
        for mv in movers:
            entry = {"bodies": []}
            if mv["name"] in picks:
                c = lib["characters"][picks[mv["name"]]]
                entry["walker"] = Walker(c)
                for pose in c["poses"] + [c["idle"]]:
                    b = spec.worldbody.add_body(name=f"mover/{mv['name']}/{pose}", mocap=True, pos=[0, 0, PARK_Z])
                    for k, (mi, mesh) in enumerate(poses[pose]):
                        if mi not in pmats:  # its image is the world's (the module's text)
                            pmats[mi] = model.material(spec, f"pm{mi}", pinfo["materials"][mi], None, {})
                        model.mesh_geom(spec, b, f"pose_{mv['name']}_{pose}_{k}", mesh, pmats[mi], group=2)
                    entry["bodies"].append(b.name)
            else:
                b = spec.worldbody.add_body(name=f"mover/{mv['name']}", mocap=True, pos=[0, 0, PARK_Z])
                if mv["kind"] == "car":
                    from . import car_mesh

                    r = float(mv.get("radius", 1.0))
                    rgba = [*(mv.get("colour") or (0.3, 0.35, 0.8)), 1.0]
                    car_mesh.add_sedan_to_body(
                        spec,
                        b,
                        f"mover/{mv['name']}",
                        rgba,
                        length=max(3.6, r * 3.5),
                        width=max(1.68, r * 1.65),
                        height=1.38,
                        group=2,
                        z_offset=0.0,
                        shared_meshes=car_meshes,
                        shared_mats=car_mats,
                    )
                else:
                    _stand_in(b, mv)
                entry["bodies"].append(b.name)
            out[mv["name"]] = entry
        return out

    # ---------------------------------------------------------------------------------------------- posing
    def pose(self, cams: list, movers: dict | None = None, robot: list | None = None, t: float | None = None,
             shots: dict | None = None) -> None:
        """The moment's poses: each camera's [x, y, z, r00..r22] (columns right, up, backward: MuJoCo's camera frame),
        movers {name: [x, y, yaw]}, the drawn bodies' [[x, y, z, r00..r22]] (row-major), in their order, and the
        pellets' streaks and marks (pellets.py's `drawn`)."""
        d, q = self.data, np.empty(4)
        self.shots = (shots or {}) if self.draws_shots else {}
        for k, v in [*zip(self.cam_mocap, cams), *zip(self.robot_mocap, robot or [])]:
            d.mocap_pos[k] = v[:3]
            mujoco.mju_mat2Quat(q, np.asarray(v[3:12], float))
            d.mocap_quat[k] = q
        for name, (x, y, yaw) in (movers or {}).items():
            e = self.movers.get(name)
            if e is None:
                continue
            walker = e.get("walker")
            i = walker.update(x, y, yaw, t) if walker else 0
            if e["shown"] is not None and e["shown"] != i:
                d.mocap_pos[e["mocap"][e["shown"]]] = [0, 0, PARK_Z]
            e["shown"] = i
            k = e["mocap"][i]
            d.mocap_pos[k] = [x, y, 0.0]
            a = yaw + (math.pi / 2 if walker else 0.0)  # the library's characters face -y
            d.mocap_quat[k] = [math.cos(a / 2), 0, 0, math.sin(a / 2)]
        mujoco.mj_kinematics(self.model, d)
        mujoco.mj_camlight(self.model, d)  # the cameras' and lights' frames: mj_kinematics leaves them
        self.at = np.asarray(cams[0][:3], float)

    # ---------------------------------------------------------------------------------------------- the cull
    def _hulls(self, i: int) -> list[np.ndarray] | None:
        """cull.py's hulls for view `i`: its camera's, with the world's lamps and box; None for a plan view."""
        m, d, w = self.model, self.data, self.world
        cam = self.cams[i]
        if m.cam_projection[cam] != mujoco.mjtProjection.mjPROJ_PERSPECTIVE:
            return None
        return cull.hulls(d.cam_xpos[cam], d.cam_xmat[cam], float(m.cam_fovy[cam]), *self.sizes[i], w.world_lo,
                          w.world_hi, w.model, w.data)

    def _posed(self) -> tuple[np.ndarray, np.ndarray]:
        """The moving geoms' boxes in the world's frame as the moment poses them: each geom's own box (MuJoCo's
        `geom_aabb`, in its frame) turned and placed."""
        m, d, g = self.model, self.data, self.moving
        rot = d.geom_xmat[g].reshape(-1, 3, 3)
        centre = d.geom_xpos[g] + np.einsum("nij,nj->ni", rot, m.geom_aabb[g, :3])
        half = np.einsum("nij,nj->ni", np.abs(rot), m.geom_aabb[g, 3:])
        return centre - half, centre + half

    def _cull(self, i: int) -> None:
        """Show the world's pieces and the part's moving geoms view `i` can be changed by, hide the rest (cull.py),
        and the objects the seed leaves out."""
        w = self.world
        hulls = self._hulls(i)
        if hulls is None:  # a plan view: drawn whole
            keep, moving = np.ones(len(w.ids), bool), np.ones(len(self.moving), bool)
        elif not hulls:  # the whole world behind the camera
            keep, moving = np.zeros(len(w.ids), bool), np.ones(len(self.moving), bool)
        else:
            keep = cull.inside(w.lo, w.hi, hulls)
            moving = cull.inside(*self._posed(), hulls) if len(self.moving) else np.zeros(0, bool)
        keep &= ~self.hidden
        w.model.geom_group[w.ids] = np.where(keep, 0, cull.HIDDEN)
        self.model.geom_group[self.moving] = np.where(moving, self.moving_group, cull.HIDDEN)
        self.drawn_pieces = int(keep.sum())

    # ---------------------------------------------------------------------------------------------- its scene's
    def upload(self, con: mujoco.MjrContext | None = None) -> mujoco.MjrContext:
        """Its meshes in the world's OpenGL context, current on its scene's thread (the module's text): `con`, made
        for another part whose meshes are the same (`meshes_key`), or a context made for them here. Returns the one
        it draws with, which its scene frees (scene.py's `Meshes`)."""
        self.con = con if con is not None else model.upload(self.model, mujoco.mjtFontScale.mjFONTSCALE_50)
        self.mesh_shift = int(self.con.baseMesh) - int(self.world.con.baseMesh)
        return self.con

    def draw(self) -> None:
        """Every view as posed (the module's text), each read into `out`."""
        w = self.world
        wm, wd, pm, pd, scn = w.model, w.data, self.model, self.data, w.scn
        # another context made since the last picture (a part's) leaves its own framebuffer bound: the world's again
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, w.con)
        wm.vis.headlight.ambient[:] = model.ambient(w.open_sky, self.ortho)
        wm.vis.headlight.diffuse[:] = LIGHTS["plan" if self.ortho else "headlight"]
        w.set_lights(self.at, lit=not self.ortho)
        for i, (cam, rect) in enumerate(zip(self.mvcams, self.rects, strict=True)):
            self._cull(i)
            scn.ngeom = 0
            mujoco.mjv_addGeoms(wm, wd, w.opt, w.pert, mujoco.mjtCatBit.mjCAT_ALL, scn)
            n0 = scn.ngeom
            mujoco.mjv_addGeoms(pm, pd, w.opt, w.pert, mujoco.mjtCatBit.mjCAT_ALL, scn)
            for k in range(n0, scn.ngeom):
                g = scn.geoms[k]
                if g.type == mujoco.mjtGeom.mjGEOM_MESH and g.dataid >= 0:
                    g.dataid = g.dataid + self.mesh_shift
                if g.matid >= 0:
                    g.matid = int(self.matid[g.matid])
            mujoco.mjv_updateCamera(pm, pd, cam, scn)
            mujoco.mjv_makeLights(wm, wd, scn)
            by = self.lit_by[i]
            if by != i and scn.nlight and scn.lights[0].headlight:  # another view's headlight
                k = self.mvcams[by].fixedcamid
                scn.lights[0].pos[:] = pd.cam_xpos[k]
                scn.lights[0].dir[:] = -pd.cam_xmat[k].reshape(3, 3)[:, 2]  # its camera looks along its -z
            if self.shots:
                add_shots(scn, self.shots)
            mujoco.mjr_render(rect, scn, w.con)
            depth = self.depths[i]
            mujoco.mjr_readPixels(self.out[i], depth, rect, w.con)
            check_drawn(i)
            if depth is not None:
                _depth_metres(depth, scn.camera[0])

    def read(self, i: int) -> np.ndarray:
        """Plane `i` in pixel_layout order, top row first, valid until the next draw."""
        return self.out[i][::-1]  # OpenGL's rows run up

    def free(self) -> None:
        """It draws no more. Its meshes' context is its scene's to free, where no other part draws with it."""
        self.con = None


_CLUSTERED: dict[bytes, tuple[np.ndarray, np.ndarray]] = {}
_CLUSTERED_LOCK = threading.Lock()


def clustered(v: np.ndarray, f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A robot's mesh clustered (lod.py), once in a process, which keeps the last `CLUSTERED_KEPT`: a renderer builds
    a part for every trial, and clustering a robot's meshes took 12 to 399 ms a part, holding Python's lock, which
    every camera's connection waits for, up to 25 ms at a time.
    What it gives is read, never written."""
    h = hashlib.sha256()
    for a in (v, f):
        a = np.ascontiguousarray(a)
        h.update(f"{a.dtype} {a.shape}".encode())
        h.update(a)
    key = h.digest()
    with _CLUSTERED_LOCK:
        kept = _CLUSTERED.get(key)
    if kept is None:
        kept = lod.cluster(v, f)
        for a in kept:
            a.flags.writeable = False
        with _CLUSTERED_LOCK:
            _CLUSTERED[key] = kept
            while len(_CLUSTERED) > CLUSTERED_KEPT:
                del _CLUSTERED[next(iter(_CLUSTERED))]
    return kept


def meshes_key(m: mujoco.MjModel) -> str:
    """What a part's context is made from (`upload`): its model's meshes as MuJoCo compiled them, hulls and all, and
    its textures, skins and height fields (a part has none), hashed. Parts with the same key draw with one context."""
    h = hashlib.sha256()
    for name in sorted(n for n in dir(m) if n.startswith(("mesh_", "tex_", "skin_", "hfield_"))):
        a = getattr(m, name)
        if isinstance(a, np.ndarray):
            h.update(f"{name} {a.dtype} {a.shape}".encode())
            h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def add_shots(scn: mujoco.MjvScene, shots: dict) -> None:
    """The streaks ([x0, y0, z0, x1, y1, z1]) and marks ([x, y, z]) of `shots` added to a scene the model's geoms are
    in, as decoration, which casts no shadow, glowing; as many as the scene has room for."""
    from ..mujoco.pellets import MARK_DIAMETER_M, STREAK_WIDTH_M

    zero3, eye = np.zeros(3), np.eye(3).ravel()
    streak, mark = np.array(STREAK_RGBA, np.float32), np.array(MARK_RGBA, np.float32)
    r = MARK_DIAMETER_M / 2
    for s in shots.get("streaks", ()):
        a, b = np.asarray(s[:3], float), np.asarray(s[3:6], float)
        if scn.ngeom >= scn.maxgeom or float(np.linalg.norm(b - a)) < 1e-6:
            continue
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, zero3, zero3, eye, streak)
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, STREAK_WIDTH_M / 2, a, b)
        g.emission, g.category = 1.0, int(mujoco.mjtCatBit.mjCAT_DECOR)
        scn.ngeom += 1
    for p in shots.get("marks", ()):
        if scn.ngeom >= scn.maxgeom:
            return
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([r, r, r]), np.asarray(p, float), eye, mark)
        g.emission, g.category = 0.8, int(mujoco.mjtCatBit.mjCAT_DECOR)
        scn.ngeom += 1


def _stand_in(body, mv: dict) -> None:
    """A mover drawn without a character: a person a capsule with a head, in a colour of its name; a pet a low capsule
    along its heading; an object a ball in its colour, resting on the ground."""
    from ..blender.visual import srgb

    r = float(mv.get("radius", 0.25))
    kw = {"contype": 0, "conaffinity": 0, "group": 2}

    def rgba(*linear):  # these colours were Blender's, linear
        return [*(srgb(c) for c in linear), 1.0]

    if mv["kind"] == "object":  # in its colour as the physics model has it
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[r, 0, 0], pos=[0, 0, r + 0.02],
                      rgba=[*(mv.get("colour") or (0.5, 0.5, 0.5)), 1.0], **kw)
    elif mv["kind"] == "pet":
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[0.7 * r, 0.3 * r, 0], pos=[0, 0, 0.7 * r + 0.02],
                      quat=[math.cos(math.pi / 4), 0, math.sin(math.pi / 4), 0], rgba=rgba(0.45, 0.3, 0.16), **kw)
    else:
        hue = int(hashlib.md5(mv["name"].encode()).hexdigest()[:4], 16) / 65535
        torso = max(PERSON_HEIGHT - 0.25, 0.5)
        half = max(torso - 2 * r, 0.05) / 2
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[r, half, 0], pos=[0, 0, r + half],
                      rgba=rgba(*colorsys.hsv_to_rgb(hue, 0.55, 0.55)), **kw)
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[0.11, 0.02, 0], pos=[0, 0, torso + 0.15],
                      rgba=rgba(0.78, 0.57, 0.45), **kw)


def _people_library() -> dict:
    from ..blender.people import library_info

    return library_info()


def choose(movers: list[dict], characters: dict) -> dict[str, str]:
    """mover name -> character, for the movers whose kind the library has. A mover may name its own ("character",
    `MoverSpec.character`), and those are taken first, so the others avoid them; the others' first choice comes from a
    hash of the name, and one already taken by another mover of the case gives way to the next free character (movers
    taken in name order), so a case's people differ while there are enough characters."""
    pools: dict[str, list[str]] = {}
    for c, i in sorted(characters.items()):
        pools.setdefault(i["kind"], []).append(c)
    out, used = {}, {}
    for m in movers:
        if m.get("character") in characters:
            out[m["name"]] = m["character"]
            used.setdefault(characters[m["character"]]["kind"], set()).add(m["character"])
    for m in sorted(movers, key=lambda m: m["name"]):
        pool = pools.get(m["kind"])
        if m["name"] in out or not pool:
            continue
        start = int(hashlib.md5(m["name"].encode()).hexdigest()[:8], 16) % len(pool)
        order = pool[start:] + pool[:start]
        taken = used.setdefault(m["kind"], set())
        pick = next((c for c in order if c not in taken), order[0])
        taken.add(pick)
        if len(taken) == len(pool):  # all in use: start another round
            taken.clear()
        out[m["name"]] = pick
    return out


class Walker:
    """Which pose a mover's character shows: the walk pose for the distance it has walked, or the idle pose once it
    has stood still IDLE_AFTER_S. `update` returns its index in the character's poses, then the idle."""

    IDLE_AFTER_S = 0.3
    MOVING_MPS = 0.05  # slower than this is standing still
    JUMP_M = 1.5  # a step longer than this is a teleport, not walking
    DT = 0.1  # the time step assumed when update() gets no time

    def __init__(self, character: dict):
        self.n, self.stride = len(character["poses"]), float(character["stride_m"])
        self.distance, self.last_xy, self.last_t, self.moved_t = 0.0, None, None, -math.inf

    def update(self, x: float, y: float, yaw: float, t: float | None = None) -> int:
        if t is None:
            t = (self.last_t or 0.0) + self.DT
        if self.last_t is not None and t < self.last_t:  # time went back: a new episode
            self.last_xy, self.moved_t = None, -math.inf
        if self.last_xy is not None:
            step = math.hypot(x - self.last_xy[0], y - self.last_xy[1])
            if step < self.JUMP_M:
                self.distance += step
                if step > max(self.MOVING_MPS * (t - self.last_t), 1e-4):
                    self.moved_t = t
        self.last_xy, self.last_t = (x, y), t
        if t - self.moved_t > self.IDLE_AFTER_S:
            return self.n
        return int(self.distance / self.stride * self.n) % self.n
