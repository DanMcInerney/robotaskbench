"""Bake people and pets into static pose meshes for the camera worker. Runs inside Blender:

    blender -b --factory-startup --python bl_people_bake.py -- payload.json

Payload (rtb/blender/people.py): {"characters": {name: {"kind", "height", "fbx", "textures": {map: path}, "walk",
"idle"}}, "walk_poses", "texture_px", "tex_dir", "out"}.

- People: the avatar's bones copy the world rotation of the same-named bones of the clip's skeleton (and the pelvis its
  position), so any Rocketbox clip drives any Rocketbox avatar whatever their rest poses.
- Pets: Rocketbox has no animal clips, so a trot is made here by swinging the legs in diagonal pairs.
- Each pose is the deformed mesh frozen into its own mesh datablock, `<character>/walk_NN` or `<character>/idle`,
  normalised: facing -y, centred on x = y = 0, lowest vertex at z = 0, scaled to the character's height.
- Textures are downscaled, saved as PNG and packed into the library, so the library file stands alone.
Saves the meshes and a text block `rtb_people` (JSON: per character its kind, poses, idle pose and stride) and prints
the same JSON after RTB_RESULT.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bl_common import emit, payload, short  # noqa: E402

FPS = 30  # Rocketbox clips are 30 frames/s
TEXT = "rtb_people"


# ------------------------------------------------------------------ import
def import_fbx(path: str) -> list:
    before = set(bpy.data.objects)
    bpy.ops.import_scene.fbx(filepath=short(path))
    return [o for o in bpy.data.objects if o not in before]


def one(objs, kind):
    found = [o for o in objs if o.type == kind]
    if len(found) != 1:
        raise RuntimeError(f"expected one {kind}, got {[o.name for o in found]}")
    return found[0]


# ------------------------------------------------------------------ materials
def texture(path: str, px: int, tex_dir: Path, colour: bool):
    """The image downscaled to px, saved as PNG in tex_dir and packed."""
    out = tex_dir / f"{Path(path).stem}_{px}.png"
    if not out.exists():
        img = bpy.data.images.load(short(path))
        if max(img.size) > px:
            img.scale(px, px * img.size[1] // img.size[0])
        img.filepath_raw = str(out)
        img.file_format = "PNG"
        img.save()
        bpy.data.images.remove(img)
    img = bpy.data.images.load(str(out), check_existing=True)
    img.colorspace_settings.name = "sRGB" if colour else "Non-Color"
    img.pack()
    return img


def new_material(name):
    mat = bpy.data.materials.new(name)
    if mat.node_tree is None or "Principled BSDF" not in mat.node_tree.nodes:
        mat.use_nodes = True
    return mat, mat.node_tree, mat.node_tree.nodes["Principled BSDF"]


def pbr(name, col, nor=None, bump=None, roughness=0.6, alpha=False, specular=0.5):
    mat, nt, bsdf = new_material(name)
    tc = nt.nodes.new("ShaderNodeTexImage")
    tc.image = col
    nt.links.new(tc.outputs["Color"], bsdf.inputs["Base Color"])
    if alpha:
        nt.links.new(tc.outputs["Alpha"], bsdf.inputs["Alpha"])
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Specular IOR Level"].default_value = specular
    if nor is not None:
        tn = nt.nodes.new("ShaderNodeTexImage")
        tn.image = nor
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nt.links.new(tn.outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    if bump is not None:
        tb = nt.nodes.new("ShaderNodeTexImage")
        tb.image = bump
        bn = nt.nodes.new("ShaderNodeBump")
        bn.inputs["Strength"].default_value = 0.3
        nt.links.new(tb.outputs["Color"], bn.inputs["Height"])
        nt.links.new(bn.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def dress(mesh_obj, name, C, px, tex_dir):
    """Replace the imported materials (their texture paths point at the authors' disks) with our own."""
    t = C["textures"]
    if C["kind"] == "pet":
        mats = {None: pbr(f"{name}/fur", texture(t["color"], px, tex_dir, True),
                          bump=texture(t["bump"], px, tex_dir, False), roughness=0.8)}
    else:
        # Rocketbox's specular maps are dark nearly everywhere (hair darkest), so the sheen is kept low: at
        # Principled's default, painted and carded hair turns grey under the room's lights.
        mats = {"body": pbr(f"{name}/body", texture(t["body_color"], px, tex_dir, True),
                            texture(t["body_normal"], px, tex_dir, False), roughness=0.75, specular=0.3),
                "head": pbr(f"{name}/head", texture(t["head_color"], px, tex_dir, True),
                            texture(t["head_normal"], px, tex_dir, False), roughness=0.6, specular=0.15),
                "opacity": pbr(f"{name}/hair", texture(t["opacity_color"], px, tex_dir, True), roughness=0.75,
                               alpha=True, specular=0.1)}
    slots = mesh_obj.data.materials
    for i, m in enumerate(slots):
        key = None if None in mats else m.name.rsplit("_", 1)[-1]
        if key not in mats:
            raise RuntimeError(f"{name}: no material for slot {m.name}")
        slots[i] = mats[key]


# ------------------------------------------------------------------ posing
def drive(avatar, clip):
    """Constrain the avatar's bones to the clip's skeleton (world rotations, plus the pelvis' position)."""
    for pb in avatar.pose.bones:
        for c in list(pb.constraints):
            pb.constraints.remove(c)
        if pb.name not in clip.pose.bones:
            continue
        c = pb.constraints.new("COPY_ROTATION")
        c.target, c.subtarget = clip, pb.name
        if pb.parent is None:
            c = pb.constraints.new("COPY_LOCATION")
            c.target, c.subtarget = clip, pb.name


def clip_range(clip):
    a = clip.animation_data.action
    return round(a.frame_range[0]), round(a.frame_range[1])


def set_frame(f: float):
    i = math.floor(f)
    bpy.context.scene.frame_set(i, subframe=f - i)


def bone_world(arm, name) -> np.ndarray:
    return np.array(arm.matrix_world @ arm.pose.bones[name].head)


def world_verts(obj) -> tuple[bpy.types.Mesh, Matrix]:
    dg = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(dg)
    return bpy.data.meshes.new_from_object(ev, preserve_all_data_layers=False, depsgraph=dg), ev.matrix_world.copy()


def freeze(obj, name: str, norm: Matrix) -> bpy.types.Mesh:
    """The evaluated (deformed) mesh as a new static mesh in the normalised frame, lowest vertex at z = 0."""
    me, mw = world_verts(obj)
    me.transform(norm @ mw)
    v = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", v)
    me.transform(Matrix.Translation((0, 0, -v.reshape(-1, 3)[:, 2].min())))
    me.name = name
    me.use_fake_user = True
    for p in me.polygons:
        p.use_smooth = True
    return me


def heading_to_minus_y(forward_xy) -> Matrix:
    """Rotation about z taking the horizontal direction `forward_xy` to -y."""
    ang = math.atan2(forward_xy[1], forward_xy[0])
    return Matrix.Rotation(-math.pi / 2 - ang, 4, "Z")


def mesh_height(obj) -> float:
    me, mw = world_verts(obj)
    me.transform(mw)
    v = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", v)
    bpy.data.meshes.remove(me)
    z = v.reshape(-1, 3)[:, 2]
    return float(z.max() - z.min())


def bake_person(name, C, n_poses, px, tex_dir) -> dict:
    objs = import_fbx(C["fbx"])
    avatar, body = one(objs, "ARMATURE"), one(objs, "MESH")
    avatar.animation_data_clear()
    dress(body, name, C, px, tex_dir)
    walk = one(import_fbx(C["walk"]), "ARMATURE")
    idle = one(import_fbx(C["idle"]), "ARMATURE")
    feet = ("Bip01 L Foot", "Bip01 R Foot")
    toes = ("Bip01 L Toe0", "Bip01 R Toe0")

    # idle first: its height sets the scale
    drive(avatar, idle)
    set_frame(clip_range(idle)[0])
    s = C["height"] / mesh_height(body)
    fwd_idle = sum(bone_world(avatar, t) - bone_world(avatar, f) for f, t in zip(feet, toes))[:2]
    mid = (bone_world(avatar, feet[0]) + bone_world(avatar, feet[1]))[:2] / 2
    rot = heading_to_minus_y(fwd_idle)
    norm = Matrix.Scale(s, 4) @ rot @ Matrix.Translation((-mid[0], -mid[1], 0))
    idle_mesh = freeze(body, f"{name}/idle", norm)

    # The walk clip moves its root (the skeleton object) forward with the body while the planted foot stays put.
    # Each pose is taken relative to the root, so the person walks in place; the root's travel over one cycle is the
    # stride.
    drive(avatar, walk)
    f0, f1 = clip_range(walk)
    track = {}
    for f in range(f0, f1 + 1):
        set_frame(f)
        root = np.array(walk.matrix_world.translation)
        track[f] = {b: bone_world(avatar, b) - root * [1, 1, 0] for b in feet + ("Bip01 Pelvis",)}
        track[f]["root"] = root

    def gap(a, b):  # pose difference, in place
        return max(float(np.linalg.norm(track[a][k] - track[b][k])) for k in feet + ("Bip01 Pelvis",))

    period = f1 - f0 if gap(f0, f1) < 0.02 else f1 - f0 + 1  # a looping clip repeats its first frame last
    travel = (track[f0 + period]["root"] - track[f0]["root"])[:2] if f0 + period <= f1 else None
    if travel is None or np.linalg.norm(travel) < 0.3:
        raise RuntimeError(f"{name}: the walk clip's root does not travel ({travel}); is it an in-place clip?")
    fwd = travel / np.linalg.norm(travel)
    frames = range(f0, f0 + period)
    centre = np.mean([track[f]["Bip01 Pelvis"][:2] for f in frames], axis=0)
    rot = heading_to_minus_y(fwd)
    poses = []
    for i in range(n_poses):
        f = f0 + i * period / n_poses
        set_frame(f)
        root = walk.matrix_world.translation
        norm = (Matrix.Scale(s, 4) @ rot @ Matrix.Translation((-centre[0], -centre[1], 0))
                @ Matrix.Translation((-root.x, -root.y, 0)))
        poses.append(freeze(body, f"{name}/walk_{i:02d}", norm).name)
    stride = float(np.linalg.norm(travel)) * s
    return {"kind": "person", "poses": poses, "idle": idle_mesh.name, "stride_m": round(stride, 4),
            "clip_speed_mps": round(stride * FPS / period, 3), "period_s": round(period / FPS, 3),
            "scale": round(s, 4), "height_m": C["height"], "triangles": tri_count(idle_mesh)}


# Pet trot: diagonal legs together. Each leg's foot sweeps back at a constant speed while planted (no sliding), and
# swings forward with the lower joints flexed to lift the paw.
PET_LEGS = {  # leg: (upper bone, flexing bones with their flex signs, phase); + turns a paw toward the tail
    "LF": ("UpperArm", (("Forearm", -1.0), ("Hand", 1.0)), 0.0),
    "RH": ("Thigh", (("Calf", 1.0), ("Foot", -1.0)), 0.0),
    "RF": ("UpperArm", (("Forearm", -1.0), ("Hand", 1.0)), 0.5),
    "LH": ("Thigh", (("Calf", 1.0), ("Foot", -1.0)), 0.5),
}
PET_REACH = 0.32  # half the paw's sweep, as a fraction of the hip's height
PET_FLEX = math.radians(38)
PET_TAIL = math.radians(12)


def bake_pet(name, C, n_poses, px, tex_dir) -> dict:
    objs = import_fbx(C["fbx"])
    arm, body = one(objs, "ARMATURE"), one(objs, "MESH")
    arm.animation_data_clear()
    dress(body, name, C, px, tex_dir)
    prefix = arm.data.bones[0].name.split(" ")[0]  # "beagle"
    bpy.context.view_layer.update()
    s = C["height"] / mesh_height(body)
    rest = {b.name: b.matrix_local.copy() for b in arm.data.bones}
    fwd = (bone_world(arm, f"{prefix} Head") - bone_world(arm, f"{prefix} Pelvis"))[:2]
    fwd /= np.linalg.norm(fwd)
    to_arm = arm.matrix_world.to_3x3().inverted()
    lateral = (to_arm @ Vector((-fwd[1], fwd[0], 0))).normalized()  # turning about it by + swings a paw back
    up = (to_arm @ Vector((0, 0, 1))).normalized()

    def bone(side, part):
        n = f"{prefix} {side} {part}"
        return n if n in arm.pose.bones else None

    def turn(bname, axis, ang):
        pb = arm.pose.bones[bname]
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = Quaternion((rest[bname].to_3x3().inverted() @ axis).normalized(), ang)

    def pose(phase):
        for leg, (upper, flexers, offset) in PET_LEGS.items():
            side = leg[0]
            q = (phase + offset) % 1.0
            b = bone(side, upper)
            hip_z = hips[b]
            reach = PET_REACH * hip_z
            if q < 0.5:  # planted: the paw moves from front to back at a constant speed
                x, lift = -reach + 4 * reach * q, 0.0
            else:  # swinging forward, paw lifted
                u = (q - 0.5) / 0.5
                x, lift = reach * math.cos(math.pi * u), math.sin(math.pi * u)
            turn(b, lateral, math.asin(max(-1.0, min(1.0, x / hip_z))))
            for part, sign in flexers:
                turn(bone(side, part), lateral, sign * PET_FLEX * lift)
        tail = f"{prefix} Tail"
        if tail in arm.pose.bones:
            turn(tail, up, PET_TAIL * math.sin(2 * math.pi * phase))
        bpy.context.view_layer.update()

    hips = {bone(side, part): float(bone_world(arm, bone(side, part))[2]) for side in "LR"
            for part in ("UpperArm", "Thigh")}
    me, mw = world_verts(body)  # centre on the rest pose's bounding box
    me.transform(mw)
    v = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", v)
    bpy.data.meshes.remove(me)
    v = v.reshape(-1, 3)
    centre = (v.min(axis=0) + v.max(axis=0))[:2] / 2
    norm = Matrix.Scale(s, 4) @ heading_to_minus_y(fwd) @ Matrix.Translation((-centre[0], -centre[1], 0))
    idle_mesh = freeze(body, f"{name}/idle", norm)
    poses = []
    for i in range(n_poses):
        pose(i / n_poses)
        poses.append(freeze(body, f"{name}/walk_{i:02d}", norm).name)
    # a planted paw sweeps 2 reach in half a cycle, so the body covers 4 reach per cycle (hind legs set the pace)
    stride = 4 * PET_REACH * hips[bone("L", "Thigh")] * s
    return {"kind": "pet", "poses": poses, "idle": idle_mesh.name, "stride_m": round(stride, 4),
            "scale": round(s, 4), "height_m": C["height"], "triangles": tri_count(idle_mesh)}


def tri_count(me) -> int:
    me.calc_loop_triangles()
    return len(me.loop_triangles)


def main() -> dict:
    P = payload()
    tex_dir = Path(P["tex_dir"])
    tex_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.render.fps = FPS
    out = {}
    for name, C in P["characters"].items():
        baker = bake_person if C["kind"] == "person" else bake_pet
        out[name] = baker(name, C, P["walk_poses"], P["texture_px"], tex_dir)
        # keep only the frozen meshes and their materials
        for o in list(bpy.data.objects):
            bpy.data.objects.remove(o)
        for a in list(bpy.data.actions):
            bpy.data.actions.remove(a)
        for a in list(bpy.data.armatures):
            bpy.data.armatures.remove(a)
        for m in [m for m in bpy.data.meshes if m.users == 0 and not m.use_fake_user]:
            bpy.data.meshes.remove(m)
    for m in [m for m in bpy.data.materials if m.users == 0]:
        bpy.data.materials.remove(m)
    for im in [im for im in bpy.data.images if im.users == 0]:
        bpy.data.images.remove(im)
    info = {"characters": out, "walk_poses": P["walk_poses"], "texture_px": P["texture_px"]}
    text = bpy.data.texts.new(TEXT)
    text.write(json.dumps(info))
    text.use_fake_user = True
    Path(P["out"]).parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=P["out"], compress=False)
    info["seconds"] = round(time.perf_counter() - t0, 1)
    return info


if __name__ == "__main__":
    emit(main())
