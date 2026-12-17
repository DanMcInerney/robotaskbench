"""Build a world's render scene from the JSON that rtb/blender/scene.py prepares. Runs inside Blender:

    blender -b --factory-startup --python bl_build.py -- payload.json

- Walls, frames, glass, fixtures and rugs are boxes; floors are planes; all get Poly Haven PBR textures with
  world-space box-mapped UVs, or plain materials (ceramic, steel...). A ceiling closes the house, a ground plane and
  the sky HDRI sit outside the windows, and each room has a ceiling light panel. Under an open sky (`ceiling: false`)
  there is no ceiling and no panel: the sky lights the world, over a textured ground that reaches 150 m out.
- Prebuilt models are imported once each (bl_common.import_normalised, the convention MuJoCo's collision shares);
  repeated placements share mesh data.
The cameras draw the scene through its visual model (visual.py), which bl_export.py exports from it. Prints the
scene's stats after RTB_RESULT.
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import bmesh
import bpy
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bl_common import emit, import_normalised, payload, short  # noqa: E402

TEX_SIZE_M = {"laminate_floor_02": 2.0, "herringbone_parquet": 2.0, "plank_flooring_02": 2.0, "interior_tiles": 1.2,
              "floor_tiles_06": 1.5, "white_plaster_02": 2.0, "beige_wall_001": 2.0, "ceiling_interior": 2.0,
              "marble_01": 1.0, "fabric_pattern_05": 0.6, "fabric_pattern_07": 0.8, "floral_jacquard": 0.8,
              "oak_veneer_01": 1.0, "kitchen_wood": 1.0, "concrete_floor_worn_001": 3.0, "anti_slip_concrete": 1.25,
              "painted_concrete": 2.0, "old_linoleum_flooring_01": 2.0,
              "painted_metal_shutter": 2.0}
BOX_MATERIAL = {"wall": "white_plaster_02", "door_wood": "oak_veneer_01", "cabinet": "kitchen_wood",
                "countertop": "marble_01", "shutter": "painted_metal_shutter"}
PLAIN = {  # name: (rgb, roughness, metallic)
    "appliance": ((0.88, 0.88, 0.86), 0.25, 0.0),
    "ceramic": ((0.94, 0.94, 0.93), 0.08, 0.0),
    "ceramic_off": ((0.9, 0.9, 0.87), 0.2, 0.0),
    "cabinet_white": ((0.88, 0.88, 0.86), 0.45, 0.0),
    "steel": ((0.72, 0.72, 0.74), 0.25, 1.0),
    "frame": ((0.9, 0.9, 0.88), 0.4, 0.0),
    "ground": ((0.16, 0.22, 0.09), 0.95, 0.0),
    "plastic_dark": ((0.035, 0.035, 0.04), 0.45, 0.0),
    "plastic_red": ((0.42, 0.012, 0.01), 0.35, 0.0),
    "plastic_blue": ((0.012, 0.05, 0.42), 0.35, 0.0),
    "plastic_green": ((0.02, 0.25, 0.04), 0.35, 0.0),
    "glass_dark": ((0.03, 0.035, 0.04), 0.05, 0.0),  # a window seen from outside: dark, with sky reflections
}


# ------------------------------------------------------------------ materials
def new_material(name: str) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    if mat.node_tree is None or "Principled BSDF" not in mat.node_tree.nodes:
        mat.use_nodes = True
    return mat


def pbr_material(tex: str, maps: dict) -> bpy.types.Material:
    """Principled BSDF with colour, roughness and OpenGL normal maps on the mesh's UVs."""
    mat = new_material(tex)
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]

    def image(path, colour):
        n = nt.nodes.new("ShaderNodeTexImage")
        n.image = bpy.data.images.load(short(path), check_existing=True)
        n.image.colorspace_settings.name = "sRGB" if colour else "Non-Color"
        return n

    nt.links.new(image(maps["diff"], True).outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(image(maps["rough"], False).outputs["Color"], bsdf.inputs["Roughness"])
    nmap = nt.nodes.new("ShaderNodeNormalMap")
    nt.links.new(image(maps["nor"], False).outputs["Color"], nmap.inputs["Color"])
    nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def vary(mat, name, scale=0.15):
    """Darken and lighten a tiled texture in patches several metres across, so the ground does not show its tiling."""
    mat.name = name
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    colour = bsdf.inputs["Base Color"].links[0].from_socket
    coords = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = scale
    noise.inputs["Detail"].default_value = 3.0
    nt.links.new(coords.outputs["Object"], noise.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeMapRange")
    ramp.inputs["To Min"].default_value, ramp.inputs["To Max"].default_value = 0.75, 1.2
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Value"])
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type, mix.blend_type = "RGBA", "MULTIPLY"
    mix.inputs["Factor"].default_value = 1.0
    a, b = (next(s for s in mix.inputs if s.name == n and s.type == "RGBA") for n in ("A", "B"))
    nt.links.new(colour, a)
    nt.links.new(ramp.outputs["Result"], b)
    nt.links.new(next(s for s in mix.outputs if s.name == "Result" and s.type == "RGBA"), bsdf.inputs["Base Color"])
    return mat


def plain_material(name, rgb, roughness, metallic=0.0):
    mat = new_material(name)
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*rgb, 1)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    return mat


def paint_material(name, rgb):
    """Matte wall paint with a faint roller texture, so large walls do not look like flat colour."""
    mat = plain_material(name, rgb, 0.85)
    nt = mat.node_tree
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 60.0
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.04
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], nt.nodes["Principled BSDF"].inputs["Normal"])
    return mat


def emission_material(name, strength):
    mat = new_material(name)
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (1.0, 0.97, 0.9, 1)
    bsdf.inputs["Emission Color"].default_value = (1.0, 0.93, 0.85, 1)
    bsdf.inputs["Emission Strength"].default_value = strength
    return mat


def glass_material():
    """Thin window glass: mostly transparent, so light and shadow rays pass, with a faint gloss."""
    mat = new_material("glass")
    nt = mat.node_tree
    for n in list(nt.nodes):
        if n.type != "OUTPUT_MATERIAL":
            nt.nodes.remove(n)
    out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    gl = nt.nodes.new("ShaderNodeBsdfGlossy")
    gl.inputs["Roughness"].default_value = 0.02
    mix = nt.nodes.new("ShaderNodeMixShader")
    mix.inputs["Fac"].default_value = 0.08
    nt.links.new(tr.outputs[0], mix.inputs[1])
    nt.links.new(gl.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    return mat


# ------------------------------------------------------------------ geometry
def world_uvs(obj, size_m: float) -> None:
    """UVs from world coordinates, projected along each face's dominant normal axis (box mapping)."""
    me, mw = obj.data, obj.matrix_world
    uv = me.uv_layers.new(name="UVMap")
    rot = mw.to_3x3()
    for poly in me.polygons:
        n = rot @ poly.normal
        axis = max(range(3), key=lambda k: abs(n[k]))
        a, b = [(1, 2), (0, 2), (0, 1)][axis]
        for li in poly.loop_indices:
            w = mw @ me.vertices[me.loops[li].vertex_index].co
            uv.data[li].uv = (w[a] / size_m, w[b] / size_m)


def box_object(name, centre, half, yaw, collection, bevel=0.0, shape="box"):
    bm = bmesh.new()
    if shape == "round":  # an upright elliptic cylinder filling the box
        bmesh.ops.create_cone(bm, cap_ends=True, segments=40, radius1=1.0, radius2=1.0, depth=2.0)
    else:
        bmesh.ops.create_cube(bm, size=2.0)
    bmesh.ops.scale(bm, vec=Vector(half), verts=bm.verts)
    if bevel > 0:  # rounded edges, baked into the mesh (a modifier would be re-evaluated)
        edges = list(bm.edges) if shape != "round" else [  # a cylinder: only its two rims
            e for e in bm.edges if abs(e.verts[0].co.z - e.verts[1].co.z) < 1e-9]
        bmesh.ops.bevel(bm, geom=edges, offset=min(bevel, 0.4 * min(half)), segments=3, affect="EDGES",
                        clamp_overlap=True)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new(name, me)
    collection.objects.link(obj)
    obj.matrix_world = Matrix.Translation(Vector(centre)) @ Matrix.Rotation(yaw, 4, "Z")
    return obj


def split_at_rooms(obj, b, rooms) -> None:
    """Cut a wall piece where a room boundary crosses it along its length, so each face lies in one room and takes
    that room's paint (an exterior wall runs past several rooms between two windows)."""
    axis = 0 if b["half"][0] >= b["half"][1] else 1
    c, h = b["centre"][axis], b["half"][axis]
    cuts = sorted({r[axis] for r in rooms.values()} | {r[axis + 2] for r in rooms.values()})
    cuts = [v for v in cuts if c - h + 1e-3 < v < c + h - 1e-3]
    if not cuts or abs(b["yaw"]) > 1e-9:
        return
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    normal = Vector((1, 0, 0)) if axis == 0 else Vector((0, 1, 0))
    for v in cuts:
        bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=normal * (v - c),
                               plane_no=normal)
    bm.to_mesh(obj.data)
    bm.free()


def plane_object(name, x0, y0, x1, y1, z, collection, flip=False):
    bm = bmesh.new()
    vs = [bm.verts.new(v) for v in [(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)]]
    bm.faces.new(vs[::-1] if flip else vs)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new(name, me)
    collection.objects.link(obj)
    return obj


def add_sign(name, centre, yaw, w, h, text, board, ink, collection, material_for):
    """A shop sign: a thin board (its front facing -y at yaw 0, like a model) with raised letters on that front."""
    obj = box_object(name, centre, (w / 2, 0.03, h / 2), yaw, collection, bevel=0.01)
    obj.data.materials.append(material_for(board)[0])
    curve = bpy.data.curves.new(f"{name}_text", "FONT")
    curve.body, curve.align_x, curve.align_y = text, "CENTER", "CENTER"
    curve.size, curve.extrude = 0.75 * h, 0.006
    letters = bpy.data.objects.new(f"{name}_text", curve)
    collection.objects.link(letters)
    letters.data.materials.append(material_for(ink)[0])
    # upright, on the board's front face: the text's own z points along -y (out of the front)
    letters.matrix_world = (Matrix.Translation(Vector(centre)) @ Matrix.Rotation(yaw, 4, "Z")
                            @ Matrix.Translation((0.0, -0.037, 0.0)) @ Matrix.Rotation(math.pi / 2, 4, "X"))
    bpy.context.view_layer.update()
    width = letters.dimensions.x
    if width > 0.9 * w:  # shrink a long word to fit the board
        curve.size *= 0.9 * w / width


def descendants(o):
    out = []
    for c in o.children:
        out += [c] + descendants(c)
    return out


def duplicate(group, collection):
    """Copy a group's hierarchy, sharing mesh data (the export evaluates each mesh once)."""
    mapping = {}
    for o in [group] + descendants(group):
        c = o.copy()
        collection.objects.link(c)
        mapping[o] = c
    for o, c in mapping.items():
        if o.parent in mapping:
            c.parent = mapping[o.parent]
    return mapping[group]


# ------------------------------------------------------------------ scene
def build(P: dict) -> dict:
    t0 = time.perf_counter()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    colls = {}
    for name in ("structure", "models", "lights"):
        colls[name] = bpy.data.collections.new(name)
        scene.collection.children.link(colls[name])

    tex = {t: pbr_material(t, maps) for t, maps in P["textures"].items()}
    mats = {k: plain_material(k, *v) for k, v in PLAIN.items()}
    mats["glass"] = glass_material()
    ceiling_mat = paint_material("ceiling", (0.92, 0.92, 0.9))
    default_paint = paint_material("paint", (0.86, 0.84, 0.8))
    paints = {room: tex[v] if isinstance(v, str) else paint_material(f"paint_{room}", v)  # a texture or a colour
              for room, v in P.get("paint", {}).items()}

    def room_at(x, y):
        for room, (x0, y0, x1, y1) in P["rooms"].items():
            if x0 < x < x1 and y0 < y < y1:
                return room
        return None

    def material_for(name):
        if name in BOX_MATERIAL:
            return tex[BOX_MATERIAL[name]], TEX_SIZE_M.get(BOX_MATERIAL[name], 1.0)
        if name in tex:  # a texture named by a wall style or a fixture
            return tex[name], TEX_SIZE_M.get(name, 2.0)
        if name.startswith("rgb:") and name not in mats:  # a plain colour: a painted door, road paint
            mats[name] = plain_material(name, tuple(float(v) for v in name[4:].split(",")), 0.45)
        return mats[name], None

    # walls, frames, glass, fixtures
    for b in P["boxes"]:
        bevel = {"fixture": 0.012}.get(b["part"], 0.0)
        if b["material"] in ("ceramic", "ceramic_off"):
            bevel = 0.035
        obj = box_object(b["name"], b["centre"], b["half"], b["yaw"], colls["structure"], bevel=bevel,
                         shape=b.get("shape", "box"))
        if b["material"] == "wall":
            split_at_rooms(obj, b, P["rooms"])
        mat, size = material_for(b["material"])
        if size:
            world_uvs(obj, size)
        obj.data.materials.append(mat)
        if b["material"] == "wall":  # each face inside a room takes that room's paint; outside faces keep plaster
            slots = {}
            mw, rot = obj.matrix_world, obj.matrix_world.to_3x3()
            for poly in obj.data.polygons:
                probe = mw @ poly.center + (rot @ poly.normal) * 0.12
                room = room_at(probe.x, probe.y)
                if room is None or poly.normal.z ** 2 > 0.5:
                    continue
                if room not in slots:
                    slots[room] = len(obj.data.materials)
                    obj.data.materials.append(paints.get(room, default_paint))
                poly.material_index = slots[room]
    # floors, rugs, ceiling, ground
    for i, (x0, y0, x1, y1, t, *z) in enumerate(P["floors"]):  # z: raised a few mm (paint over a road)
        obj = plane_object(f"floor_{i}", x0, y0, x1, y1, z[0] if z else 0.0, colls["structure"])
        mat, size = material_for(t)
        world_uvs(obj, size or TEX_SIZE_M.get(t, 2.0))
        obj.data.materials.append(mat)
    for name, (cx, cy, sx, sy, yaw, t) in P["rugs"].items():
        obj = box_object(f"rug_{name}", (cx, cy, 0.004), (sx / 2, sy / 2, 0.004), math.radians(yaw), colls["structure"])
        if isinstance(t, list):  # a plain mat in one colour (a landing pad): matte rubber
            obj.data.materials.append(plain_material(f"rug_{name}", tuple(t), 0.85))
            continue
        world_uvs(obj, TEX_SIZE_M.get(t, 0.8))
        obj.data.materials.append(tex[t])
    for i, (x, y, z, yaw, w, h, text, board, ink) in enumerate(P.get("signs", [])):
        add_sign(f"sign_{i}", (x, y, z), math.radians(yaw), w, h, text, board, ink, colls["structure"], material_for)
    x0, y0, x1, y1 = P["size"]
    if P.get("ceiling", True):
        ceil = plane_object("ceiling", x0 - 0.2, y0 - 0.2, x1 + 0.2, y1 + 0.2, P["height"], colls["structure"],
                            flip=True)
        world_uvs(ceil, TEX_SIZE_M["ceiling_interior"])
        ceil.data.materials.append(ceiling_mat)
    if P.get("ground"):  # outdoors: a textured ground out to where the sky's own horizon takes over
        m, g = 150.0, P["ground"]
        ground = plane_object("ground", x0 - m, y0 - m, x1 + m, y1 + m, -0.01, colls["structure"])
        world_uvs(ground, TEX_SIZE_M.get(g["texture"], 2.0))
        ground.data.materials.append(vary(tex[g["texture"]].copy(), "ground_varied"))
    else:
        ground = plane_object("ground", x0 - 40, y0 - 40, x1 + 40, y1 + 40, -0.01, colls["structure"])
        ground.data.materials.append(mats["ground"])

    # lights: a panel per room, warm white, plus the sky
    lamp_mat = emission_material("lamp", 6.0)
    for li in P["lights"]:
        data = bpy.data.lights.new(f"light_{li['room']}", type="AREA")
        data.shape, data.size, data.size_y = "RECTANGLE", li["size"][0], li["size"][1]
        data.energy, data.color = li["watts"], (1.0, 0.93, 0.85)
        obj = bpy.data.objects.new(f"light_{li['room']}", data)
        colls["lights"].objects.link(obj)
        obj.location = li["at"]
        if li.get("fixture", True):  # a flush ceiling lamp where the light comes from
            x, y, _ = li["at"]
            bm = bmesh.new()
            bmesh.ops.create_cone(bm, cap_ends=True, segments=32, radius1=0.2, radius2=0.17, depth=0.05)
            me = bpy.data.meshes.new(f"lamp_{li['room']}")
            bm.to_mesh(me)
            bm.free()
            lamp = bpy.data.objects.new(f"lamp_{li['room']}", me)
            colls["structure"].objects.link(lamp)
            lamp.location = (x, y, li["at"][2] - 0.005)
            me.materials.append(lamp_mat)
    world = bpy.data.worlds.new("sky")
    if world.node_tree is None or "Background" not in world.node_tree.nodes:
        world.use_nodes = True
    env = world.node_tree.nodes.new("ShaderNodeTexEnvironment")
    env.image = bpy.data.images.load(short(P["hdri"]))
    if P.get("sky_yaw"):  # turn the sky anticlockwise (seen from above) by the yaw
        wt = world.node_tree
        coords, rot = wt.nodes.new("ShaderNodeTexCoord"), wt.nodes.new("ShaderNodeMapping")
        rot.inputs["Rotation"].default_value = (0.0, 0.0, math.radians(P["sky_yaw"]))
        wt.links.new(coords.outputs["Generated"], rot.inputs["Vector"])
        wt.links.new(rot.outputs["Vector"], env.inputs["Vector"])
    world.node_tree.links.new(env.outputs["Color"], world.node_tree.nodes["Background"].inputs["Color"])
    scene.world = world

    # prebuilt models
    t_models = time.perf_counter()
    first = {}
    for p in P["placements"]:
        a = p["asset"]
        if a in first:
            g = duplicate(first[a], colls["models"])
        else:
            g = first[a] = import_normalised(Path(P["gltf"][a]), colls["models"])[0]
        # the parts take names under the placement's, so none can squat on another placement's "<asset>.NNN"
        # (a glTF's own nodes, or Blender's copies, are often called "<asset>.001")
        for k, o in enumerate(descendants(g)):
            o.name = f"{p['name']}/{k}"
        g.name = p["name"]
        g.matrix_world = (Matrix.Translation((p["x"], p["y"], p["z"])) @ Matrix.Rotation(p["yaw"], 4, "Z")
                          @ Matrix.Scale(p["scale"], 4))
    t_models = time.perf_counter() - t_models
    bpy.context.view_layer.update()

    stats = scene_stats(scene)
    stats.update({"models_s": round(t_models, 1), "build_s": round(time.perf_counter() - t0, 1)})
    Path(P["out"]).parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=P["out"], compress=False)
    return stats


def scene_stats(scene) -> dict:
    deps = bpy.context.evaluated_depsgraph_get()
    tris, n_mesh = 0, 0
    for inst in deps.object_instances:
        o = inst.object
        if o.type != "MESH":
            continue
        me = o.data
        me.calc_loop_triangles()
        tris += len(me.loop_triangles)
        n_mesh += 1
    return {"mesh_objects": n_mesh, "triangles": tris, "objects": len(scene.objects),
            "materials": len(bpy.data.materials), "images": len(bpy.data.images)}


if __name__ == "__main__":
    emit(build(payload()))
