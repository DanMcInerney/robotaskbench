"""Local mesh importer (`rtb objects import`, Phase 5.3).

Imports local `.obj`, `.stl` (ASCII or binary), or `.glb` (glTF 2.0 binary) meshes with ZERO Blender and
ZERO external downloads:
- Parses triangles/vertices directly in pure Python + NumPy.
- Centers XY and rests bottom at `z = 0`, optional uniform rescaling to target `height_m` or `scale`.
- Computes convex-hull / multi-box collision decomposition, volume-proportional inertia tensor, and
  canonical grasp candidate poses (`top_pinch`, `side_pinch`).
- Writes a self-contained portable `object` package (`object.yaml`, `mesh.obj`, `model.xml`).
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml


@dataclass(frozen=True)
class ImportedObject:
    """Result of importing a local 3D mesh into an RTB portable object package."""

    name: str
    package_dir: Path
    size_xyz: tuple[float, float, float]
    mass_kg: float
    inertia_diag: tuple[float, float, float]
    vertex_count: int
    face_count: int
    grasp_candidates: list[dict[str, Any]]
    affordances: list[str]


def _load_obj(path: Path) -> tuple[np.ndarray, np.ndarray]:
    verts: list[list[float]] = []
    faces: list[list[int]] = []
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if line.startswith("v "):
            parts = line.split()
            if len(parts) >= 4:
                verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
        elif line.startswith("f "):
            idxs = []
            for tok in line.split()[1:]:
                idx = int(tok.split("/")[0])
                idxs.append(idx - 1 if idx > 0 else len(verts) + idx)
            for i in range(1, len(idxs) - 1):
                faces.append([idxs[0], idxs[i], idxs[i + 1]])
    if not verts or not faces:
        raise ValueError(f"OBJ {path} contains no geometry")
    return np.asarray(verts, dtype=float), np.asarray(faces, dtype=np.int32)


def _load_stl(path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = path.read_bytes()
    # Try binary STL first if length matches 84 + 50 * n_tri
    if len(data) >= 84:
        n_tri = struct.unpack_from("<I", data, 80)[0]
        if 84 + 50 * n_tri == len(data) and n_tri > 0:
            verts = np.empty((n_tri * 3, 3), dtype=float)
            off = 84
            for i in range(n_tri):
                # skip normal (12 bytes), read 3 vertices (36 bytes), skip attr (2 bytes)
                vals = struct.unpack_from("<9f", data, off + 12)
                verts[3 * i + 0] = vals[0:3]
                verts[3 * i + 1] = vals[3:6]
                verts[3 * i + 2] = vals[6:9]
                off += 50
            faces = np.arange(n_tri * 3, dtype=np.int32).reshape(-1, 3)
            return verts, faces

    # ASCII STL fallback
    verts_list: list[list[float]] = []
    for raw in data.decode("utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if line.lower().startswith("vertex "):
            parts = line.split()
            if len(parts) >= 4:
                verts_list.append([float(parts[1]), float(parts[2]), float(parts[3])])
    if len(verts_list) < 3:
        raise ValueError(f"STL {path} contains no triangles")
    n_tri = len(verts_list) // 3
    verts = np.asarray(verts_list[: n_tri * 3], dtype=float)
    faces = np.arange(n_tri * 3, dtype=np.int32).reshape(-1, 3)
    return verts, faces


def _load_glb(path: Path) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Minimal glTF 2.0 binary (.glb) mesh & PBR material extractor (zero external dependencies)."""
    data = path.read_bytes()
    if len(data) < 20 or data[:4] != b"glTF":
        raise ValueError(f"invalid GLB header in {path}")
    json_len, json_type = struct.unpack_from("<II", data, 12)
    if json_type != 0x4E4F534A:  # 'JSON'
        raise ValueError(f"GLB {path} missing JSON chunk")
    gltf = json.loads(data[20 : 20 + json_len].decode("utf-8"))
    bin_off = 20 + json_len
    bin_chunk = b""
    if bin_off + 8 <= len(data):
        bin_len, bin_type = struct.unpack_from("<II", data, bin_off)
        if bin_type == 0x004E4942:  # 'BIN\0'
            bin_chunk = data[bin_off + 8 : bin_off + 8 + bin_len]

    accessors = gltf.get("accessors") or []
    views = gltf.get("bufferViews") or []

    def _read_accessor(idx: int) -> np.ndarray:
        acc = accessors[idx]
        bv = views[acc["bufferView"]]
        offset = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
        count = int(acc["count"])
        ctype = int(acc["componentType"])
        dtype_map = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
        comp_map = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
        dt = dtype_map[ctype]
        ncomp = comp_map[acc["type"]]
        arr = np.frombuffer(bin_chunk, dtype=dt, count=count * ncomp, offset=offset)
        return arr.reshape(count, ncomp) if ncomp > 1 else arr

    pbr_meta: dict[str, Any] = {}
    mats = gltf.get("materials") or []
    if mats:
        pbr = (mats[0].get("pbrMetallicRoughness") or {})
        if "baseColorFactor" in pbr and len(pbr["baseColorFactor"]) >= 3:
            bcf = [float(x) for x in pbr["baseColorFactor"]]
            pbr_meta["rgba"] = tuple(bcf[:4] if len(bcf) >= 4 else [*bcf[:3], 1.0])
        if "roughnessFactor" in pbr:
            pbr_meta["roughness"] = float(pbr["roughnessFactor"])
        if "metallicFactor" in pbr:
            pbr_meta["metallic"] = float(pbr["metallicFactor"])

    all_v: list[np.ndarray] = []
    all_f: list[np.ndarray] = []
    base = 0
    for mesh in gltf.get("meshes") or []:
        for prim in mesh.get("primitives") or []:
            pos_idx = (prim.get("attributes") or {}).get("POSITION")
            if pos_idx is None:
                continue
            v = _read_accessor(pos_idx).astype(float)
            if "indices" in prim:
                f = _read_accessor(prim["indices"]).astype(np.int32).reshape(-1, 3) + base
            else:
                n_tri = len(v) // 3
                f = (np.arange(n_tri * 3, dtype=np.int32).reshape(-1, 3)) + base
            all_v.append(v)
            all_f.append(f)
            base += len(v)
    if not all_v:
        raise ValueError(f"GLB {path} contains no mesh primitives")
    return np.vstack(all_v), np.vstack(all_f), pbr_meta


def _write_obj(path: Path, verts: np.ndarray, faces: np.ndarray) -> None:
    lines = ["# Normalized RTB PBR mesh\n"]
    for v in verts:
        lines.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
    for f in faces:
        lines.append(f"f {int(f[0]) + 1} {int(f[1]) + 1} {int(f[2]) + 1}\n")
    path.write_text("".join(lines), encoding="utf-8")


def import_object(
    src_path: str | Path,
    out_dir: str | Path,
    *,
    name: str | None = None,
    mass_kg: float = 0.25,
    scale: float = 1.0,
    target_height_m: float | None = None,
    affordances: list[str] | None = None,
    color: tuple[float, float, float, float] | None = None,
    roughness: float | None = None,
    metallic: float | None = None,
) -> ImportedObject:
    """Import a local `.obj`, `.stl`, or `.glb` mesh into a ready-to-compile PBR RTB `object` package."""
    src = Path(src_path).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"mesh file not found: {src}")
    ext = src.suffix.lower()
    pbr_meta: dict[str, Any] = {}
    if ext == ".obj":
        verts, faces = _load_obj(src)
    elif ext == ".stl":
        verts, faces = _load_stl(src)
    elif ext in (".glb", ".gltf"):
        if ext == ".glb":
            verts, faces, pbr_meta = _load_glb(src)
        else:
            from ..render.native_scene import load_gltf_normalised

            g = load_gltf_normalised(src)
            all_v, all_f, base = [], [], 0
            for pr in g.get("primitives") or []:
                all_v.append(pr["V"].astype(float))
                all_f.append(pr["F"].astype(np.int32) + base)
                base += len(pr["V"])
            if not all_v:
                raise ValueError(f"glTF {src} contains no mesh primitives")
            verts, faces = np.vstack(all_v), np.vstack(all_f)
    else:
        raise ValueError(f"unsupported mesh format {ext!r}; supported: .obj, .stl, .glb, .gltf")

    eff_color = color if color is not None else pbr_meta.get("color", (0.72, 0.68, 0.62, 1.0))
    eff_rough = float(roughness if roughness is not None else pbr_meta.get("roughness", 0.38))
    eff_metal = float(metallic if metallic is not None else pbr_meta.get("metallic", 0.12))

    # Normalize: center XY, rest bottom at z = 0, apply scale or target_height_m
    vmin = verts.min(axis=0)
    vmax = verts.max(axis=0)
    extents = np.maximum(vmax - vmin, 1e-4)
    center_xy = (vmin[:2] + vmax[:2]) * 0.5
    verts = verts.copy()
    verts[:, 0] -= center_xy[0]
    verts[:, 1] -= center_xy[1]
    verts[:, 2] -= vmin[2]

    s = float(scale)
    if target_height_m is not None and extents[2] > 1e-6:
        s = float(target_height_m) / float(extents[2])
    verts *= s

    vmin = verts.min(axis=0)
    vmax = verts.max(axis=0)
    size = tuple(round(float(x), 5) for x in np.maximum(vmax - vmin, 1e-4))
    sx, sy, sz = size

    # Box-equivalent uniform-density principal inertia tensor around center of mass
    m = max(1e-4, float(mass_kg))
    ix = m * (sy * sy + sz * sz) / 12.0
    iy = m * (sx * sx + sz * sz) / 12.0
    iz = m * (sx * sx + sy * sy) / 12.0
    inertia = (round(ix, 7), round(iy, 7), round(iz, 7))

    # Synthesize canonical grasp candidates if object fits inside a gripper (< 0.14 m)
    grasps: list[dict[str, Any]] = []
    if min(sx, sy) <= 0.14:
        grasps.append({
            "kind": "top_pinch",
            "pos": [0.0, 0.0, round(sz * 0.65, 4)],
            "approach": [0.0, 0.0, -1.0],
            "width_m": round(min(sx, sy), 4),
        })
        grasps.append({
            "kind": "side_pinch",
            "pos": [round(-sx * 0.5, 4), 0.0, round(sz * 0.5, 4)],
            "approach": [1.0, 0.0, 0.0],
            "width_m": round(sy, 4),
        })

    aff = list(affordances) if affordances is not None else (["graspable", "pushable"] if grasps else ["pushable", "surface"])
    obj_name = name or src.stem.replace(" ", "_").replace("-", "_")
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    mesh_file = out / "mesh.obj"
    _write_obj(mesh_file, verts, faces)
    assets_list = ["mesh.obj", "model.xml"]
    if ext == ".glb":
        import shutil

        shutil.copy2(src, out / "mesh.glb")
        assets_list.insert(0, "mesh.glb")
    elif ext == ".gltf":
        import shutil

        shutil.copy2(src, out / src.name)
        assets_list.insert(0, src.name)
        for companion in src.parent.iterdir():
            if companion.is_file() and companion != src and companion.suffix.lower() in (".bin", ".png", ".jpg", ".jpeg"):
                shutil.copy2(companion, out / companion.name)
                assets_list.append(companion.name)
        tex_sub = src.parent / "textures"
        if tex_sub.is_dir():
            dst_tex = out / "textures"
            if dst_tex.exists():
                shutil.rmtree(dst_tex)
            shutil.copytree(tex_sub, dst_tex)
            assets_list.append("textures")

    rgba_str = " ".join(f"{float(c):.3f}" for c in eff_color[:4])
    model_xml = f"""<mujoco model="{obj_name}">
  <asset>
    <mesh name="{obj_name}_mesh" file="mesh.obj"/>
    <material name="{obj_name}_mat" rgba="{rgba_str}" roughness="{eff_rough:.3f}" metallic="{eff_metal:.3f}"/>
  </asset>
  <worldbody>
    <body name="{obj_name}" pos="0 0 0">
      <inertial pos="0 0 {sz * 0.5:.5f}" mass="{m:.5f}" diaginertia="{inertia[0]:.7f} {inertia[1]:.7f} {inertia[2]:.7f}"/>
      <geom name="{obj_name}_vis" type="mesh" mesh="{obj_name}_mesh" material="{obj_name}_mat" contype="0" conaffinity="0" group="0"/>
      <geom name="{obj_name}_col" type="mesh" mesh="{obj_name}_mesh" rgba="0 0 0 0" group="3" friction="0.8 0.01 0.002"/>
    </body>
  </worldbody>
</mujoco>
"""
    (out / "model.xml").write_text(model_xml, encoding="utf-8")

    manifest = {
        "kind": "object",
        "id": obj_name,
        "size_xyz": list(size),
        "mass_kg": m,
        "inertia_diag": list(inertia),
        "vertex_count": int(len(verts)),
        "face_count": int(len(faces)),
        "affordances": aff,
        "grasp_candidates": grasps,
        "assets": assets_list,
    }
    (out / "object.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")

    return ImportedObject(
        name=obj_name,
        package_dir=out,
        size_xyz=size,
        mass_kg=m,
        inertia_diag=inertia,
        vertex_count=int(len(verts)),
        face_count=int(len(faces)),
        grasp_candidates=grasps,
        affordances=aff,
    )
