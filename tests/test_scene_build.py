"""Scene builds (rtb/blender/scene.py) and visual model builds (rtb/blender/visual.py) are one at a time per scene: two
episodes starting together once built the same house scene at once, and Blender refused the second save. No Blender
here: the build scripts are faked."""

import json
import threading
import time
from pathlib import Path

import numpy as np
import pytest

import rtb.blender.scene as scene
import rtb.blender.visual as visual


def test_concurrent_builds_of_one_scene_build_it_once(tmp_path, monkeypatch):
    out = tmp_path / "house-abc" / "scene.blend"
    calls = []

    def fake_run(script, payload, log=None):
        calls.append(payload["out"])
        time.sleep(0.2)  # long enough for the other thread to arrive while this one builds
        open(payload["out"], "wb").write(b"blend")
        return {}

    monkeypatch.setattr(scene, "scene_file", lambda world: out)
    monkeypatch.setattr(scene, "scene_payload", lambda world: {})
    monkeypatch.setattr(scene, "run_script", fake_run)

    class World:
        name = "house"

    results = []
    threads = [threading.Thread(target=lambda: results.append(scene.build_scene(World()))) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert len(calls) == 1, calls
    assert results == [out, out, out] and out.read_bytes() == b"blend"


def test_concurrent_builds_of_one_visual_model_build_it_once(tmp_path, monkeypatch):
    """Three episodes start together on a world whose visual model is missing: one exports it from the scene, the others
    wait for that build and use it. The export is faked as one grey triangle of the floor."""
    out = tmp_path / "visuals" / "house-abc"
    calls = []

    def fake_export(script, payload, blend=None, log=None):
        calls.append(payload["out"])
        time.sleep(0.2)  # long enough for the other threads to arrive while this one builds
        raw = Path(payload["out"])
        raw.mkdir(parents=True)
        np.savez(raw / "geometry.npz", V=np.eye(3, dtype=np.float32), N=np.tile(np.float32([0, 0, 1]), (3, 1)),
                 UV=np.zeros((3, 2), np.float32), F=np.int32([[0, 1, 2]]), FN=np.int32([[0, 1, 2]]),
                 C=np.int64([[0, 0, 0, 3, 0, 3, 0, 1]]))
        material = {"name": "floor", "kind": "plain", "rgba": [0.2, 0.2, 0.2, 1.0], "image": None, "roughness": 0.5,
                    "metallic": 0.0, "emission": 0.0, "alpha": 1.0}
        (raw / "scene.json").write_text(json.dumps({"roots": ["floor"], "materials": [material], "lights": [],
                                                    "stats": {}}), encoding="utf-8")
        return {}

    class Layout:
        ceiling = True

    class World:
        name = "house"

    monkeypatch.setattr(visual, "visual_dir", lambda world: out)
    monkeypatch.setattr(visual, "hideable", lambda world: set())
    monkeypatch.setattr(visual, "run_script", fake_export)
    monkeypatch.setattr(scene, "build_scene", lambda world: tmp_path / "scene.blend")
    monkeypatch.setattr("rtb.core.world_layout.layout_of", lambda world: Layout())
    results = []
    threads = [threading.Thread(target=lambda: results.append(visual.build_visual(World()))) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert len(calls) == 1, calls
    assert results == [out, out, out] and (out / "done").exists() and not (out / "raw").exists()
    model = json.loads((out / "model.json").read_text(encoding="utf-8"))
    assert model["groups"] == [""] and not model["open_sky"]
    assert abs(model["materials"][0]["rgba"][0] - 0.4845) < 1e-3  # Blender's linear 0.2, as sRGB
    assert np.load(out / "model.npz")["M"].tolist() == [[0, 0, 0, 3, 0, 1, 0, 1]]  # the corners' one normal and UV


def test_a_texture_whose_fetch_was_cut_short_is_not_taken_as_fetched(tmp_path, monkeypatch):
    """`rtb dev assets` writes an asset's manifest last: a folder with its files and no manifest is a fetch cut short, and the
    scene build says to fetch it, as the fetch itself would judge it, rather than build from what is there."""
    monkeypatch.setenv("RTB_CACHE", str(tmp_path))
    tex = "laminate_floor_02"  # worlds/assets.yaml: 2k
    d = tmp_path / "assets" / "polyhaven" / "textures" / tex
    d.mkdir(parents=True)
    names = [f"{tex}_{m}_2k.jpg" for m in ("diff", "rough", "nor_gl")]
    for name in names:
        (d / name).write_bytes(b"jpg")
    with pytest.raises(FileNotFoundError, match="is not downloaded"):  # its message's command is old: scene.py keys
        scene.texture_paths(tex)                                        # every render scene, so step 5 renames it
    files = {name: {"size": 3} for name in names}
    (d / "manifest.json").write_text(json.dumps({"res": "2k", "files": files}), encoding="utf-8")
    assert scene.texture_paths(tex)["rough"] == str(d / names[1])


def _grid(cols: int, rows: int, place):
    """A sheet of cols x rows cells, two triangles each, its vertices at `place(i, j)` for i in 0..cols, j in 0..rows:
    the vertices and the triangles. The last cell of the first row and the first of the last have their outer corner
    in one triangle only (an ear)."""
    i, j = np.meshgrid(np.arange(cols + 1), np.arange(rows + 1), indexing="ij")
    idx = np.arange(i.size).reshape(cols + 1, rows + 1)
    q0, q1, q2, q3 = idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]
    F = np.concatenate([np.stack([q0, q1, q2], -1).reshape(-1, 3), np.stack([q0, q2, q3], -1).reshape(-1, 3)])
    return place(i.ravel(), j.ravel()), F


def _cylinder(sides: int, rings: int, r: float, h: float, at: tuple[float, float], faceted: bool = False):
    """An open cylinder standing at `at`, cut finely, as Blender's glTF writes one (V, F, N, UV, FN): its texture
    wrapped once round it with a seam where u goes from 1 back to 0 (two vertices at each place of the seam), and
    smooth normals (one a vertex) or, `faceted`, each triangle's own (three corners of its own)."""
    a = lambda i: 2 * np.pi * i / sides  # noqa: E731
    V, F = _grid(sides, rings, lambda i, j: np.stack([at[0] + r * np.cos(a(i)), at[1] + r * np.sin(a(i)),
                                                      h * j / rings], -1))
    u, v = np.arange(sides + 1) / sides, np.arange(rings + 1) / rings
    UV = np.stack([np.repeat(u, rings + 1), np.tile(v, sides + 1)], -1)
    if not faceted:
        return V, F, np.stack([(V[:, 0] - at[0]) / r, (V[:, 1] - at[1]) / r, 0 * V[:, 2]], -1), UV, F
    p = V[F]
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    n /= np.linalg.norm(n, axis=1)[:, None]
    return V, F, np.repeat(n, 3, 0), UV[F].reshape(-1, 2), np.arange(3 * len(F)).reshape(-1, 3)


def _export(raw: Path, chunks: list, roots: list[str], materials: list[dict], lights: list[dict]) -> None:
    """Blender's export as bl_export.py writes it, of `chunks`: each (root, material, parts), each part (V, F, N, UV,
    FN), a chunk's triangles indexing its own vertices (F) and corners (FN)."""
    out = {k: [] for k in ("V", "N", "UV", "F", "FN")}
    C, nv, nc, nf = [], 0, 0, 0
    for root, material, parts in chunks:
        v0, c0, f0 = nv, nc, nf
        for V, F, N, UV, FN in parts:
            for k, x in (("V", V), ("N", N), ("UV", UV), ("F", F + nv - v0), ("FN", FN + nc - c0)):
                out[k].append(x)
            nv, nc, nf = nv + len(V), nc + len(N), nf + len(F)
        C.append([root, material, v0, nv - v0, c0, nc - c0, f0, nf - f0])
    raw.mkdir()
    np.savez(raw / "geometry.npz", C=np.int64(C), **{k: np.concatenate(x).astype(np.int32 if k in ("F", "FN")
                                                                                    else np.float32)
                                                       for k, x in out.items()})
    (raw / "scene.json").write_text(json.dumps({"roots": roots, "materials": materials, "lights": lights}),
                                    encoding="utf-8")


def test_a_world_model_is_decimated_within_its_tolerance_keeping_what_the_cameras_see(tmp_path):
    """A world's visual model is built from Blender's export with fewer triangles (rtb/blender/decimate.py) and its
    textures as JPEG, and what a camera sees of it stays:
    - a finely cut leg loses most of its triangles, keeps its shape within the tolerance and opens no crack along its
      texture's seam; its end by a lamp keeps every side, since a shadow moves more than the edge that casts it
      (visual.py's NEAR_LAMP_M), and its far end does not;
    - a flat seat loses most of its triangles and keeps its outline, its area to the square millimetre and its four
      corners, two of them in one triangle each, and every triangle faces up;
    - a faceted vase's triangles are lit as the faces they now are, every corner's normal its triangle's;
    - a wall of a few large triangles keeps every one of them, which the camera lights at their corners (EDGE_M);
    - a JPEG texture is copied as it was, byte for byte, and a PNG one becomes a JPEG of the same size."""
    from PIL import Image

    leg = _cylinder(96, 40, 0.02, 0.45, (1.0, 1.0))
    seat_v, seat_f = _grid(8, 8, lambda i, j: np.stack([2.0 + 0.01 * i, 1.0 + 0.01 * j, 0.45 + 0 * i], -1))
    seat = (seat_v, seat_f, np.tile([0.0, 0.0, 1.0], (len(seat_v), 1)), (seat_v[:, :2] - [2.0, 1.0]) / 0.08, seat_f)
    vase = _cylinder(48, 20, 0.05, 0.3, (3.0, 1.0), faceted=True)
    wall_v, wall_f = _grid(2, 2, lambda i, j: np.stack([2.0 * i, 3.0 + 0 * i, 1.25 * j], -1))
    wall = (wall_v, wall_f, np.tile([0.0, -1.0, 0.0], (len(wall_v), 1)), wall_v[:, [0, 2]] / 4, wall_f)
    rng = np.random.default_rng(0)
    Image.fromarray(rng.integers(0, 255, (64, 64, 3), np.uint8)).save(tmp_path / "wood.jpg", quality=90)
    Image.fromarray(rng.integers(0, 255, (32, 48, 3), np.uint8)).save(tmp_path / "paint.png")
    materials = [{"name": n, "kind": "plain", "rgba": [1, 1, 1, 1], "image": str(tmp_path / f), "roughness": 0.5,
                  "metallic": 0.0, "emission": 0.0, "alpha": 1.0} for n, f in (("wood", "wood.jpg"),
                                                                               ("paint", "paint.png"))]
    raw, out = tmp_path / "raw", tmp_path / "model"
    _export(raw, [(0, 0, [leg, seat]), (1, 1, [wall]), (2, 1, [vase])], ["chair", "walls", "vase"], materials,
            [{"name": "lamp", "type": "AREA", "at": [1.0, 1.0, 0.46]}])  # a centimetre above the leg
    out.mkdir()
    visual.assemble(out, raw, lambda root: "", {}, {})

    g = np.load(out / "model.npz")
    wood, paint = [dict(zip("gmvVcCfF", row)) for row in g["M"].tolist()]

    def part(mesh, x0, x1, y0=0.0, y1=2.0):
        """The triangles of `mesh` centred between x0 and x1, y0 and y1: their corners' places and normals."""
        v = g["V"][mesh["v"]:mesh["v"] + mesh["V"]].astype(np.float64)[g["F"][mesh["f"]:mesh["f"] + mesh["F"]]]
        n = g["N"][mesh["c"]:mesh["c"] + mesh["C"]][g["FC"][mesh["f"]:mesh["f"] + mesh["F"]]]
        c = v.mean(1)
        on = (c[:, 0] > x0) & (c[:, 0] < x1) & (c[:, 1] > y0) & (c[:, 1] < y1)
        return v[on], n[on].astype(np.float64)

    def sides(p, z):  # how many places a cylinder's corners have at height z: its sides there
        return len(np.unique(np.round(p.reshape(-1, 3)[np.abs(p.reshape(-1, 3)[:, 2] - z) < 1e-6] * 1e5), axis=0))

    p, _ = part(wood, 0.9, 1.1)
    assert len(p) < len(leg[1]) / 3, len(p)
    sag = 0.02 - np.hypot(p.mean(1)[:, 0] - 1.0, p.mean(1)[:, 1] - 1.0)  # how far a triangle is inside the surface
    assert sag.max() < visual.TOL_M + 1e-6, sag.max()
    _, weld = np.unique(np.round(p.reshape(-1, 3) * 1e5), axis=0, return_inverse=True)  # a seam's sides meet
    edges, count = np.unique(np.sort(weld.reshape(-1, 3)[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1), axis=0,
                             return_counts=True)
    z = np.zeros(weld.max() + 1)
    z[weld.ravel()] = p.reshape(-1, 3)[:, 2]
    border = edges[count == 1]
    assert len(border) and np.isin(np.round(z[border], 6), [0.0, 0.45]).all(), "a crack: a border not at an end"
    assert sides(p, 0.45) == 96 and sides(p, 0.0) < 96, (sides(p, 0.45), sides(p, 0.0))
    p, _ = part(wood, 1.9, 2.2)
    up = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])[:, 2] / 2
    assert len(p) < len(seat_f) / 3 and (up > 0).all() and abs(up.sum() - 0.08 ** 2) < 1e-6, up.sum()
    corners = {tuple(c) for c in np.round(p.reshape(-1, 3)[:, :2], 6).tolist()}
    assert corners >= {(2.0, 1.0), (2.08, 1.0), (2.0, 1.08), (2.08, 1.08)}
    p, n = part(paint, 2.9, 3.1)
    face = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    face /= np.linalg.norm(face, axis=1)[:, None]
    assert len(p) < len(vase[1]) / 2 and (np.einsum("tcj,tj->tc", n, face) > 0.9999).all()
    assert len(part(paint, -1.0, 5.0, 2.0, 4.0)[0]) == len(wall_f) == 8
    model = json.loads((out / "model.json").read_text(encoding="utf-8"))
    wood_jpg, paint_jpg = (out / "tex" / m["image"] for m in model["materials"])
    assert wood_jpg.read_bytes() == (tmp_path / "wood.jpg").read_bytes()
    with Image.open(paint_jpg) as im:
        assert (im.format, im.size) == ("JPEG", (48, 32))
