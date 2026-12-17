"""What a camera's view leaves out (rtb/render/cull.py): the world's meshes cut into pieces lose no triangle, and a
picture drawn with what the view cannot see left out is the same, to the bit, as one drawn with everything, though a
box out of view throws its shadow into it, from a ceiling lamp behind the camera or from the sun. Leaving out by the
view alone changes that picture, so the shadow's case is one the test meets. What moves (a robot's links, a person)
is left out the same way, by its box as posed. A mesh, whole or in pieces, is shaded by the normals its corners were
given (rtb/render/model.py's `mesh_geom`), which MuJoCo's own corner indices lost. And a robot's fine mesh is drawn
clustered (rtb/render/lod.py), with fewer triangles and its picture within the error lod.py states.

The world is made here, a visual model of a floor and a box (tests/visuals.py), and drawn by a renderer on the CPU
(Mesa's llvmpipe), which every machine has.
"""

import numpy as np
import pytest
from visuals import (at, box_mesh, drawn, floor_and_box, floor_mesh, looking, part, scene, software_or_skip, sphere,
                     write)

from rtb.render import cull


def test_a_mesh_cut_into_pieces_keeps_every_triangle_and_a_small_one_stays_whole():
    V, F = floor_mesh(10.0, 0.5)
    FC = np.arange(3 * len(F)).reshape(-1, 3)
    N = np.repeat(np.eye(3)[[2]], 3 * len(F), 0)
    UV = np.random.default_rng(0).random((3 * len(F), 2))
    mesh = {"V": V, "N": N, "UV": UV, "F": F, "FC": FC}
    out = cull.pieces(mesh)
    assert len(out) == 100

    def triangles(m):  # each triangle's corners with their UVs, as a set
        return {tuple(np.round(np.concatenate([m["V"][f].ravel(), m["UV"][c].ravel()]), 6))
                for f, c in zip(m["F"], m["FC"])}

    whole = triangles(mesh)
    assert set().union(*(triangles(p) for p in out)) == whole
    assert sum(len(p["F"]) for p in out) == len(F)
    box_v, box_f = box_mesh((0, 0, 0), (1, 1, 1))
    small = {"V": box_v, "N": N[:36], "UV": UV[:36], "F": box_f, "FC": FC[:12]}
    assert cull.pieces(small) == [small]


def _moving_shown(p) -> int:
    """The part's geoms that move and its last view drew (rtb/render/part.py's `_cull`)."""
    return int((p.model.geom_group[p.moving] != cull.HIDDEN).sum())


@pytest.mark.parametrize("sky", [False, True], ids=["lamp", "sun"])
def test_a_view_drawn_with_what_it_cannot_see_left_out_is_the_same_to_the_bit(tmp_path, monkeypatch, sky):
    from rtb.render.renderer import Renderer

    software_or_skip()
    # a robot's link in view (a ball ahead of the camera, on the floor); a long one, turned past a right angle, whose
    # middle is under and behind the camera, out of the view and the lamp's way, and whose end is in the view, with a
    # block at its other end so that MuJoCo's frame for it (its middle by area) is not its box's; one far off to the
    # side; and a person behind the camera off to the side
    bar, block = box_mesh((-1.5, -0.05, -0.05), (1.5, 0.05, 0.05)), box_mesh((-1.5, -0.3, -0.05), (-1.0, 0.3, 0.1))
    arm = (np.concatenate([bar[0], block[0]]), np.concatenate([bar[1], block[1] + len(bar[0])]))
    robot, npz = drawn([sphere(0.15, 2), arm, [0.2, 0.2, 0.2]])
    person = [{"name": "aside", "kind": "person", "radius": 0.25}]
    world = floor_and_box(tmp_path / "visual", sky=sky)
    poses = {"cams": [looking((0.0, 0.0, 1.2), 35.0)], "movers": {"aside": (6.0, 8.0, 0.0)},
             "robot": [at(-1.4, 0.0, 0.15), at(0.6, 0.0, 0.05, 150.0), at(5.0, -8.0, 0.2)]}
    real_hulls = cull.hulls

    def view_alone(*args):  # the view's pyramid without the lamps' hulls
        lamps = args[-2]
        cast = lamps.light_castshadow.copy()
        lamps.light_castshadow[:] = 0
        try:
            return real_hulls(*args)
        finally:
            lamps.light_castshadow[:] = cast

    renderer = Renderer("cpu", tmp_path)
    try:
        joined = renderer.join(scene(tmp_path, world), part(drawn=robot, movers=person), npz)
        p = joined.part

        def picture():
            renderer.draw(joined, poses)
            return p.read(0).copy(), p.drawn_pieces, _moving_shown(p)

        with monkeypatch.context() as everything:
            everything.setattr(cull, "inside", lambda lo, hi, hulls: np.ones(len(lo), bool))
            whole, n, moving = picture()
        culled, kept, moving_kept = picture()
        with monkeypatch.context() as alone:
            alone.setattr(cull, "hulls", view_alone)
            by_the_view, _, _ = picture()
    finally:
        renderer.close()
    differs = np.any(by_the_view != whole, axis=2).mean()
    print(f"{kept} of {n} pieces drawn, {moving_kept} of {moving} geoms that move; leaving out by the view alone "
          f"changed {differs:.4f} of the pixels")
    assert n == 101 and kept < n / 2, (n, kept)
    assert np.array_equal(culled, whole), np.abs(culled.astype(int) - whole).max()
    assert differs > 0.002, f"the box's shadow is not in the view ({differs:.4f} of its pixels changed)"
    assert moving_kept == 2 and moving >= 4, (moving_kept, moving)  # the ball and the bar; the box and the person out


@pytest.mark.parametrize("cut", [False, True], ids=["whole", "in pieces"])
def test_a_mesh_is_shaded_by_the_normal_each_corner_was_given(tmp_path, monkeypatch, cut):
    """A flat floor whose normals lean 30 degrees toward the sun and away from it by turns, a 0.5 m stripe each, seen
    from 4 m straight above: the stripes that lean toward the sun are the brighter, by the cosines' difference, whole
    or cut into 2 m pieces. When MuJoCo gave every corner of a mesh its first normal, the floor was one shade, and each
    of its pieces one of its own."""
    from rtb.render.renderer import Renderer

    software_or_skip()
    if not cut:
        monkeypatch.setattr(cull, "pieces", lambda mesh, size=cull.PIECE_M: [mesh])
    V, F = floor_mesh(10.0, 0.5)
    stripe = np.floor(V[F].mean(1)[:, 0] / 0.5)
    lean = np.where(stripe % 2 == 0, 1.0, -1.0) * np.radians(30.0)  # toward +x, where the sun is (model.py's sun)
    N = np.repeat(np.stack([np.sin(lean), np.zeros_like(lean), np.cos(lean)], 1), 3, 0)
    world = write(tmp_path / "visual", [(V, F, N)], sky=True)
    renderer = Renderer("cpu", tmp_path)
    try:
        joined = renderer.join(scene(tmp_path, world), part())
        assert joined.said["scene"]["pieces"] == (100 if cut else 1), joined.said
        renderer.draw(joined, {"cams": [looking((0.0, 0.0, 4.0), 90.0)]})  # straight down: the picture's up is -x
        luma = joined.part.read(0).astype(float).mean(2)
    finally:
        renderer.close()
    x = ((np.arange(120) + 0.5) / 60 - 1) * 4.0 * np.tan(np.radians(30.0))  # each row's x, top row the least
    s = np.floor(x / 0.5)
    middle = np.abs(x / 0.5 - s - 0.5) < 0.25  # the middle half of each stripe's rows
    toward, away = luma[middle & (s % 2 == 0)].mean(), luma[middle & (s % 2 == 1)].mean()
    print(f"toward the sun {toward:.1f}, away {away:.1f}")
    assert toward - away > 15, (toward, away)


def test_a_robot_s_fine_mesh_is_drawn_clustered_with_far_fewer_triangles_and_nearly_the_same_picture(tmp_path,
                                                                                                    monkeypatch):
    """A ball 12 mm across of 20,480 triangles (a vertex every 0.2 mm, as a maker's CAD export spends them on a
    fillet), 4 cm ahead of the camera, as a gripper's jaw is to LeKiwi's wrist camera: the camera's part holds a
    fraction of its triangles, and its picture is within 40 dB of the one drawn from every triangle (lod.py's measure
    on LeKiwi's wrist camera: 54.4 dB at the worst)."""
    from rtb.render import lod, part as parts
    from rtb.render.renderer import Renderer

    software_or_skip()
    robot, npz = drawn([sphere(0.006, 5)])
    world = floor_and_box(tmp_path / "visual", sky=False)
    renderer = Renderer("cpu", tmp_path)

    def picture():
        joined = renderer.join(scene(tmp_path, world), part(drawn=robot), npz)
        try:
            renderer.draw(joined, {"cams": [looking((0.0, 0.0, 0.3), 30.0)], "robot": [at(-0.0346, 0.0, 0.28)]})
            return joined.part.read(0).astype(float), joined.said["part"]["drawn_triangles"]
        finally:
            renderer.leave(joined)

    try:
        clustered, (exported, kept) = picture()
        monkeypatch.setattr(parts, "clustered", lambda V, F: (np.asarray(V, np.float32), np.asarray(F, np.int32)))
        every, _ = picture()
    finally:
        renderer.close()
    mse = ((clustered - every) ** 2).mean()
    psnr = 10 * np.log10(255 ** 2 / mse) if mse else np.inf
    print(f"{kept} of {exported} triangles drawn; {psnr:.1f} dB from the picture of every triangle")
    assert exported == 20480 and kept < exported / 4, (exported, kept)
    assert mse > 0 and psnr > 40, psnr
    assert lod.CELL_M == 0.0005
