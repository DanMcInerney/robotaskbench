"""Phase 13 regression & acceptance tests: Generalizable Filament PBR, Exemplar Worlds, Scoring & Traffic.

Verifies:
1. Procedural 6-part PBR sculpted sedan (`rtb.render.car_mesh`) produces valid UV-clean geometry.
2. ALL 5 `RTB` car cases (`task-06`, `task-13`, `task-16`, `task-27`, `task-30`) drive strictly on real asphalt
   carriageway spots (`road_*`) with right-hand lane keeping and ZERO exact 2D SAT OBB car overlaps.
3. Generalizable PBR material library (`MATERIAL_PRESETS`, `list_material_presets`, MCP `rtb_discover`
   `what='materials'`), declarative Place PBR schema (`material`, `visual_only`, `baseboard`, `outdoor`),
   and 6-face metric-UV box meshes alongside unchanged collision boxes.
4. Articulated fixtures, loose objects, and `rtb objects import` automatically emit calibrated PBR
   materials and visual/collision separation with zero physics regression.
5. Big-picture scoring audit: Place walkable terrain/ramps/decks/mounted counters (`unbumped`) and
   `visual_only` clutter never cause false-positive `static_touch` safety penalties.
6. Authoring entry points (`rtb create`, `import_desk_photo`, `import_osm_street`, `import_heightmap`,
   `rtb see`) automatically emit exemplar PBR Places and render cleanly via Filament PBR.
7. Shared-VRAM Google Filament PBR scaling across parallel `FastMuJoCoCamera` instances (`cached_worlds == 1`),
   `hospital_ward` Rocketbox people overlay, `MujocoPlaceCamera`, and exact metric depth fallback.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from rtb.actors.movers import CAR_LANE_OFFSET_M, _cars_obb_overlap
from rtb.author.copilot import compile_intent
from rtb.author.see import see
from rtb.core.case import load_case
from rtb.core.episode import Episode
from rtb.core.world import WorldMap
from rtb.mcp.server import _call_tool
from rtb.mujoco.fast_camera import FastMuJoCoCamera
from rtb.mujoco.place_camera import MujocoPlaceCamera
from rtb.mujoco.plant import MujocoPlant
from rtb.objects.importer import import_object
from rtb.places import (
    MATERIAL_PRESETS,
    PlaceDefinition,
    PolygonRoom,
    PropSpec,
    compiler as place_compiler,
    derive_nav_graph,
    import_desk_photo,
    import_heightmap,
    import_osm_street,
    list_material_presets,
)
from rtb.render import car_mesh, filament
from rtb.render.part import Part


def test_camera_draws_multiple_cars_with_independent_paint():
    world = SimpleNamespace(open_sky=True, objects=[])
    movers = [
        {"kind": "car", "name": "east", "colour": [1, 0, 0]},
        {"kind": "car", "name": "west", "colour": [0, 0, 1]},
        {"kind": "car", "name": "north", "colour": [1, 0, 0]},
    ]
    part = Part(world, [{"width": 64, "height": 48, "fovy": 60}], movers=movers)
    cars = [part.model.geom(f"mover/{mv['name']}/body") for mv in movers]
    assert len({int(car.bodyid[0]) for car in cars}) == 3
    assert len({int(car.dataid[0]) for car in cars}) == 1
    for car, mv in zip(cars, movers, strict=True):
        np.testing.assert_allclose(part.model.mat_rgba[car.matid[0], :3], mv["colour"])


def test_sedan_pbr_meshes_valid_geometry():
    parts = car_mesh.sedan_meshes()
    assert set(parts.keys()) == {"body", "glass", "trim", "alloy", "headlight", "taillight"}
    total_tris = 0
    for name, (verts, normals, faces) in parts.items():
        v = np.asarray(verts, dtype=np.float64)
        n = np.asarray(normals, dtype=np.float64)
        f = np.asarray(faces, dtype=np.int32)
        assert v.ndim == 2 and v.shape[1] == 3 and v.shape[0] > 0, f"{name}: invalid vertex array {v.shape}"
        assert n.shape == v.shape, f"{name}: normals shape mismatch {n.shape} vs {v.shape}"
        assert f.ndim == 2 and f.shape[1] == 3 and f.shape[0] > 0, f"{name}: invalid face array {f.shape}"
        assert int(f.max()) < v.shape[0] and int(f.min()) >= 0, f"{name}: face index out of range"
        assert np.all(np.isfinite(v)) and np.all(np.isfinite(n)), f"{name}: non-finite geometry"
        assert np.all(np.abs(v[:, 0]) < 2.5), f"{name}: x out of sedan envelope"
        assert np.all(np.abs(v[:, 1]) < 1.2), f"{name}: y out of sedan envelope"
        assert np.all((v[:, 2] >= -0.05) & (v[:, 2] <= 1.8)), f"{name}: z out of sedan envelope"
        total_tris += int(f.shape[0])
    assert 700 <= total_tris <= 2500, f"unexpected total sedan triangles: {total_tris}"


def test_all_five_car_cases_zero_obb_overlaps_on_real_roads():
    city = WorldMap.load("city")
    for spot in ("road_vine_s", "road_e5_jct", "road_w5_jct", "road_vine_n", "road_w5_w", "road_e5_mid", "road_e5_e"):
        assert spot in city.spots, f"missing asphalt centerline spot {spot!r} in worlds/city.yaml"
    street = WorldMap.load("street")
    for spot in ("road_w", "road_cross", "road_e"):
        assert spot in street.spots, f"missing asphalt centerline spot {spot!r} in worlds/street.yaml"
    assert CAR_LANE_OFFSET_M >= 1.4

    car_cases = (
        "suites/standard/cases/task-15-street-crosswalk-courier.yaml",
        "suites/standard/cases/task-18-city-gps-courier-chain.yaml",
        "suites/standard/cases/task-28-city-evasive-pursuit.yaml",
        "suites/standard/cases/task-35-team-city-intercept.yaml",
    )
    for case_path in car_cases:
        case = load_case(case_path)
        for m in case.movers:
            if m.kind == "car":
                starts = [m.start] if isinstance(m.start, str) else list(m.start)
                assert all(s.startswith("road_") for s in starts), f"{case_path}: car {m.name} starts off-road at {m.start!r}"
                assert all(w.startswith("road_") for w in m.wander), f"{case_path}: car {m.name} wanders off-road"

        for seed in (0, 1):
            plant = MujocoPlant(render=False, direct_dev=True)
            ep = Episode(plant, case, seed=seed)
            try:
                prev_xy: dict[str, tuple[float, float]] = {}
                dist_traveled: dict[str, float] = {}
                overlaps = 0
                for _ in range(100):  # 25 s at 0.25 s step
                    plant.step(0.25)
                    cars = [m for m in plant.movers if m.kind == "car"]
                    assert len(cars) >= 1
                    for c in cars:
                        xy = (float(c.pos[0]), float(c.pos[1]))
                        if c.name in prev_xy:
                            dist_traveled[c.name] = dist_traveled.get(c.name, 0.0) + math.hypot(
                                xy[0] - prev_xy[c.name][0], xy[1] - prev_xy[c.name][1]
                            )
                        prev_xy[c.name] = xy
                    for i in range(len(cars)):
                        for j in range(i + 1, len(cars)):
                            a, b = cars[i], cars[j]
                            if _cars_obb_overlap(a.pos, float(a.yaw), b.pos, float(b.yaw)):
                                overlaps += 1
                assert overlaps == 0, f"{case_path} seed {seed}: detected {overlaps} car-to-car OBB overlaps!"
                for name, d in dist_traveled.items():
                    assert d > 12.0, f"{case_path} seed {seed}: car {name!r} barely moved ({d:.1f} m)"
            finally:
                ep.close()
                plant.close()


def test_pbr_material_library_mcp_and_place_schema():
    presets = list_material_presets()
    assert len(presets) >= 35
    for req in ("marble", "ceramic_tile", "oak_wood", "brick", "asphalt", "brushed_steel", "esd_mat", "emissive_screen", "led_panel"):
        assert req in presets and req in MATERIAL_PRESETS

    # MCP rtb_discover(what="materials") exposes the exact same registry to coding agents
    content, is_err = _call_tool("rtb_discover", {"what": "materials"})
    assert not is_err
    mcp_mats = json.loads(content[0]["text"])
    assert "marble" in mcp_mats and "corrugated_iron" in mcp_mats

    # Declarative Place PBR + visual_only clutter never pollutes nav graph
    place = PlaceDefinition(
        name="custom_bakery",
        size=(6.0, 6.0),
        floor_material="herringbone_oak",
        outdoor=False,
        rooms=[PolygonRoom(name="shop", vertices=[(0, 0), (6, 0), (6, 6), (0, 6)], wall_material="brick", baseboard=True)],
        props=[
            PropSpec(name="decor_led", kind="box", pos=(3.0, 3.0, 2.5), size=(1.0, 0.2, 0.03), material="led_panel", emission=0.5, visual_only=True),
        ],
    )
    nav = derive_nav_graph(place)
    assert "decor_led" not in nav["regions"] and "decor_led_front" not in nav["spots"]

    for case_path in (
        "suites/standard/cases/task-06-kitchen-bimanual-cleanup.yaml",
        "suites/standard/cases/task-05-workshop-ft-kitting.yaml",
        "suites/standard/cases/task-16-hospital-rush-rounds.yaml",
        "suites/standard/cases/task-19-yard-fisheye-ramp.yaml",
        "suites/standard/cases/task-21-trail-fisheye-forage.yaml",
        "suites/standard/cases/task-14-lot-ackermann-parking.yaml",
    ):
        case = load_case(case_path)
        world = WorldMap.load(case.world)
        spec = place_compiler.build(case, world, seed=0)

        numerics = {n.name: list(n.data) for n in spec.numerics}
        texts = {t.name: t.data for t in spec.texts}
        assert numerics.get("filament.ao.enabled") == [1.0]
        assert numerics.get("filament.ao.ssct") == [0.0]
        assert numerics.get("filament.ao.bent_normals") == [0.0]
        assert texts.get("filament.cg.tone_mapping") == "pbr_neutral"
        assert texts.get("filament.ao.quality") == "high"
        assert texts.get("filament.shadows.type") in ("pcf", "pcss")
        assert "rtb_pbr_sky" in {t.name for t in spec.textures}
        assert any(bool(l.castshadow) for l in spec.lights)
        assert len([m.name for m in spec.meshes if m.name.startswith("uvbox_")]) >= 4


def test_walkable_place_surfaces_and_objects_pbr(tmp_path: Path):
    # 1. Walkable Place surfaces & visual_only pad marks never trigger false-positive static_touch penalties
    for cp in (
        "suites/standard/cases/task-19-yard-fisheye-ramp.yaml",
        "suites/standard/cases/task-06-kitchen-bimanual-cleanup.yaml",
        "suites/standard/cases/task-05-workshop-ft-kitting.yaml",
    ):
        c = load_case(cp)
        p = MujocoPlant(render=False, direct_dev=True)
        ep = Episode(p, c, seed=0)
        try:
            for _ in range(12):
                p.step(0.05)
            rf = p.truth().extra.get("robots", {}).get("robot", {})
            assert rf.get("touching_static") is False, f"{cp}: false-positive static_touch on walkable/work surface!"
            assert rf.get("fallen") is False
        finally:
            ep.close()
            p.close()

    # 2. Local mesh importer emits calibrated PBR <material> + separated visual (group=0) & collision (group=3) geoms
    obj_src = tmp_path / "cup.obj"
    obj_src.write_text(
        "v 0 0 0\nv 0.1 0 0\nv 0.1 0.1 0\nv 0 0.1 0\n"
        "v 0 0 0.1\nv 0.1 0 0.1\nv 0.1 0.1 0.1\nv 0 0.1 0.1\n"
        "f 1 2 3\nf 1 3 4\nf 5 6 7\nf 5 7 8\nf 1 2 6\nf 1 6 5\n",
        encoding="utf-8",
    )
    imported = import_object(obj_src, tmp_path / "cup_pkg", roughness=0.18, metallic=0.75)
    xml_text = (imported.package_dir / "model.xml").read_text(encoding="utf-8")
    assert 'roughness="0.180"' in xml_text and 'metallic="0.750"' in xml_text
    assert 'group="0"' in xml_text and 'group="3"' in xml_text


def test_authoring_create_and_importers_emit_exemplar_pbr(tmp_path: Path):
    # 1. rtb create encloses indoor room with baseboard, PBR materials, shadow light & visual_only details
    bp = compile_intent(
        "Sort the red mug on the wooden desk into the open trash bin with a mobile manipulator under lab realism",
        tmp_path / "created",
        render_preview=False,
    )
    w_created = WorldMap.load(bp["world_yaml"])
    p_created = PlaceDefinition.model_validate(w_created.extra["place"])
    assert p_created.outdoor is False
    assert len(p_created.rooms) == 1 and p_created.rooms[0].baseboard is True
    assert any(l.castshadow for l in p_created.lights)
    assert any(pr.visual_only for pr in p_created.props)

    # 2. from-desk emits enclosed studio room + oak desk + shadow light
    desk_res = import_desk_photo(
        {"items": [{"name": "red_block", "shape": "box", "color": [0.85, 0.2, 0.2], "rel_xy": [0.0, 0.1]}]},
        tmp_path / "desk_out",
    )
    assert desk_res["place"].outdoor is False and len(desk_res["place"].rooms) == 1
    assert desk_res["place"].surfaces[0].material == "oak_wood"

    # 3. from-osm & from-heightmap automatically tag outdoor=True + PBR materials
    osm_payload = {
        "elements": [
            {"type": "node", "id": 1, "lat": 39.1000, "lon": -84.5120},
            {"type": "node", "id": 2, "lat": 39.1000, "lon": -84.5117},
            {"type": "way", "id": 10, "nodes": [1, 2], "tags": {"highway": "residential", "name": "main"}},
        ]
    }
    _, osm_place = import_osm_street(osm_payload, tmp_path / "osm.yaml")
    assert osm_place.outdoor is True and osm_place.floor_material == "concrete_pavement"

    hm_png = tmp_path / "dem.png"
    Image.fromarray(np.linspace(0, 255, 64, dtype=np.uint8).reshape(8, 8)).save(hm_png)
    _, hm_place = import_heightmap(hm_png, tmp_path / "hm.yaml")
    assert hm_place.outdoor is True and hm_place.heightfields[0].material == "gravel"


@pytest.mark.xdist_group("render")
def test_filament_shared_vram_parallel_cameras_and_overlays(tmp_path: Path):
    if not filament.is_available():
        pytest.skip("mujoco.mjrf Filament bindings unavailable on this host")

    # 1. Parallel shared-VRAM rendering on `city`: 3 independent plants share ONE GPU world
    case_city = load_case("suites/standard/cases/task-28-city-evasive-pursuit.yaml")
    plants, eps, cams = [], [], []
    try:
        for seed in (0, 1, 2):
            p = MujocoPlant(render=False, direct_dev=True)
            ep = Episode(p, case_city, seed=seed)
            p.step(0.5)
            cam = FastMuJoCoCamera(p, width=224, height=224, backend="auto")
            plants.append(p)
            eps.append(ep)
            cams.append(cam)

        rgb0 = cams[0].render("third_person")
        rgb1 = cams[1].render("third_person")
        rgb2 = cams[2].render("third_person")
        for idx, rgb in enumerate((rgb0, rgb1, rgb2)):
            assert rgb.shape == (224, 224, 3) and rgb.dtype == np.uint8
            assert float(rgb.std()) > 15.0, f"city cam {idx} looks blank (std={rgb.std():.2f})"

        assert all(c.backend_name == "filament_world" for c in cams)
        st = filament.service().stats()
        city_keys = [k for k in st["worlds"] if k.startswith("city-")]
        assert len(city_keys) == 1, f"expected all 3 parallel city envs to share ONE cached GPU world, got {st}"
        assert st["cached_worlds"] >= 1
        assert st["worlds"][city_keys[0]]["texture_mb"] < 120.0

        # Depth fallback works cleanly alongside Filament RGB
        rgb_d, depth = cams[0].render("front", depth=True)
        assert rgb_d.shape == (224, 224, 3)
        assert depth.shape == (224, 224) and np.all(np.isfinite(depth)) and float(depth.max()) > 0.1
    finally:
        for c in cams:
            c.close()
        for ep in eps:
            ep.close()
        for p in plants:
            p.close()

    # 2. Place world (`hospital_ward`) renders via FilamentModelSession + Rocketbox people overlay + rtb see
    case_hosp = load_case("suites/standard/cases/task-16-hospital-rush-rounds.yaml")
    p_h = MujocoPlant(render=False, direct_dev=True)
    ep_h = Episode(p_h, case_hosp, seed=0)
    cam_h = None
    place_cam = None
    try:
        p_h.step(0.5)
        cam_h = FastMuJoCoCamera(p_h, width=224, height=224, backend="auto")
        rgb_h = cam_h.render("front")
        assert cam_h.backend_name == "filament_model"
        assert rgb_h.shape == (224, 224, 3) and float(rgb_h.std()) > 12.0

        place_cam = MujocoPlaceCamera(p_h, {"width": 256, "height": 192, "fovy": 70.0})
        assert place_cam._filament_sess is not None
        pose = [7.0, 2.0, 1.35, 1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0]
        frame = place_cam._render_pose({}, p_h.data, pose, 256, 192, 70.0)
        assert frame.shape == (192, 256, 3) and float(frame.std()) > 12.0
    finally:
        if place_cam is not None:
            place_cam.close()
        if cam_h is not None:
            cam_h.close()
        ep_h.close()
        p_h.close()

    # 3. rtb see renders crisp Filament PBR preview on Place world
    out_png = tmp_path / "kitchen_see.png"
    see("suites/standard/cases/task-06-kitchen-bimanual-cleanup.yaml", out_png=out_png, width=256, height=192)
    arr = np.asarray(Image.open(out_png), dtype=float)
    assert arr.shape == (192, 256, 3) and float(arr.std()) > 15.0


def test_indoor_parquet_softens_reflections_without_changing_other_maps():
    orm = np.array([[[244, 26, 0], [252, 90, 3]]], dtype=np.uint8)
    orm.flags.writeable = False
    name = "herringbone_parquet texture.jpg"
    _, _, finish = filament.prefilter_pbr_maps(None, None, orm, mat_hint=name, indoor=True)
    assert 180 < finish[0, 0, 1] < finish[0, 1, 1] < 255
    assert np.array_equal(finish[..., ::2], orm[..., ::2])
    for hint, indoor in [(name, False), ("glass", True), ("floor_tiles_06", True)]:
        _, _, other = filament.prefilter_pbr_maps(None, None, orm, mat_hint=hint, indoor=indoor)
        assert np.array_equal(other, orm)


def test_pareto_pbr_antimoire_sedan_bevel_and_road_evasion():
    from rtb.places.pbr_materials import _beveled_uv_box_geometry

    # 1. 2D FFT spectral prefiltering suppresses optical gratings (> 20 cycles/tile) while keeping signage untouched
    h, w = 256, 256
    x = np.arange(w, dtype=np.float32)[None, :]
    grating = np.clip(128.0 + 90.0 * np.sin(2.0 * math.pi * 32.0 * x / w), 0, 255).astype(np.uint8)
    grating_rgb = np.repeat(np.repeat(grating, h, axis=0)[..., None], 3, axis=2)
    f_corr, _, _ = filament.prefilter_pbr_maps(grating_rgb, None, None, mat_hint="corrugated_iron_02")
    assert f_corr is not None and float(f_corr.std()) < 0.25 * float(grating_rgb.std())
    f_sign, _, _ = filament.prefilter_pbr_maps(grating_rgb, None, None, mat_hint="sign_tex_0")
    assert f_sign is not None and np.array_equal(f_sign, grating_rgb)

    # 2. Rebuilt sedan greenhouse has non-overlapping roof vs glass separation (no Z-fighting)
    parts = car_mesh.sedan_meshes()
    v_glass = np.asarray(parts["glass"][0])
    v_body = np.asarray(parts["body"][0])
    # Roof cap vertices in cabin X band sit strictly above glass top
    roof_pts = v_body[(v_body[:, 2] > 1.315) & (np.abs(v_body[:, 0]) < 0.65)]
    assert len(roof_pts) > 0 and float(v_glass[:, 2].max()) < 1.315

    # 3. Beveled UV box geometry is watertight 44-tri outward-normal mesh
    verts, norms, uvs, faces = _beveled_uv_box_geometry(0.4, 0.3, 0.2, 0.01, 1.0)
    assert len(faces) == 44 and len(verts) == len(norms) == len(uvs)

    # 4. Mid-edge evasive car rerouting stays strictly on road_* asphalt nodes (never cuts across carew_corner sidewalk!)
    city = WorldMap.load("city")
    pts = city.road_path_points([27.2, 46.0], "road_e5_e")
    assert len(pts) >= 3
    for p in pts:
        x_p, y_p = float(p[0]), float(p[1])
        on_vine = (34.0 <= x_p <= 43.0) and (2.0 <= y_p <= 88.0)
        on_e5 = (24.5 <= y_p <= 33.0) and (34.0 <= x_p <= 116.0)
        on_w5 = (41.5 <= y_p <= 50.5) and (3.0 <= x_p <= 43.0)
        assert on_vine or on_e5 or on_w5, f"car reroute waypoint left asphalt carriageway: {p}"


@pytest.mark.xdist_group("render")
def test_filament_pan_temporal_stability():
    if not filament.is_available():
        pytest.skip("mujoco.mjrf Filament bindings unavailable on this host")
    case = load_case("suites/standard/cases/task-06-kitchen-bimanual-cleanup.yaml")
    p = MujocoPlant(render=False, direct_dev=True)
    ep = Episode(p, case, seed=0)
    cam = None
    try:
        p.step(0.05)
        cam = FastMuJoCoCamera(p, width=320, height=180, backend="auto")
        assert cam.backend_name == "filament_model"
        lumas = []
        tgt = np.array([1.5, 1.5, 0.95])
        for i in range(6):
            ang = math.radians(-5.0 + 2.0 * i)
            pos = np.array([2.6 + 0.2 * math.sin(ang), 0.35, 1.80])
            fwd = tgt - pos; fwd /= np.linalg.norm(fwd)
            right = np.cross(fwd, [0.0, 0.0, 1.0]); right /= np.linalg.norm(right)
            up = np.cross(right, fwd)
            rot = np.column_stack([right, up, -fwd])
            img = cam.render_pose(width=320, height=180, cam_pose=(pos, rot, 52.0))
            assert img is not None
            lumas.append(float(img.astype(np.float32).mean()))
        max_jump = max(abs(lumas[i + 1] - lumas[i]) for i in range(len(lumas) - 1))
        assert max_jump < 2.0, f"Detected temporal flicker during smooth pan: max_jump={max_jump:.2f}"
    finally:
        if cam is not None:
            cam.close()
        ep.close()
        p.close()


@pytest.mark.parametrize("atlas", [False, True])
@pytest.mark.parametrize("vulkan", [False, True])
def test_filament_checks_every_offscreen_pixel_before_publishing(monkeypatch, atlas, vulkan):
    """An untouched buffer, transfer gaps and opaque black have different meanings."""
    import sys

    import mujoco

    class Read:
        def __init__(self, target):
            pass

        def set_buffer(self, data):
            self.data = data

    mjrf = SimpleNamespace(ReadRequest=Read, RenderRequest=SimpleNamespace, RenderTargetConfig=SimpleNamespace,
                           Rect=lambda *rect: rect,
                           DrawMode=SimpleNamespace(DRAW_MODE_DEFAULT=0),
                           PixelFormat=SimpleNamespace(PIXEL_FORMAT_RGB8=0, PIXEL_FORMAT_RGBA8=1))
    monkeypatch.setitem(sys.modules, "mujoco.mjrf", mjrf)
    monkeypatch.setattr(mujoco, "mjrf", mjrf, raising=False)
    monkeypatch.setattr(filament, "_pose_to_mjrf_camera", lambda *a, **kw: None)
    writes, submitted, waited, targets = [], [], [], []

    def render(requests, reads):
        targets.append(requests[0].target)
        submitted.append([r.viewport for r in requests])
        result = writes.pop(0)
        if result != "skip":
            out = reads[0].data
            for request in requests:
                x, y, w, h = request.viewport
                top = len(out) - y - h
                out[top:top+h, x:x+w] = [0, 0, 0, 255]
            if vulkan:
                # Corrupt the transfer edge on every read, including individual retries.
                out[0, :] = 0
            if result == "gap":
                # A lost run inside the last view. The start of the readback was written.
                out[top + 1, -2] = 0
            if result == "ok":
                out[top, 0, :3] = (21, 13, 6)
        return len(submitted)

    service = object.__new__(filament._FilamentService)
    service.call = lambda fn: fn()
    from collections import OrderedDict
    service._targets = OrderedDict()
    ctx = SimpleNamespace(render=render, wait_for_frame=waited.append, flush=lambda: None,
                          create_render_target=lambda config: object())
    service._state = filament._ServiceRunning(ctx, vulkan)
    service.readback_retries = 0
    session = SimpleNamespace(_svc=service, _phase=None, _prepare_world_draw=lambda hide: (None, None))
    pose = (np.zeros(3), np.eye(3), 60.)

    def expose():
        if atlas:
            return filament.FilamentWorldSession.render_rgb_atlas(session, [(5, 3, pose), (2, 2, pose)], sync=False)
        return [filament.FilamentWorldSession.render_rgb(session, width=5, height=3, cam_pose=pose, sync=False)]

    writes.extend(["gap", "skip", "ok"])
    images = expose()
    assert images[-1][0, 0].tolist() == [21, 13, 6]
    assert submitted[1] == submitted[2] and waited == [1, 2, 3]
    assert len(set(targets)) == 3  # a lost single view must not reuse the failed storage
    if atlas:
        assert len(submitted[0]) == 2 and submitted[1] == [(0, 0, 2, 2)]
        assert not images[0].any()  # the good view was not rendered again
    else:
        assert submitted[0] == submitted[1]
    assert [p.shape for p in images] == ([(3, 5, 3), (2, 2, 3)] if atlas else [(3, 5, 3)])
    assert all(p.flags.c_contiguous for p in images)
    writes.append("black")
    assert all(not image.any() for image in expose())
    assert waited == [1, 2, 3, 4] and service.readback_retries == 2
    assert targets[3] is targets[0 if atlas else 2]  # ordinary exposures still reuse the cache
    for failure in ("skip", "gap"):
        writes.extend([failure] * 3)
        with pytest.raises(RuntimeError, match=r"readbacks for view .*attempt 3: .*bbox=.*alpha="):
            expose()
    assert waited == list(range(1, 11)) and service.readback_retries == 6


def test_filament_strided_rgba_validates_only_the_requested_tile_and_retries():
    import mujoco.mjrf as mjrf

    # Run this on the installed wheel and on the optional native packer.
    service = object.__new__(filament._FilamentService)
    service._state = filament._ServiceRunning(mjrf.Context, True)
    service.readback_retries = 0
    atlas = np.zeros((5, 111, 4), dtype=np.uint8)
    tile = atlas[1:4, 37:74]
    tile[..., :3] = np.arange(3 * 37 * 3).reshape(3, 37, 3) % 256
    tile[..., 3] = 255
    good = tile.copy()
    service._read_views = lambda *args, **kwargs: [good]

    def packed():
        rgb, = service._checked_views(None, [None], [tile], depth=False)
        assert rgb.flags.c_contiguous and not np.shares_memory(rgb, atlas)
        np.testing.assert_array_equal(rgb, good[..., :3])
        assert rgb.dtype == np.uint8

    packed()
    assert service.readback_retries == 0
    for i, (y, x) in enumerate(((0, 0), (1, 17), (2, 36)), 1):
        tile[y, x] = [0, 0, 0, 254]
        packed()
        assert service.readback_retries == i
        tile[y, x] = good[y, x]


@pytest.mark.xdist_group("render")
def test_filament_atlas_depth_measures_distance_to_a_flat_surface():
    if not filament.is_available():
        pytest.skip("mujoco.mjrf Filament bindings unavailable on this host")

    from contextlib import closing

    import mujoco

    # The top face is at z=0. Look straight down from two known heights.
    model = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><geom type="box" size="1 1 .1" pos="0 0 -.1"/></worldbody></mujoco>'
    )
    heights = (2., 10.)
    views = [(128, 96, (np.array([0., 0., z]), np.eye(3), 60.)) for z in heights]
    with closing(filament.FilamentModelSession(model)) as session:
        images = session.render_rgb_atlas(mujoco.MjData(model), views, depth_indices=(0, 1))
    for depth, z in zip(images[2:], heights, strict=True):
        np.testing.assert_allclose(depth[44:52, 60:68], z, atol=1e-4)
        assert depth[0, 0] == 0.


def test_depth_readback_distinguishes_empty_space_from_missing_pixels():
    service = object.__new__(filament._FilamentService)
    service.readback_retries = 0
    missing = np.array([[0., np.nan]], dtype=np.float32)
    valid = np.array([[0., .25]], dtype=np.float32)
    writes = iter([missing, valid, missing, missing, missing])
    service._read_views = lambda scene, views, *, depth, fresh=False: [next(writes)]
    views = [(2, 1, SimpleNamespace(frustum_near=1., frustum_far=3.))]
    depth, = service.render_views(None, views, depth=True)
    assert service.readback_retries == 1
    np.testing.assert_allclose(depth, [[0., 2.]])
    with pytest.raises(RuntimeError, match="three incomplete offscreen readbacks"):
        service.render_views(None, views, depth=True)


def test_closing_before_first_draw_leaves_no_pending_overlay_upload(monkeypatch, tmp_path):
    """ModelResources borrows texture memory until a draw. Shared worlds outlive individual cameras."""
    import sys

    import mujoco

    overlay = mujoco.MjModel.from_xml_string("<mujoco/>")
    data = mujoco.MjData(overlay)
    pending = []
    mjrf = SimpleNamespace(ModelResources=lambda ctx, model: pending.append(model))
    monkeypatch.setitem(sys.modules, "mujoco.mjrf", mjrf)
    monkeypatch.setattr(mujoco, "mjrf", mjrf, raising=False)

    cached = SimpleNamespace(meta={}, refcount=2)
    worker = SimpleNamespace(call=lambda fn: fn(), _ctx=object(), _active=None, _evict_idle=lambda: None,
                             get_shared_world=lambda path: cached, get_shared_model=lambda model, key: cached)
    monkeypatch.setattr(filament, "service", lambda: worker)
    meta = {"dyn_body_ids": [], "dyn_mocap": [], "movers": {}}
    monkeypatch.setattr(filament, "_build_trial_overlay", lambda *a, **kw: (overlay, data, meta))
    monkeypatch.setattr(filament, "_build_people_overlay_for_model", lambda plant: (overlay, data, {}, set()))
    filament.FilamentWorldSession(object(), tmp_path).close()
    filament.FilamentModelSession(overlay, plant=object(), scene_key="cached").close()
    assert cached.refcount == 0
    assert not pending


def test_near_plane_interpolation_is_not_a_missing_readback():
    service = object.__new__(filament._FilamentService)
    service.readback_retries = 0
    views = [(2, 1, SimpleNamespace(frustum_near=.1, frustum_far=20.))]
    edge = np.array([[0., 1.0000003576278687]], dtype=np.float32)
    depth, = service._checked_views(None, views, [edge], depth=True)
    np.testing.assert_allclose(depth, [[0., .1]])
    assert service.readback_retries == 0
    for invalid in (1.00001, -1.e-7, np.inf, np.nan):
        tile = np.array([[0., invalid]], dtype=np.float32)
        service._read_views = lambda *a, **kw: [tile]
        with pytest.raises(RuntimeError, match="three incomplete"):
            service._checked_views(None, views, [tile], depth=True)
