---
name: rtb-new-place
description: Build a photorealistic Shared-VRAM Filament PBR Place world (rooms, ramps, stairs, heightfields, OSM roads, articulated objects, visual-only clutter, shadows and HDRI lighting) with zero Blender.
---

# RTB Skill: New Place World

Author zero-Blender Shared-VRAM Filament PBR `Place` worlds (`rtb/places/`). Study shipped exemplars under `suites/standard/worlds/` (`kitchen_counter.yaml`, `workshop_bench.yaml`, `hospital_ward.yaml`, `construction_yard.yaml`) before writing from scratch.

## Mandatory Rules

1. **Use curated PBR materials** (`rtb.places.pbr_materials.list_material_presets()` or MCP `rtb_discover(what="materials")`):
   - Floors: `floor_tile`, `ceramic_tile`, `wood_plank`, `herringbone_oak`, `concrete_worn`, `concrete_pavement`, `asphalt`, `grass`, `gravel`.
   - Walls: `white_plaster`, `white_stucco`, `painted_plaster`, `brick`, `clay_plaster`, `concrete_block`.
   - Surfaces/props: `marble`, `oak_wood`, `kitchen_wood`, `esd_mat`, `corrugated_iron`, `stainless_steel`, `brushed_steel`, `dark_steel`, `chrome`, `anodized_black`, `painted_metal`, `fabric_linen`, `glossy_ceramic`, `matte_plastic`, `glass_tinted`, `safety_orange`, `safety_yellow`, `emissive_screen`, `led_panel`.
2. **Drop 3D glTF assets instead of primitive boxes:** search cached CC0 models via `rtb assets search "QUERY" --json` and attach via `asset: <id|./mesh.glb>` (1:1 metric scale).
3. **Room enclosure & lighting:**
   - Indoor: enclose with `PolygonRoom(..., baseboard=True, wall_material=...)`, separate adjacent shared wall centers by `wall_thickness_m + 0.02 m`, set `ceiling: false` for multi-room cutaway visibility, add `WallOpening` doorways/windows and 1–2 `LightSpec(castshadow=True)` + `lighting_preset`.
   - Outdoor: set `outdoor: true` (2K HDRI skybox IBL, atmospheric fog, 4K directional sun shadows).
4. **Collision hygiene:** mark decorative clutter, floor markings, monitors, handrails, and trim `visual_only: true` (`contype=0, conaffinity=0`) outside robot spawn/reach envelopes. Keep `kind: "car"` movers on asphalt `road_*` `walkways:`.
5. **Articulated fixtures & custom meshes:** use `drawer_cabinet`, `lidded_bin`, `hinged_door`, `push_button`, `lever_switch` (`joint_state` checks read `state.extra["objects"][name]["joints"][joint]`), or import `.obj`/`.stl`/`.glb` via `rtb objects import mesh.glb --out ./my_obj`. Keep total meshes under ~1,000 for low parallel `RTBVecEnv` RAM.
6. **Verify:** run `rtb scene audit`, inspect `rtb see my_case.yaml -o sheet.png --view sheet`, run `rtb check`, and confirm `DoNothing == 0.000` via `rtb prove --soundness-only`.
