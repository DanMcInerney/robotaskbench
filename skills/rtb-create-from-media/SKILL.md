---
name: rtb-create-from-media
description: Turn any photo, video, or text description of any robot, environment, and task into a photorealistic Filament PBR Place world with 3D glTF assets, verified Case YAML, multi-angle contact sheet, and registered RTB task.
---

# RTB Skill: Create a Task From Photo, Video, or Text

Turn user-supplied photos, videos, or text descriptions of any robot, environment, and task into a photorealistic, physics-verified, registered RTB task.

## 6-Step Workflow

### 1. Inspect Media & Discover 3D PBR Assets
```bash
rtb media inspect <photo_or_video_or_dir> [photo2.jpg ...] -o <work_dir>/frames --frames 6 --json
rtb assets search "<domain or object>" --json
rtb assets list --kind models --json
```
Or MCP `rtb_media_inspect`, `rtb_assets_search`, `rtb_discover(what="models"|"materials"|"lighting")`.
- Inspect `storyboard.png` for floorplan connectivity, surfaces, lighting direction/warmth, furniture, decoys vs. targets, cables/mats, and robot pose.
- For missing objects, search Poly Haven with `rtb assets search "<query>" --online` and fetch the selected asset with `rtb assets fetch <id> --kind models|hdris`, or reference a local `.glb`/`.gltf` via `asset: ./model.glb`.

### 2. Match or Onboard Robot & Probe Workspace
Select the requested robot independently of the scene. It can be absent from every photo. Show the proposed mount, estimated dimensions, uncertainties and grading criteria. Ask for corrections where scale or object identity is unresolved.
```bash
rtb robots match "<robot description>" --json
rtb robots workspace <robot> --mount X,Y,Z --yaw DEG --points '{"start":[...],"goal":[...]}' --json
```
Or MCP `rtb_robot_match`, `rtb_robot_workspace`.
- Bolted/tabletop arms (`b601`, `so101`, `franka_panda`, `aloha`): require `all_reachable: true` before finalizing coordinates.
- Custom robots: `rtb robots import <menagerie:...|model.urdf|model.xml|template:...> --out <work_dir>/robot_pkg --bridge ros2 --json`. Imported L1 robots run over RTB's boxed ROS 2 Jazzy Fast DDS wire with zero base-image rebuilds.
- Mobile/aerial robots: verify corridor clearances (`>= 2.5 * robot_radius`), doorway `WallOpening` widths, ramp slopes, and flight bounds.

### 3. Author Filament PBR `Place` World (`world.yaml`)
- **Multi-room separation:** space adjacent `PolygonRoom` shared wall centers by `wall_thickness_m + 0.02 m` (prevents z-fighting). Set `ceiling: false` on multi-room worlds for cutaway views.
- **3D PBR models over boxes:** drop real glTF assets in 1:1 metric scale (`asset: dining_chair_02` or `./custom.glb`; optional `height_m` or `scale`); set `visual_only: true` for background clutter, `visual_only: false` for physical obstacles (attaches precomputed CoACD convex hulls).
- **Lighting & IBL:** set `lighting_preset` (`dining_warm`, `daylight_room`, `studio_clean`, `workshop_industrial`, `hospital_clean`, `evening_cozy`, `outdoor_sun`, `outdoor_overcast`) or `hdri:` + `sky_yaw_deg`. Enclose indoor rooms (`PolygonRoom(..., baseboard=True)` + 1–2 `LightSpec(castshadow=True)`); set `outdoor: true` on outdoor scenes.
- **Materials, mats & cables:** use curated PBR materials (`rtb_discover(what="materials")`); use `texture_file: ./mat.png` + `corner_radius_m: 0.018` for printed mats/placemats; use `kind: "tube"` + `points: [[x,y,z], ...]` + `radius_m` for cables/hoses.
- **Bolted stations:** declare `stations: {arm_mount: {say, robots: [b601], mount: [x, y], yaw: DEG, surface: Z}}`.

### 4. Author `Case` YAML (`case.yaml`)
- **Objects (`Case.objects`):** use `asset: <id|./part.glb>`, sculpted built-ins (`fork`, `spoon`, `dinner_knife`, `plate`, `bowl`, `cup`, `christmas_tree`), primitives, or `shape: mesh` + `mesh_package`. Stack items with `on_top_of: <base>`.
- **Ungameable checks:** combine `inside`/`on_top`/`near`, `relative`, `aligned` (`yaw_deg`, `tol_deg`, `symmetry_deg`), `upright`, `in_view` (`full: true`, `margin_frac`), `at_rest`/`parked`, and `not: {contact: ...}` inside `held_for: {seconds: 2.0, check: ...}`.
- Add 4–7 weighted `milestones:` summing to `1.0`, `jitter`, `seeds: {dev: [0, 1], test: [10, 11]}`, and realistic `limit_s`.

### 5. Fast Audit & Visual Verification (Before Docker)
```bash
rtb check <work_dir>/bench.yaml --require-runnable --json
rtb scene audit <work_dir>/case.yaml --json
rtb see <work_dir>/case.yaml -o <work_dir>/preview_sheet.png --view sheet --width 1280 --height 960 --json
rtb see <work_dir>/case.yaml -o <work_dir>/ego_vantage.png --view camera --pose X,Y,YAW_DEG --eval-checks --json
rtb see <work_dir>/case.yaml -o <work_dir>/photo_angle.png --azimuth A --elevation E --distance D --lookat X,Y,Z --width 960 --height 720
```
Or MCP `rtb_scene_audit`, `rtb_see`. Fix every reported `error`/`warning` and visually verify surroundings, material sheen, robot proportions, camera framing, and zero clipping/floating/z-fighting.

### 6. Prove Soundness, Register & Render Video
```bash
rtb prove <work_dir>/case.yaml --soundness-only --json
rtb tasks add <work_dir>/case.yaml --json
rtb video <trial_dir> -o demo.mp4 --storyboard storyboard.png --lookat X,Y,Z --azimuth AZ --elevation EL --distance D --json
```
Or MCP `rtb_prove(soundness_only=True)`, `rtb_task_register`, `rtb_video` (use `recommended_camera.cli_flags` from `rtb scene audit`).
