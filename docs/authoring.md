# Authoring, Suites & RL/VLA Evaluation

Concise reference for authoring photorealistic worlds and tasks, managing benchmark suites, and running zero-Docker RL, VLA, world-model, stress, and real-hardware evaluations.

## 1. Zero-Blender Filament PBR `Place` Authoring (`rtb/places/`)

Two world paths share one Filament PBR renderer (`rtb/render/filament.py`):
- **Blender layout worlds (`worlds/`):** `house`, `office`, `street`, `depot`, `city` (visual models built offline by `rtb/blender/`, cached in `RTB_CACHE`).
- **Declarative `Place` worlds (`suites/*/worlds/`, `rtb create`, `rtb scene`):** `kitchen_counter`, `workshop_bench`, `hospital_ward`, `construction_yard`, `dining_desk`, `outdoor_trail`, `parking_lot`, and all custom environments — zero Blender required (shared via `PlacePool` when `RTB_PLACE_SHARED_RENDER=1`).

**Mandatory authoring standards:**
1. **3D PBR assets over primitive boxes:** search cached CC0 Poly Haven glTF models first (`rtb assets search "QUERY" --json` or `rtb assets list --kind models --json`). Drop into any `PropSpec` or graspable `ObjectSpec` via `asset: <polyhaven_id>` or `asset: ./local.glb` (1:1 real-world metric scale, full Albedo + Normal + ORM textures, precomputed CoACD convex hulls; optional `height_m` or `scale`).
2. **Multi-room geometry:** separate adjacent `PolygonRoom` shared wall centers by `wall_thickness_m + 0.02 m` (prevents z-fighting). Set `ceiling: false` on multi-room worlds so cutaway overhead cameras see inside. Use `WallOpening(kind="doorway"|"window", ...)` and `baseboard: true`.
3. **Lighting & IBL:** set `lighting_preset` (`dining_warm`, `daylight_room`, `studio_clean`, `workshop_industrial`, `hospital_clean`, `evening_cozy`, `outdoor_sun`, `outdoor_overcast`) or `hdri:` (file path or Poly Haven ID) + `sky_yaw_deg`. Set `outdoor: true` on outdoor worlds for 2K HDRI skybox + directional 4K shadows. Indoor rooms: use 1–2 shadow-casting `LightSpec(castshadow=True)`.
4. **PBR materials (`rtb/places/pbr_materials.py`):** query all available keys with `rtb.places.pbr_materials.list_material_presets()` or MCP `rtb_discover(what="materials")`. Key groups:
   - Floors/wood: `herringbone_oak`, `oak_wood`, `kitchen_wood`, `dark_walnut`, `walnut_wood`, `laminate_wood`, `wood_parquet`, `wood_plank`, `floor_tile`, `floor_tile_light`, `square_tile`, `linoleum`, `marble`.
   - Walls/outdoor: `white_stucco`, `white_plaster`, `painted_plaster`, `clay_plaster`, `stone_plaster`, `brick`, `ceramic_tile`, `concrete_block`, `asphalt`, `concrete_pavement`, `concrete_worn`, `anti_slip_concrete`, `gravel`, `grass`.
   - Metals/props: `stainless_steel`, `brushed_steel`, `chrome`, `dark_steel`, `anodized_black`, `painted_metal`, `corrugated_iron`, `metal_shutter`, `esd_mat`, `teal_mat`, `linen_placemat`, `glossy_ceramic`, `matte_plastic`, `rubber`, `fabric_dark`, `fabric_linen`, `glass_clear`, `glass_tinted`, `emissive_screen`, `led_panel`.
   - Under `physics: calibrated`, materials map automatically via `rtb/core/materials.py` and `rtb/mujoco/tribology.py` into pairwise friction/compliance `<contact><pair>` physics.
5. **Mats, decals & cables:** printed mats/placemats use `texture_file: ./mat.png` + `corner_radius_m: 0.018` (beveled rounded corners + fabric micro-weave). Cables/hoses/pipes use `kind: "tube"` + `points: [[x,y,z], ...]` + `radius_m`.
6. **Collision hygiene:** mark non-interactive clutter, wall trim, monitors, floor stripes, and background furniture `visual_only: true` (`contype=0, conaffinity=0`) to avoid false `static_touch` penalties. Floors, ramps, stairs, heightfields, and surfaces auto-register as walkable (`unbumped`). Keep `kind: "car"` movers strictly on asphalt `road_*` `walkways:`.
7. **Articulated fixtures & custom meshes (`rtb/objects/`):** built-in catalog (`rtb objects list`) provides passive fixtures (`drawer_cabinet`, `lidded_bin`, `hinged_door`, `push_button`, `lever_switch`) and driven moving-target fixtures (`turntable`, `shuttle_track`, `pendulum_cradle`, `wave_deck`) exposing joint positions at `state.extra["objects"][name]["joints"][joint]`. Import custom meshes via `rtb objects import mesh.glb --out ./pkg` (extracts glTF PBR textures + CoACD hulls).
8. **Bolted station arms (`b601`, `so101`, `franka_panda`, `aloha`):** declare `stations: {<name>: {say, robots, mount: [x, y], yaw: DEG, surface: Z}}` and verify reachability with `rtb robots workspace <robot> --mount X,Y,Z --yaw DEG --points '...' --json`.

## 2. Case Authoring, Checks, Audit & Proof Loop

**Graspable objects (`Case.objects`):** supports `asset: <id|./file.glb>`, sculpted built-ins (`fork`, `spoon`, `dinner_knife`, `plate`, `bowl`, `cup`, `christmas_tree`, `agv_shuttle`), primitives (`box`, `sphere`, `cylinder`, `knife`), or `shape: mesh` + `mesh_package`. Stack items cleanly with `on_top_of: <base>` (+ optional `z_offset`), and add bounded tabletop self-propulsion via `motion: {kind: wander_bay, ...}` (automatically cuts to zero when lifted or docked outside the powered bay).

**Check operators (`rtb/core/checks/tree.py`):**
- **Spatial / physical leaves:** `inside`, `near`, `on_top`, `contact`, `held`, `separation`, `relative`, `aligned` (`yaw_deg`, `tol_deg`, `symmetry_deg`), `upright`, `at_rest`, `parked`, `on_pad`, `motors_stopped`, `joint_state`, `loaded`, `fired`, `hit`, `after`.
- **Trackers:** `in_view` (`full: true`, `margin_frac` checks base/mid/top unobstructed), `covered`, `follows`, `answered`.
- **Combinators & temporal:** `all`, `any`, `not`, `then`, `held_for` (`seconds`, `check`), `ever`, `never`, `always`, `every`, `some`, `each`, `count`, `if` (`cond`, `then`, optional `else`, `latch`), `fallback`, `on` (`event`, `do`, optional `must_trigger`).

**Ungameable task checklist:**
- Wrap final condition in `held_for` (`seconds: 2.0`) + settling (`at_rest` / `not: {contact: {a: robot, b: ...}}`).
- Add 4–7 weighted `milestones:` summing to `1.0` (`name`, `weight`, `check`, `latch: true`). Make the last one the goal's own check, so that every milestone credited means the goal was met (its hold may still be running: a hold is time and earns nothing). Say in the sentence what the goal needs that a pilot could not guess: a landmark its sensors can find, and what must be in view.
- Include `jitter`, `seeds: {dev: [...], test: [...]}`, and realistic `limit_s`.

**Fast verification loop (before any Docker trial):**
```bash
rtb scene audit case.yaml --json                                           # static/wire/sensor/LiDAR/nav/in_view/IK audit + recommended camera
rtb see case.yaml -o sheet.png --view sheet --width 1280 --height 960      # 2x2 Filament PBR contact sheet
rtb see case.yaml -o ego.png --view camera --pose X,Y,YAW --eval-checks    # live pose teleport + Referee leaf margins
rtb prove case.yaml --soundness-only -o proof.json --json                  # verifies DoNothing == 0.000 (<60s)
rtb tasks add case.yaml --json                                             # validate, prove & register as a custom task
```

Scene importers: `rtb scene from-desk`, `rtb scene from-osm`, `rtb scene from-floorplan`, `rtb scene from-heightmap`.

### One solver per robot

Use `roster` in a case and list it as a `case` entry in the bench file. With `topology: per_robot` (the default), `rtb run` starts an independent copy of the selected solver for each entry with `role: solver`. Each copy receives its robot's name, native controls, sensors and task channel. A common `success` check lets them work toward one goal.

This excerpt gives the solver control of `lead` while `courier` follows a route in the same street world.

```yaml
world: street
topology: per_robot
roster:
  - id: lead
    robot: lekiwi
    role: solver
    spawn: bakery_door
    offset: [-0.32, 0]
    yaw: -1.5708
  - id: courier
    robot: lekiwi
    role: scripted
    spawn: bakery_door
    offset: [0.32, 0]
    yaw: -1.5708
    script: {kind: route, goal: s_bakery}
success: {inside: {entity: lead, region: cafe_door}}
```

For a second solver, change the courier's role to `solver` and remove its `script`. Each scripted robot needs a unique ID and a route. Keep at least one solver. The replay shows all robots, including the scripted ones.

Check the plan with `uv run rtb check bench.yaml --require-runnable`. The standard worker leaves trials unjudged when a solver must control multiple robots. A roster may mix dedicated computers and world-hosted interfaces. Multiple dedicated computers need admission for joint boot. Each robot keeps its own control rate on a shared physics timestep. At most one imported ROS 2 interface can run in one world container.

With a `radio` configured, `rtb-task radio "at the door"` broadcasts a message. Run `rtb-task radio` to read and clear up to 32 recent messages. The receiver gets the sender's robot ID and the text. A successful send confirms transmission only. Range, walls, loss, latency and bandwidth follow the case's radio settings.

## 3. Suites, Sensor Tiers (`S0`–`S6`), Portable Bundles & Lockfiles

- **Official suites (`suites/`):** inspect dynamically via `rtb suite list --json` and `rtb suite info <name> --json`:
  - **`standard`:** 40 tasks across 7 domains (6×6 + 4 progressive moving-object `dynamic_manipulation` tasks across all 4 stationary arms), 13 lean robots, 16 PBR worlds, 100% `physics: calibrated`, 7 composable sensor tiers (`S0` blind LiDAR/ToF, `S1` degraded/noisy/grayscale camera, `S2` 222° `DoubleSphere` fisheye/budget wrist, `S3` RGB+proximity/bumpers, `S4` RGB+360° LiDAR, `S5` multi-cam RGB-D+6-axis wrist F/T, `S6` outdoor GNSS multipath/canopy-denied+IMU), and 1-to-4 step interactive task chains (23 single-step, 7 two-step, 4 three-step, 6 four-step). Subsets: `standard-smoke`, `standard-mini`, `standard-chains`, `standard-sensors`, `standard-dexterity`, `standard-dynamic`, `standard-mobile-manip`, `standard-vehicles`, `standard-legged`, `standard-aerial`, `standard-teams`.
  - **`dexterity`:** 4 contact-rich `physics: calibrated` fine-manipulation tasks on `dining_desk`.
  - **`dynamic_grasp`:** 5 progressive `physics: calibrated` moving-object grasping tasks strictly for stationary arms (`so101`, `b601`, `aloha`, `franka_panda`) scaling from a rotary lazy Susan turntable and linear shuttle bench through a non-periodic micro-AGV workcell to two true-3D tasks (2-DOF overhead swinging pendulum cradle and 3-DOF irregular heave-pitch-roll maritime wave deck). Subset: `dynamic_grasp-3d`.
- **Menagerie cache:** run `rtb suite prefetch standard` once to cache Menagerie meshes (mounted RO at `/rtb-menagerie/` in containers).
- **Soundness audit:** `rtb suite audit standard-mini --json` verifies zero-free-lunch (`DoNothing == 0.000`), camera rendering, and physics stability.
- **Sharing & reproducibility:** `rtb export bench.yaml -o eval.rtb [--offline]` packs bench plus external cases, worlds, and proofs; `rtb freeze bench.yaml -o bench.lock` pins all content hashes and proof levels (`--verify bench.lock`).

## 4. Zero-Docker RL, VLA, World Models, Stress & Real Hardware

### Gymnasium RL (`rtb.gym`)
```python
from rtb.gym import RTBEnv, RTBVecEnv

env = RTBEnv(
    "suites/standard/cases/task-06-kitchen-bimanual-cleanup.yaml",
    obs_mode="dict",                       # "state" | "rgb" | "rgbd" | "dict"
    cameras=("front", "third_person"),
    camera_size=(224, 224),
    visual_dr=True,                        # lighting/appearance DR (persisted across steps)
    reward_mode="dense",                   # "dense" | "stl" | "milestone" | "sparse"
)
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
env.close()                                # explicit INIT -> RUNNING -> DONE -> CLOSED FSM

vec = RTBVecEnv("suites/standard/cases/task-05-workshop-ft-kitting.yaml", num_envs=8, obs_mode="rgb", backend="process")
obs, infos = vec.reset(seed=0)
```

### VLA Policy Servers & LeRobot v2.1 Datasets (`rtb.integrations`)
```bash
rtb run CASE --clock step_locked --solver openpi://localhost:8000 --record-cameras front,wrist
rtb run CASE --clock step_locked --solver lerobot://localhost:8080
rtb dataset runs/my_rollouts -o datasets/rtb_ds --repo-id org/rtb --fps 20 --success-only
```
Python: `OpenPIClient`, `LeRobotPolicyClient`, `evaluate_vla`, `export_lerobot_dataset` (supports `copy_images=True|False`, handles `.png`/`.jpg`/`.jpeg` frames, retries transient HTTP 429/503 via `rtb.core.http_retry`).

### Counterfactual World-Model Audits, Stress Sweeps & Sim-to-Real
```bash
# Visual + state counterfactual JEPA/world-model audit (nominal vs mass/friction/wind/shock interventions)
rtb worldmodel CASE --predictor nominal_memorizer --visual --json
rtb worldmodel CASE --predictor worldmodel://localhost:9000 --visual --json

# AUGC & World-Model Resilience Index + GIL-free multi-core seed sweeps
rtb stress CASE --robot R --axes mass,friction,wind,shock --workers 4 -o stress.json --json
rtb sweep CASE --robot R --seeds 0,1,2,3 --workers 4 --json

# Physical LAN hardware runner (unified trial record) + Sim-to-Real Fidelity score (0-100)
rtb run case.yaml --real ROBOT_HOST:PORT --out runs/real_trial
rtb fidelity runs/sim_trial runs/real_trial --json
```


## DEXI 3

Choose `dexi3` in a case or roster. The [robot package](../suites/standard/robots/dexi3) declares
four site motors, a fixed forward RGB camera, an IMU, downward range and optical flow.
The [camera-off house chain](../suites/standard/cases/task-26-house-dexi-flow-dock.yaml) uses
`options: {camera: false}`. Keep both the IMU and the downward sensors enabled.

### Solver interface

The standard box includes [MAVSDK Python](https://mavsdk.mavlink.io/main/en/python/) 4.5.0.
Use the host in `ROBOT_HOST` for MAVLink 2 UDP port 14550. The RGB companion endpoint
serves a JPEG at `/snapshot.jpg` and MJPEG at `/stream.mjpeg` on port 19860 when enabled.
This HTTP camera is an RTB interface. For an example that checks telemetry, flies and
lands from the standard solver box, see [the offline solver test](../tests/test_px4_sitl.py).

The estimator starts with no GPS or global home. Local north follows the initial heading,
east is to the right and down is positive. Use local position or body velocity setpoints.
Stream zero velocity for at least a second before switching to offboard mode and arming.
Keep streaming during flight. Wait for automatic disarm after landing before closing a task.
The link accepts flight controls and telemetry requests. Shell access, parameter changes,
file transfers, forced arming and simulated sensor injection are unavailable.

### Fidelity and replay

The world runs [PX4 v1.16.1](https://github.com/PX4/PX4-Autopilot/releases/tag/v1.16.1)
as a native Linux process per aircraft. For local Linux development outside Docker, put the pinned
`px4_sitl_default/bin` on PATH with its sibling `etc` directory intact. The standard world
image builds both. PX4 boots stationary before the trial, then runs at 250 Hz on MuJoCo's
clock. Its four motor demands drive the physical rotor sites with an estimated 25 ms response.
The wire run records applied thrust in `robot/motors.npy` for replay. Direct scripted trials
use the imported robot controller and do not establish PX4 performance.

This is a first model of the [DEXI 3](https://droneblocks.io/hardware/dexi-3/).
The indoor [DroneBlocks settings](https://github.com/DroneBlocks/dexi-fc-params) inform the
rate gains, GPS-free estimation and 0.48 hover target. Stock SITL uses the barometer as the
height reference so range can establish terrain validity for optical flow. The barometer
does not model rotor wash, so the estimator uses no near-ground pressure dead zone. Flow is an
estimate from ground-relative motion and measured range. It lacks texture and lighting
failures. A 10 Hz onboard power monitor reports a linear ten-minute motor-time discharge
estimate for the 3S pack. Landing does not recharge it. PX4 checks charge and sensor health.
Mass, inertia, drag, camera mounting, rotor geometry and the thrust curve need
hardware calibration. There is no lateral range array or simulator pose feed to the solver.
