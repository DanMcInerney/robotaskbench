---
name: rtb-add-robot
description: Onboard any new URDF, MJCF, vehicle template, or hardware robot into RTB as a portable robot package and qualify it through Ladder Rungs 0-4 with zero core-RTB edits.
---

# RTB Skill: Add a Robot

Onboard any URDF, MJCF, Menagerie model, or vehicle template as a portable RTB robot package and qualify it through Rungs 0–4.

## Workflow

1. **Import at L0 or L1:**
   Prefer MuJoCo Menagerie references (`menagerie:<model>[:entry]`) over committing binary meshes (`rtb suite prefetch` caches them locally and mounts `/rtb-menagerie` read-only in containers):
   ```bash
   rtb robots import <menagerie:universal_robots_ur5e|model.urdf|model.xml|template:ackermann_car> --out ./my_robot --bridge ros2 --json
   ```
   Supported bridges: `direct`, `ros2`, `lerobot`, `ardupilot`, `px4`. Or MCP `rtb_robot_import`.
2. **Qualify through Ladder Rungs 0–4:**
   ```bash
   rtb robots doctor ./my_robot --max-rung 4 --json
   ```
   Or MCP `rtb_robot_doctor`. Verifies:
   - Rung 0: MuJoCo compile, finite mass, ground settling, footprint/reach auto-probe
   - Rung 1: `MujocoPlant` interface + live L1 bridge socket loopback
   - Rung 2: physical locomotion / arm displacement
   - Rung 3: inaction fails (`0.000`) & trait-composed reference skill passes
   - Rung 4: 2-instance multi-robot isolation in one `MjSpec` → writes `proof.json` (`ladder_rung4`) for automatic admission via `rung4_admitted_kits()`.
3. **Optional L2 hardware parts bus:** bind `sts3215`, `xl330`/`xl430`, `damiao` (SocketCAN), `bno08x`, `vl53l8cx`, and `lds03` via `rtb.robots.parts_bus.PartsBus`.
