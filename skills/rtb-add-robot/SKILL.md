---
name: rtb-add-robot
description: Add a robot to RTB from a URDF, an MJCF, a MuJoCo Menagerie model or a vehicle template, as a folder of data, and check that it stands, obeys and does a small task.
---

# Add a robot

A robot is a folder: `traits.yaml` (what it is and has) and its model. No RTB code changes.

1. **Import it.** Prefer Menagerie's models to a mesh of your own:
   ```bash
   rtb robots import <menagerie:universal_robots_ur5e|model.urdf|model.xml|template:ackermann_car> --out ./my_robot --json
   ```
   A URDF's meshes come with it, from beside it or from its `package://`. How it moves is guessed from its joints' names (`wheel`, `steer`, `knee`): where that is wrong, say `--locomotion none|diff|omni|ackermann|legged|rotor|vtol|marine`. An arm with no gripper, such as Menagerie's UR5e, can reach and press but not pick up: add one to its MJCF, its joints named `finger`, `grip` or `jaw`, and import that file with its `assets/` beside it.
   A solver speaks ROS 2 to it. A drone that flies on PX4 has `bridge: px4_sitl` and its airframe under `extra: px4`; copy `suites/standard/robots/holybro_x500`. RTB runs PX4 itself.
2. **Make `traits.yaml` true.** Its sensors with their rates and errors, its speeds, its actuators' force limits and its grip's material decide how close a score here is to one on the real robot. Take each from the maker's sheet.
3. **Check it:**
   ```bash
   rtb robots doctor ./my_robot --json
   ```
   It stands on its own feet; it takes a command and refuses nonsense; and of two in one world, the one that is driven does a small task and its idle twin does not. The result is `proof.json` in its folder.
4. **Look at it, then run a solver on it:**
   ```bash
   rtb see cases/h1-go.yaml --robot ./my_robot -o robot.png
   rtb run cases/h1-go.yaml --robot ./my_robot --solver <image> --out runs/first
   ```
