<div align="center">

# RoboTaskBench

### The real-time robotics benchmark where the world never pauses while your AI thinks.

*Real robot software (ROS 2 · MAVLink · PX4 · LeRobot) · Live physics clock · Private anti-cheat grading · Laptop to cluster*

**13 real robots** · **16 realistic 3D worlds** · **40 multi-step missions** · **80 trials (88 agents)** · **7 sensor tiers**

[Real2Sim](#1-real2sim-phone-photos-to-a-graded-benchmark-trial) · [Parallel Speed](#2-blazing-parallel-speed-from-a-gaming-laptop-to-one-gpu) · [Custom Trials, Chains & Teams](#3-beyond-static-datasets-custom-scenes-chains-duels-and-teams) · [Why Real-Time Matters](#4-why-real-robots-need-a-live-clock) · [Robots & Worlds](#whats-in-the-standard-suite) · [Quickstart](#quickstart)

</div>

---

> **Why RoboTaskBench?**
> Most robotics simulations **freeze time** while your AI thinks and talk to the world through fake Python shortcuts—so a model that scores 99% in sim fails immediately on physical hardware.
>
> **RoboTaskBench runs on a live wall clock over the robot's actual network protocols** (ROS 2, MAVLink/PX4, LeRobot) inside isolated containers. Cars keep speeding away, people keep walking down hallways, grasps slip, and time spent thinking costs real seconds—while you can turn **your own real-world setup** into a reproducible benchmark trial in minutes.

<table>
<tr>
<td width="25%" align="center" valign="top"><b>📸 Real2Sim from Photos</b><br/><sub>Turn 5 phone photos of your real robot &amp; table into a graded MuJoCo trial.</sub></td>
<td width="25%" align="center" valign="top"><b>⚡ Runs Fast on a Gaming Laptop</b><br/><sub>82 min of driving in 8.4 s on 8 CPU cores; 6–8 live GPU trials on a 12 GB laptop GPU.</sub></td>
<td width="25%" align="center" valign="top"><b>🔗 Chains, Duels &amp; Teams</b><br/><sub>Mid-flight task chains, drone dogfights, and radio-linked multi-robot teams.</sub></td>
<td width="25%" align="center" valign="top"><b>🎯 1.06° Real-Arm Fidelity</b><br/><sub>Validated against 20 real SO-101 arm recordings; zero shortcuts, partial credit.</sub></td>
</tr>
</table>

---

## 1. Real2Sim: Phone Photos to a Graded Benchmark Trial

**Test your AI on *your* real table before it breaks real hardware.**
Start with five phone photos showing how your physical robot arm is mounted and where objects sit. RTB reconstructs the physical layout, camera view, and grading rules into a runnable MuJoCo trial—complete with side-by-side 3D replay and onboard wrist camera.

**Step 1 — The real setup** *(5 phone photos of a physical B601 DM arm and crossed cutlery on a mat)*:

<p align="center">
<a href="docs/media/dinner/table.jpg"><img src="docs/media/dinner/table.jpg" width="18.5%" alt="Across the table, the B601 faces three crossed utensils on a blue mat."></a>
<a href="docs/media/dinner/overhead.jpg"><img src="docs/media/dinner/overhead.jpg" width="18.5%" alt="Overhead view of the fork, spoon and knife under the gripper."></a>
<a href="docs/media/dinner/side.jpg"><img src="docs/media/dinner/side.jpg" width="18.5%" alt="Side view of the wrist camera, gripper and tabletop."></a>
<a href="docs/media/dinner/clamp.jpg"><img src="docs/media/dinner/clamp.jpg" width="18.5%" alt="A blue clamp fixes the arm to the edge of the table."></a>
<a href="docs/media/dinner/reach.jpg"><img src="docs/media/dinner/reach.jpg" width="18.5%" alt="View from behind the arm showing its reach across the mat."></a>
</p>

**Step 2 — The runnable RTB trial** *(watch the simulated arm move the knife twice—first to free the trapped spoon, then back into place beside it)*:

<a href="docs/media/dinner.mp4"><img src="docs/media/dinner.webp" width="100%" alt="A B601 arm separates a fork, spoon and knife. The replay and recorded wrist camera run side by side as each utensil settles into place."></a>

[**Watch the full replay** · 18 s · MP4](docs/media/dinner.mp4) · Live 3D view (left) + simulated wrist camera (right) · Scripted controller with simulator state · 3× playback

**Step 3 — Recreate your own desk with a coding agent.**
RTB ships with [seven agent skills](skills) that guide Claude Code or Codex through measuring photos, checking scale, verifying physics, and diagnosing failed grasps. Open this repo and run the [tabletop photo skill](skills/rtb-task-from-photo/SKILL.md) on [these photos](docs/media/dinner) or your own:

> Use `rtb-task-from-photo` with the photos in `docs/media/dinner/`. Recreate the B601 DM arm and crossed utensils. Show me the layout and scale estimates first. Have the arm put the fork on the left, the knife on the right and the spoon outside the knife. Require all three to stay still for 1.5 seconds. Record the replay and wrist view side by side.

<details>
<summary><b>No robot in the photo?</b> Build a table-setting trial from a single image.</summary>

<br/>
<a href="docs/media/place-setting.mp4"><img src="docs/media/place-setting.webp" width="100%" alt="Left, a photograph of a place setting. Right, a simulated B601 arm rearranges the fork, spoon and knife around a saucer."></a>

We calibrated scale from a 19.4 cm fork and dropped a B601 arm onto the table. Watch it lift the spoon from above the saucer and align all three utensils. [**13 s · MP4**](docs/media/place-setting.mp4) · [Edit the layout](docs/examples/setting.yaml) · [Run it](docs/workflows.md#build-a-dinner-trial)

<sub>Photo by <a href="https://commons.wikimedia.org/wiki/File:BLW_Place_setting.jpg">Maria Vorontsova</a>. Scripted controller with simulator state. <a href="NOTICE">Credits and licence</a></sub>

</details>

---

## 2. Blazing Parallel Speed: From a Gaming Laptop to One GPU

Running robotics evals shouldn't require a rented GPU cluster—or an overnight wait. RTB scales automatically to whatever hardware you own, from a good gaming laptop to a multi-machine fleet:

- **Real-time GPU-camera trials on a gaming laptop or single workstation:** Traditional 3D simulators reload the entire world for every container and run out of VRAM after 2–3 trials. RTB shares world assets through a world-sharded **Google Filament PBR** renderer (`RTB_RENDERER=filament`, `RTB_RENDER_WORKERS=auto`) paired with an adaptive host keeper:
  - **Lightweight enough for a good GPU laptop:** Measured live telemetry shows **~1.1 GB RAM per trial** (`0.83 GB` world + `0.25 GB` agent) and only **14% GPU / 18 W** across 5–8 simultaneous camera-enabled trials—letting an 8–16 core, 12 GB GPU, 32 GB RAM gaming laptop run **6–8 live trials in parallel** and cut a 7.2-hour 72-trial live run down to **~1.2 hours** (estimated).
  - **Measured live on one desktop workstation:** On a single DGX Spark, RTB ran up to **21 simultaneous containerized trials** and finished a **72-trial (80-agent) live benchmark run in 53 minutes** (`8.1×` faster than sequential, `17%` mean GPU util, `RTF = 1.000`)—and scales linearly across machines with `--on`. [Camera probe & qualification](docs/workflows.md#shared-camera-test)

![Real-time 72-trial benchmark scaling from sequential (7.2 hrs) to a gaming/GPU laptop (~1.2 hrs estimated) and one DGX Spark (53 min measured live) with per-trial RAM and GPU power telemetry](docs/media/gpu-scaling.svg)

- **Zero-Docker CPU sweeps on any laptop:** **82 minutes of simulated driving in 8.42 seconds on 8 cores** (`6.22 s` on 16 cores, **10.2×** speedup). Sweeping 192 controller speeds across a two-stage course produced **100% bit-identical motion traces, scores, and outcomes** across every worker count. Run `rtb sweep --tune` on any laptop to automatically find your highest verified concurrency.

![Elapsed time for the same 192 trials with one, four, eight and sixteen CPU workers](docs/media/sweep.svg)

<sub>Median of three runs on one 20-core NVIDIA DGX Spark (headless controller sweep without cameras, Docker, or model inference; 4–8 worker rows mirror typical laptop CPU core counts). [Reproduce the timing](docs/workflows.md#measure-parallel-speed)</sub>

---

## 3. Beyond Static Datasets: Custom Scenes, Chains, Duels and Teams

Most robotics benchmarks lock you into fixed single-step tabletop tasks. RTB is an **open testbed** built around real robots and worlds—mix any robot, environment, sensor rig, or multi-agent rule without touching simulator code.

### A. Turn Any Space into a Stress Test

**How narrow can an aisle get before your navigation stack fails?**
We turned one photo of a museum lobby into a two-leg round trip for a TurtleBot3 (65 s to reach the glass door, 65 s to return). Slide the queue barriers 10 cm closer, keep the controller and clock fixed, and watch exactly where it breaks—or pack the whole trial into a single `.rtb` file to share with your team.

<a href="docs/media/museum.mp4"><img src="docs/media/museum.webp" width="100%" alt="Left, a photo of a museum lobby. Right, the reconstructed ramp, doorway and queue, followed by a TurtleBot3 driving down the aisle and back."></a>

[**Watch the round trip** · 14 s · MP4](docs/media/museum.mp4) · [Run it](docs/workflows.md#drive-through-the-museum) · [Edit the room](docs/examples/lobby/world.yaml) · [Edit the goals](docs/examples/lobby/case.yaml) · [Skill: build from any photo/video](skills/rtb-create-from-media/SKILL.md)

<sub>Photo by <a href="https://commons.wikimedia.org/wiki/File:Museum_Lobby_and_Entrance_Hallway_Interior_View.jpg">PAULIX04</a>. Scripted controller with simulator state. <a href="NOTICE">Credits and licence</a></sub>

### B. Multi-Task Chains (Memory + Error Recovery Under a Live Clock)

**Instructions arrive mid-flight—and the world never resets between steps.**
First, a native PX4 `DEXI 3` drone must fly blind (camera off, optical flow + rangefinder only) through a 1.1 m doorway. Only once it clears the doorway and stabilizes does RTB reveal where to land. Leave the drone drifting at the end of step 1 and you spend step 2 fighting your own momentum.

<a href="docs/media/doorway.mp4"><img src="docs/media/doorway.webp" width="100%" alt="A simulated DEXI 3 flies through a doorway. Its second instruction arrives in flight, and it lands on the orange mat beside the dining table."></a>

[**Watch the flight** · 11 s · MP4](docs/media/doorway.mp4) · [Mission 26](suites/standard/cases/task-26-house-dexi-flow-dock.yaml) · Real-time trial at 3× playback · [Also see 4-step hospital rounds (Mission 16)](suites/standard/cases/task-16-hospital-rush-rounds.yaml)

### C. Head-to-Head Duels & Radio-Linked Robot Teams

**Two live AIs sharing one physical world—adversarial or cooperative.**
- **Head-to-head physics duels:** Two drones climb, dodge, and trade shots over the same street while the simulator arbitrates every trajectory and hit in real time (first balloon hit wins).
- **Cooperative multi-robot teams:** In [Mission 33](suites/standard/cases/task-33-team-dexi-home-retrieve.yaml), two independent AI agents run in separate containers—a PX4 scout drone locates a red cup on its camera and radios coordinates to a LeKiwi mobile arm over a **14 m line-of-sight radio blocked by walls**, while the arm retrieves the cup and the drone returns to base.

<a href="docs/media/balloon-tag.mp4"><img src="docs/media/balloon-tag.webp" width="100%" alt="Two simulated Crazyflies trade shots above a street. The last yellow trail reaches the orange marker on the right."></a>

[**Watch balloon tag** · 12 s · MP4 · 0.6× playback](docs/media/balloon-tag.mp4) · [Run the duel](docs/workflows.md#play-balloon-tag) · [Browse versus matches](cases/versus.yaml) · [Try all 4 team missions](suites/standard/standard-teams.yaml)

---

## 4. Why Real Robots Need a Live Clock

A [fleeing car in Mission 28](suites/standard/cases/task-28-city-evasive-pursuit.yaml) travels **18.6 metres** during a 3-second LLM pause. Real robotics is a closed loop: **sense → reason → act → recover**, all while physics keeps moving.

<a href="docs/media/pursuit.mp4"><img src="docs/media/pursuit.webp" width="100%" alt="The drone pursues the red sedan through traffic. The replay shows an overhead view next to the recorded front camera and grading checks."></a>

[**Watch the city pursuit** · 12 s · MP4 · 3× playback](docs/media/pursuit.mp4) · Overhead replay (left) + onboard camera & live grading checks (right)

### Honest Grading — Inaction Earns Zero, Earned Progress Counts

<table>
<tr>
<td width="50%"><a href="docs/media/drawer.mp4"><img src="docs/media/drawer.webp" width="100%" alt="A yellow SO-101 arm reaches across the kitchen counter. The brown drawer stays shut."></a></td>
<td width="50%"><a href="docs/media/bakery.mp4"><img src="docs/media/bakery.webp" width="100%" alt="Two LeKiwi robots drive apart. The one on the right approaches the bakery door."></a></td>
</tr>
<tr>
<td valign="top"><b>Reaching isn't opening (0 pts).</b> The SO-101 extends across the counter, but earns zero until the drawer opens at least 8 cm.<br/><a href="docs/media/drawer.mp4">Kitchen attempt · 9 s</a> · <a href="suites/standard/cases/task-02-kitchen-drawer-rack.yaml">Grading rules</a></td>
<td valign="top"><b>Only your robot's work counts.</b> The lead LeKiwi earns credit for reaching the bakery; a scripted teammate cannot carry the score.<br/><a href="docs/media/bakery.mp4">Street trial · 7 s</a> · <a href="docs/authoring.md#one-solver-per-robot">Team rules</a></td>
</tr>
</table>

- **Score out of 100:** `0` for doing nothing · up to **`90`** for verifiable partial milestones · **`95` + up to `5` speed bonus** for a verified finish · **`0` for the whole chain** on a safety disqualification (while keeping diagnostic evidence) · **unjudged (void)** if the host falls behind real time. [Scoring spec](docs/architecture.md#scoring)
- **Validated against physical hardware:** Replaying recorded open-loop commands from [20 real SO-101 arm episodes](validate/extract/so101/README.md) at 30 Hz produced a median joint error of **1.06° RMS** across all five joints. [Validation data & limits](docs/physical-validation.md#independent-checks-and-missing-data)
- **One task file, every workflow:** RTB also supports fast step-locked controller sweeps, Gymnasium (`RTBEnv`), VLA policy servers, and counterfactual world-model stress tests—always kept strictly separate from real-time rankings. [Choose a workflow](docs/authoring.md)

---

## What's in the Standard Suite

The `standard` benchmark spans **40 missions** across **13 real robots**, **16 realistic 3D worlds**, and **7 real-world sensor tiers** (`2 seeds` per mission = **80 trials**; Missions 33–36 run 2 independent solver containers as a team = **88 agent runs**).

### 13 Real Robots (Native Control Protocols)

| Category | Robots (`standard` suite) | Native Control Interface | Missions |
| --- | --- | --- | ---: |
| **Tabletop & Bimanual Arms** | `so101` (3), `b601` (3), `aloha` (2), `franka_panda` (2) | LeRobot USB/ZMQ hosts, ROS 2 Jazzy | 10 |
| **Mobile Manipulators** | `lekiwi` (4), `stretch3` (2) | LeRobot ZMQ host, ROS 2 Jazzy | 6 |
| **Humanoid & Legged** | `unitree_g1` (3), `unitree_go2` (5), `microduck` (2) | ROS 2 Jazzy, Pollen Microduck host | 10 |
| **Wheeled Delivery** | `turtlebot3` (4), `delivery_rover` (5) | ROS 2 Jazzy (+ OpenCR firmware) | 9 |
| **Flying Drones** | `dexi3` (4), `scout_drone` (5) | Native PX4 v1.16.1 + MAVLink v2, ArduPilot MAVLink v2 | 9 |

<sub>Counts reflect robot appearances across all 40 missions (including the 4 two-robot team missions). Custom trials also support `pupper`, `crazyflie`, and importing any MuJoCo Menagerie or URDF/MJCF robot via `rtb robots import`.</sub>

### 16 Realistic 3D Worlds

![Simulation views of homes, streets, a warehouse, a kitchen, a workshop, a hospital, a construction site, a dining table, a parking lot and a forest trail](docs/media/worlds-gallery.png)

- **Manipulation & tabletop:** `dining_desk`, `kitchen_counter`, `workshop_bench`
- **Moving-target dynamic workcells:** `turntable_studio`, `conveyor_bench`, `overhead_monorail`, `maritime_deck`
- **Indoor navigation & service:** `house`, `office`, `hospital_ward`, `depot`
- **Outdoor & dynamic traffic:** `parking_lot`, `street`, `city`, `construction_yard`, `outdoor_trail`

### 7 Real-World Sensor Tiers (`S0`–`S6`)

Real robots rarely get clean studio RGB. Missions progress from blind 2D LiDAR (`S0`) and grainy monochrome cameras to 222° fisheye lenses, multi-camera RGB-D with grip force, and outdoor GPS that drops out under tree cover:

![Seven sensor configurations, from laser-only navigation and noisy grayscale to wrist depth and GPS that drops out under trees](docs/media/sensor-ladder-real.png)

<details>
<summary><b>Scoring details &amp; reproducing the 1.06° SO-101 hardware check</b></summary>

<br/>

**Cutlery grader sanity check (step-locked, out of real-time rankings):**

| What the arm did | Score / 100 | Verdict |
| --- | ---: | --- |
| Stayed still | 0 | Failed |
| Swapped the fork and spoon | 70 | Failed |
| Set all three correctly in 49.5 of 65 s | 96.19 | Passed |

**SO-101 hardware motion validation:** Starting from the first measured joint pose, the simulated arm received recorded open-loop commands from 20 real trajectories at 30 Hz with no pose corrections. Grasping under load and contact forces require separate checks ([measurements &amp; limitations](docs/physical-validation.md#independent-checks-and-missing-data)). Reproduce locally with `uv run rtb dev validate --kit so101`.

</details>

---

## Quickstart

### 1. Run Your First 3D Replay in 60 Seconds (No Docker, No Blender)

Requires [uv](https://docs.astral.sh/uv/getting-started/installation/) and Python 3.12:

```bash
git clone https://github.com/DanMcInerney/robotaskbench.git
cd robotaskbench

# Run the downtown drone pursuit demo and open an interactive 3D replay in your browser
uv run rtb run suites/standard/cases/task-28-city-evasive-pursuit.yaml \
  --clock step_locked --record-cameras front,third_person --out runs/pursuit
uv run rtb studio runs/pursuit --html runs/pursuit.html
```

<sub>Note: this step-locked demo uses a built-in reference controller to verify your local setup. For textured scenes and real-time evaluation of your own AI agent, install the full container stack below.</sub>

### 2. Create & Share a Custom Trial

```bash
uv run rtb create "Use a B601 DM arm to set the placemat with silverware for dinner" -o runs/dinner
uv run rtb check runs/dinner/bench.yaml --require-runnable
uv run rtb see runs/dinner/case.yaml --view sheet -o runs/dinner.png
uv run rtb export runs/dinner/bench.yaml -o runs/dinner.rtb
```

### 3. Run Real-Time Evaluations (Docker + GPU)

For real-time container-isolated trials with native robot software (Linux x86-64 or ARM64, Docker 26+ with buildx, cgroup v2, GPU — [host requirements](docs/workflows.md#host-requirements)):

```bash
uv run rtb setup
uv run rtb doctor --timing

# Evaluate a coding agent directly (Claude Code or Codex)
MODEL=haiku EFFORT=xhigh uv run rtb run standard-smoke --solver claude-code --login claude-code

# Or build and evaluate your own solver container
docker build -t my-solver rtb/examples/turtlebot3
uv run rtb run rtb/examples/turtlebot3/bench.yaml --solver my-solver
```

<details>
<summary><b>More workflows: rewind/fork debugging, suite audit &amp; multi-machine scaling</b></summary>

```bash
# Rewind a failed run to second 5, fork with a new solver, and compare side-by-side in 3D
uv run rtb autopsy runs/pursuit --filmstrip runs/filmstrip.png
uv run rtb fork runs/pursuit@5.0 --solver auto --out runs/second
uv run rtb studio runs/pursuit --compare runs/second --html runs/compare.html

# Inspect & audit the standard suite
uv run rtb suite info standard
uv run rtb check standard --require-runnable --json
uv run rtb suite prefetch standard
uv run rtb suite audit standard-mini

# Scale real-time runs across multiple Linux hosts over SSH
uv run rtb run standard --solver my-solver --on here --on node-2:rtb --on node-3:rtb
```

</details>

---

## Settings

<details>
<summary><b>Change assignment deadlines and model budgets</b></summary>

**Trial time limits.** Run `uv run rtb check standard` to see each trial's maximum episode time and the seconds available for each assignment. Add `--json` for `limit_s` and `task_limits_s`. The standard suite allows at least 180 seconds per assignment. The cutlery mission gets 3 × 200 seconds plus two 3-second judging windows, or 606 seconds. Setup and final judging take additional time.

```bash
uv run rtb check standard --time-scale 1.5
uv run rtb run standard --solver house --time-scale 1.5
```

On `run`, `check`, `up`, `tournament` and `sweep`, choose one positive, finite value:
- `--time-scale 1.5` multiplies each assignment's budget for the selected robot. Use `0.5` to halve it.
- `--limit-s 120` gives every assignment exactly 120 seconds.

Both `--solver codex` and `--solver claude-code` accept `MODEL` and `EFFORT` from the shell (for example `MODEL=haiku EFFORT=xhigh`). Claude Code also accepts `MAX_USD` for its session budget (default `1`).

</details>

<details>
<summary><b>Environment variables and defaults</b></summary>

| Variable | Default | What it does |
| --- | --- | --- |
| `RTB_HOSTS` | `~/.config/rtb/hosts`, if present | Machines `rtb run` and `rtb check --play` distribute across (`here`, or `NAME:CHECKOUT` separated by spaces/commas/lines). Set and empty: this machine alone. |
| `RTB_CAMERA_DEVICE` | `auto` | What draws robot cameras: `auto` (GPU if available, else CPU), `cpu`, `gpu`, or `gpu:<k>`. |
| `RTB_RENDERER` | `filament` | Camera backend for GPU MuJoCo cameras (both `Place` and layout worlds): `filament` (shared-VRAM Google Filament PBR, default when available) or `classic` (classic MuJoCo OpenGL fallback). |
| `RTB_RENDER_WORKERS` | `auto` | World-sharded GPU Filament worker limit inside `rtb-render` (`auto` spawns workers lazily whenever live free GPU/unified memory stays above `RTB_GPU_MIN_FREE_MB + 2000 MB`, reaps idle workers, and spills saturated hot worlds; set an integer `>= 1` for a hard cap or `1` for single-process mode). |
| `RTB_PLACE_SHARED_RENDER` | `1` | Route zero-Blender `Place` worlds through the shared-VRAM `rtb-render` daemon (`PlacePool`). Set `0` for per-container GPU passthrough. |
| `RTB_FILAMENT_API` | `vulkan` on Linux w/ ICD, else `opengl` | Graphics API used by Google Filament PBR (`vulkan` or `opengl`). |
| `RTB_FILAMENT_IMAGE` | unset | Optional explicit local image ID override for the shared GPU renderer (by default `rtb-render` runs the `render` image built by `rtb setup`, which layers the patched Filament Vulkan readback extension over `world`). |
| `RTB_FILAMENT_SW` | `0` | `1`: allow software GPU drivers (llvmpipe / SwiftShader) for Filament PBR instead of falling back to classic MuJoCo. |
| `RTB_CAMERA_THREADS` | `4` | Threads for CPU software camera rendering (Mesa llvmpipe). |
| `RTB_GPU_MIN_FREE_MB` | `4000` | Minimum free NVIDIA VRAM required to start a GPU camera renderer. |
| `RTB_GPU_MAX_C` | `85` | Maximum GPU temperature (°C) permitted to launch a GPU renderer. |
| `RTB_MOST_TRIALS` | none | Hard cap on concurrent trials on this machine. The keeper auto-tunes when unset. On Linux hosts with up to 20 available CPUs, automatic stack tests default to at most six concurrent trials. Manual tests retain the host settings. |
| `RTB_LEAVE_FREE` | `0` CPU, `0.05` mem | Fraction of host CPUs and memory reserved for other programs. |
| `RTB_NETWORKS` | `172.16.0.0/16` | Private subnet range for isolated per-trial Docker networks. |
| `RTB_REGISTRY`, `RTB_ARTIFACTS` | unset | Registry / artifact mirror for `rtb setup` (`RTB_BUILD=1` forces local builds). |
| `RTB_BLENDER` | unpacked Blender or `PATH` | Path to Blender binary for camera visual models. |
| `RTB_QEMU_I386` | `rtb setup` build | ARM64 user-mode QEMU binary for 32-bit x86 firmware emulation. |
| `RTB_HOME` | `~/.local/share/rtb` | Data & runs directory when installed via `uvx` / `uv tool install`. |
| `RTB_CACHE` | `~/.cache/rtb` | Shared machine cache for visual models and keeper resource measurements. |
| `RTB_SEAL_TAG` | none | Optional suffix on local image & keeper names for parallel worktrees. |
| `RTB_ROBOTS` | none | Extra directories holding external robot packages (`:` separated; `;` on Windows). |
| `RTB_QUALIFY_WORLDS` | 2 | Simultaneous RGB-D worlds to reach in the manual qualification test. Set this to the planned concurrency on the host. |
| `RTB_TEST_WORKERS` | auto from host CPUs/mem | Worker count for `rtb dev test` (`RTB_SWEEP=1` adds slow sweeps). |
| `RTB_DEBUG` | unset | `1`: print full tracebacks on refusals. |
| `RTB_JSON` | unset | `1`: emit structured JSON (`ok`, `code`, `error`, `choices`) on stderr refusals. |
| `RTB_SLOTS` | `1` | Reuse warm robot/world container slots during `rtb run` (`0` starts fresh containers per trial). |
| `RTB_MAX_CONCURRENCY` | auto | Optional hard ceiling on adaptive concurrent trials for an external-API solver bulkhead (auto-tuned via CUBIC congestion control). |
| `RTB_RETRY_UPSTREAM` | `auto` | Retry policy when a trial hits an unrecovered upstream HTTP 429/529/503 (`auto`, `pre_motion`, or `never`). |
| `RTB_MAX_COOLDOWN_S` | `300` | Maximum `Retry-After` seconds to wait before treating a quota wall as long-horizon and draining cleanly for `--resume`. |
| `RTB_WAIT_FOR_QUOTA` | `0` | `1`: sleep through long-horizon quota resets (`Retry-After > RTB_MAX_COOLDOWN_S`) instead of draining for `--resume`. |
| `RTB_ADAPTIVE_PRIORS` | `1` | `1`: persist 24 h warm concurrency priors (`w_max`) and cross-process throttle hints under `RTB_CACHE/adaptive/` (`0` disables). |
| `RTB_RECONNECT_S` | `0` | Seconds a remote `rtb join` worker waits to reconnect over a dropped control socket before stopping active trials. |
| `RTB_ALLOW_PARTIAL_FLEET` | `0` | `1`: skip unreachable remote `--on` hosts during image prep with a warning when at least one healthy host remains. |

A solver's box receives `ROBOT_HOST`, `RTB_TASKS`, `HTTPS_PROXY`, `HTTP_PROXY`, `NO_PROXY`, and any opt-in `--secret` variables.

</details>

---

## More

[Authoring and training](docs/authoring.md) · [Worked examples](docs/workflows.md) · [Physics validation](docs/physical-validation.md) · [Qualify your host](docs/qualification.md) · [How trials work](docs/architecture.md) · [Using a coding agent](AGENTS.md)

RTB code is [MIT licensed](LICENSE). [Third-party notices](NOTICE) cover robot models, firmware and other dependencies.
