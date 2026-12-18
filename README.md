<div align="center">

# RoboTaskBench

**A real-time robotics benchmark where the world keeps moving while your AI thinks.**

13 robot models · 12 worlds · 36 missions · 72 trials

[Real2Sim](#real2sim) · [Parallel runs](#parallel-runs) · [Build your own](#build-your-own-trial) · [Task chains](#multi-task-chains) · [Rivals & teams](#head-to-head-and-team-trials) · [Run a trial](#core-workflows)

</div>

## Real2Sim

**The real setup.** Five camera angles show where the B601 DM arm is mounted and how the knife crosses the spoon. We used them to estimate the layout in RTB.

<p align="center">
<a href="docs/media/dinner/table.jpg"><img src="docs/media/dinner/table.jpg" width="18.5%" alt="Across the table, the B601 faces three crossed utensils on a blue mat."></a>
<a href="docs/media/dinner/overhead.jpg"><img src="docs/media/dinner/overhead.jpg" width="18.5%" alt="Overhead view of the fork, spoon and knife under the gripper."></a>
<a href="docs/media/dinner/side.jpg"><img src="docs/media/dinner/side.jpg" width="18.5%" alt="Side view of the wrist camera, gripper and tabletop."></a>
<a href="docs/media/dinner/clamp.jpg"><img src="docs/media/dinner/clamp.jpg" width="18.5%" alt="A blue clamp fixes the arm to the edge of the table."></a>
<a href="docs/media/dinner/reach.jpg"><img src="docs/media/dinner/reach.jpg" width="18.5%" alt="View from behind the arm showing its reach across the mat."></a>
</p>

**The RTB trial.** Watch the simulated arm move the knife twice. First it frees the spoon. Then it comes back to put the knife beside it.

<a href="docs/media/dinner.mp4"><img src="docs/media/dinner.webp" width="100%" alt="A B601 arm separates a fork, spoon and knife. The replay and recorded wrist camera run side by side as each utensil settles into place."></a>

[**Watch the replay** · 18 s · MP4](docs/media/dinner.mp4) · Wrist camera on the right · Scripted controller with simulator state · 3× playback

**Try it with your coding agent.** RTB ships with [seven skills](skills) that guide the agent through building scenes, checking goals and diagnosing failures. Open the repo and try the [tabletop skill](skills/rtb-task-from-photo/SKILL.md) with [these photos](docs/media/dinner) or your own.

> Use `rtb-task-from-photo` with the photos in `docs/media/dinner/`. Recreate the B601 DM arm and crossed utensils. Show me the layout and scale estimates first. Have the arm put the fork on the left, the knife on the right and the spoon outside the knife. Require all three to stay still for 1.5 seconds. Record the replay and wrist view side by side.

<details>
<summary><b>What if the robot isn’t in the photo?</b> Try a second table setting from a single image.</summary>

<a href="docs/media/place-setting.mp4"><img src="docs/media/place-setting.webp" width="100%" alt="Left, a photograph of a place setting. Right, a simulated B601 arm rearranges the fork, spoon and knife around a saucer."></a>

**Set the table.** We used a 19.4 cm fork for scale. Watch the arm lift the spoon from above the saucer and lay it beside the knife. [13 s · MP4](docs/media/place-setting.mp4) · [Edit the layout](docs/examples/setting.yaml) · [Run it](docs/workflows.md#build-a-dinner-trial)

<sub>Photo by <a href="https://commons.wikimedia.org/wiki/File:BLW_Place_setting.jpg">Maria Vorontsova</a>. Scripted controller with simulator state. <a href="NOTICE">Credits and licence</a></sub>

</details>

## Parallel runs

**82 minutes of simulated driving in 6.22 seconds.** We tried 192 driving speeds on the same two-stage course. The robot had to reach a checkpoint, then cross the finish. With 16 CPU workers the batch finished **10.2× faster** than with one. All 192 motion traces, scores and outcomes matched.

![Elapsed time for the same 192 trials with one, four, eight and sixteen CPU workers](docs/media/sweep.svg)

Median of three runs on one 20-core NVIDIA DGX Spark. This controller test runs without cameras, Docker or model inference. Use it to try changes quickly before a real-time evaluation. [Reproduce the timing](docs/workflows.md#measure-parallel-speed)

**Three kitchens, one copy of the scene on the GPU.** In a separate 30-second test, three ALOHA robots each kept up with three color cameras and one depth view at 10 Hz. A fourth kitchen pushed the cameras below target. [See the camera test](docs/workflows.md#shared-camera-test)

## Build your own trial

**How narrow can the aisle get?** We used a museum lobby photo to build a route for a TurtleBot3. It has 65 seconds to reach the glass door and another 65 to get back to the entrance.

<a href="docs/media/museum.mp4"><img src="docs/media/museum.webp" width="100%" alt="Left, a photo of a museum lobby. Right, the reconstructed ramp, doorway and queue, followed by a TurtleBot3 driving down the aisle and back."></a>

[**Watch the round trip** · 14 s · MP4](docs/media/museum.mp4) · [Run it](docs/workflows.md#drive-through-the-museum) · [Edit the room](docs/examples/lobby/world.yaml) · [Edit the goals](docs/examples/lobby/case.yaml)

Try moving the queue barriers closer to the ramp. Keep the controller and time limits fixed, then see where it gets stuck. The [rtb-create-from-media](skills/rtb-create-from-media/SKILL.md) skill can guide your coding agent through building a new scene from a photo, video or description.

[Import your own robot](docs/workflows.md#create-a-task-or-import-a-robot), change its sensors or [pack the trial](#create-and-share-a-trial) into one file for someone else to run.

<sub>Photo by <a href="https://commons.wikimedia.org/wiki/File:Museum_Lobby_and_Entrance_Hallway_Interior_View.jpg">PAULIX04</a>. Scripted controller with simulator state. <a href="NOTICE">Credits and licence</a></sub>

<details>
<summary><b>Explore the 12 worlds in the standard suite</b></summary>

![Simulation views of homes, streets, a warehouse, a kitchen, a workshop, a hospital, a construction site, a dining table, a parking lot and a forest trail](docs/media/worlds-gallery.png)

The [standard suite](suites/standard/standard.yaml) runs each mission with two seeds. Four missions use two agents each, giving 80 agent starts across 72 trials. You can also [mix and match robots, worlds and tasks](docs/authoring.md).

</details>

## Multi-task chains

**The landing instructions arrive mid-flight.** First the DEXI 3 must fly through a 1.1 m doorway with its camera off. When it clears the doorway and stabilizes, RTB reveals where to land.

<a href="docs/media/doorway.mp4"><img src="docs/media/doorway.webp" width="100%" alt="A simulated DEXI 3 flies through a doorway. Its second instruction arrives in flight, and it lands on the orange mat beside the dining table."></a>

[**Watch the flight** · 11 s · MP4](docs/media/doorway.mp4) · [Mission 26](suites/standard/cases/task-26-house-dexi-flow-dock.yaml) · Real-time trial at 3× playback

RTB reveals one task at a time. The agent keeps its memory and the world keeps moving. Leave the drone drifting at the end of one step and you’ll start the next one trying to recover.

- **Four steps, one shift.** [Visit two patient rooms, stop at the pharmacy and park at the nurses’ station](suites/standard/cases/task-16-hospital-rush-rounds.yaml) while staff move through the halls.

## Head-to-head and team trials

**First balloon hit wins.** Two Crazyflies climb, dodge and trade shots over the same street. The first five shots miss. Watch the drone on the left duck under a shot, climb back up and hit the orange balloon on the right.

<a href="docs/media/balloon-tag.mp4"><img src="docs/media/balloon-tag.webp" width="100%" alt="Two simulated Crazyflies trade shots above a street. The last yellow trail reaches the orange marker on the right."></a>

[**Watch balloon tag** · 12 s · MP4](docs/media/balloon-tag.mp4) · [Run the scripted duel](docs/workflows.md#play-balloon-tag) · [Browse competitive matches](cases/versus.yaml)

RTB’s spectator camera recorded this custom match at 50 frames per second. Each drone follows its own script. The simulator decides which shots connect. Playback is slowed to 0.6×.

**Now put the agents on the same team.** In [the home retrieval mission](suites/standard/cases/task-33-team-dexi-home-retrieve.yaml), a drone finds a red cup and radios its location to a mobile arm. The arm must deliver it to the kitchen while the drone flies home. Each agent has its own sensors and controls. Their radios reach 14 metres, and walls block the signal. [Try all four team missions](suites/standard/standard-teams.yaml)

## Can your agent keep up?

A [fleeing car](suites/standard/cases/task-28-city-evasive-pursuit.yaml) can travel **18.6 metres** in the three seconds your model spends deciding what to do. A grasp can slip. A walker can fall. RTB measures the whole loop, from reading the sensors to reasoning, sending a command and recovering from a mistake.

In a real-time run, your agent gets the current assignment and the robot’s actual interfaces, including ROS 2 on a TurtleBot3 and MAVLink on a DEXI 3. The referee keeps the world state, future instructions and grading checks private.

![Seven sensor configurations, from laser-only navigation and noisy grayscale to wrist depth and GPS that drops out under trees](docs/media/sensor-ladder-real.png)

**How close is the motion to real hardware?** We replayed commands from [20 real SO-101 arm recordings](validate/extract/so101/README.md). Across five joints, the median error per episode was **1.06°** (root mean square). [What we measured](docs/physical-validation.md#independent-checks-and-missing-data)

<details>
<summary><b>How does RTB fit alongside other benchmarks?</b></summary>

| What you want to measure | Where to start |
| --- | --- |
| Whether knowledge transfers across manipulation tasks | [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) |
| How well a policy follows a long sequence of language instructions | [CALVIN](https://github.com/mees/calvin) |
| Coverage across 1,000 household activities | [BEHAVIOR-1K](https://behavior.stanford.edu/) |
| Policy performance across GPU-parallel simulations | [ManiSkill](https://github.com/mani-skill/ManiSkill) |
| Whether a complete agent keeps up with a moving world over robot interfaces, including time spent on inference, tools and communication | [RoboTaskBench real-time trials](docs/qualification.md) |

RTB also supports fast controller sweeps, Gymnasium, vision-language-action policies and world-model experiments. Keep those results separate from real-time runs. [Choose a workflow](docs/authoring.md)

</details>

## What counts as progress?

<table>
<tr>
<td width="50%"><a href="docs/media/drawer.mp4"><img src="docs/media/drawer.webp" width="100%" alt="A yellow SO-101 arm reaches across the kitchen counter. The brown drawer stays shut."></a></td>
<td width="50%"><a href="docs/media/bakery.mp4"><img src="docs/media/bakery.webp" width="100%" alt="Two LeKiwi robots drive apart. The one on the right approaches the bakery door."></a></td>
</tr>
<tr>
<td valign="top"><b>The drawer stays shut.</b> The SO-101 reaches across the counter and earns zero. It has to pull the drawer open at least 8 cm.<br><br><a href="docs/media/drawer.mp4">Kitchen attempt · 9 s · 4×</a> · <a href="suites/standard/cases/task-02-kitchen-drawer-rack.yaml">Grading rules</a></td>
<td valign="top"><b>The lead robot scores.</b> The LeKiwi on the right reaches the bakery. Its scripted teammate can’t earn points for it.<br><br><a href="docs/media/bakery.mp4">Street trial · 7 s · 1×</a> · <a href="docs/authoring.md#one-solver-per-robot">Team setup</a></td>
</tr>
</table>

An incomplete assignment can earn up to **90 points** for progress. A verified finish earns **95** plus up to **5** for time saved. Miss a step and you can still earn credit on the next one. A safety disqualification zeros the chain. A broken testbed leaves the result unjudged. [How scoring works](docs/architecture.md#scoring)

<details>
<summary><b>See how the three attempts at the cutlery pile scored</b></summary>

All three utensils must be aligned, released and still for 1.5 seconds. These step-locked runs check the grader. They stay out of real-time rankings.

| What the arm did | Score out of 100 | Verdict |
| --- | ---: | --- |
| Stayed still | 0 | Failed |
| Swapped the fork and spoon | 70 | Failed |
| Set all three correctly in 49.5 of 65 seconds | 96.19 | Passed |

[Create a practice trial](#create-and-share-a-trial) or [inspect the standard cutlery mission](suites/standard/cases/task-03-desk-cutlery-setting.yaml).

</details>

<details>
<summary><b>Reproduce the SO-101 motion comparison</b></summary>

Starting from the first measured pose, the simulated arm received the recorded commands at 30 Hz with no further pose corrections.

This checks how the arm moves. Grasping under load and contact forces need separate tests. See the [measurements and limitations](docs/physical-validation.md#independent-checks-and-missing-data). With the SO-101 model cached, reproduce the comparison with `uv run rtb dev validate --kit so101`.

</details>

## Core workflows

### Replay a city chase

<a href="docs/media/pursuit.mp4"><img src="docs/media/pursuit.webp" width="100%" alt="The drone pursues the red sedan through traffic. The replay shows an overhead view next to the recorded front camera and grading checks."></a>

[**Watch the chase** · 12 s · MP4](docs/media/pursuit.mp4) · Step-locked demo at 3× playback

With [uv](https://docs.astral.sh/uv/getting-started/installation/) and Python 3.12, run the built-in controller and open `runs/pursuit.html` in your browser. This demo uses simulation time. It runs without Docker, Blender or a model account.

```bash
git clone https://github.com/DanMcInerney/robotaskbench.git
cd robotaskbench
uv run rtb run suites/standard/cases/task-28-city-evasive-pursuit.yaml \
  --clock step_locked --record-cameras front,third_person --out runs/pursuit
uv run rtb studio runs/pursuit --html runs/pursuit.html
```

With an empty cache, the drone sees a simplified city. For the textured streets and skyline in the clip, [run setup](#install-full-container-stack) before recording the chase.

The [reference controller](suites/standard/cases/pursuit.py) knows the car’s position. Use it to check the setup. To measure your own agent, [run it in real time](#install-full-container-stack).

<details>
<summary><b>Export the replay, inspect a failure or try a different controller</b></summary>

```bash
uv run rtb video runs/pursuit --speed 3 --distance 24 --elevation -60 --fps 15 -o runs/pursuit.mp4
uv run rtb autopsy runs/pursuit --filmstrip runs/filmstrip.png
uv run rtb fork runs/pursuit@5.0 --solver auto --out runs/second
uv run rtb studio runs/pursuit --compare runs/second --html runs/compare.html
```

</details>

<details>
<summary><b>Inspect the suite or update an older checkout</b></summary>

```bash
uv run rtb suite info standard
uv run rtb check standard --require-runnable --json
uv run rtb suite prefetch standard
uv run rtb suite audit standard-mini
```

The static check lists every trial, robot, seed and deadline. The audit compiles scenes, checks camera output and tests inaction. [Qualification](docs/qualification.md) exercises the real-time stack with offline clients.

If you have an earlier checkout, use `standard` in place of `rtb-v1` and look up the new case paths with `uv run rtb suite info standard --json`. Run setup again for container trials. Assignment budgets and scoring changed. Compare runs with matching suite, case, clock, budget and scoring rules.

</details>

### Create and share a trial

Start with a sentence or [bring your own robot and scene](docs/workflows.md#create-a-task-or-import-a-robot). These commands generate a practice layout, check it, preview four camera angles and pack the trial into one shareable file. For the photo examples, use the [Real2Sim guide](docs/workflows.md#real2sim-from-photos).

```bash
uv run rtb create "Use a B601 DM arm to set the placemat with silverware for dinner" -o runs/dinner
uv run rtb check runs/dinner/bench.yaml --require-runnable
uv run rtb see runs/dinner/case.yaml --view sheet -o runs/dinner.png
uv run rtb export runs/dinner/bench.yaml -o runs/dinner.rtb
```

### Install full container stack

For a real-time evaluation, use Linux on x86-64 or ARM64, Docker Engine 26+ with buildx, cgroup v2 and a GPU. [Check the requirements and ARM64 setup](docs/workflows.md#host-requirements) before downloading images.

```bash
uv run rtb setup
uv run rtb doctor --timing
docker build -t my-solver rtb/examples/turtlebot3
uv run rtb run rtb/examples/turtlebot3/bench.yaml --solver my-solver
```

Adapt the [TurtleBot3 solver](rtb/examples/turtlebot3/solve.py) or [run a coding agent](docs/workflows.md#run-an-agent). Distribute trials across machines to test agents in parallel while each world keeps its own real-time clock.

## Settings

<details>
<summary><b>Change assignment deadlines and model budgets</b></summary>

**Trial time limits.** Run `uv run rtb check standard` to see each trial's maximum episode time and the
seconds available for each assignment. Add `--json` for `limit_s` and `task_limits_s`. The standard suite
allows at least 180 seconds per assignment. The cutlery mission gets
3 × 200 seconds plus two 3-second judging windows, or 606 seconds. Setup and final judging take additional time.

To try a custom budget, preview it and run with the same option.

```bash
uv run rtb check standard --time-scale 1.5
uv run rtb run standard --solver house --time-scale 1.5
```

On `run`, `check`, `up`, `tournament` and `sweep`, choose one positive, finite value.

- `--time-scale 1.5` multiplies each assignment's budget for the selected robot. Use `0.5` to halve it.
- `--limit-s 120` gives every assignment exactly 120 seconds.

Both overrides can go below the standard minimum. A team or match shares one clock. Each assignment in
a chain starts a fresh clock and unused time expires. The speed bonus uses the actual budget for that
assignment or shared clock. Judging windows and simulation speed stay the same. In real time, the clock
keeps running while the solver thinks.

In a bench file, use `conditions: {time_scale: 1.5}` or `conditions: {limit_s: 120}`. The command-line option
or the Python argument `time_scale=1.5` or `limit_s=120` to `rtb.run`, `rtb.check` or `rtb.up` takes precedence.
Repeat the same option with `--resume`. Compare scores only across runs with the same budgets.

Both `--solver codex` and `--solver claude-code` accept `MODEL` and `EFFORT` from the shell.
For example, prefix a run with `MODEL=haiku EFFORT=xhigh`. The provider determines which efforts a model supports.
With no `EFFORT`, Codex requests `xhigh` and Claude Code uses its own default. Claude Code also accepts
`MAX_USD` for its session budget (default `1`).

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

## More

[Authoring and training](docs/authoring.md) · [Worked examples](docs/workflows.md) · [Physics validation](docs/physical-validation.md) · [Qualify your host](docs/qualification.md) · [How trials work](docs/architecture.md) · [Using a coding agent](AGENTS.md)

RTB code is [MIT licensed](LICENSE). [Third-party notices](NOTICE) cover robot models, firmware and other dependencies.
