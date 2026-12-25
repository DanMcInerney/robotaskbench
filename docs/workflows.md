# Running and building trials

Start with the [local replay](../README.md#run-it). For live trials, [check your host](#host-requirements) and [install the stack](../README.md#install-full-container-stack). To develop a new task, start with the [dinner example](#build-a-dinner-trial). Run these commands from a Git clone unless an example specifies a different directory. The source ZIP lacks the Git metadata RTB uses to identify the source tree for container images.

## Host requirements

Use an x86-64 or ARM64 Linux host. Check these requirements before running setup.

- Install GPU drivers and, for NVIDIA, the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html). Cameras can fall back to Mesa on the CPU. Verify that the host keeps up with the requested frame rate.
- Docker Engine 26+ with buildx on cgroup v2, [uv](https://docs.astral.sh/uv/getting-started/installation/), and git.
- Enable kernel CPU pressure reporting (`psi=1`). On x86-64, check FMA3 and 32-bit x86 execution (`ia32_emulation=1`). See [architecture](architecture.md).
- On headless Linux servers, Blender needs `libx11-6 libxext6 libxrender1 libxfixes3 libxi6 libxkbcommon0 libsm6 libgl1`.

| | CPUs (logical) | Memory | GPU VRAM free | Disk free |
| --- | ---: | ---: | ---: | ---: |
| **Minimum** | 10 | 32 GB | 4 GB | 80 GB |
| **Recommended** | 24 | 64 GB | 16 GB | 100 GB |

Local step-locked demos, `RTBEnv`, `rtb suite audit`, `rtb studio` and `rtb create` can run without Docker or Blender.

- `rtb setup` resumes interrupted work. It builds locally by default. To use your own mirrors, configure `RTB_REGISTRY` and `RTB_ARTIFACTS` and check the pins in [published.json](../rtb/install/published.json). Use `--build` for a local build, `--publish <folder>` to export or `--prune` to clean stale checkouts.
- Install the CLI with `uvx --from <clone or git URL> rtb ...` or `uv tool install`, unpacking into `RTB_HOME` (`~/.local/share/rtb`).
- **On ARM64 Linux**, Crazyflie and TurtleBot3 Burger firmware run under RTB’s custom QEMU (`docker/qemu.Dockerfile`). For Blender worlds, build headless Blender 5.2 once outside the checkout and set `RTB_BLENDER` before running `uv run rtb setup`.

```bash
git clone --depth 1 --branch v5.2.1 https://projects.blender.org/blender/blender.git && cd blender
git lfs pull && git clone --depth 1 --branch blender-v5.2-release https://projects.blender.org/blender/lib-linux_arm64.git lib/linux_arm64
CC=clang-18 CXX=clang++-18 cmake -S . -B ../build_headless -G Ninja -C build_files/cmake/config/blender_release.cmake \
  -C build_files/cmake/config/blender_headless.cmake -DWITH_CYCLES_CUDA_BINARIES=OFF -DWITH_CYCLES_DEVICE_OPTIX=OFF
ninja -C ../build_headless install
```

## Run an agent

The [TurtleBot3 example](../rtb/examples/turtlebot3) uses ROS 2. For a different agent, build its image against the solver base created by setup. The examples with `--login` use existing accounts and can spend model credits. Only pass credentials to agents you trust.

Before spending a solver budget, run `uv run rtb check standard --require-runnable --json`.
This static check exits 2 if any planned row is N/A or unsupported by the standard worker.
A plain `rtb check` still validates the definition. Neither checks live devices, credentials or host capacity.
Before a live run on each worker, use `uv run rtb dev test --manual -n 1 -k test_qualification`.
This exercises all eight team starts and checks overlapping RGB-D trials with deterministic clients.
See [physical validation](physical-validation.md) for what these checks establish.

```bash
uv run rtb run standard-smoke --solver codex --login codex
uv run rtb run standard-chains --solver claude-code --login claude-code
uv run rtb run standard-sensors --solver claude-code --login claude-code

# Use a solver image with support for every robot in the selected suite.
uv run rtb run standard --solver my-solver --on here --on node-2:rtb --junit report.xml
```

Use the same checkout and solver image on each worker. `node-2:rtb` means that SSH can reach the second machine as `node-2` and its checkout is in `~/rtb`.

The trial report uses each solver’s own usage estimate. Claude Code and Codex send final totals to
the runner on stderr during the existing exit grace period. The trial’s `result.json` includes those totals
even if the raw world record predates them. Claude Code counts turns and tokens across result events
and takes the latest dollar total per session. Missing estimates stay unknown. For a custom solver,
send `rtb-task usage` before closing the task.

For a diagnostic run, add `--stop-on-void`. The first infrastructure void stops new leases and cancels
in-flight trials across the fleet. Workers report a world void as soon as the world publishes its result,
even while solvers are still running. Scored failures and safety disqualifications do not stop the fleet.
Without the flag the usual retry policy applies.

## Play balloon tag

Run the [duel](examples/duel/play.py) from the repository root on a [configured host](#host-requirements). You can skip the first command if you already have the Crazyflie assets and firmware.

```bash
uv run rtb setup --robot crazyflie
uv run python -m docs.examples.duel.play --record runs/duel --video runs/duel.mp4
```

The two flight scripts send commands on separate schedules. Change the waypoints or shot times in either script and see which side wins. The [case](examples/duel/case.yaml) places the drones in the street. The Python example makes the balloons the only scoring targets. Loading the YAML alone uses the ordinary drone hit rule.

The program prints a shot log. In the [recording](media/balloon-tag.mp4), side `a` starts on the left and side `b` on the right. Five shots miss. The left drone fires at 7.251 seconds and hits the opposing marker at 7.278 seconds. The referee records the win on the next control tick, at 7.28 seconds.

The [spectator camera](examples/duel/film.py) records the running simulation. RTB draws the yellow trails and orange impact marks. The clip starts 0.8 seconds into the match, plays the 50 Hz camera feed at 30 fps and holds the deciding frame for one second. This custom match is outside the standard suite. Use fresh output paths for each recording, or omit both flags for the result alone.

For cooperation, run `uv run rtb check standard-teams --require-runnable --json` to inspect the two solo trials and four team missions. See [one solver per robot](authoring.md#one-solver-per-robot) to build a team.

## Create a task or import a robot

```bash
uv run rtb create "Sort the red mug on the wooden desk into the open bin under lab realism" -o my_task
uv run rtb check my_task/bench.yaml
uv run rtb see my_task/case.yaml -o preview.png --view sheet
uv run rtb prove my_task/case.yaml --soundness-only
uv run rtb tasks add my_task/case.yaml

uv run rtb robots import menagerie:universal_robots_ur5e --out my_ur5e --bridge ros2
uv run rtb robots doctor my_ur5e --max-rung 4

uv run rtb scene from-desk desk.png -o desk_world.yaml
uv run rtb objects list
```

## Real2Sim from photos

The [B601 demo](../README.md#real2sim-test-on-your-own-setup) used [five photos of one setup](media/dinner). We estimated the mat size at 32 × 42.5 cm, placed the arm and utensils by hand in the simulation, and used a script to set the table. The replay and wrist view show that simulated run.

To build a similar trial, open the checkout with your coding agent, attach the photos and use the [tabletop skill](../skills/rtb-task-from-photo/SKILL.md). For example:

> Use `rtb-task-from-photo` with the photos in `docs/media/dinner/`. Recreate the B601 DM arm and crossed utensils. Show me the layout and scale estimates first. Have the arm put the fork on the left, the knife on the right and the spoon outside the knife. Require all three to stay still for 1.5 seconds. Record the replay and wrist view side by side.

Check the proposed scale, mount and starting positions against the photos. The [media skill](../skills/rtb-create-from-media/SKILL.md) covers larger scenes such as the museum below.

The two runnable examples below each start from a single photo without a robot. They use reviewed layouts, simulation time and scripted controllers with simulator state.

### Build a dinner trial

We used a 19.4 cm fork for scale in [Maria Vorontsova’s photo](https://commons.wikimedia.org/wiki/File:BLW_Place_setting.jpg). The [editable layout](examples/setting.yaml) records the placemat size, saucer and starting position of each utensil. RTB adds the arm, builds the scene and writes a trial with a success check. The robot can be outside the photo.

```bash
uv run rtb scene from-desk docs/examples/setting.yaml --robot b601 -o runs/setting/world.yaml
uv run rtb check runs/setting/world_case_bench.yaml --require-runnable
uv run rtb scene audit runs/setting/world_case.yaml
uv run rtb see runs/setting/world_case.yaml --view sheet -o runs/setting/preview.png
uv run rtb run runs/setting/world_case.yaml --clock step_locked --out runs/setting/trial
uv run rtb export runs/setting/world_case_bench.yaml -o runs/setting.rtb
```

For your own scene, inspect the photo with `uv run rtb media inspect table.jpg --json`. Copy the layout and adjust the measurements. Distances are metres from the mat centre. Positive X points away from the diner toward the arm, positive Y to the diner’s left. Yaw is measured in degrees counterclockwise from X, from handle to tip. Check the positions and mounting point in the preview.

All three utensils must be aligned, released and still together for 1.5 seconds. Record the cameras and inspect the grasp from more than one angle.

```bash
uv run rtb prove runs/setting/world_case.yaml --seeds 0 --proven-by reference
uv run rtb run runs/setting/world_case.yaml --clock step_locked --record-cameras overhead,front --out runs/setting/cameras
uv run rtb video runs/setting/cameras --bundle runs/setting.rtb -o runs/setting.mp4
```

Keep the original bundle alongside the recording when moving it. Playback verifies the recorded inputs. For older recordings without asset hashes, an expanded-case match produces a warning.

For a practice layout without a photo, use [the one-sentence example](../README.md#create-and-share-a-trial). Direct photo import supports a narrower scene with colored objects and a blue sorting tray viewed from overhead. Review the estimated scale and positions. A missing tray leaves an incomplete draft. Supply `tray_rel_xy` and a measured `desk_size` in the returned layout before continuing.

### Drive through the museum

[PAULIX04’s photo](https://commons.wikimedia.org/wiki/File:Museum_Lobby_and_Entrance_Hallway_Interior_View.jpg) shows a ramp to the left, a central door and a queue to the right. We placed those landmarks by hand in an [8 × 10 m room](examples/lobby/world.yaml). The [two assignments](examples/lobby/case.yaml) check that the TurtleBot3 reaches the door and returns to the entrance. The robot stays in the aisle throughout.

```bash
uv run rtb check docs/examples/lobby/bench.yaml --require-runnable
uv run rtb scene audit docs/examples/lobby/case.yaml
uv run rtb see docs/examples/lobby/case.yaml --lookat 4.2,6,1 --azimuth 90 --elevation -8 --distance 5.4 -o runs/lobby.png
uv run rtb run docs/examples/lobby/case.yaml --clock step_locked --out runs/lobby
uv run rtb export docs/examples/lobby/bench.yaml -o runs/lobby.rtb
```

Change the queue or move the destination in the world file, then rerun the same controller. To share either trial, send its exported `.rtb` file. [Photo and video credits](../NOTICE)

## Parallel controller sweeps

Use simulation time for local controller iteration. Start with the same robot, world, solver
and seeds you intend to compare. These examples run a thousand consecutive seeds on a CPU
and then measure a smaller batch with the robot's configured camera rig.

```bash
uv run rtb sweep h1-go --robot turtlebot3 --count 1000 --tune
uv run rtb sweep h1-go --robot lekiwi --count 8 --camera --workers 4 --tune --json
```

Replace the task and robot with your case YAML to use an imported robot or a chain.
Choose either `--count N` (seeds 0 through N−1) or `--seeds 3,17,41`. The CLI
uses processes by default. Headless sweeps also accept `--backend thread`.
The Python function `run_fast_batch` accepts a factory for custom controllers.
Use a module-level factory for spawned workers and call from a guarded main function.

- **Measure once per workload.** With `--tune`, RTB runs the first two jobs per
  allowed worker, or the whole batch if smaller, serially and at increasing
  worker counts up to `--workers`. Defaults are at most 16 headless or four
  camera workers, bounded by available CPUs and job count. It compares ordered
  results, including MuJoCo positions, velocities and contact pairs sampled on
  control ticks, and each camera exposure when enabled. It stops increasing load
  at the first error or difference. The fastest matching setting wins. An ordinary
  unsuccessful attempt still counts as a completed simulation.
- **Read a rejected setting.** Even two serial GPU renders can produce slightly
  different pixels. RTB reports the first differing job, the number of affected
  jobs and counts by field in `tuning.candidates[].changed_fields`. An image
  difference alone disqualifies that speedup. For exploratory runs you can set
  `--workers` explicitly without tuning. Check your controller's outcomes before
  relying on the extra throughput.
- **Reuse the measured count.** Set `--workers N` and omit `--tune` on later
  runs. Calibration repeats work, so use it with repeatable local scripts only.
  The JSON report gives measured `peak_overlap`, valid `trials_per_s`, aggregate
  simulated seconds per wall second, and total time including calibration in
  `tuning.elapsed_s`. The final run rechecks the sampled prefix when it runs
  more seeds. A difference there or an execution error returns exit 2.
- **Choose the observations your controller needs.** By default no pictures are
  drawn. With `--camera`, each trial has an isolated renderer process. The
  simulator waits for each due picture, retaining the configured resolution,
  sampling schedule and simulated delivery delay. A missing camera is an error.
  Image hashes cover the encoded frame, timestamp, extra views and depth when
  present. Use the same camera setting and backend when comparing controllers.

Sweeps use development adapters and never qualify for real-time scores.
Use `rtb run` for native programs, realistic solver latency and continuously
moving physics. A timing fault keeps a diagnostic replay when available.
`rtb watch` shows the reason and observed motion separately from the verdict.
See [offline qualification](qualification.md) for comparable real-time results.

### Measure parallel speed

The [driving example](examples/sweep/compare.py) sends a simple cart down a [straight road](examples/sweep/worlds/world.yaml). The [two assignments](examples/sweep/case.yaml) each have a 15-second deadline. Each of the 192 trials has its own speed and seed. Run the comparison from the repository root.

```bash
uv run python docs/examples/sweep/compare.py
```

The script runs three batches at each worker count and reverses the order on the middle pass. It compares every trial against the first serial batch, including motion hashes, scores, safety and task outcomes. It stops on an execution error or a difference in any field except elapsed time. The timer covers the batch, including worker startup, after loading the case.

On one 20-core NVIDIA DGX Spark running Linux ARM64, all 12 batches completed with 192 different paths, 88 successes, 104 ordinary failures and 4,945.3 simulated seconds each. The median fell from 63.53 seconds with one worker to 6.22 with 16. [All measurements](examples/sweep/timings.jsonl)

This measures CPU throughput with a local constant-speed controller. It excludes camera rendering, network traffic and model inference. These results do not predict how long the standard real-time suite will take.

### Shared camera test

How much work can one GPU do when the cameras are on? We used the [ALOHA kitchen](../suites/standard/cases/task-06-kitchen-bimanual-cleanup.yaml) on the same DGX Spark with the stock MuJoCo 4.1.0 Filament renderer. Each independent simulation moved both arms and scheduled three 640 × 480 color views and one depth view at 10 Hz for 30 seconds. The renderer loaded one scene with 50 textures and 47 meshes for all four configurations. No solver boxes, model inference or scoring were involved.

```bash
export OPENBLAS_NUM_THREADS=1
for n in 1 2 4 3
do
    uv run --frozen python validate/filament/probe.py runs/cameras-$n --worlds "$n" --seconds 30
done
```

Run each probe in a fresh output directory. A missed rate makes the command return a nonzero exit status. The final boundary can add one exposure to the expected 300. Each second counts separately for each world. A busy camera can refuse multiple requests for the same exposure.

| Worlds | Exposures per world | Seconds below 10 Hz | Worst p95 camera latency (ms) | Peak step lag (ms) | Refused requests |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 301 | 0 of 30 | 52.5 | 6.42 | 0 |
| 2 | 301 | 0 of 60 | 52.5 | 5.95 | 0 |
| 3 | 301 | 0 of 90 | 79.2 | 19.95 | 150 |
| 4 | 291–292 | 34 of 120 | 127.4 | 9.53 | 37621 |

These are single runs on one machine. Measure your own workload and [qualify the full stack](qualification.md) before choosing concurrency for scored runs. [Camera probe details](../validate/filament/README.md)

## Replay, export and compare

First run the [pursuit demo](../README.md#run-it). Inspect its recorded state with `uv run rtb autopsy runs/pursuit` or compare two runs side by side with `uv run rtb studio`. Try [Gymnasium or a policy server](authoring.md#4-zero-docker-rl-vla-world-models-stress--real-hardware) for training.

```bash
uv run rtb autopsy runs/pursuit --filmstrip filmstrip.png
uv run rtb fork runs/pursuit@5.0 --solver auto --out runs/second
uv run rtb diff runs/pursuit runs/second
uv run rtb studio runs/pursuit --compare runs/second --html studio.html
uv run rtb video runs/pursuit -o chase.mp4 --storyboard sb.png

uv run rtb stress "house@hall/0: go:kitchen" --robot turtlebot3 --axes mass,friction,wind,shock --workers 4 -o stress.json
uv run rtb dataset runs/pursuit -o my_lerobot_ds --repo-id org/rtb-demo
uv run rtb worldmodel suites/standard/cases/task-16-hospital-rush-rounds.yaml --predictor nominal_memorizer --visual
uv run rtb run "house@hall/0: go:kitchen" --robot turtlebot3 --clock step_locked --solver openpi://localhost:8000

uv run rtb card runs/pursuit -o CARD.md --html CARD.html --stress stress.json
uv run rtb export suites/standard/standard-mini.yaml -o standard-mini.rtb
uv run rtb mcp
```

## Compare a single robot with hardware

For a single robot, `--real ROBOT_HOST:PORT` needs a compatible TCP or HTTP(S) endpoint that returns fresh observations and a measured position. The default controller is the reference. Select `--solver still` for an idle run and give each recording a new output folder. Lost telemetry leaves the run unjudged. The hardware runner refuses paced controllers and send-only transports. Compare a simulation with a hardware run using `rtb fidelity` when both have the same case, robot and seed, with overlapping position measurements.

```bash
uv run rtb run "house@hall/0: go:kitchen" --robot turtlebot3 --solver still --seed 0 --clock step_locked --out runs/sim_trial
uv run rtb run "house@hall/0: go:kitchen" --robot turtlebot3 --solver still --seed 0 --real ROBOT_HOST:PORT --out runs/real_trial
uv run rtb fidelity runs/sim_trial runs/real_trial
```
