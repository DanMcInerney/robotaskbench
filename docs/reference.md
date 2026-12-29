# Commands and settings

`uv run rtb --help` lists every command, and most take `--json`. This page has what the help doesn't say.

## Set up a machine

Boxed real-time runs need x86-64 or ARM64 Linux with Docker Engine 26+ (buildx, cgroup v2), git, uv and CPU pressure reporting (`psi=1`). An NVIDIA GPU needs the [Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html). Without one, and under Windows, Mesa draws the cameras on the CPU. x86-64 also needs FMA3 and `ia32_emulation=1` for the TurtleBot3's 32-bit firmware. ARM64 runs that firmware under RTB's own QEMU.

| | CPUs (logical) | Memory | GPU VRAM free | Disk free |
| --- | ---: | ---: | ---: | ---: |
| **Minimum** | 10 | 32 GB | 4 GB | 80 GB |
| **Recommended** | 24 | 64 GB | 16 GB | 100 GB |

`--clock step_locked`, `rtb suite audit` and `rtb studio` need none of this.

```bash
uv run rtb setup                    # resumable; --robot dexi3 for one robot's trials alone
uv run rtb doctor --timing          # is the machine ready, how many trials fit, does the clock hold
uv run rtb suite prefetch standard  # robot models, about 25 MB
```

`rtb setup` fetches the bases and firmware pinned in `rtb/install/published.json` from `RTB_REGISTRY` and `RTB_ARTIFACTS`, and builds here what it can't fetch. `--build` always builds, `--publish DIR` exports, `--prune` removes the images of checkouts that are gone. Installed by `uvx --from <clone or git URL> rtb` or `uv tool install`, RTB unpacks into `RTB_HOME`.

## Run solvers

Check the plan before starting a real-time run. `check` reads definitions and exits 2 with `--require-runnable` if a planned trial cannot run. It doesn't test devices, credentials or host capacity. [Check the live sensors](physical-validation.md#before-a-live-solver-run) or [measure concurrency without inference](qualification.md) separately.

```bash
uv run rtb check standard --require-runnable --json
uv run rtb run standard-smoke --solver codex --login codex --out runs/smoke
```

The second command uses the signed-in account’s plan. `standard-smoke` runs seven missions once each. `standard` runs all 40 missions on both seeds.

| Solver | How to run it |
| --- | --- |
| [Codex](../rtb/examples/codex/solve.sh) | Use `--solver codex --login codex` or `--solver codex --secret OPENAI_API_KEY`. The defaults are `gpt-6.2-sol` and `xhigh`. |
| [Claude Code](../rtb/examples/claude-code/solve.sh) | Use `--solver claude-code --login claude-code` or `--solver claude-code --secret ANTHROPIC_API_KEY`. The defaults are `haiku` and Claude Code's own effort. Set `MAX_USD` for a per-session cap. |
| [Antigravity](../rtb/examples/antigravity/bench.yaml) | Follow the example's build and separate sign-in steps. Use `--solver antigravity-solver --login antigravity`. The image defaults to `gemini-4-neon-xhigh`. |
| Case reference | Use `--solver house` when the case supplies a reference. The standard missions have none. |

Codex and Claude Code read `MODEL` and `EFFORT` from the shell. To match a [leaderboard run](leaderboard/README.md), check its model, effort, session cap and software version first. For Antigravity the model name includes the effort. Set `MODEL` under `solver.env` in its bench file to change it.

### Bring your own solver

Start with a [ROS 2 example](../rtb/examples/turtlebot3/solve.py) that drives one TurtleBot3 straight ahead. Run `rtb setup` first to build the base image.

```bash
docker build -t my-solver rtb/examples/turtlebot3
uv run rtb run rtb/examples/turtlebot3/bench.yaml --solver my-solver --junit report.xml
```

Each solver gets the first assignment on standard input and controls its own robot through the robot's native interface. Read `ROBOT_HOST` for its address. Use [`rtb-task`](../rtb/box/rtb_task.py) or send newline-delimited JSON to the Unix socket at `RTB_TASKS`. Use `rtb-task status` to check the clock and assignment, `rtb-task report ANSWER` for questions and `rtb-task close N` to finish assignment N. In a chain, wait for the next assignment in the same process. Send usage estimates with `rtb-task usage` before closing.

By default, the box has internet access through `HTTPS_PROXY` and `HTTP_PROXY`. Solvers may research the robot and its software. The instructions ask them to leave RTB's tasks, maps and source alone. Pass credentials by name with `--secret` or `--login`. The record keeps ordinary `env` values.

### Results and recovery

Read `report.md` or `report.json` in the run folder. The pass mark uses the fraction of successful goal trials. The mean score also includes partial credit and safety penalties. Exit 0 means the run passed, 1 means it failed and 2 means no verdict. Inspect individual [trial folders](architecture.md#a-trials-folder) with `rtb autopsy`.

- RTB retries a void trial up to three attempts in all. `--stop-on-void` stops at the first testbed fault. Earlier attempts go under `voids/`.
- A provider rate limit slows admission while the world keeps moving. Custom solvers can notify RTB with `rtb-task signal rate_limit` and retry the call. An exhausted quota or rejected login stops new trials. A trial interrupted by that refusal before the robot moved is void.
- Press Ctrl-C once to let active trials finish. To resume, repeat the original command with the same `--out`, solver, credentials and time settings, adding `--resume`. RTB keeps valid trials and checks that the build, plan and inputs still match. Even a documentation edit changes the [tree fingerprint](../rtb/core/provenance.py).
- `rtb run` schedules locally. External schedulers such as [BenchRunner](https://github.com/DanMcInerney/BenchRunner/blob/main/docs/operations.md#run-robotaskbench) use [`rtb play`](../rtb/bench/playing.py) on each host. RTB signals `fits` when ready, starts on `go` and returns the scored record on `ended`.

## Time limits

`rtb check standard --json` gives each trial's `limit_s` and `task_limits_s`. `run`, `check`, `up` and `sweep` take one of:

- `--time-scale 1.5`: multiply every assignment's budget.
- `--limit-s 120`: give every assignment exactly this long.

A bench file says the same with `conditions: {time_scale: 1.5}` or `conditions: {limit_s: 120}`, and Python with an argument to `rtb.run`, `rtb.check` or `rtb.up`. The command line wins. Repeat the option with `--resume`. The speed bonus uses the changed budget, so compare scores only at equal budgets. Each assignment of a chain starts a fresh clock, unused time expires, and a team or match shares one clock.

## Practise fast

```bash
uv run rtb sweep h1-go --robot turtlebot3 --count 1000 --tune
uv run rtb sweep h1-go --robot lekiwi --count 8 --camera --workers 4 --tune --json
```

A sweep runs a scripted controller in simulation time on development adapters. Its results never count as real-time scores.

- `--count N` is seeds 0 to N−1; `--seeds 3,17,41` names them. `run_fast_batch` ([source](../rtb/trial/fast_batch.py)) takes a factory for your own controller: module-level, and called from a guarded `main`.
- `--tune` repeats the first jobs at rising worker counts, up to 16 without cameras and 4 with, and keeps the fastest count whose results match the serial ones exactly. Reuse it as `--workers N`. Two GPU renders can differ by a pixel, which rules a count out: `tuning.candidates[].changed_fields` says what differed.
- `--camera` gives each trial its own renderer and waits for every due picture. Without it none is drawn.
- Exit 2 means an execution error, or a result that differed on the final run.

## Look at a trial, and change it

```bash
uv run rtb autopsy runs/chase --filmstrip filmstrip.png
uv run rtb fork runs/chase@5.0 --solver auto --out runs/chase_fork
uv run rtb diff runs/chase runs/chase_fork
uv run rtb studio runs/chase --compare runs/chase_fork
uv run rtb video runs/chase -o chase.mp4 --storyboard sb.png
uv run rtb export suites/standard/standard-mini.yaml -o standard-mini.rtb
```

The [chase demo](../README.md#run-it) produces `runs/chase`. For a real-time run, point these tools at an individual trial folder within the run.

`rtb fork` is for diagnosis with one robot. It starts at the last checkpoint at or before the requested time. A step-locked recording can replay earlier commands. A real-time recording with no command history restores physics alone, so it cannot resume a chain partway through. The original solver session stays in the original record.

Keep a `.rtb` bundle beside the recordings made from it: `rtb video --bundle` checks the recording's inputs against it.

## Settings

Nothing needs setting for a first run, and `rtb doctor` shows what is in force.

| Variable | Default | What it does |
| --- | --- | --- |
| `RTB_CAMERA_DEVICE` | `auto` | What draws robot cameras: `auto` (GPU if available, else CPU), `cpu`, `gpu`, or `gpu:<k>`. |
| `RTB_CAMERA_THREADS` | `4` | Threads for each renderer process on the CPU (Mesa's lavapipe). |
| `RTB_GPU_MIN_FREE_MB` | `4000` | Minimum free NVIDIA VRAM required to start a GPU camera renderer. |
| `RTB_GPU_MAX_C` | `85` | Maximum GPU temperature (°C) permitted to launch a GPU renderer. |
| `RTB_MOST_TRIALS` | none | Hard cap on concurrent trials on this machine. The keeper auto-tunes when unset. |
| `RTB_LEAVE_FREE` | `0` CPU, `0.05` mem | Fraction of host CPUs and memory reserved for other programs. |
| `RTB_NETWORKS` | `172.16.0.0/16` | Private subnet range for isolated per-trial Docker networks. |
| `RTB_REGISTRY`, `RTB_ARTIFACTS` | unset | Registry / artifact mirror for `rtb setup` (`RTB_BUILD=1` forces local builds). |
| `RTB_QEMU_I386` | `rtb setup` build | ARM64 user-mode QEMU binary for 32-bit x86 firmware emulation. |
| `RTB_HOME` | `~/.local/share/rtb` | Data & runs directory when installed via `uvx` / `uv tool install`. |
| `RTB_CACHE` | `~/.cache/rtb` | Shared machine cache for the worlds' pictures, assets and keeper resource measurements. |
| `RTB_SEAL_TAG` | none | Optional suffix on local image & keeper names for parallel worktrees. |
| `RTB_ROBOTS` | none | Extra directories holding external robot packages (`:` separated; `;` on Windows). |
| `RTB_QUALIFY_WORLDS` | 2 | Simultaneous RGB-D worlds to reach in the manual qualification test. Set this to the planned concurrency on the host. |
| `RTB_SWEEP` | unset | `1`: the tests also sweep every seed and pair. |
| `RTB_DEBUG` | unset | `1`: print full tracebacks on refusals. |
| `RTB_JSON` | unset | `1`: emit structured JSON (`ok`, `code`, `error`, `choices`) on stderr refusals. |
