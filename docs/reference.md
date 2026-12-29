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

```bash
uv run rtb check standard --require-runnable --json                      # exits 2 if a planned trial can't run here
uv run rtb run standard-smoke --solver codex --login codex
docker build -t my-solver rtb/examples/turtlebot3
uv run rtb run rtb/examples/turtlebot3/bench.yaml --solver my-solver --junit report.xml
uv run rtb run standard --solver my-solver
```

- `rtb check` reads definitions. It doesn't test devices, credentials or capacity. Before a paid run: `uv run rtb dev test --manual -n 1 -k test_qualification` ([what it covers](physical-validation.md#before-a-live-solver-run)).
- `codex` and `claude-code` take `MODEL` and `EFFORT` from the shell. Without `EFFORT`, Codex asks for `xhigh` and Claude Code uses its own default. Claude Code also takes `MAX_USD`, the most a session may spend (no limit without it). Neither brings its account's connectors, plugins or synced skills into the box.
- Antigravity (Gemini) is an image to build, [`rtb/examples/antigravity`](../rtb/examples/antigravity/bench.yaml), which says how to sign in for it.
- `--solver house` plays a case's own reference. The `standard` missions have none.
- `--stop-on-void` ends a run at its first testbed fault. Without it a void trial is played again, up to three tries in all.
- `rtb run` plays on this machine, as many trials at once as it holds. A program that spreads trials over machines gives them to `rtb play` on each: that says when a trial fits, plays it when told to, and answers with its record ([the words it uses](../rtb/bench/playing.py)).
- A solver whose model is refused a call (429) must call again, as `codex` and `claude-code` do until the trial ends. The world doesn't wait. The report says how long each solver waited, and the run plays fewer trials at once. One whose credit is spent (402) or whose login is refused prints the error on stderr, where RTB hears it: the run starts no more trials and can be resumed, and a trial whose robot had not moved is void.
- Usage in a report is the solver's own estimate, and a missing one stays unknown. A custom solver sends `rtb-task usage` before it closes the task.
- A solver's box has `ROBOT_HOST`, `RTB_TASKS`, `HTTPS_PROXY`, `HTTP_PROXY`, `NO_PROXY` and any `--secret` variables.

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
