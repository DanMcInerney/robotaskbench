# How RTB works inside

For whoever changes RTB. It says how the parts fit and what must stay true. How a part works is in its own file.

## One trial, from start to verdict

1. `rtb run` (`rtb/bench/run.py`) makes a bench file into trials and gives them to this machine (`rtb/bench/playing.py`),
   which starts each once the keeper (`rtb/keeper/`) has room. `rtb play` lets another program give it trials instead.
2. `play` (`rtb/trial/play.py`) plays one.
3. `Trial` (`rtb/trial/trial.py`) starts the containers: the world, a computer for each robot that has one, running its
   maker's software, and a box for each solver, on a network of their own.
4. In the world's container, `play` (`rtb/trial/live.py`) steps the physics against the wall clock. It speaks to each
   solver over one socket, its task channel, and to nothing else.
5. The solver drives the robot through the robot's own network port. When it says it is done, its link is cut and the
   referee (`rtb/core/referee.py`) watches the world a moment longer, then judges.
6. The trial's folder is its record. Everything that looks back (`rtb autopsy`, `video`, `studio`, `diff`) reads it through
   `TrialRecord` (`rtb/record/reader.py`).

A scripted run in one process (`rtb dev play`, `rtb prove`, most tests) goes through the same `Episode` and the same loop,
`drive` in `rtb/core/episode.py`. Only the driver differs.

## Layers

A module imports only from its own layer and those above it in this table. The top changes least. `LAYERS` in
`tests/test_boundaries.py` is the exact list, and the test enforces it.

| Layer | What is in it |
| --- | --- |
| words and files | exit codes, paths, the cache, a world's map, materials |
| the machine | `rtb/hosts`: Docker, GPUs, signals, CPUs |
| places and things | `rtb/places`, `rtb/objects`: a world and what stands in it, built from its file |
| which robots there are | `rtb/robots/__init__.py`, the one lookup of a robot by its name |
| a case, its rules and its run | `rtb/core`, `rtb/actors`: checks, scores, the episode, scripted robots |
| images, room, pictures, physics | `rtb/install/images.py`, `rtb/keeper`, `rtb/render`, `rtb/mujoco` |
| what robots are made of | `rtb/kits`, `rtb/bridges`, `rtb/hosts/realtime`: servos, sensors, buses, links |
| robots | one folder each |
| a trial | `rtb/trial`, `rtb/box`: one world, its robots, the solvers' boxes, the network |
| many trials | `rtb/bench`, and what reads a record |
| people | `rtb/author`, `rtb dev`, the command line |

What a lower layer needs of a higher one it asks for by name: a robot's code through `rtb/robots`, a plant through
`rtb/engines.py`.

## Where a new thing goes

| To add | Write |
| --- | --- |
| a robot from a URDF or MJCF | `rtb robots import`: a folder with its model and `traits.yaml`, no Python |
| a robot with its maker's software | a folder in `rtb/robots/`: its kit, its wire and its image |
| a world | one file in `worlds/` ([authoring](authoring.md)) |
| a task | one file in `cases/` |
| a check | a class in `rtb/core/checks/` |
| a sensor or servo | a file in `rtb/kits/`, which every robot that has one shares |
| an object | a row in `rtb/objects/`, or `asset:` in the case |
| a solver | nothing: any command that runs in a container |

## What must stay true

**A solver senses only what the real robot would tell it.**
- `Plant.observe` is built from sensors, each value stamped when it was taken. `Plant.truth` is for the referee and the
  scripted reference. Nothing passes from one to the other.
- A box has the robot interface and task channel. RTB keeps world files, grading and other solvers outside it.
  By default a proxy allows public web research. The [prompt](../rtb/box/task.py) asks solvers to leave RTB, its tasks,
  maps and code alone. A solver definition can turn off internet access or list extra destinations under `reach`.
- The task channel (`rtb/trial/channel.py`) says the time, the task and the limit. It never says how the solver is doing.

**A result is about the solver, or it is void.**
- A machine that was late, a camera that missed its rate, a container that died: the trial is void and runs again.
  `rtb/core/voids.py` names every cause.
- A provider refusing calls (429, 529) is only a slow model. The solver calls again, the trial counts and is marked, and
  the run plays fewer trials at once (`rtb/bench/rate.py`). A spent quota or a refused login ends the run: `--resume` plays
  the rest, and what it ended before the robot moved.

**The world never waits.** Scored trials run on the wall clock. There are two other clocks, whose results never mix with
those: `fast` for scripts, and `step_locked` for developing without Docker and for policy servers.

**The machine decides how much runs at once.** The keeper measures what each kind of trial uses and admits the next when it
fits. Provider refusals can temporarily slow admission, and the operator can set `RTB_MOST_TRIALS`.

**Friction belongs to two materials** (`rtb/core/materials.yaml`, `rtb/mujoco/friction.py`). Whoever makes a shape says what
it is made of, and a robot says what it grips with and stands on.

**Opened means there is something to close.** What can be opened and closed is `None` until it is opened. A procedure with
steps is a generator. There is a table of states only where a device's own manual has one.

## The score

RTB records scores from 0 to 1. The leaderboard multiplies them by 100. Read the verdict and score separately. A robot can complete the task and lose points for a collision.

- **Completion.** The [referee](../rtb/core/referee.py) awards `1 - 0.05 × elapsed / limit`. Thinking time counts. The referee checks the goal at the claim or deadline and through the judging window.
- **Partial credit.** An unfinished task earns `0.90 × final progress`. [Progress](../rtb/core/partial.py) uses the weighted milestones, or the goal check itself if there are none. A latched milestone keeps its credit once achieved. A robot that never moves earns nothing.
- **Chains.** [Every assignment](../rtb/core/side.py) has equal weight, including those never reached. After a failed step, a later goal already true when assigned earns zero. The robot can still earn credit for other steps.
- **Safety.** Multiply the score by `1 / (1 + sum of penalties)`. For example, a single counted wall bump divides the score by 1.1. [Safety](../rtb/core/safety.py) records who caused each contact. Causing contact with a person or pet, falling onto one, or falling with `realism.falls_fail: true` disqualifies the robot and zeros the entire trial. The record still shows progress.
- **Teams and races.** A [cooperative team](../rtb/core/episode.py) shares one score. It uses the lowest safety factor among its robots, and a disqualification zeros the team score. An unfinished team earns partial credit on mean progress. In a race the first robot to meet its goal wins. A simultaneous finish is a draw.

## The real-time host

A robot with a computer of its own runs its maker's software in its own container ([which](robots.md)). Its servos and
sensors are modelled in a separate process, `devices.py` in `rtb/hosts/realtime/`, which answers on the ttys and buses that
the software opens. It shares memory with the world, which steps the physics. The gate there voids a trial whose physics or
devices ran late: past 75 ms the robot would have felt it.

## Pictures

Google's Filament draws every picture: robots' cameras, `rtb see`, videos. The world's model is compiled once into the cache
and sent to the GPU once. The trial's is what moves, posed by the physics at each exposure. All trials' cameras on one device
draw in one container (`rtb/render/start.py`). Without a GPU, and under Windows, it draws on the CPU, without shadows.

## Images

Each image has two layers, so that a change to Python rebuilds in seconds.
- **The base** holds what is slow to build. Its key hashes the Dockerfile and `images.INPUTS`. A changed key is a download for
  everyone, so compare `rtb.install.images.base_key` before and after.
- **The tree** copies RTB's own files over it.

The TurtleBot3's OpenCR firmware is a 32-bit x86 program. An x86 kernel must be able to run those (`ia32_emulation=1` where
the distribution turned it off). On ARM64, `rtb setup` fetches or builds QEMU to run it.

## A trial's folder

| Path | What it is |
| --- | --- |
| `result.json` | the verdict, whether it is valid, and why not |
| `world/result.json` | what the referee found |
| `trial.json` | what was played: case, robot, solver, digests |
| `world/poses.jsonl`, `world/keyframes.mjstate` | where everything was, and states to replay or fork from |
| `world/senses/`, `eyes/<camera>/` | what the robot sensed and saw |
| `solver/` | its prompt, what it printed, its proxy's log and its files |
| `robot/`, `machine/` | the logs of the robot's software and of this machine |

## Tests

Run `uv run rtb dev test` for the quick checks and then the clock-sensitive tests. RTB runs the two groups
separately so the quick checks don't interfere with timing.

The quick checks include the TurtleBot3's firmware. A fresh checkout or worktree has its own `assets/cache/`.
If the firmware build is missing, the tests can invoke Docker. On ARM64 Linux, run
`uv run rtb setup --robot turtlebot3` first to get the OpenCR build and its QEMU emulator.
See [machine setup](reference.md#set-up-a-machine) for the other robots.

- `rtb dev test --full` also starts the robots' containers for the stack tests.
- `rtb dev test --manual` runs only the slow tests of isolation, solver boxes and robots. Run these after a change
  to `rtb/box/`, `rtb/trial/`, a network fence or a container's capabilities.

Tests that boot containers mostly wait for a robot on the real clock, so many run at once, each a pytest of its own, and the
keeper makes room for their trials as it does for a run's. `--on` spreads them over machines, given once for each. One that
fails beside others runs again alone, and that verdict counts. Give a slow one only what must happen in one trial.

`rtb dev validate` plays recordings of real servos against RTB's ([how the physics is checked](physical-validation.md)).
