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
- A box has no RTB file, no capability and one network, where it reaches its own robot and what `reach` lists. The world and
  the other solvers are out of reach. A proxy lets it out to the public internet, never to a private address.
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
fits. Nothing else caps it.

**Friction belongs to two materials** (`rtb/core/materials.yaml`, `rtb/mujoco/friction.py`). Whoever makes a shape says what
it is made of, and a robot says what it grips with and stands on.

**Opened means there is something to close.** What can be opened and closed is `None` until it is opened. A procedure with
steps is a generator. There is a table of states only where a device's own manual has one.

## The score

The referee (`rtb/core/referee.py`) alone gives it, from 0 to 1. Reports show it out of 100.
- **A task that is done** earns `1 - 0.05 × elapsed / limit`: 0.95, and up to 0.05 for speed. The clock starts when the task is
  given, so thinking counts, and stops when the solver says it is done. The goal must still hold a moment later, once the
  robot has come to rest.
- **One that is not** earns 0.90 times the milestones of its case that the robot reached. One stays earned though it is undone
  later, unless the case says otherwise. Doing nothing earns nothing. `rtb dev gates` proves that for each case, and that its
  reference passes.
- **A chain** earns the mean of its tasks. One that already held when it was given, after an earlier one failed, earns nothing.
- **Safety** multiplies it. Hurting someone makes the whole run 0.
- **A team** earns one score together. **A race** credits its winner, and a simultaneous finish is a draw.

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
the distribution turned it off). ARM64 runs it under QEMU, which `rtb setup` builds.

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

A test's marker says what it needs, and `rtb/testing/suite.py` plays each kind apart from the others.
- `rtb dev test`: all that boot no container.
- `rtb dev test --full`: those, and the ones that boot a robot.
- `rtb dev test --manual`: slow ones, of the fences, the boxes and the robots. No other level runs them. Run them after a change
  to `rtb/box/`, `rtb/trial/`, a network's fence or a container's capabilities.

Tests that boot containers mostly wait for a robot on the real clock, so many run at once, each a pytest of its own, and the
keeper makes room for their trials as it does for a run's. `--on` spreads them over machines, given once for each. One that
fails beside others runs again alone, and that verdict counts. Give a slow one only what must happen in one trial.

`rtb dev validate` plays recordings of real servos against RTB's ([how the physics is checked](physical-validation.md)).
