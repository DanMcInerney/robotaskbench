# Making worlds, tasks and suites

To make one from photos or a description, a coding agent can follow the skill `rtb-create-from-media`.

## A world

A world is one YAML file with a `place:` block: `rtb/places/schema.py` says what it can hold, `worlds/` and `suites/*/worlds/` have examples to copy. `rtb/places/compiler.py` makes two models of the same shapes, one for the physics and one for the cameras.

1. **Things (`props:`)** are plain shapes, furniture with moving parts, or 3D models. A real model looks better than a box: find one with `rtb assets search WORDS`, or in Poly Haven with `--online` and then `rtb assets fetch NAME`, and name it with `asset: dining_chair_02`. A file of your own works the same way: `asset: ./mug.glb` (.glb, .obj or .stl). It has its real size unless you give `height_m`, `scale` or `size`. A prop's `yaw` is in radians, as a robot's is.
2. **Rooms (`rooms:`)** that touch share an edge, and the wall on it is one wall with each room's own look on its side. A doorway or a window is one entry of `openings:`, `{name, at: [x, y] on the wall, width_m, height_m, sill_m (a window), panes, fill, frame}`. `walls:` adds free-standing ones. Things that stand somewhere else each seed are `choices:`.
3. **Materials** (`rtb/core/materials.yaml`) decide the look, the grip and what a laser gets back. A thing with none has its own `color` and grips like plain wood or plastic. A new one is a line in that file.
4. **Light** is a `lighting_preset` (`rtb assets search` lists them), or for an outdoor sky an `hdri`. Set `outdoor: true` where there is no roof. `lights:` adds lamps.
5. **Mats, signs and cables:** a flat box with `texture_file: ./mat.png` and `corner_radius_m`; a box with `text: LIFTS`; `kind: tube` with `points` and `radius_m`.
6. **What a robot sees standing in its way it must be able to run into.** Keep `visual_only: true` for flat marks and mats, for looks laid over a solid thing, and for what hangs out of every robot's reach.
7. **Furniture with moving parts** (`rtb/objects/articulated.py`): `drawer_cabinet`, `lidded_bin`, `hinged_door`, `push_button`, `lever_switch`, and with a motor `turntable`, `shuttle_track`, `pendulum_cradle`, `wave_deck`. `joint_state` checks their joints.
8. **What short tasks can name** is the world's `vocabulary:`: its `places`, `things`, `areas` and `people`, each with the words a sentence uses for it (`rtb/core/vocabulary.py`; `worlds/house.yaml` has all of them). With one, `rtb run "WORLD/0: go:kitchen, dock"` writes the task for you. A world whose cases are all files of their own needs none.
9. **Arms that are bolted down** (`b601`, `so101`, `franka_fr3`, `aloha`) stand at a station, `stations: {NAME: {say, robots, mount: [x, y], yaw: DEG, surface: Z}}`. Check what one can reach with `rtb robots workspace ROBOT --mount X,Y,Z --yaw DEG --points '...'`.

## A task

A task is one YAML file, a case. This one is complete:

```yaml
id: red-block
world: suites/standard/worlds/dining_desk.yaml
category: [place]
robot: {name: so101, spawn: arm_mount, yaw: 1.5708}
say: Put the red block in the marked zone on the right of the mat, and let go of it.
objects:
  - {name: red_block, shape: box, size: [0.032, 0.032, 0.032], colour: [0.8, 0.14, 0.12], material: wood, mass: 0.055,
     at: left_pick, jitter: [0.015, 0.015, 30]}  # by the seed, up to 1.5 cm away and turned up to 30 degrees
success:
  held_for:
    seconds: 2
    check: &placed
      all:
        - inside: {entity: red_block, region: target_zone}
        - not: {contact: {a: robot, b: red_block}}
        - at_rest: {entity: red_block}
milestones:  # what each part earns of a task left unfinished
  - {name: touched, weight: 0.2, latch: true, check: {contact: {a: robot, b: red_block}}}
  - {name: held, weight: 0.4, latch: true, check: {held: {by: robot, entity: red_block}}}
  - {name: placed, weight: 0.4, latch: true, check: *placed}
limit_s: 150
seeds: {dev: [0, 1, 2], test: [10, 11, 12]}
```

`rtb worlds WORLD` lists the names a case can use: where a robot can start, where a thing can stand (`spots`), and what a
check can look inside (`regions`). `rtb schema case` has every field.

**What it is about.** `category` is what the robot must be able to do: `go`, `dock`, `find`, `follow`, `inspect`, `cover`,
`carry`, `pickup`, `place` or `push`. `say` is the sentence the solver gets. Put in it what the goal needs and a pilot
could not guess: a landmark its sensors can find, what must be in view, how near is near enough. The names on your map
mean nothing to the solver, since doors and parking stalls carry no lettering: say where the place is ("the next room
along, on the same side"). A robot whose camera sees only the floor at its feet needs the whole way: put it in
`brief.directions`.

**Things (`objects:`)** are a 3D model (`asset: NAME` or `./file.glb`), one of RTB's own shapes (`fork`, `spoon`,
`dinner_knife`, `plate`, `bowl`, `cup`, `christmas_tree`, `agv_shuttle`), or a `box`, `sphere`, `cylinder` or `knife`.
`material` decides how it grips. `on_top_of` stacks it on another. `motion: {kind: wander_bay}` lets it drive itself about
until it is lifted. People, pets and cars are `movers:`.

**Several tasks, one after another (`tasks:`)**, make a chain: a list of two or more, in place of the case's own `say`,
`category`, `success`, `milestones` and `limit_s`. The robot is told each once the one before is over, the world runs on
between them, and each counts the same:

```yaml
tasks:
  - say: Drive to the loading bay at the east end and stop inside it.
    category: go
    limit_s: 180
    success: {all: [{inside: {entity: robot, region: loading_bay}}, {parked: {entity: robot}}]}
  - say: Now park in the green stall on the north side.
    category: go
    limit_s: 180
    success: {all: [{inside: {entity: robot, region: stall_b}}, {parked: {entity: robot}}]}
```

**Checks** (`rtb/core/checks/`) say when the goal is met:

| | |
| --- | --- |
| where a thing is | `inside`, `near`, `on_top`, `relative`, `aligned`, `upright` |
| what touches it | `contact`, `held` |
| whether it is still | `at_rest`, `parked`, `motors_stopped` |
| a drawer, a door, a switch | `joint_state` |
| what the robot saw, swept, followed or said | `in_view`, `covered`, `follows`, `answered` |
| several of them | `all`, `any`, `not`, `count`, `each` |
| over time | `then` (one after another), `held_for`, `ever`, `never`, `always`, `after` |

**A score that can't be had by accident:**
- End the goal in `held_for`, with the thing at rest and out of the robot's hand.
- Use `milestones` to reward meaningful intermediate results. RTB normalizes their weights. Set `latch: false` when a
  condition must still hold at the end. Without milestones, the goal check supplies [progress](architecture.md#the-score).
- Give what stands about a `jitter`, so that no two seeds are alike, and keep the `test` seeds for the final score.

**Before any trial:**

```bash
rtb scene audit case.yaml                                  # what is in the way: overlaps, no way through, out of reach or sight
rtb see case.yaml -o look.png --view sheet                 # the scene from four sides
rtb see case.yaml -o eye.png --view camera --pose X,Y,YAW --eval-checks   # what the robot sees there, and what the judge says
rtb prove case.yaml --soundness-only                       # inaction earns zero and random commands fail
rtb tasks add case.yaml                                    # prove it and put it with RTB's own: then `rtb run ID`
```

With a `reference` in the case, `rtb prove case.yaml` also shows that it can be done: a scripted pilot plays it, and no
solver is told of it. For a robot that moves about it is a way to go, `reference: {kind: route, goal: SPOT}`, or `stops`,
`dock`, `track`, `inspect` or `coverage`, as in `cases/`. In a chain each task has its own.

A world written from data (a street map, a floor plan, a height map) is a short script of your own that writes a `place:`.
`suites/dexterity/` has finished tabletop tasks to start from.

## Several robots in one world

A case's `roster:` names each robot. Every one with `role: solver` gets a copy of the solver of its own, which is told its
robot's name, controls and sensors, and none of the others'. One `success` for the case makes them a team; one in each entry
makes it a race. Here a solver drives `lead`, while `courier` follows a route:

```yaml
world: street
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

A `role: scripted` robot needs a `script`. At least one robot has a solver, and at most one with a solver may be an imported
ROS 2 robot. `rtb check bench.yaml --require-runnable` says whether the plan can be played.

With a `radio:` in the case, `rtb-task radio "at the door"` sends the others a message, and `rtb-task radio` reads what came,
the last 32 at most, each with its sender's name. That it was sent doesn't mean that it arrived: walls and distance cut the
link, as the case sets it.

## Suites and sharing

`rtb suite list` names the suites and their parts, and `rtb suite info NAME` lists a suite's missions. The `standard` suite groups missions by sensor setup. These labels describe the inputs. The referee uses the same scoring formula across tiers.

| | |
| --- | --- |
| S0 | no camera: a laser or a distance sensor |
| S1 | a poor camera: noisy, dim or grey |
| S2 | one good camera |
| S3 | a camera and close-range sensors or bumpers |
| S4 | a camera and a laser all round |
| S5 | several cameras with depth, or a force sensor at the wrist |
| S6 | outdoors, by GPS that buildings and trees disturb |

`rtb suite audit NAME` checks that each mission has at least four milestones across its assignments, that doing nothing
earns zero in a short trial and that the sampled images are nonblank. `rtb suite prefetch NAME` downloads robot models.

To run multiple cases or seeds, write a [bench file](../rtb/bench/bench.py). For example, save the red-block case above as `case.yaml` and this file beside it as `bench.yaml`.

```yaml
name: red-block-practice
trials:
  - case: ./case.yaml
    seeds: [0, 1, 2]
```

Check the three trials with `rtb check bench.yaml --require-runnable`. Run them with `rtb run bench.yaml --solver my-solver` after building a [solver image](reference.md#bring-your-own-solver).

`rtb export bench.yaml -o task.rtb` bundles the bench and its inputs. To share only the case, run `rtb export case.yaml -o red-block.rtb`.
Name your files from the file that names them (`./world.yaml`), never by their place on your machine. A bench can also be
run from the web at one revision: `rtb run gh:owner/repo@REV:bench.yaml`.

## Playing against a policy server, with no Docker

```bash
rtb run CASE --clock step_locked --solver policy://localhost:8000 --camera
rtb sweep CASE --robot R --seeds 0,1,2,3 --workers 4 --json
```

On this clock the world waits for each answer. Every step the server's `/act` is sent `{"case", "say", "obs"}` and
answers with a command, a list of them, or `{"commands": [...]}`. The robot's own cameras are in `obs["camera"]`.
