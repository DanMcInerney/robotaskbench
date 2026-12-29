# RoboTaskBench

**A testbed and benchmark for AI that operates robots.** Your AI gets the real robot's controls and sensors, and the world keeps moving while it thinks.

[Why it exists](#why-it-exists) · [The benchmark](#the-v1-benchmark) · [Speed](#fast-enough-to-learn-from) · [Chains](#chains-one-job-after-another) · [Real2Sim](#real2sim-test-on-your-own-setup) · [Customize](#customizable) · [Teams](#multi-robot-teams) · [Run it](#run-it) · [Leaderboard](docs/leaderboard/README.md)

<a href="docs/media/pursuit.mp4"><img src="docs/media/pursuit.webp" width="100%" alt="A drone follows a red car through city traffic. The drone's own camera view is inset."></a>

<sub>[Mission 28](suites/standard/cases/task-28-city-evasive-pursuit.yaml): a drone follows a red car that is trying to get away. The car can cover 18.6 metres during a three-second pause to think. Scripted demo with an earlier drone model, 3× speed. [Watch the video](docs/media/pursuit.mp4)</sub>

## Why it exists

Robot benchmarks usually [freeze the world while the model thinks](https://arxiv.org/abs/2611.26969), and many control the robot through a Python function. A model can do well there and still fail on hardware, where time passes and the interface is harder to use. RoboTaskBench keeps both.

| On a real robot | In RoboTaskBench |
| --- | --- |
| Time passes while you think | Physics runs on a wall clock. Cars drive off, people walk past and grasps slip. |
| You use the robot's own software | LeRobot drives the SO-101, AgileX's driver the Hunter SE, and PX4 flies the drones. A program written for the real robot should need only its connection settings changed. Some makers publish no source, and [this page](docs/robots.md) says what RoboTaskBench had to write instead. |
| Sensors are limited | Seven sensor setups, from lidar with no camera to GPS that wanders between tall buildings. |
| Nobody hands you the answer | The AI can't see the simulator's state, the grading or its next task. |
| A fall ends the job | Falling, or running into a person or pet, scores zero for the whole trial. |

## The v1 benchmark

40 missions with 13 robots in 16 worlds. Each mission runs from two different starting setups, which makes 80 trials. In the code, v1 is the `standard` suite.

<table>
<tr><th align="left">Kind of mission</th><th align="left">What it tests</th><th align="left">Robots</th><th align="left">Worlds</th><th>Missions</th></tr>
<tr>
<td width="200"><img src="docs/media/suite/arms.jpg" width="200" alt="Simulator view: working at a bench"><br><b>Working&nbsp;at&nbsp;a&nbsp;bench</b></td>
<td>Set a table, stock a drawer, press buttons in order, clean up with two arms</td>
<td>SO-101, B601, Franka FR3, ALOHA</td>
<td>Dining desk, kitchen, workshop</td>
<td align="center">6</td>
</tr>
<tr>
<td width="200"><img src="docs/media/suite/moving.jpg" width="200" alt="Simulator view: catching moving things"><br><b>Catching&nbsp;moving&nbsp;things</b></td>
<td>Take a mug off a turntable, sort parts on a conveyor, unload a rocking ship's deck</td>
<td>SO-101, B601, Franka FR3, ALOHA</td>
<td>Turntable, conveyor, overhead rail, ship's deck</td>
<td align="center">4</td>
</tr>
<tr>
<td width="200"><img src="docs/media/suite/carry.jpg" width="200" alt="Simulator view: fetching and carrying"><br><b>Fetching&nbsp;and&nbsp;carrying</b></td>
<td>Bring a cup to the kitchen, deliver medicine, tidy an office around coworkers</td>
<td>LeKiwi, Stretch 3, Unitree G1</td>
<td>House, office, hospital, warehouse</td>
<td align="center">6</td>
</tr>
<tr>
<td width="200"><img src="docs/media/suite/drive.jpg" width="200" alt="Simulator view: driving"><br><b>Driving</b></td>
<td>Park between two cars, deliver through city traffic, find a room with no camera</td>
<td>TurtleBot3, AgileX Hunter SE</td>
<td>Office, hospital, warehouse, parking lot, street, city</td>
<td align="center">6</td>
</tr>
<tr>
<td width="200"><img src="docs/media/suite/walk.jpg" width="200" alt="Simulator view: walking"><br><b>Walking</b></td>
<td>Climb a ramp in gusty wind, cross a footbridge, walk beside a resident</td>
<td>Unitree Go2, Microduck</td>
<td>House, hospital, construction yard, trail</td>
<td align="center">6</td>
</tr>
<tr>
<td width="200"><img src="docs/media/suite/fly.jpg" width="200" alt="Simulator view: flying"><br><b>Flying</b></td>
<td>Chase a car, search a trail for a beacon, land indoors with the camera off</td>
<td>DEXI 3, Holybro X500</td>
<td>House, warehouse, street, city, construction yard, trail</td>
<td align="center">6</td>
</tr>
<tr>
<td width="200"><img src="docs/media/suite/team.jpg" width="200" alt="Simulator view: searching and teamwork"><br><b>Searching&nbsp;and&nbsp;teamwork</b></td>
<td>A drone finds the cup and radios a second robot to fetch it</td>
<td>Seven of the robots above, alone or in pairs</td>
<td>House, warehouse, parking lot, city, trail</td>
<td align="center">6</td>
</tr>
</table>

<details>
<summary><b>All 40 missions</b></summary>

| # | Mission | Robot | World | Steps |
| ---: | --- | --- | --- | ---: |
| [1](suites/standard/cases/task-01-desk-thin-knife-align.yaml) | Pick up a thin knife and line it up beside the placemat | SO-101 | dining desk | 1 |
| [2](suites/standard/cases/task-02-kitchen-drawer-rack.yaml) | Open a drawer, put the cutlery away and rack a mug, using a poor webcam | SO-101 | kitchen | 1 |
| [3](suites/standard/cases/task-03-desk-cutlery-setting.yaml) | Untangle a fork, knife and spoon and set the table | B601 | dining desk | 3 |
| [4](suites/standard/cases/task-04-workshop-qa-precision.yaml) | Flip a switch, move a part and press a button, in that order | B601 | workshop | 1 |
| [5](suites/standard/cases/task-05-workshop-ft-kitting.yaml) | Open a drawer and sort parts without tipping a glass vial | Franka FR3 | workshop | 2 |
| [6](suites/standard/cases/task-06-kitchen-bimanual-cleanup.yaml) | Clean up after a meal with two arms | ALOHA | kitchen | 1 |
| [7](suites/standard/cases/task-07-home-cup-delivery.yaml) | Find a red cup and take it to the kitchen | LeKiwi | house | 1 |
| [8](suites/standard/cases/task-08-office-desk-tidy.yaml) | Tidy an office while people walk around | LeKiwi | office | 1 |
| [9](suites/standard/cases/task-09-house-two-item-tidy.yaml) | Put away a cup and a carton, then park | Stretch 3 | house | 2 |
| [10](suites/standard/cases/task-10-hospital-pharmacy-loop.yaml) | Collect medicine and deliver it to a patient's room | Stretch 3 | hospital | 4 |
| [11](suites/standard/cases/task-11-office-adaptive-mission.yaml) | Deliver a cup, choosing another room if the first is busy | Unitree G1 | office | 1 |
| [12](suites/standard/cases/task-12-depot-humanoid-kitting.yaml) | Carry a box and push a crate across a slippery floor | Unitree G1 | warehouse | 1 |
| [13](suites/standard/cases/task-13-office-blind-lidar-mail.yaml) | Deliver mail using lidar and no camera | TurtleBot3 | office | 1 |
| [14](suites/standard/cases/task-14-lot-ackermann-parking.yaml) | Drive through cones and park between two cars | Hunter SE | parking lot | 1 |
| [15](suites/standard/cases/task-15-street-crosswalk-courier.yaml) | Deliver a parcel past pedestrians and traffic | Hunter SE | street | 1 |
| [16](suites/standard/cases/task-16-hospital-rush-rounds.yaml) | Visit four stops in a busy corridor | TurtleBot3 | hospital | 4 |
| [17](suites/standard/cases/task-17-depot-dusty-bay-sweep.yaml) | Sweep a dusty loading bay | TurtleBot3 | warehouse | 3 |
| [18](suites/standard/cases/task-18-city-gps-courier-chain.yaml) | Make three downtown deliveries with unreliable GPS | Hunter SE | city | 3 |
| [19](suites/standard/cases/task-19-yard-ramp-climb.yaml) | Climb a ramp to a loading deck using a wide camera | Unitree Go2 | construction yard | 1 |
| [20](suites/standard/cases/task-20-home-eldercare-escort.yaml) | Walk beside a resident, then park | Microduck | house | 2 |
| [21](suites/standard/cases/task-21-trail-beacon-search.yaml) | Cross a footbridge and find a beacon | Unitree Go2 | trail | 1 |
| [22](suites/standard/cases/task-22-hospital-ward-companion.yaml) | Visit two patients' rooms without getting in the way | Microduck | hospital | 2 |
| [23](suites/standard/cases/task-23-yard-storm-patrol.yaml) | Patrol gravel and ramps in gusty wind | Unitree Go2 | construction yard | 4 |
| [24](suites/standard/cases/task-24-trail-canopy-patrol.yaml) | Patrol a trail through thick trees, with no GPS | Unitree Go2 | trail | 4 |
| [25](suites/standard/cases/task-25-depot-dexi-aisle-recon.yaml) | Find a box in the aisles and fly back | DEXI 3 | warehouse | 1 |
| [26](suites/standard/cases/task-26-house-dexi-flow-dock.yaml) | Fly through a doorway and land with the camera off | DEXI 3 | house | 2 |
| [27](suites/standard/cases/task-27-street-dexi-wind-chain.yaml) | Find a parcel, follow a walker, check a shopfront and land | DEXI 3 | street | 4 |
| [28](suites/standard/cases/task-28-city-evasive-pursuit.yaml) | Follow a red car that is trying to get away | Holybro X500 | city | 1 |
| [29](suites/standard/cases/task-29-yard-storm-survey.yaml) | Survey a building site in a storm without GPS | Holybro X500 | construction yard | 4 |
| [30](suites/standard/cases/task-30-trail-wilderness-sar.yaml) | Find a distress beacon and fly back | Holybro X500 | trail | 2 |
| [31](suites/standard/cases/task-31-house-inspect-qa.yaml) | Find out which room the dog is in | LeKiwi | house | 1 |
| [32](suites/standard/cases/task-32-lot-dynamic-chain.yaml) | Drive to three parking spots, told one at a time | Hunter SE | parking lot | 3 |
| [33](suites/standard/cases/task-33-team-dexi-home-retrieve.yaml) | A drone finds a cup and a second robot fetches it | DEXI 3 + LeKiwi | house | 1 |
| [34](suites/standard/cases/task-34-team-depot-relay.yaml) | A humanoid moves a crate, then a second robot sweeps | Unitree G1 + TurtleBot3 | warehouse | 1 |
| [35](suites/standard/cases/task-35-team-city-intercept.yaml) | A drone tracks a car so a rover can catch up with it | Holybro X500 + Hunter SE | city | 1 |
| [36](suites/standard/cases/task-36-team-trail-rescue.yaml) | A drone finds a beacon and guides a robot dog to it | Holybro X500 + Unitree Go2 | trail | 1 |
| [37](suites/standard/cases/task-37-turntable-mug-intercept.yaml) | Take a mug off a spinning turntable | SO-101 | turntable | 1 |
| [38](suites/standard/cases/task-38-conveyor-shuttle-sort.yaml) | Sort parts from a moving conveyor | B601 | conveyor | 1 |
| [39](suites/standard/cases/task-39-pendulum-3d-pluck.yaml) | Catch a canister swinging overhead | Franka FR3 | overhead rail | 1 |
| [40](suites/standard/cases/task-40-wave-deck-3d-transfer.yaml) | Move canisters off a rocking ship's deck | ALOHA | ship's deck | 2 |

</details>

### Scoring

Finishing a task earns 95 points, plus up to 5 for speed. An unfinished task can earn up to 90 for the parts that were done. Doing nothing earns 0. In a chain, every step counts equally. The full rules are in [scoring](docs/architecture.md#the-score).

In the first published run, Claude Opus 5.5 averaged **34.4 out of 100** and fully completed 4 of 72 trials. The [leaderboard](docs/leaderboard/README.md) has the score for every trial. Since then the suite has grown from 36 missions to 40 and several robots have been replaced or rebuilt, so new scores can't be compared with that one.

## Fast enough to learn from

An AI that improves itself has to try something, see what went wrong and try again. The number of tries it gets depends on how long each one takes. RoboTaskBench has a fast mode for practice and a real-time mode for the test.

### Practice: 2 hours of driving in 27 seconds

We drove a TurtleBot3 through the same house 192 times on one 20-core desktop. Running 16 at once was 11 times faster than one at a time.

<img src="docs/media/sweep.svg" width="100%" alt="Seconds to finish 192 driving trials: 296 with one worker, 76 with four, 39 with eight and 27 with sixteen">

<sub>Median of three runs on an NVIDIA DGX Spark, and one run with one worker. No cameras: camera tasks take longer. Try it with `uv run rtb sweep h1-go --robot turtlebot3 --count 192 --workers 16`.</sub>

### Test: 6.2 hours of robot time in 1 hour

Real time can't be sped up, so RoboTaskBench runs trials side by side. The 72-trial Opus run [finished in 61 minutes](docs/leaderboard/standard/249ec383/README.md) on four of these desktops, with up to 12 trials going at once and every one on a real-time clock. In a later test with a script in place of the AI, [one desktop ran up to 21 at once](docs/qualification.md#one-dgx-spark-27-december-2026).

### When a trial fails, rewind it

Find out what went wrong, go back to just before the mistake and try a fix from there.

```bash
uv run rtb sweep h1-go --robot turtlebot3 --count 1000 --tune    # practice on 1,000 seeds
uv run rtb autopsy runs/attempt                                  # see why a trial failed
uv run rtb fork runs/attempt@39 --solver auto --out runs/retry   # try again from second 39
```

## Chains: one job after another

In a chain, the AI gets one instruction at a time and the world never resets in between. The robot starts each step wherever it finished the last one. If it misses a step, it can still earn points for the rest.

<a href="docs/media/courier.mp4"><img src="docs/media/courier.webp" width="100%" alt="A small delivery rover drives to three stops in a city with moving cars. A map draws its route, and each new stop appears only after the last one is done."></a>

<sub>[Mission 18](suites/standard/cases/task-18-city-gps-courier-chain.yaml): an AI agent drives a delivery rover to three stops through city traffic. It learns each stop only after finishing the one before. While it's stopped in the road, a car bumps into it. Recorded with an earlier rover. Run in real time, shown at 2–6× speed with pauses cut. [Watch the video](docs/media/courier.mp4)</sub>

17 of the 40 missions are chains of two to four steps.

## Real2Sim: test on your own setup

Take a few photos of your robot and workspace. A coding agent uses them to build a simulated copy, with a task and grading you can edit. Here are three of the five photos we used for one desk.

<p>
<img src="docs/media/dinner/table.jpg" width="32%" alt="Photo of a B601 arm facing crossed cutlery on a blue mat">
<img src="docs/media/dinner/overhead.jpg" width="32%" alt="Photo from above of the fork, spoon and knife under the gripper">
<img src="docs/media/dinner/side.jpg" width="32%" alt="Photo from the side showing the wrist camera and gripper">
</p>

<a href="docs/media/dinner.mp4"><img src="docs/media/dinner.webp" width="100%" alt="The simulated copy of the desk. The arm separates the fork, spoon and knife. A second view shows the wrist camera."></a>

<sub>The simulated copy, with the wrist camera on the right. Scripted controller, 3× speed. [Watch the video](docs/media/dinner.mp4)</sub>

**How close is the simulation?** We sent two simulated arms the commands from recordings of real ones. The [median joint error](docs/physical-validation.md) was 1.06° for the SO-101 and 0.59° for ALOHA. This checks how the arms move. It doesn't cover gripping, and we haven't yet run the same AI on a real robot and its simulated copy.

## Customizable

The 40 missions are a starting point. You can mix any robot, world and task that fit together, or add your own. The repo includes four skills for coding agents such as Claude Code and Codex, so you can ask for what you want in plain words.

| You want to | Skill |
| --- | --- |
| Turn a photo, video or description into a world and a task | [`rtb-create-from-media`](skills/rtb-create-from-media/SKILL.md) |
| Add your own robot from a URDF or MJCF file | [`rtb-add-robot`](skills/rtb-add-robot/SKILL.md) |
| Have several robots race, compete or work as a team | [`rtb-new-team`](skills/rtb-new-team/SKILL.md) |
| Find out why a trial failed | [`rtb-debug-failure`](skills/rtb-debug-failure/SKILL.md) |

For example, open the repo in your coding agent and ask:

> Use rtb-create-from-media with the photos in my_lab/. Build a three-step task where the arm opens the drawer, puts the red block inside and closes it.

When it works, `rtb export` packs the task into one file that anyone with RoboTaskBench can run.

## Multi-robot teams

Put several robots in one world and [give each its own AI](docs/authoring.md#several-robots-in-one-world). Each AI gets only its own robot's cameras and sensors, so they have to work together by radio. A message is lost if the robots are too far apart or a wall is in the way.

<a href="docs/media/rescue.mp4"><img src="docs/media/rescue.webp" width="100%" alt="A drone searches a park and finds an orange beacon, then guides a robot dog over a bridge to reach it. Their radio messages and both cameras are shown."></a>

<sub>[Mission 36](suites/standard/cases/task-36-team-trail-rescue.yaml): one AI agent flies the drone and another walks the robot dog. The drone finds the orange beacon, then guides the dog over the bridge to it. These are their own radio messages, some shortened. Recorded with an earlier drone. Run in real time, shown at 2–6× speed with pauses cut. [Watch the video](docs/media/rescue.mp4)</sub>

Four of the 40 missions are for teams of two. To build your own, use the [`rtb-new-team`](skills/rtb-new-team/SKILL.md) skill. It also covers races and matches.

## Which benchmark should you use?

| If you want to know | Use |
| --- | --- |
| Whether an AI can operate a robot in a moving world, through the robot's own interface, with arms, wheels, legs or rotors | **RoboTaskBench** |
| Whether skills carry over between tabletop tasks | [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO), 130 tasks |
| How a policy handles a wide range of household activities | [BEHAVIOR-1K](https://behavior.stanford.edu/), 1,000 activities |
| How a policy handles everyday kitchen work | [RoboCasa365](https://arxiv.org/abs/2603.04356), 365 tasks |
| How to train a policy with as many simulated frames as possible | [ManiSkill3](https://arxiv.org/abs/2410.00425), over 30,000 frames per second |
| How much inference delay hurts a manipulation policy | [RoboDyna](https://arxiv.org/abs/2611.26969), 30 tasks |

## Run it

You need [uv](https://docs.astral.sh/uv/getting-started/installation/) and Python 3.12. This runs the car chase with a scripted controller and saves a 3D replay you can open in a browser. It doesn't need Docker or a model account. The first run downloads about 100 MB of 3D models and textures.

```bash
git clone https://github.com/DanMcInerney/robotaskbench.git
cd robotaskbench
uv run rtb run suites/standard/cases/task-28-city-evasive-pursuit.yaml \
  --clock step_locked --camera --out runs/chase
uv run rtb studio runs/chase
```

To test an AI in real time, you need [Linux, Docker and preferably a GPU](docs/reference.md#set-up-a-machine).

```bash
uv run rtb setup
uv run rtb doctor --timing
uv run rtb run standard-smoke --solver claude-code --login claude-code   # 7 missions; uses your Claude plan
```

To look at one trial while you work on it, `uv run rtb up task-14-lot-ackermann-parking` starts its world and leaves it running for you to connect to.

## More

- [Commands and settings](docs/reference.md): time limits, practice sweeps and every setting
- [What each robot runs](docs/robots.md): the maker's software on each robot, and what isn't the maker's
- [How the simulation was checked](docs/physical-validation.md) against real robots
- [Building worlds, tasks and suites](docs/authoring.md), and playing trials against a policy server
- [How it works inside](docs/architecture.md), and [AGENTS.md](AGENTS.md) for coding agents working on RoboTaskBench itself

## Licence

RTB's own code is under the MIT licence: [LICENSE](LICENSE). Bundled and fetched third-party software and robot models retain their respective licences (including GPL-3.0 firmware components and Apache-2.0 / BSD-3-Clause MuJoCo Menagerie models): [NOTICE](NOTICE).
