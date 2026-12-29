# Qualifying RTB without inference

A pass qualifies one machine, a dedicated Linux one with one NVIDIA GPU. Follow the [full setup](reference.md#set-up-a-machine). Run `uv run rtb suite prefetch standard` and `uv run rtb doctor --timing` there first. Do not share the machine with another stack suite. Set a unique `RTB_SEAL_TAG` if checkouts share Docker image names.

Run from the repository root.

```bash
uv run rtb dev qualify standard --at-once 1
```

The default is one trial at a time. The limit counts startups and camera-free trials. The keeper can always admit fewer. A new directory under `runs/` holds the production reports, every trial's record, host measurements and `qualification.json`. Pass `--out DIR` to choose a fresh directory. Keep the directory private because it includes host details and grading data.

The standard bench file must resolve to bench hash `71ae7e55f678a294`, 40 cases, both seeds, 80 trials and 88 solver seats. Qualify the two-sided LeKiwi race and two scripted-teammate controls separately from the benchmark score. The parked lead must score zero even while its courier moves. The driving lead must move into the goal and earn the timed score for its decision time.

Each client in its box sees only public instructions, its robot's declared controls and sensors, and its own task channel. Clients take several sensor samples, exercise representative controls, wait while physics advances and close each assignment in turn. The arm probes read joint feedback. ROS clients count the pictures that reach them while their computer is busy, and the pass fails if that is fewer than RTB owes its cameras. Mobile ones drive until their odometry reports travel. The audit checks actual travel separately. The drones and Microduck probe sensors without trying to navigate. The production task limits remain in force. Early claims make these short runs. They do not measure long-horizon performance, operator skill or model latency.

For sustained testing, keep the same cap and add `--long-chains`:

```bash
uv run rtb dev qualify standard --at-once 2 --long-chains
```

This can take hours. The client exercises the robot, then uses the public clock
to wait until three seconds before each current assignment's deadline. Physics,
sensor production and grading continue normally. Each task in a chain must have
an acknowledged claim in its last five seconds according to the referee. A missed
deadline or a missing assignment fails qualification. Single assignments and the
three controls retain the short probes. The report records `long_chains` so the
two workloads can be compared separately. The idle intervals exercise the world
while an operator thinks. They do not simulate model compute or repeated sensor reads.

To measure how much one machine holds, keep every trial open for the same time:

```bash
uv run rtb dev qualify standard --at-once 12 --hold 60
```

`--hold` ends each trial once its own clock has run that many seconds. Without it
most trials end within seconds of starting, so their worlds seldom run together.
The robot stands still after its probe while physics, sensors and grading go on.
Compare two results only at the same hold.

`--mission N` plays that mission alone and `--copies N` plays each seed N times.
Copies of one mission share a world and a camera workload, so they find a
different limit from the mixed suite. Such a run passes the same checks on every
trial and leaves out the controls. It measures the machine and qualifies nothing.

```bash
uv run rtb dev qualify standard --at-once 8 --hold 60 --mission 6 --copies 8
```

The host's `admission` in `qualification.json` says what the machine's keeper let
run: the mean and the most trials held and up, the mean CPU and GPU use, and
`short_s`, the seconds in which fewer trials ran than the cap while others waited,
with the keeper's reasons. `worst_lag_ms` is the latest any physics step was.

### One DGX Spark, 27 December 2026

The 40 missions, both seeds, each played twice: 160 trials, every one held 60 s, with `--at-once 40 --copies 2`. The
keeper decides how many run. A pass with `--copies 1` came first, since a new kind of trial is held back until it has
been measured.

| Trials per hour | Most at once | On average | Latest physics step | Worst camera p95 | Played again |
| --- | --- | --- | --- | --- | --- |
| 466 | 21 | 9 | 55 ms | 76 ms | 1, for a late picture |

One pass. The solver here is a script that hardly moves the robot, and one that uses more CPU leaves room for fewer
trials. What stops the next trial is CPU: a Unitree G1's own software takes two by itself. The heavy robots come last, so
the last third of the pass runs few at once.

## Reading a qualification result

The throughput measurement above used repeated trials. Only the full suite with its controls qualifies a machine. A pass requires exit zero and `clean` true. Missing or retried trials, client errors, incomplete handoffs, voids, incorrect controls, clock or camera validity faults, gaps in replay evidence and incomplete shutdown fail the pass. Ordinary unsuccessful claims are expected. Preserve the first failure and reproduce it before changing the setting. Restart with a fresh directory. A resumed run cannot qualify.

Check the measured overlap when testing concurrency. Inspect the camera records and replay motion. Compare all first attempts (the 80 trials and three controls) per machine-hour including dispatch, controls and cleanup. Setup and prefetch are separate prerequisites. Host peaks are sampled at roughly one-second intervals. Camera skips count individual requests refused while drawing. Each whole second must still satisfy the production minimum. Worst p95 is the largest individual camera p95. Persistent renderers and keepers may remain idle between runs. Trial and slot containers, networks and volumes must be gone.
