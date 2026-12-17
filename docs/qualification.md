# Qualifying RTB without inference

Use dedicated Linux workers with one NVIDIA GPU each. Follow the [full setup](../README.md#install-full-container-stack) in identical checkouts on every worker. Run `uv run rtb suite prefetch standard` and `uv run rtb doctor --timing` there first. Do not share the machines with another stack suite. Set a unique `RTB_SEAL_TAG` if checkouts share Docker image names.

Run from the repository root. Set `RTB_HOSTS` as for `rtb run`, or repeat `--on` with `here` and each SSH destination and checkout.

```bash
uv run rtb dev qualify standard --per-host 1
```

The default is one trial per worker. The limit counts all leases, including startups and camera-free trials. The keeper can always admit fewer. A new directory under `runs/` holds the production reports, every worker record, host measurements and `qualification.json`. Pass `--out DIR` to choose a fresh directory. Keep the directory private because it includes host details and grading data.

The official manifest must resolve to bench hash `b843180cd5b8d229`, 36 cases, both seeds, 72 trials and 80 solver seats. Qualify the two-sided LeKiwi race and two scripted-teammate controls separately from the benchmark score. The parked lead must score zero even while its courier moves. The driving lead must move into the goal and earn the timed score for its decision time.

Each client in its box sees only public instructions, native products and its own task channel. Clients take several sensor samples, exercise representative controls, wait while physics advances and close each assignment in turn. The arm probes read joint feedback. Mobile ROS clients drive until their odometry reports travel. The audit checks actual travel separately. The drones and Microduck probe sensors without trying to navigate. The production task limits remain in force. Early claims make these short runs. They do not measure long-horizon performance, operator skill or model latency.

For sustained testing, keep the same host selection and cap and add `--long-chains`.
For example, with the workers configured in `RTB_HOSTS` run

```bash
uv run rtb dev qualify standard --per-host 2 --long-chains
```

This can take hours. The client exercises the robot, then uses the public clock
to wait until three seconds before each current assignment's deadline. Physics,
sensor production and grading continue normally. Each task in a chain must have
an acknowledged claim in its last five seconds according to the referee. A missed
deadline or a missing assignment fails qualification. Single assignments and the
three controls retain the short probes. The report records `long_chains` so the
two workloads can be compared separately. The idle intervals exercise the world
while an operator thinks. They do not simulate model compute or repeated sensor reads.

A pass requires exit zero and `clean` true. Missing or retried trials, client errors, incomplete handoffs, voids, incorrect controls, clock or camera validity faults, gaps in replay evidence and incomplete shutdown fail the pass. Ordinary unsuccessful claims are expected. Preserve the first failure and reproduce it before changing the setting. Restart with a fresh directory. A resumed run cannot qualify.

Increase the cap only after a clean baseline. Require three consecutive complete clean passes at the proposed setting, with actual overlapping solver windows on each worker for a concurrent setting. Inspect the camera records and replay motion. Compare all 75 first attempts per machine-hour including dispatch, controls and cleanup. Setup and prefetch are separate prerequisites. Host peaks are sampled at roughly one-second intervals. Camera skips count individual requests refused while drawing. Each whole second must still satisfy the production minimum. Worst p95 is the largest individual camera p95. Persistent renderers and keepers may remain idle between runs. Trial and slot containers, networks and volumes must be gone.
