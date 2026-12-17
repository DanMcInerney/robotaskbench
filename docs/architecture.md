# How a trial works

A trial combines a world, one or more robots, a sequence of assignments and a clock. [Author a trial](authoring.md) or [run the examples](workflows.md).

## What the solver sees

Each solver gets its robot's controls and sensor feeds, plus a task channel through `RTB_TASKS`. A separate referee sees the simulated state and checks the goal. In a chain the next assignment arrives after the previous one ends. The world and solver session continue, so a misplaced object or a dropped tool can matter later.

In a match, robots share a world and a clock. Each solver has a separate environment and network. A scripted teammate can help a solver reach a goal. The scoring rule determines whose progress counts.

## Which clock to use

* **Real time** measures the complete agent. Physics advances while the solver reads a camera frame, calls a model or waits for a reply.
* **Step locked** is useful for reproducing controller and grader behavior one step at a time.
* **Fast batch** runs controller sweeps for training and tuning.

Compare scores only across matching clocks, task definitions, budgets and seeds. Keep step-locked and fast-batch runs separate from real-time rankings. [Check host capacity](qualification.md) before adding parallel trials.

## Scoring

A verified success earns 95 points plus up to five points for the fraction of the assignment budget saved. A successful claim stops the timer at submission. The referee checks that the goal holds through the verification window. The time spent checking a valid claim costs the solver nothing.

An incomplete assignment earns up to 90 points for measured progress. Doing nothing earns zero. The chain score averages all assignments, including zeros for those never attempted. If an earlier task failed and the next goal was already satisfied when issued, that goal earns zero. A safety disqualification zeros the entire chain and retains the progress records.

A solver fault scores zero in reports. A testbed failure invalidates the result. In a two-sided race a simultaneous finish earns 95 points for each successful side and no winner bonus. Arena formats have their own points and rankings.

## Reading a record

Start with `result.json` for validity, problems and solver faults. The referee's verdict is in `world/result.json`. Recorded poses, keyframes and camera frames let you replay the attempt. See [replay and export](workflows.md#replay-export-and-compare) for commands. Review the files before sharing a record because they can include machine details, solver transcripts and private grading data.

## Host and firmware

Use the [host requirements](workflows.md#host-requirements) for setup. Docker reuses a base image for each target and builds a layer with the current RTB code. Firmware for the Crazyflie and TurtleBot3 requires 32-bit x86 execution. On x86-64, check for IA32 emulation if the kernel rejects a firmware executable. A kernel built with the feature but with it disabled at boot can enable it with `ia32_emulation=1`. ARM64 hosts use the QEMU build installed by setup.

For end-to-end checks with the robot interfaces, run `uv run --group sdks rtb dev test --manual` on an idle, configured host. Run only one container suite at a time on each host.
