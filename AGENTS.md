# Build a trial with a coding agent

Start with the [commands and settings](docs/reference.md) and the [authoring guide](docs/authoring.md). The [skills](skills) cover photo reconstruction, custom robots, failure analysis and multi-robot trials.

1. Run `uv run rtb --help`. Use the catalog commands with `--json` to find a robot, world and goal that fit the task.
2. Save a custom trial separately so an existing suite stays reproducible. Include the scale assumptions behind any reconstruction from a photo.
3. Give the solver the robot's controls, sensors and current assignment. Keep the simulator, grader and future assignments outside the solver environment.
4. Inspect a replay. Check that doing nothing earns no progress and that a successful run actually meets the goal.
5. Report the seed, clock, time budget and trial configuration. Label scripted demonstrations and keep them out of real-time scores.

Before sharing, review the output for credentials, private photos, host details and solver logs.
