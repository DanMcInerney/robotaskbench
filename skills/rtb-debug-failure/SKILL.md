---
name: rtb-debug-failure
description: Find out why an RTB trial failed, from what its checks say, pictures of it and its replay, and try again from a moment of it.
---

# Find out why a trial failed

1. **Read the autopsy:**
   ```bash
   rtb autopsy <trial_dir> --filmstrip diagnosis.png --json
   ```
   `headline` says how the run ended. Each of `steps` says whether it was met, the checks that were not (`unmet`: what each needed, the value it `reached`, the `best` it got and when) and what happened inside it (`events`: a thing dropped, a collision, a long stand, a person in the way, radio lost). Then `died` (robot programs that crashed), `wire` and `solver_stderr_tail`. For raw contacts and motor loads of the last seconds, read `world/physics.bin` (`rtb.record.capture.read_physics_dump`).
2. **Try again from just before it failed:**
   ```bash
   rtb fork <trial_dir>@<t_seconds> --solver auto --out runs/fork_fix --json
   ```
   `--solver` is `auto`, `house`, `still` or `policy://...`. Use `house` only for a case with a reference. A fork starts at a saved checkpoint. Check [what it restores](../../docs/reference.md#look-at-a-trial-and-change-it) before interpreting a result.
3. **Look at it, export it, or compare two runs:**
   ```bash
   rtb studio <trial_dir>          # <trial_dir>.studio.html
   rtb dev export <trial_dir>      # <trial_dir>.mcap, for Foxglove
   rtb diff <run_a> <run_b> --json
   ```
