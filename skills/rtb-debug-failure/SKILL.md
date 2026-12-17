---
name: rtb-debug-failure
description: Diagnose why an RTB trial failed using rtb autopsy, physics contact/torque dumps, diagnostic filmstrips, rtb studio, and time-travel rtb fork replay.
---

# RTB Skill: Debug a Failing Trial

Isolate the exact physical, check, or protocol root cause of any failed trial without ad-hoc probe scripts.

## Workflow

1. **Run root-cause autopsy + diagnostic filmstrip:**
   ```bash
   rtb autopsy <trial_dir> --filmstrip diagnosis.png --json
   ```
   Or MCP `rtb_autopsy`. Inspect `diagnosis` (`contact_stall`, `near_miss`, `safety_disqualified`, `claim_broken`, `never_moved`, `solver_error`, `limit_reached`), `physics.stall_pair`, `stl.lowest_final_leaves`, `wire`, and `solver_stderr_tail`.
2. **Time-travel fork right before the failure:**
   ```bash
   rtb fork <trial_dir>@<t_seconds> --solver house --out runs/fork_fix --json
   ```
   Or MCP `rtb_fork` (`--solver auto|house|still|policy://...`). Restores exact `mjSTATE_FULLPHYSICS` from `world/keyframes.mjstate` at `<t_seconds>` and replays forward.
3. **Inspect interactively, export, or diff:**
   ```bash
   rtb studio <trial_dir> --rrd trial.rrd --mcap trial.mcap --html studio.html --no-serve
   rtb diff <run_a> <run_b> --json
   ```
