---
name: rtb-new-arena
description: Author a multi-robot cooperative or competitive N-robot RTB arena (race, relay, tag, ctf, sumo, koth, escort, pursuit, shared_carry, cooperative_all) with world-shaped radio and OpenSkill tournaments.
---

# RTB Skill: New Multi-Robot Arena

Build a multi-robot cooperative or competitive N-robot arena and run rotated OpenSkill tournaments.

## Workflow

1. **Choose roster topology & template:**
   - Topologies (`rtb/core/roster.py`): `per_robot`, `per_team`, or `fleet` (1 solver box driving N robots).
   - Data-driven templates (`rtb/arena/templates.py`): `race`, `relay`, `tag`, `ctf`, `sumo`, `koth`, `escort`, `pursuit`, `shared_carry`, `cooperative_all`, `last_standing`, `score_at_limit`.
   - World-shaped radio (`radio:`): `range_m`, `through_walls` (MuJoCo `mj_ray` LOS occlusion), `latency_ms`, `bandwidth_bps`, deterministic `loss_prob`.
2. **Verify & preview:**
   ```bash
   rtb check <arena.yaml>
   rtb see <arena.yaml> -o preview.png --view sheet
   ```
3. **Run rotated OpenSkill tournament & export card:**
   ```bash
   rtb tournament <arena_or_bench.yaml> --solvers house:reference,house:paced,house:idle --seeds 0,1 --out runs/tourney --json
   rtb card runs/tourney -o CARD.md --html CARD.html
   ```
   Or MCP `rtb_tournament`.
