---
name: rtb-new-team
description: Put several robots in one RTB world, as a team with one goal, a race of any number, or a match of two, each with its own AI and a radio that walls and distance cut.
---

# Several robots in one world

1. **Name the robots** in the case's `roster:`, each with an `id`, a `robot` and a `spawn`. An AI of its own drives each.
2. **Give the goal:**
   - a team: one `success:` for the case, met by all together (`all:` of each robot's part);
   - a race: a `success:` in each roster entry, and no other. The first to meet its own wins;
   - a match of two alike, with mirror-fair starts: `match:` (`cases/versus/` has races and duels).
3. **Let them talk, or not:** `radio:` takes `range_m`, `through_walls` (a wall in the way cuts the link), `latency_ms` and `kbps`.
4. **Check, look, run:**
   ```bash
   rtb check <case.yaml>
   rtb see <case.yaml> -o preview.png --view sheet
   rtb run <case.yaml> --clock step_locked --solver still   # it loads and plays, with no Docker
   rtb run <case.yaml> --solver <image> --out runs/team
   ```
