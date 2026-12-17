---
name: rtb-stress-test
description: Measure true physical generalization (World-Model Resilience Index, AUGC, breaking frontiers under mass, friction, wind and mid-episode shocks) and quantify Sim-to-Real Fidelity.
---

# RTB Skill: Physical Stress & Sim-to-Real Profiling

Separate open-loop memorizers from closed-loop controllers/world models and quantify sim-to-real fidelity against `--real` hardware runs.

## Workflow

1. **Create or select a task with milestones & realism:**
   ```bash
   rtb create "mobile manipulator opens lidded bin under lab realism with wind" -o ./my_task --json
   ```
   Or MCP `rtb_create`.
2. **Run multi-core physical stress sweep:**
   ```bash
   rtb stress ./my_task/case.yaml --axes mass,friction,wind,shock --seeds 0,1 -o stress.json --json
   ```
   Or MCP `rtb_stress`. Inspect `world_model_resilience_index` (0–100), `overall_augc`, per-axis `breaking_point`, and `classification` (`world_model_resilient` vs `fragile_or_memorized`).
3. **Quantify Sim-to-Real Fidelity against `--real` hardware logs:**
   ```bash
   rtb fidelity runs/sim_trial runs/real_trial --json
   ```
   Or MCP `rtb_fidelity` (trajectory RMSE/DTW, STL correlation, speed ratio, physics calibration hints).
4. **Generate shareable SVG Radar Card & Studio comparison:**
   ```bash
   rtb card runs/sim_trial -o CARD.md --html card.html --stress stress.json
   rtb studio runs/sim_trial --compare runs/real_trial --html compare.html --no-serve
   ```
