---
name: rtb-task-from-photo
description: Build and verify a tabletop sorting or dinner task from an overhead photo or a reviewed layout.
---

# Tabletop photo workflow

1. Inspect the photo with `rtb media inspect <photo> --json`. The robot need not be visible. Select it from the request with `rtb robots match "Use a B601 DM arm" --json` or use the requested package. Check the proposed mount and reach against the table.
2. For overhead photos of colored objects and a blue tray, run the following command or MCP `rtb_scene_from_desk`.

   ```bash
   rtb scene from-desk <photo.png|layout.yaml> -o scene --name desk --robot so101 --json
   ```

   Show the returned detections, scale assumptions, fitted positions, mount and goal. Ask for missing measurements, ambiguous identities and the intended destination. Stop on a draft. Edit the returned layout and rerun with the reviewed YAML. For silverware use a reviewed `task: dinner` layout and `--robot b601` as in the README. General scenes use `skills/rtb-create-from-media/SKILL.md`.
3. Check the bench, audit the case and show the rendered preview for review before proof or registration.

   ```bash
   rtb check scene/desk_case_bench.yaml --require-runnable --json
   rtb scene audit scene/desk_case.yaml --json
   rtb see scene/desk_case.yaml -o scene/preview.png --view sheet --json
   ```

4. Run the case and inspect the result. A soundness-only proof checks negative controls. It cannot establish that a solver can complete the task.

   ```bash
   rtb prove scene/desk_case.yaml --soundness-only -o scene/proof.json
   rtb run scene/desk_case.yaml --clock step_locked
   ```

   Register with `rtb tasks add scene/desk_case.yaml` when requested. Share the project with `rtb export scene/desk_case_bench.yaml -o desk.rtb`.
