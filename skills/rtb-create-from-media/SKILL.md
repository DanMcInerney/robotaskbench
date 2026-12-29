---
name: rtb-create-from-media
description: Make a new RTB world and task from photos, a video or a description, for any robot, and prove that it can be done before a solver tries it.
---

# Make a world and a task from photos, a video or words

`docs/authoring.md` says how a world and a case are written. Keep everything the case names (`world.yaml`, models, pictures, a robot's folder) in the case's own folder and name it from there, `./like/this`.

1. **Look.** `rtb media inspect PHOTOS... -o DIR --json` puts photos and a video's frames on one sheet, `DIR/sheet.png`, and gives their colours as a world's `color:` takes them. Read from it the rooms and what connects them, the furniture, where the light comes from, what the task is about, what only looks like it, and where the robot stands. Say which sizes you guessed, and ask where a guess decides the task.
2. **Choose the robot.** It need not be in the photo. `rtb robots match WORDS` lists those that fit the words. One that RTB lacks is imported: `rtb robots import URDF_OR_MJCF --out DIR/robot`. For a bolted arm, `rtb robots workspace ROBOT --mount X,Y,Z --yaw DEG --points '{"cup": [X,Y,Z]}'` says what it reaches.
3. **Find the things.** `rtb assets search WORDS --online`, then `rtb assets fetch NAME`. A model of your own is `asset: ./mug.glb`.
4. **Write `world.yaml` and `case.yaml`.** For a tabletop, start from `suites/standard/worlds/dining_desk.yaml` and the cases of `suites/dexterity/`.
5. **Compare it with the photo.** `rtb see case.yaml -o look.png --azimuth A --elevation E --distance D --lookat X,Y,Z` draws it from where the photo was taken, `--view sheet` from all sides, `--view camera --pose X,Y,YAW --eval-checks` as the robot sees it from a place, with what the judge says there. Nothing floats, sinks in or flickers.
6. **Check it.** `rtb scene audit case.yaml` says what is in the way: things stuck in one another, no way through, out of reach, out of sight. `rtb prove case.yaml --soundness-only` shows that doing nothing earns nothing. With a reference in the case, `rtb prove case.yaml` shows that it can be done.
7. **Add it.** `rtb tasks add case.yaml`. From then on `rtb run ID` plays it. `rtb export bench.yaml -o task.rtb` packs it for someone else.
