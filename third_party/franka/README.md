# Franka's description of the Franka Research 3

From [franka_description](https://github.com/frankarobotics/franka_description) 2.9.0
(`7aeeddc449edf8d62b594f9e36a81da53e7796f9`), Apache-2.0: `LICENSE` and `NOTICE` are Franka's. It is of the arm Franka
sells, v2.1 (`fr3v2_1`), and of its white hand. `rtb/robots/franka_fr3/body.py` makes RTB's body of it, and the arm's
controller reads the same URDF.

| File | Franka's | Changed |
| --- | --- | --- |
| `fr3v2_1.urdf` | The release's own file, sha256 `4bd0a499879b1a324421a30bb9b527dceb51f34a252e165d89e04fc319d5b759` | No |
| `collision/link0.stl` to `link7.stl` | `meshes/robots/fr3v2_1/collision/` | No |
| `collision/hand.stl` | `meshes/robot_ee/franka_hand_white/collision/` | No |
| `visual/link*.obj` | `meshes/robots/fr3v2_1/visual/*.dae` | Yes |
| `visual/hand_*.obj`, `visual/finger_*.obj` | `meshes/robot_ee/franka_hand_white/visual/*.dae` | Yes |

**The changes.** Each visual mesh is split by its material into the colours `body.py` paints (white, dark, metal, red,
light). The printed marks, axis numbers and arrows are left out. The larger parts have fewer triangles, by Blender's
Decimate. No shape was moved or scaled.
