# ALOHA joint motion

Ten episodes (0, 5, … 45) of [lerobot/aloha_static_cups_open](https://huggingface.co/datasets/lerobot/aloha_static_cups_open/tree/d793c969cf716001dcca18a0842c3d7e9de9e41b), a real ALOHA teleoperated at 50 Hz, published under the MIT licence. No images. Nothing in RTB was fitted to them.

`episodes.npz` holds one little-endian float32 array per episode, keyed by its number, of shape (400 frames, 2, 14): `observation.state`, then `action`, sorted by `frame_index`. Channels are the left arm's six joints in radians and its gripper from 0 (shut) to 1 (open), then the right's. RTB checks the file's hash before measuring.

`uv run rtb dev validate --kit aloha` starts each episode from its first recorded pose and then sends only the commands, to bare arms: no cup, no table.
