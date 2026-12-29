"""What the suite's scripted clients' boxes are guaranteed (rtb/box/share.py): little, so that many fit at once."""

from __future__ import annotations

from rtb.box.share import Share

TEST_CLIENT = Share()
VIDEO_CLIENT = Share(cpus=2.0, memory_gb=4.0)  # decodes the robot's video (the Microduck's WebRTC)
BUSY_CLIENT = Share(cpus=2.0)  # its threads keep its task channel busy
