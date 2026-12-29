"""RTB's stand-in for `pyrealsense2`: stretch_body imports it at its top, and uses it only to open a camera with no ROS,
which this robot has none of: its cameras are on their ROS topics (rtb/kits/realsense_feed.py)."""


def __getattr__(name: str):
    raise AttributeError(f"pyrealsense2.{name}: no RealSense is on this computer's USB (RTB's stand-in)")
