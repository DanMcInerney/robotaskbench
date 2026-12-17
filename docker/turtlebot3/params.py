"""The parameters ROBOTIS's robot.launch.py hands its programs in temporary files, written once into the TurtleBot3 Burger's
robot image (docker/turtlebot3.Dockerfile), one file a program, as launch_ros would pass them (rtb/kits/turtlebot3_realtime.py):
robot_state_publisher's robot_description is the xacro output as launch_ros reads it, a YAML scalar whose lines fold into one,
with use_sim_time false; turtlebot3_node's namespace is empty.

    python3 params.py PREFIX OUT
"""

import sys
from pathlib import Path

import yaml


def main(prefix: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    files = {
        "robot_state_publisher": {"robot_description": yaml.safe_load((prefix / "robot_description.urdf").read_text(encoding="utf-8")),
                                  "use_sim_time": False},
        "turtlebot3_node": {"namespace": ""},
    }
    for name, values in files.items():
        (out / f"{name}.params.yaml").write_text(yaml.safe_dump({"/**": {"ros__parameters": values}}), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
