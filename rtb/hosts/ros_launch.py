"""What a ROS 2 launch file would start, captured instead of started: the launch is evaluated through ROS's own launch API (`LaunchService`, as `ros2 launch` runs it, with
the launch file's own defaults), each process's command is prepared as launch would exec it, and nothing is executed.
It runs on the system Python with ROS's setup sourced (the launch packages need its `lark`), never in RTB's venv, and
imports nothing of RTB's:

    /usr/bin/python3 -P rtb/hosts/ros_launch.py LAUNCH_FILE OUT_DIR [--absent PACKAGE ...]

It writes OUT_DIR/launch.json: `code`, the launch's own exit code, and `processes`, in the order launch starts them,
each with
- `name`, launch's name for the process (the executable's file name and a count);
- `package`, a launch_ros Node's package (None for a plain process);
- `cmd`, the argv; `cwd`;
- `env`, what launch sets beyond its own environment (empty when it sets nothing; a variable it removes is None);
- `emulate_tty`, whether launch would give the process a pty (by default it gives pipes).

The parameter files launch_ros writes to the temporary directory for one run (`launch_params_*`) are copied to
OUT_DIR/params/, each named by its content's SHA-256 (16 hex digits), and the argv names the copy: so a capture is the
same in every run, and its commands run as they are. A package declared with `--absent` (one an image leaves out on
purpose) gives its executable as `ABSENT:<package>/<executable>`. A declared package that is found, any other package
that is not, or a launch that fails, ends the capture with an error.

The Pupper's launch table (docker/pupper.Dockerfile) is its user.
"""

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import launch
from ament_index_python.packages import PackageNotFoundError
from launch.actions import ExecuteLocal, IncludeLaunchDescription
from launch.conditions import evaluate_condition_expression
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.utilities import normalize_to_list_of_substitutions, perform_substitutions
from launch_ros.substitutions import ExecutableInPackage

ABSENT = "ABSENT:"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("launch_file")
    ap.add_argument("out", type=Path)
    ap.add_argument("--absent", action="append", default=[], metavar="PACKAGE",
                    help="a package left out of this image on purpose")
    a = ap.parse_args()
    params = a.out / "params"
    params.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.gettempdir())
    processes, absent_seen = [], set()

    find = ExecutableInPackage.perform

    def perform(self, context):  # an absent package's executable, by name
        try:
            return find(self, context)
        except PackageNotFoundError:
            package = perform_substitutions(context, self.package)
            if package not in a.absent:
                raise
            absent_seen.add(package)
            return f"{ABSENT}{package}/{perform_substitutions(context, self.executable)}"

    def stable(arg: str) -> str:  # launch_ros's temporary parameter file, as its content-named copy
        path = Path(arg)
        if path.parent != temp or not path.name.startswith("launch_params_"):
            return arg
        data = path.read_bytes()
        copy = params / f"{hashlib.sha256(data).hexdigest()[:16]}.yaml"
        copy.write_bytes(data)
        return str(copy)

    def capture(self, context):  # ExecuteLocal.execute, which prepares the process and starts nothing
        self.prepare(context)
        d = self.process_description
        env = {k: v for k, v in d.final_env.items() if os.environ.get(k) != v}
        env.update({k: None for k in os.environ if k not in d.final_env})
        tty = self.emulate_tty  # as ExecuteLocal decides it when it starts the process
        if "emulate_tty" in context.launch_configurations:
            tty = evaluate_condition_expression(
                context, normalize_to_list_of_substitutions(context.launch_configurations["emulate_tty"]))
        package = getattr(self, "node_package", None)
        processes.append({
            "name": d.final_name,
            "package": None if package is None else perform_substitutions(
                context, normalize_to_list_of_substitutions(package)),
            "cmd": [stable(str(x)) for x in d.final_cmd], "cwd": d.final_cwd, "env": env, "emulate_tty": bool(tty)})

    ExecutableInPackage.perform = perform
    ExecuteLocal.execute = capture
    service = launch.LaunchService(argv=[], noninteractive=True)
    service.include_launch_description(IncludeLaunchDescription(PythonLaunchDescriptionSource(a.launch_file)))
    code = service.run()
    (a.out / "launch.json").write_text(json.dumps({"code": code, "processes": processes}, indent=1) + "\n",
                                       encoding="utf-8")
    if code != 0:
        print(f"ros_launch: {a.launch_file} failed (code {code})", file=sys.stderr)
        return 1
    found = sorted(set(a.absent) - absent_seen)
    if found:
        print(f"ros_launch: declared absent, but the launch found or never asked for: {found}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
