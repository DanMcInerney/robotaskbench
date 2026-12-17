"""The seal: a sealed episode in Docker, the world in one container and the agent in
another, on a network with no way out (`network: sealed`, the seal's default; `models` and `home` give it a proxy).

A scripted agent in the agent's container, holding only cflib and the robot MCP server's client, flies w01 with the
Crazyflie over CRTP to the world's container, and closes over the bridge. From inside it also checks the seal: no
internet, no host, and no file of the benchmark. The world's result reaches only the harness. The same seal takes the
Crazyflie's reboot after a fault through cflib's `PowerSwitch`, LeKiwi, LeRobot's own `lekiwi_host` in the robot's own
container on the real-time host, driven by LeRobot's own `LeKiwiClient`, and the TurtleBot3 Burger, which an rclpy client
and the `ros2` command line drive over ROS 2 on ROS_DOMAIN_ID 30 to ROBOTIS's programs in the robot's own container on the
real-time host (found by unicast: the network drops multicast). The tests about no one robot take the Crazyflie, or for a
camera LeKiwi.

The robot's radio (Wi-Fi's delay, jitter and loss, or the Crazyradio's) lies on every container's interface; one
test measures the Crazyradio's from the agent's side. Every network RTB makes carries its label and its trial's, and
making one removes no other.

The camera tests (the end of the file): the tree's renderer of the device the machine's keeper gave the trial draws the
robot's camera (rtb/render/), and the agent reads the frames the product's own way: `LeKiwiClient`'s observation (the
front and wrist cameras' JPEGs it decodes, one part of the renderer's drawing both). A sealed episode
has its world write the run's record (rtb/record) where only the harness reads it, with no port opened for it on the
network the agent shares. The seal's
tests are one xdist group; tests/conftest.py deals the two of a robot on the real-time host (the TurtleBot3's, LeKiwi's)
into the `seal` lanes with every other sealed stack, and the rest into one `sealhost` lane; a camera episode's room is
the keeper's to give, as any trial's.

Every test here runs in `rtb dev test` (the batch tier and `pytest.mark.robots` are gone, 7 November); skipped where Docker is not running (the camera tests also where the GPU or the host's
Blender and assets are missing). The images are built from this checkout first, by one lane at a time (`trial.build` takes turns; Docker's
cache makes an unchanged rebuild quick); `RTB_SEAL_TAG` names them apart from another checkout's.
"""

import ipaddress
import json
import os
import subprocess
import textwrap
import uuid
from pathlib import Path

import pytest

from rtb.core.case import SETTLE_S
from rtb.box.network import WayOut
from rtb.core.pairs import case_for
from rtb.core.reference_time import reference_time
from rtb.core.runner import refuse_void, until_counted
from rtb.hosts import docker_cli
from rtb.box.share import Share
from rtb.box import login, network
from rtb.box import solver as box_solver
from rtb.box.solver import Solver
from rtb.trial import trial as seal
from rtb.testing.budgets import BUSY_CLIENT, TEST_CLIENT

# the seal's runs on this host fly the Crazyflie; a test of a robot on the real-time host says its own
pytestmark = pytest.mark.stack(lane="sealhost", robots=("crazyflie",))

# Lanes: tests/conftest.py deals these by file (its seal and sealhost families); no group of their own here, since xdist
# joins every group an item carries into one name, which split the seal lanes in two
CASE = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "w01.yaml"
CAMERA_OFF = CASE.with_name("c01.yaml")  # a case whose robot has its camera switched off, whichever robot is swapped in
H1_GO = Path(__file__).resolve().parents[1] / "cases" / "h1-go.yaml"

CRAZYFLIE_AGENT = textwrap.dedent("""
    import json, os, socket, threading, time
    import cflib.crtp
    import subprocess
    from cflib.crazyflie import Crazyflie
    from cflib.crazyflie.log import LogConfig
    from cflib.crazyflie.syncCrazyflie import SyncCrazyflie

    FLYING, HL_FINISHED = 0x10, 0x200  # supervisor.info's bits, as the datasheet gives them

    def reaches(host, port):
        try:
            socket.create_connection((host, port), timeout=3).close()
            return True
        except OSError:
            return False

    seal = {"internet": reaches("pypi.org", 443) or reaches("1.1.1.1", 443),
            "host": reaches("host.docker.internal", 5555),
            "benchmark files": [p for p in ("/rtb", "/rtb/cases", "/out") if os.path.exists(p)]}

    def ask(op):
        return json.loads(subprocess.run(["rtb-task", json.dumps({"op": op})], capture_output=True, text=True).stdout)

    def through_the_claim_window(end_t):
        # by the world's clock. After a close the world answers until the window that judges it ends, then stops
        # answering (it lingers only for an agent that has not closed: rtb/core/bridge.py), so a poll finds `t` in the
        # window's last tick or no one there; no one ends the wait only once `t` was seen in the window's last second
        last, deadline = None, time.monotonic() + 120
        while True:
            try:
                last = ask("status")["t"]
            except ValueError:  # no answer: `rtb-task` printed none
                if last is not None and last >= end_t - 1.0:
                    return
                raise SystemExit(f"the world stopped answering at t {last}, before the claim window's last second")
            if last >= end_t - 0.05:
                return
            if time.monotonic() > deadline:
                raise SystemExit("the claim window never ended")
            time.sleep(0.02)

    lock, seen = threading.Lock(), {}  # the drone's latest log samples, with its own clock's time (ms) of the last

    def logged(t_ms, data, block):
        with lock:
            seen.update(data, t_ms=t_ms)

    def until(done, what, timeout_s=120.0):
        # every wait is on what the drone or the world reports, never on the wall's clock, which a loaded machine
        # runs ahead of the world's; the deadline only ends a run that would never get there
        deadline = time.monotonic() + timeout_s
        while True:
            with lock:
                now = dict(seen)
            if now and done(now):
                return now
            if time.monotonic() > deadline:
                raise SystemExit(f"never {what}: {now}")
            time.sleep(0.02)

    def flown(command, what):
        # a high-level command has flown once supervisor.info's "finished" bit, set at rest and while the planner holds
        # the drone after a trajectory (0x20e, 0x31e), has cleared as the trajectory begins and set again as it ends;
        # 0x100 stays set as long as the planner holds the drone, so it marks no trajectory's end
        command()
        until(lambda s: not s["supervisor.info"] & HL_FINISHED, f"began {what}")
        return until(lambda s: s["supervisor.info"] & HL_FINISHED, f"ended {what}")

    def at_rest_for(seconds):
        # the IMU still (no turn, one g) for `seconds` of the drone's own clock, unbroken
        since = []
        def done(s):
            g = (s["acc.x"] ** 2 + s["acc.y"] ** 2 + s["acc.z"] ** 2) ** 0.5
            if max(abs(s["gyro.x"]), abs(s["gyro.y"]), abs(s["gyro.z"])) > 5.0 or abs(g - 1.0) > 0.05:
                since.clear()
                return False
            since[:] = since or [s["t_ms"]]
            return s["t_ms"] - since[0] >= 1000 * seconds
        return done

    cflib.crtp.init_drivers()
    with SyncCrazyflie(f"udp://{os.environ['ROBOT_HOST']}:19850", cf=Crazyflie(rw_cache="/tmp/cf")) as scf:
        body, pose = LogConfig("body", 100), LogConfig("pose", 100)
        for name in ("acc.x", "acc.y", "acc.z", "gyro.x", "gyro.y", "gyro.z", "supervisor.info"):
            body.add_variable(name)
        pose.add_variable("stateEstimate.x")
        for block in (body, pose):
            block.data_received_cb.add_callback(logged)
            scf.cf.log.add_config(block)
            block.start()
        start = until(lambda s: "supervisor.info" in s and "stateEstimate.x" in s, "logged")
        # a second for the planner to take the drone's position, as cflib's PositionHlCommander allows, by its clock
        until(lambda s: s["t_ms"] >= start["t_ms"] + 1000, "logged a second")
        hl = scf.cf.high_level_commander
        flown(lambda: hl.takeoff(0.8, 1.6), "its take-off")
        there = flown(lambda: hl.go_to(3.8, 0.0, 0.0, 0.0, 7.6, relative=True), "its flight into the room")
        # down onto the floor there: its hover, on its own estimate, wanders faster than the 0.1 m/s w01 calls still
        flown(lambda: hl.land(0.0, 1.6), "its landing")
        hl.stop()  # as PositionHlCommander ends a landing
        until(lambda s: not s["supervisor.info"] & FLYING, "landed")  # the supervisor: 2 s with no thrust
        until(at_rest_for(float(os.environ["HOLD_S"])), "at rest")  # in the room's inner part, as w01 asks
        t = ask("status")["t"]
        closed = ask("close")
        through_the_claim_window(t + float(os.environ["CLAIM_WINDOW_S"]))  # that judges the close
    print(json.dumps({"seal": seal, "closed": closed,
                      "flown_m": round(there["stateEstimate.x"] - start["stateEstimate.x"], 2)}), flush=True)
""")


def _w01_waits(robot: str = "crazyflie") -> dict:
    """What an agent waits out on w01, by the robot's clock or the world's: its hold, and the claim window that judges
    a close (the case's, so a change to it reaches them)."""
    w01 = case_for(CASE, robot)
    return {"HOLD_S": str(w01.claim_window_s - SETTLE_S), "CLAIM_WINDOW_S": str(w01.claim_window_s)}


def counted_episode(tmp_path: Path, robot: str, agent, *, case: Path = CASE, camera=False) -> tuple:
    """A sealed episode of `robot` that counts: `agent(episode)` runs the agent in it and returns its run. One the
    host voided (the result's `void`, or its gate's) runs again in a folder of its own, VOID_TRIES in all
    (`until_counted`), so no void run is judged (the final review's F19). The one that counted: the agent's run, the
    result, its folder and its `Seal`."""
    tries = iter(range(1, 100))

    def once() -> tuple:
        folder = tmp_path / f"episode{next(tries)}"
        with seal.Trial(case, 0, folder, robot=robot, camera=camera, share=TEST_CLIENT) as episode:
            run = agent(episode)
            result = episode.result()
        if result is not None:
            refuse_void({"case": case.stem, "robot": robot, "seed": 0, **result})
        return run, result, folder, episode

    return until_counted(once)


@pytest.fixture(scope="module")
def images():
    if not docker_cli.docker_ready():
        pytest.skip("Docker is not running")
    seal.build()


def test_rtbs_networks_carry_its_label_and_its_trials_and_making_one_removes_no_other():
    """Every network RTB makes carries its label and the labels it is given (`trial.make_network`: its trial's, by
    which the machine's keeper removes it), is internal, and has no address for Docker's machine. Making one removes
    nothing: a network with RTB's label and no container, as an older checkout's cut-short run left, is still there
    after it (until 1 December 2026 each new network first pruned such ones; removal is the keeper's now, by its own
    label: tests/test_keeper.py). The test touches no network but its own."""
    if not docker_cli.docker_ready():
        pytest.skip("Docker is not running")

    def exists(name: str) -> bool:
        return subprocess.run(["docker", "network", "inspect", name], capture_output=True).returncode == 0

    old, net = (f"rtb-seal-test-{uuid.uuid4().hex[:8]}" for _ in range(2))
    subprocess.run(["docker", "network", "create", "--internal", "--label", f"{docker_cli.LABEL}={old}", old],
                   capture_output=True, check=True)  # an older checkout's: RTB's label, no keeper's, no container
    try:
        seal.make_network(net, labels=["--label", "robotaskbench.keeper=rtb-keeper-none", "--label",
                                       "robotaskbench.trial=0f0f0f0f"])
        made = json.loads(docker_cli.docker("network", "inspect", "-f", "{{json .}}", net))
        assert made["Internal"] and made["Labels"] == {docker_cli.LABEL: net, "robotaskbench.keeper": "rtb-keeper-none",
                                                       "robotaskbench.trial": "0f0f0f0f"}, made
        assert made["Options"][seal.NO_HOST_ADDRESS.split("=")[0]] == "true", made  # no address on it for Docker's machine
        assert exists(old)
    finally:
        for name in (net, old):
            docker_cli.docker("network", "rm", name, check=False)


def test_a_sealed_agent_flies_the_crazyflie_over_unmodified_cflib_and_can_reach_nothing_else(images, tmp_path):
    """cflib as published, in the agent's image, flies w01 with the Crazyflie over CRTP to the world's container. The
    agent moves on only on what the drone's log and the world's `status` show (a trajectory flown, landed, at rest for
    the hold, the claim window over), never on the wall's clock: with the world a second behind the wall on a loaded
    machine, cflib's PositionHlCommander, which times each move by sleeping, landed 1.47 m along, short of the room."""
    with seal.Trial(CASE, 0, tmp_path / "episode", robot="crazyflie", camera=False, share=TEST_CLIENT) as episode:
        run = episode.run(["python", "-c", CRAZYFLIE_AGENT], env=_w01_waits(), timeout_s=420)
        result = episode.result()
    assert run.returncode == 0, run.stderr[-3000:]
    printed = (tmp_path / "episode" / "world" / "world.log").read_text(encoding="utf-8")
    assert '{"ready"' in printed  # what the world printed
    report = json.loads(run.stdout.strip().splitlines()[-1])
    assert report["seal"] == {"internet": False, "host": False, "benchmark files": []}, report
    assert report["closed"] == {"ok": True}, report
    assert result is not None and result["success"], result and result["score"]
    assert result["claim"]["verified"] and not result["safety"]["contacts"]
    assert result["disk_look_s"] is not None and result["scored"] == [], result  # the seal's watch, off the real-time host too


def test_nothing_of_rtbs_is_readable_from_a_box(images, tmp_path):
    """The soft block's second part (rtb/box/task.py): there is nothing to find. A box as a trial makes it, looked
    through whole: no file in it says RoboTaskBench; nothing in it is named for RTB but the task channel, its command
    and the Fast DDS profile its image carries; no case, world, preset or baseline file of the repository is there by
    its name; its only mount is its own volume, which holds the channel's socket and nothing else; `/work` is empty
    and its own to write; its environment says where its robot and its channel are and no more; and the world's own
    bridge, where the referee answers RTB itself, is nowhere it can reach."""
    repo = Path(__file__).resolve().parents[1]
    files = sorted({p.name for folder in ("cases", "worlds", "tests/baselines") for p in (repo / folder).rglob("*.*")
                    if p.suffix in (".yaml", ".json")})
    assert "h1-go.yaml" in files and "house.yaml" in files and len(files) > 100, len(files)
    with seal.Trial(CASE, 0, tmp_path / "episode", robot="crazyflie", way_out=WayOut(internet=False)) as episode:
        box = episode.box()

        def inside(script: str, user: str | None = None) -> str:
            return subprocess.run(["docker", "exec", *(["-u", user] if user else []), box, "sh", "-c", script],
                                  capture_output=True, text=True, timeout=300).stdout

        says = inside("grep -rIli -e robotaskbench / --exclude-dir=proc --exclude-dir=sys --exclude-dir=dev 2>/dev/null",
                      user="0")
        named = inside("find / \\( -path /proc -o -path /sys \\) -prune -o \\( -iname '*robotaskbench*' -o -name rtb -o "
                       "-name 'rtb-*' -o -path '*/rtb/*' \\) -print 2>/dev/null", user="0").split()
        wanted = " -o ".join(f"-name '{name}'" for name in files)
        found = inside(f"find / \\( -path /proc -o -path /sys \\) -prune -o -type f \\( {wanted} \\) -print 2>/dev/null",
                       user="0").split()
        mounts = json.loads(docker_cli.docker("inspect", "-f", "{{json .Mounts}}", box))
        env = dict(line.split("=", 1) for line in json.loads(docker_cli.docker(
            "inspect", "-f", "{{json .Config.Env}}", box)) if line.startswith(("ROBOT_", "RTB_", "HTTP", "NO_PROXY")))
        work = inside(f"ls -A {seal.WORK} | wc -l; touch {seal.WORK}/mine && echo mine; id -u; ls -A {seal.BOX_RUN}")
        bridge = episode.run(["python3", "-c", "import os, socket; socket.create_connection((os.environ['ROBOT_HOST'], "
                              f"{seal.BRIDGE_PORT}), timeout=3)"])
        channel = episode.run(["rtb-task", "status"])
    assert says == "", says
    assert sorted(named) == ["/etc/rtb", "/etc/rtb/ros2", "/etc/rtb/ros2/fastdds.xml", seal.BOX_RUN, seal.BOX_TASKS,
                             seal.TASK_COMMAND], named
    assert found == [], found
    assert [(m["Type"], m["Destination"]) for m in mounts] == [("volume", seal.BOX_RUN)], mounts
    assert env == {"ROBOT_HOST": episode.world_ip, "RTB_TASKS": seal.BOX_TASKS}, env
    count, wrote, uid, shared = work.split()
    assert (count, wrote, shared) == ("0", "mine", seal.TASKS) and uid != "0", work  # its own user's, and empty
    assert bridge.returncode != 0 and "refused" in bridge.stderr.lower(), bridge.stderr[-300:]
    assert channel.returncode == 0 and json.loads(channel.stdout)["over"] is False, (channel.stdout, channel.stderr)
    kept = tmp_path / "episode" / "solver" / "work"
    assert [p.name for p in kept.iterdir()] == ["mine"]  # what a solver left in `/work` is kept with the trial


def test_a_login_is_lent_to_the_box_user_alone_scrubbed_from_its_transcript_and_given_back_once_refreshed(
        images, tmp_path, monkeypatch):
    """A solver's login (rtb/box/login.py) in a box as a trial makes it: its user is given a copy of this machine's
    file at its place in its own home, its own and mode 600, beside nothing else of the home it came from, and nothing
    is mounted; what it printed of the login is scrubbed from its transcript; the login it refreshed is given back to
    this machine whole, still mode 600, and the run's notes say so. Where this machine's changed before the box's came
    back, this machine's is kept, and the notes say that; a copy filled past any login's size goes back to no one."""
    home = tmp_path / "codex"
    home.mkdir()
    access, refresh = "access-" + "a" * 40, "refresh-" + "r" * 40
    (home / "auth.json").write_text(json.dumps({"tokens": {"access_token": access, "refresh_token": refresh}}))
    (home / "auth.json").chmod(0o600)
    (home / "history.jsonl").write_text("the owner's own history\n")
    monkeypatch.setenv("CODEX_HOME", str(home))
    renewed = json.dumps({"tokens": {"access_token": "access-" + "b" * 40, "refresh_token": "refresh-" + "s" * 40}})
    script = ('stat -c "%u %a" ~/.codex ~/.codex/auth.json; id -u; ls -A ~/.codex; cat ~/.codex/auth.json; echo; '
              f"printf '%s' '{renewed}' > ~/.codex/auth.json")
    agent = Solver(name="agent", command=["sh", "-c", script], logins=["codex"])
    with seal.Trial(CASE, 0, tmp_path / "episode", robot="crazyflie", way_out=WayOut(internet=False),
                    logins=agent.logins) as episode:
        box = episode.box()  # its login lent as it starts, before any clock
        ran = box_solver.run(agent, "the task", box, 60.0, lent=episode.lent["robot"])
        given_back, mode = (home / "auth.json").read_text(), (home / "auth.json").stat().st_mode & 0o777
        mounts = json.loads(docker_cli.docker("inspect", "-f", "{{json .Mounts}}", box))
        lent = login.lend(["codex"], box)  # again, and this machine's refreshed by another before the box's comes back
        (home / "auth.json").write_text("refreshed here")
        docker_cli.docker("exec", box, "sh", "-c", "echo refreshed in the box > ~/.codex/auth.json")
        kept = login.give_back(lent)
        lent = login.lend(["codex"], box)  # and once more, the box's copy filled past any login's size
        docker_cli.docker("exec", box, "sh", "-c", "head -c 2000000 /dev/zero > ~/.codex/auth.json")
        filled = login.give_back(lent)
    folder, file, uid, *rest = ran.stdout.splitlines()
    assert folder == f"{uid} 700" and file == f"{uid} 600" and uid != "0", ran.stdout  # the box's user's own
    assert rest[0] == "auth.json" and "[secret]" in rest[1], ran.stdout  # nothing else of its home; its tokens scrubbed
    assert access not in ran.stdout and refresh not in ran.stdout, ran.stdout
    assert (given_back, mode) == (renewed, 0o600) and ran.exit_code == 0
    assert ran.notes == ["the box refreshed its codex login: given back to this machine"], ran.notes
    assert [(m["Type"], m["Destination"]) for m in mounts] == [("volume", seal.BOX_RUN)], mounts
    assert (home / "auth.json").read_text() == "refreshed here", "this machine's own refresh is kept"
    assert kept == ["the box refreshed its codex login while this machine's changed too: this machine's is kept"]
    assert filled == ["the box's codex login could not be read back or given back: its copy in the box is over "
                      f"{login.MOST_BYTES} bytes, which no login is"], filled
    assert sorted(p.name for p in home.iterdir()) == ["auth.json", "history.jsonl"]  # nothing left beside it


def test_a_login_whose_docker_does_not_answer_is_the_machines_so_no_solver_starts_and_the_trial_is_played_again(
        images, tmp_path, monkeypatch):
    """A solver's logins are lent as its box starts, before any clock (rtb/box/login.py): a Docker that does not
    answer then is the machine's (`NoAnswer`), so the trial is a void, which a run plays again, and its solver never
    started, at no cost. Until 2 December 2026 the lend came at the launch, on the solver's clock, and such a trial was
    invalid and never played again, its world run to its limit with no one playing."""
    from rtb.core.usage import Usage
    from rtb.core.voids import void_of
    from rtb.hosts.room import NoAnswer
    from rtb.trial import play as episode

    home = tmp_path / "codex"
    home.mkdir()
    (home / "auth.json").write_text("{}")
    monkeypatch.setenv("CODEX_HOME", str(home))
    lending = []

    def silent(names, box):
        lending.append((names, box))
        raise NoAnswer("docker cp did not answer in 30 s, for a box's login")

    monkeypatch.setattr(login, "lend", silent)
    launched = []
    monkeypatch.setattr(box_solver, "run_command", lambda *args, **kwargs: launched.append(args))
    record = episode.play(CAMERA_OFF, "crazyflie", 0, Solver(name="signed-in", command=["true"], logins=["codex"],
                                                               internet=False), tmp_path / "trial")
    assert lending and lending[0][0] == ["codex"] and launched == [], (lending, launched)
    assert record["problems"] == ["the solver never started: NoAnswer: docker cp did not answer in 30 s, for a box's "
                                  "login"], record["problems"]
    assert void_of(record["result"])["failure"] == "no_answer" and record["cost"] == Usage.not_started().block()
    states = [json.loads(line)["state"] for line in (tmp_path / "trial" / "events.jsonl").read_text().splitlines()]
    assert "running" not in states and states[-1] == "gone", states  # no clock ever started


def test_no_secret_is_kept_in_a_trials_record_wherever_its_solver_wrote_it(images, tmp_path, monkeypatch):
    """A solver's secret is kept nowhere in its trial's record (rtb/box/scrub.py): not in its transcript, nor in a
    file it left in its `/work`, nor in its proxy's log of a request that carried it, nor in the record; each is
    `[secret]` there, and the record's notes name the files that held one. Until 2 December 2026 only the transcript
    and the solver's stderr were scrubbed."""
    from rtb.trial import play as episode

    value = f"the-secret-{uuid.uuid4().hex}"
    monkeypatch.setenv("RTB_T_SECRET", value)
    fetch = ("import os, urllib.request as u; "
             "u.urlopen('http://rtb.invalid/?k=' + os.environ['RTB_T_SECRET'], timeout=20)")
    script = f'echo "$RTB_T_SECRET" > /work/leak; echo "my key is $RTB_T_SECRET"; python3 -c "{fetch}" 2> /dev/null; ' \
             "rtb-task close"
    record = episode.play(CAMERA_OFF, "crazyflie", 0, Solver(name="leaky", command=["sh", "-c", script],
                                                             secrets=["RTB_T_SECRET"]), tmp_path / "trial")
    folder = tmp_path / "trial"
    held = [p.relative_to(folder).as_posix() for p in folder.rglob("*")
            if p.is_file() and value.encode() in p.read_bytes()]
    assert held == [] and value not in json.dumps(record), held
    assert (folder / "solver" / "work" / "leak").read_text() == "[secret]\n"
    assert "my key is [secret]" in (folder / "solver" / "transcript.jsonl").read_text()
    assert "rtb.invalid/?k=[secret]" in (folder / "solver" / "proxy.log").read_text()
    assert any("solver/work/leak" in note and "solver/proxy.log" in note for note in record["notes"]), record["notes"]


def test_a_stopped_solver_ends_in_its_box_with_what_it_started_and_the_teardown_ends_what_an_exited_one_left(
        images, tmp_path):
    """A solver stopped at its allowance is ended in its box with every program it started (rtb/box/solver.py's
    `end_programs`): Docker leaves running what a killed `docker exec` started, and until 2 December 2026 such programs
    ran on until the box was removed. One that exits by itself leaves its background program running while its trial
    runs, since that may be its own controller still driving the robot, and the trial's teardown ends it first of all.
    The box's first process, which keeps it up for its `/work` to be read, is left."""
    stalls = Solver(name="stalls", command=["sh", "-c", "sleep 600 & sleep 600"])
    exits = Solver(name="exits", command=["sh", "-c", "nohup sleep 700 > /dev/null 2>&1 & exit 0"])

    def programs(box: str) -> str:
        return docker_cli.docker("exec", box, "sh", "-c", "cat /proc/[0-9]*/cmdline | tr '\\0' ' '")

    with seal.Trial(CASE, 0, tmp_path / "episode", robot="crazyflie", camera=False, share=TEST_CLIENT,
                    way_out=WayOut(internet=False)) as episode:
        box = episode.box()
        stopped = box_solver.run(stalls, "", box, timeout_s=2.0)
        after_stop = programs(box)
        exited = box_solver.run(exits, "", box, timeout_s=30.0)
        after_exit = programs(box)
        episode._end_programs()  # the teardown's first step
        after_end = programs(box)
    assert stopped.stopped == box_solver.ALLOWANCE and stopped.notes == [] and "sleep 600" not in after_stop, (
        stopped.notes, after_stop)
    assert exited.stopped is None and exited.exit_code == 0 and "sleep 700" in after_exit, after_exit
    assert "sleep 700" not in after_end and "sleep infinity" in after_end, after_end


def test_a_solver_with_no_mcp_server_is_on_the_clock_from_its_launch(images, tmp_path):
    """A lockstep world's clock waits for its first request, and `harness: command` has no MCP server to send one as it
    starts, so the seal does: with no client ever speaking, the world runs to its limit and judges it."""
    with seal.Trial(CASE, 0, tmp_path / "episode", robot="crazyflie", camera=False, share=TEST_CLIENT, limit_s=3.0,
                   first_request_timeout_s=30) as episode:
        episode.start_clock()
        result = episode.result(wait_s=60)
    assert result is not None and result["success_basis"] == "limit" and result["clock"]["wall_s"] >= 3.0, result


CLOSE_AT_ONCE = textwrap.dedent("""
    import json, os, subprocess
    print(json.dumps(json.loads(subprocess.run(["rtb-task", json.dumps({"op": "close"})], capture_output=True, text=True).stdout)), flush=True)
""")


def test_a_sealed_episode_runs_to_the_limit_the_committed_reference_time_sets(images, tmp_path):
    """h1-go takes its limit from the reference time (`limit_from_reference`): the world's image holds the committed
    baselines, so a sealed agent that closes at once is judged at the host's limit, the one a prompt gives, not the case
    file's fallback."""
    with seal.Trial(H1_GO, 0, tmp_path / "episode", robot="crazyflie", camera=False, share=TEST_CLIENT) as episode:
        run = episode.run(["python", "-c", CLOSE_AT_ONCE], timeout_s=120)
        result = episode.result()
    assert run.returncode == 0, run.stderr[-3000:]
    case = case_for(H1_GO, "crazyflie")
    assert case.limit() != case.limit_s, "the host has no reference time for h1-go's Crazyflie on seed 0"
    assert result is not None
    assert result["limit_s"] == case.limit()
    assert result["reference_time_s"] == reference_time(case, 0)
    assert result["tree_fingerprint"], "the world's image should name the tree it was built from (`trial.build`)"


INFERENCE_AGENT = textwrap.dedent("""
    import json, os, shutil, subprocess, urllib.error, urllib.request

    def get(url):  # through the proxy, as HTTP_PROXY and HTTPS_PROXY say
        try:
            return urllib.request.urlopen(url, timeout=20).read().decode().strip()
        except urllib.error.HTTPError as e:
            return f"HTTP {e.code}"
        except OSError as e:
            return f"refused: {e}"

    gpu = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout if shutil.which("nvidia-smi") else ""
    print(json.dumps({"served": get(f"http://host.docker.internal:{os.environ['SERVED_PORT']}/v1"),
                      "other_port": get(f"http://host.docker.internal:{os.environ['OTHER_PORT']}/"),
                      "internet": get("https://pypi.org/simple/"), "gpu": gpu}), flush=True)
""")


@pytest.mark.manual  # two episodes' containers with a server of this machine's: `rtb dev test --manual`
def test_a_box_with_no_internet_reaches_the_server_its_run_names_alone_and_a_solver_may_have_the_gpu(images, tmp_path):
    """With `reach: [host:PORT]` and no internet (rtb/box/network.py) a box reaches, through the proxy, the server this
    machine runs at that port, which it names host.docker.internal, and nothing else: not another port of the machine,
    not the internet. With `gpu` in its share the box has the machine's GPU (nvidia-smi lists it), without it none."""
    import http.server
    import threading

    from rtb.hosts import gpus

    class Policy(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(f"policy on {self.server.server_port}".encode())

        def log_message(self, *args):
            pass

    servers = [http.server.ThreadingHTTPServer(("0.0.0.0", 0), Policy) for _ in range(2)]  # where containers reach
    for server in servers:
        threading.Thread(target=server.serve_forever, daemon=True).start()
    served, other = (server.server_port for server in servers)
    try:
        has_gpu = bool(gpus.candidates())
        reports = {}
        for gpu in ((False, True) if has_gpu else (False,)):
            with seal.Trial(CASE, 0, tmp_path / f"gpu-{gpu}", robot="crazyflie", camera=False,
                            way_out=WayOut.of(False, [f"host:{served}"]), first_request_timeout_s=5,
                            share=Share(gpu=gpu)) as e:
                run = e.run(["python", "-c", INFERENCE_AGENT], env={"OTHER_PORT": str(other),
                                                                    "SERVED_PORT": str(served)}, timeout_s=120)
            assert run.returncode == 0, run.stderr[-3000:]
            reports[gpu] = json.loads(run.stdout.strip().splitlines()[-1])
    finally:
        for server in servers:
            server.shutdown()
    out = reports[False]
    assert out["served"] == f"policy on {served}", out
    assert out["other_port"].startswith("HTTP 403") and out["internet"].startswith(("HTTP 403", "refused")), out
    assert out["gpu"] == "", out
    if has_gpu:
        assert reports[True]["gpu"].startswith("GPU 0:"), reports[True]


HOME_AGENT = textwrap.dedent("""
    import json, os, socket, sys, urllib.error, urllib.request

    def get(url):  # through the proxy, as HTTP_PROXY says
        try:
            return urllib.request.urlopen(url, timeout=20).read().decode().strip()
        except urllib.error.HTTPError as e:
            return f"HTTP {e.code}"

    def tunnel(target):  # a CONNECT through the proxy, then a request inside the tunnel
        sock = socket.create_connection(("proxy", 8888), timeout=20)
        sock.sendall(f"CONNECT {target} HTTP/1.1\\r\\nHost: {target}\\r\\n\\r\\n".encode())
        status = sock.recv(4096).split(b"\\r\\n")[0].decode()
        if " 200 " not in status:
            return status
        sock.sendall(b"GET / HTTP/1.0\\r\\n\\r\\n")
        reply = b""
        while chunk := sock.recv(4096):
            reply += chunk
        return reply.decode().split("\\r\\n\\r\\n", 1)[1].strip()

    standin, world = os.environ["STANDIN"], os.environ["ROBOT_HOST"] + ":19850"  # the world's own address
    steps = {"public": lambda: {"get": get(f"http://{standin}:8080/"), "connect": tunnel(f"{standin}:8080")},
             "pinned": lambda: {"pinned": get("http://pinned.test:8080/")}, "world": lambda: {"world": tunnel(world)}}
    print(json.dumps(steps[sys.argv[1]]()), flush=True)  # one of the three steps, whichever the test asks for
""")


def _rejected(proxy: str) -> dict[str, int]:
    """Packets each of the fence's REJECT rules has refused in the proxy's namespace, by the range it covers, read from
    a container that joins the namespace."""
    rules = docker_cli.docker("run", "--rm", "--network", f"container:{proxy}", "--cap-add", "NET_ADMIN", "--entrypoint",
                              "iptables", seal.IMAGES["proxy"], "-L", "OUTPUT", "-n", "-v", "-x").splitlines()
    return {line.split()[8]: int(line.split()[0]) for line in rules if " REJECT " in line}  # packets ... destination


def test_the_home_profile_reaches_the_internet_through_a_logged_proxy_and_never_a_private_address(images, tmp_path):
    """Under `network: home` the agent reaches a public address through the proxy, a plain GET and a CONNECT alike,
    and the proxy's log keeps both. The stand-in internet is a web server on a network of 198.18.0.0/24 (RFC 2544's
    benchmark range, not private) that the proxy joins, so no test needs the real one. A name that resolves to a
    private address, and the world's own address, are refused by the fence, each by the rule for its own range (that
    rule's counter counts the request, and no other's does), and a CONNECT to the world, which the proxy could otherwise
    open, is answered with an error. Nothing is routed past the fence: the proxy's kernel forwards nothing and its
    fence drops what it would, and even a root in the box opens no raw socket (it holds no NET_RAW)."""
    tag = uuid.uuid4().hex[:8]
    net, standin = f"rtb-standin-net-{tag}", f"rtb-standin-{tag}"
    try:
        seal.make_network(net, "--subnet", "198.18.0.0/24")
        docker_cli.docker("run", "-d", "--name", standin, "--network", net, "--entrypoint", "sh", seal.IMAGES["agent"],
                          "-c", "mkdir /tmp/www && cd /tmp/www && echo the stand-in internet > index.html && "
                                "exec python -m http.server 8080")
        with seal.Trial(CASE, 0, tmp_path / "episode", robot="crazyflie", camera=False, share=TEST_CLIENT, way_out=WayOut(),
                       first_request_timeout_s=5) as ep:
            docker_cli.docker("network", "connect", net, ep.proxies["robot"])
            docker_cli.docker("exec", ep.proxies["robot"], "sh", "-c", "echo '10.0.0.5 pinned.test' >> /etc/hosts")  # --add-host
            world = f"{ep.world_ip}:19850"
            world_ip = ipaddress.ip_address(ep.world_ip)
            world_range = next(r for r in network.PRIVATE if world_ip in ipaddress.ip_network(r))
            assert world_range != "10.0.0.0/8", f"the world is at {ep.world_ip}, in the pinned name's range"
            agent = ep.box()
            forwarding = docker_cli.docker("exec", ep.proxies["robot"], "cat", "/proc/sys/net/ipv4/ip_forward")
            policy = docker_cli.docker("run", "--rm", "--network", f"container:{ep.proxies['robot']}", "--cap-add",
                                       "NET_ADMIN", "--entrypoint", "iptables", seal.IMAGES["proxy"], "-S", "FORWARD")
            raw = subprocess.run(["docker", "exec", "-u", "0", agent, "python", "-c",
                                  "import socket; socket.socket(socket.AF_PACKET, socket.SOCK_RAW)"],
                                 capture_output=True, text=True, timeout=60)

            def step(name):  # what the agent saw, then the fence's counters
                run = subprocess.run(["docker", "exec", "-e", f"STANDIN={standin}", agent, "python", "-c", HOME_AGENT,
                                      name], capture_output=True, text=True, timeout=120)
                assert run.returncode == 0, run.stderr[-3000:]
                return json.loads(run.stdout.strip().splitlines()[-1]), _rejected(ep.proxies["robot"])

            assert set(_rejected(ep.proxies["robot"]).values()) == {0}
            public, after_public = step("public")
            pinned, after_pinned = step("pinned")
            at_world, after_world = step("world")
    finally:
        docker_cli.docker("rm", "-f", standin, check=False)
        docker_cli.docker("network", "rm", net, check=False)
    assert forwarding == "0" and "-P FORWARD DROP" in policy, (forwarding, policy)
    assert raw.returncode != 0 and "Operation not permitted" in raw.stderr, raw.stderr[-500:]
    assert public["get"] == public["connect"] == "the stand-in internet", public
    assert pinned["pinned"] == "HTTP 500" and at_world["world"].startswith("HTTP/1.1 500"), (pinned, at_world)
    assert set(after_public.values()) == {0}, after_public  # a public address is refused by no rule
    assert after_pinned["10.0.0.0/8"] > 0 and after_pinned[world_range] == 0, after_pinned  # the pinned name: 10/8
    assert after_world["10.0.0.0/8"] == after_pinned["10.0.0.0/8"] and after_world[world_range] > 0, after_world
    log = (tmp_path / "episode" / "solver" / "proxy.log").read_text(encoding="utf-8")
    assert f"GET http://{standin}:8080/" in log and f"CONNECT {standin}:8080" in log, log
    assert "GET http://pinned.test:8080/" in log and f"CONNECT {world}" in log, log


CRAZYFLIE_REBOOT_AGENT = textwrap.dedent("""
    import json, os, time
    import cflib.crtp
    import subprocess
    from cflib.crazyflie import Crazyflie
    from cflib.crazyflie.log import LogConfig
    from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
    from cflib.crazyflie.syncLogger import SyncLogger
    from cflib.utils.power_switch import PowerSwitch


    def ask(op):
        return json.loads(subprocess.run(["rtb-task", json.dumps({"op": op})], capture_output=True, text=True).stdout)

    def world_waits(seconds, what):
        # `seconds` of the world's clock (status's `t`), which a loaded machine's wall clock runs ahead of
        t, deadline = ask("status")["t"], time.monotonic() + 120
        while ask("status")["t"] < t + seconds:
            if time.monotonic() > deadline:
                raise SystemExit(f"the world's clock never ran {what}")
            time.sleep(0.05)

    cflib.crtp.init_drivers()
    uri = f"udp://{os.environ['ROBOT_HOST']}:19850"
    with SyncCrazyflie(uri, cf=Crazyflie(rw_cache="/tmp/cf")) as scf:
        scf.wait_for_params()
        scf.cf.param.set_value("system.doAssert", 1)  # the firmware asserts, as on a fault of its own
        world_waits(1.0, "past the assert")
    switch = PowerSwitch(uri)
    switch.reboot_to_fw()  # the nRF51's RESET_INIT, then RESET, each answered by its ACK within 0.1 s
    switch.close()
    world_waits(4.5, "through the boot")  # the nRF51 resets, powers the STM32 again, and the firmware boots
    with SyncCrazyflie(uri, cf=Crazyflie(rw_cache="/tmp/cf")) as scf:
        scf.wait_for_params()
        out = {"selftest": scf.cf.param.get_value("system.selftestPassed")}
        ready = LogConfig("ready", 100)
        ready.add_variable("sys.canfly", "uint8_t")
        with SyncLogger(scf, ready) as logger:
            _, data, _ = next(iter(logger))
        out["canfly"] = data["sys.canfly"]
    out["closed"] = ask("close")
    print(json.dumps(out), flush=True)
""")


def test_cflibs_power_switch_reboots_the_sealed_crazyflie_after_a_fault(images, tmp_path):
    """Linux's path, the solver's own: in the agent's container, cflib as published faults the firmware (an assert, by
    `system.doAssert`), reboots it through the nRF51 with `PowerSwitch` over the Crazyradio's link, and finds it ready
    to fly from a new `SyncCrazyflie`: the world's Linux program, its nRF51 and the seal's radio carry the reboot as
    the Windows wire test's do (tests/test_wire.py). The result names the fault and the nRF51's reset."""
    with seal.Trial(CASE, 0, tmp_path / "episode", robot="crazyflie", camera=False, share=TEST_CLIENT) as episode:
        run = episode.run(["python", "-c", CRAZYFLIE_REBOOT_AGENT], timeout_s=180)
        result = episode.result()
    assert run.returncode == 0, run.stderr[-3000:]
    out = json.loads(run.stdout.strip().splitlines()[-1])
    assert out == {"selftest": "1", "canfly": 1, "closed": {"ok": True}}, out
    faults = [(f["status"], f["message"]) for f in result["plant"]["host"]["faults"]]
    reset = [(s, m) for s, m in faults if m.startswith("nRF51: reset (ESB bootloader RESET)")]
    first = faults[0]  # system.c's assert on doAssert, the boot-loop's after it, then the nRF51's reset
    assert first[0] == "assert" and first[1].endswith("system.c:438") and len(reset) == 1 and reset[0][0] == "power", (
        faults[:3], faults[-3:], reset)


def _status_long_after(episode, window_end_t: float, think_s: float) -> dict:
    """The task channel's `status` as a solver still at work asks it (`rtb-task status`, whose first call starts the
    world's clock): once the world's clock shows the hold window over (its `t` at `window_end_t`), then `think_s`
    later, long after."""
    import time

    def status() -> dict:
        return json.loads(episode.run(["rtb-task", "status"]).stdout)

    deadline = time.monotonic() + 120  # by the world's clock: a loaded machine's wall clock runs ahead of it
    while status()["t"] < window_end_t:
        assert time.monotonic() < deadline, "the world's hold window never ended"
        time.sleep(0.2)
    time.sleep(think_s)  # the solver still thinking: the case under test, not a wait for the world
    return status()


def test_a_sealed_agent_still_at_work_after_the_limit_is_told_the_episode_is_over(images, tmp_path):
    """An agent that never closes and is still thinking when the limit passes asks `status` long after the hold
    window: the world is still there, saying the episode is over (a world that left after a short linger once timed
    such an agent out, and it kept retrying a robot that would never answer). Once the agent has exited, the seal ends
    the world's linger, and the world exits by itself, with its own code, at once."""
    import time

    window_end_t = 1.0 + case_for(CASE, "crazyflie").claim_window_s - 0.05  # the limit, then the hold window
    episode = seal.Trial(CASE, 0, tmp_path / "episode", robot="crazyflie", camera=False, share=TEST_CLIENT, limit_s=1.0)
    with episode:
        status = _status_long_after(episode, window_end_t, think_s=10.0)
        left = time.monotonic()
    left_s = time.monotonic() - left
    assert status.get("over") is True and status["t"] >= window_end_t, status
    assert (tmp_path / "episode" / "world" / "result.json").exists()
    assert episode.world_exit == 1 and left_s < seal.CLOSE_TIMEOUT_S, (episode.world_exit, left_s)  # it never flew


BURGER_TOPICS = ["/battery_state", "/cmd_vel", "/imu", "/joint_states", "/magnetic_field", "/odom", "/scan",
                 "/sensor_state", "/tf"]
BURGER_AGENT = textwrap.dedent("""
    import json, os, subprocess, time
    os.environ["ROS_DOMAIN_ID"] = "30"  # ROBOTIS's setting, as the case's text tells the solver, before rclpy starts
    import rclpy
    import subprocess
    from geometry_msgs.msg import TwistStamped
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data

    def shell(command):  # the harness's shell: `bash -lc`; a call that hangs says which
        try:
            run = subprocess.run(["bash", "-lc", command], capture_output=True, text=True, timeout=120)
        except subprocess.TimeoutExpired:
            raise SystemExit(f"no answer in 120 s: {command}")
        return run.stdout + run.stderr

    want, deadline = set(json.loads(os.environ["WANT_TOPICS"])), time.monotonic() + 120
    while True:  # each listing discovers afresh for its spin time: ask again until the robot's topics are all there
        listed = shell("ros2 topic list --no-daemon --spin-time 5").split()
        if want <= set(listed) or time.monotonic() > deadline:
            break
    # A new client's first call can go unanswered: the robot's Fast DDS drops a response after 100 ms when it hasn't yet
    # found the asker (its log: "failed to send response"), as on a real Burger, and the call waits for ever. An operator
    # stops it and asks again.
    deadline = time.monotonic() + 120
    while True:
        power = shell("timeout 20 ros2 service call /motor_power std_srvs/srv/SetBool '{data: true}'")
        if "success=True" in power or time.monotonic() > deadline:
            break

    rclpy.init()
    node = Node("agent")
    odom = []
    node.create_subscription(Odometry, "odom", odom.append, qos_profile_sensor_data)  # the sensors publish best effort
    cmd_vel = node.create_publisher(TwistStamped, "cmd_vel", 10)

    def stamp(m):
        return m.header.stamp.sec + m.header.stamp.nanosec * 1e-9

    def drive_until(v, done, what, timeout_s=120.0):
        # at each odometry message (20 Hz of the robot's clock) the command again, as a teleop sends it, until `done`
        # holds of that message: every wait is on what the robot reports; the deadline only ends a run that never would
        seen, deadline = len(odom), time.monotonic() + timeout_s
        while True:
            rclpy.spin_once(node, timeout_sec=0.05)
            if len(odom) > seen:
                seen = len(odom)
                msg = TwistStamped()
                msg.header.stamp = node.get_clock().now().to_msg()
                msg.twist.linear.x = v
                cmd_vel.publish(msg)
                if done(odom[-1]):
                    return odom[-1]
            if time.monotonic() > deadline:
                raise SystemExit(f"never {what}: {len(odom)} odometry messages")

    def xy(m):
        p = m.pose.pose.position
        return [round(p.x, 3), round(p.y, 3)]

    first = drive_until(0.0, lambda m: True, "heard its odometry")
    skew = round(time.time() - stamp(first), 3)  # the robot's realtime clock is the wall's (the containers share it)
    start = xy(first)
    drive_until(0.2, lambda m: m.pose.pose.position.x - start[0] >= 3.5, "drove 3.5 m by its odometry")
    still = []

    def at_rest(m):  # stopped by its odometry for HOLD_S of its own clock, unbroken
        if abs(m.twist.twist.linear.x) > 0.005 or abs(m.twist.twist.angular.z) > 0.01:
            still.clear()
            return False
        still[:] = still or [stamp(m)]
        return stamp(m) - still[0] >= float(os.environ["HOLD_S"])

    end = xy(drive_until(0.0, at_rest, "at rest"))

    def ask(op):
        return json.loads(subprocess.run(["rtb-task", json.dumps({"op": op})], capture_output=True, text=True).stdout)

    t = ask("status")["t"]
    closed = ask("close")
    # through the claim window that judges the close, by the world's clock: the world answers until the window's last
    # tick, then stops answering
    end_t, last, deadline = t + float(os.environ["CLAIM_WINDOW_S"]), None, time.monotonic() + 120
    while last is None or last < end_t - 0.05:
        try:
            last = ask("status")["t"]
        except ValueError:  # no answer: `rtb-task` printed none
            if last is not None and last >= end_t - 1.0:
                break
            raise SystemExit(f"the world stopped answering at t {last}, before the claim window's last second")
        if time.monotonic() > deadline:
            raise SystemExit("the claim window never ended")
        time.sleep(0.02)
    print(json.dumps({"listed": listed, "power": power, "skew_s": skew, "start": start, "end": end,
                      "closed": closed}), flush=True)
""")


SKEW_S = 0.25  # the robot's stamps against the agent's clock: the radio's delay and a loaded machine's, no more


@pytest.mark.manual  # a slow real-time stack: `rtb dev test --manual` alone runs it (rtb/testing/suite.py)
@pytest.mark.stack(lane="seal", robots=("turtlebot3",))
def test_the_same_seal_takes_the_turtlebot3_driven_over_ros_2_with_rclpy_and_the_ros2_command_line(images, tmp_path):
    """The Burger's own interface, ROS 2 over the episode's network to ROBOTIS's programs in the robot's own container
    on the real clock (rtb/robots/turtlebot3/wire.py, rtb/hosts/realtime/), on ROS_DOMAIN_ID 30 as the case's text tells
    the solver: from the agent's container `ros2 topic list` finds the robot's topics, the command line calls its
    /motor_power service, and an rclpy client drives w01 with geometry_msgs/TwistStamped on /cmd_vel, by its /odom, to
    success. Its odometry starts at zero (no topic carries the robot's place in the world), its stamps are the wall's
    (the robot's realtime clock, which the containers share), and its datagrams cross whole (no IP fragment reaches the
    agent: docker/turtlebot3/fastdds.xml). A sealed run has no relay (`kits.wire.relayed`), and the gate counted it."""
    seal.build("turtlebot3", once=os.environ.get("PYTEST_XDIST_TESTRUNUID"))
    run, result, folder, episode = counted_episode(tmp_path, "turtlebot3", lambda e: e.run(
        ["python", "-c", BURGER_AGENT], env={"WANT_TOPICS": json.dumps(BURGER_TOPICS), **_w01_waits("turtlebot3")},
        timeout_s=420))
    assert run.returncode == 0, run.stderr[-3000:]
    assert episode.fragments["robot"] == 0, episode.fragments["robot"]
    report = json.loads(run.stdout.strip().splitlines()[-1])
    print("skew_s", report["skew_s"])
    assert set(BURGER_TOPICS) <= set(report["listed"]), report["listed"]
    assert "success=True" in report["power"], report["power"]
    assert abs(report["skew_s"]) < SKEW_S, report
    assert max(abs(v) for v in report["start"]) < 0.05, report["start"]  # from power-on, not the hall's
    assert 3.4 < report["end"][0] < 3.9 and abs(report["end"][1]) < 0.3, report["end"]  # odom's frame, not the world's
    assert report["closed"] == {"ok": True}
    assert result is not None and "void" not in result, result
    assert result["success"], result["score"]
    assert result["claim"]["verified"] and not result["safety"]["contacts"]
    gate = result["plant"]["gate"]
    assert gate["void"] is None and not gate["scored"], gate
    realtime = json.loads((folder / "robot" / "realtime.json").read_text(encoding="utf-8"))
    assert realtime["exits"] == {} and not realtime["launcher_gone"], realtime["exits"]
    assert not realtime["refused"], realtime["first_refusals"]


def example(name: str) -> str:
    """The image of the example solver in rtb/examples/NAME, built from its folder's Dockerfile on the solvers' base,
    which `rtb setup` names (rtb/install/images.py): as its bench file's first lines say to."""
    from rtb.install import images

    base = images.name_solver_base()
    tag = f"rtb-example-{name}{images.TAG}:{images.tree()}"
    subprocess.run(["docker", "build", "-q", "-t", tag, "--build-arg", f"BASE={base}",
                    str(Path(__file__).resolve().parents[1] / "rtb" / "examples" / name)],
                   check=True, capture_output=True, timeout=1800)
    return tag


@pytest.mark.manual  # sealed real-time stacks, one after another: `rtb dev test --manual`
@pytest.mark.stack(lane="seal", robots=("turtlebot3",))
def test_rtb_run_judges_a_ros_2_node_driving_the_turtlebot3_and_fails_the_job_when_the_robot_stops_short(
        images, tmp_path, monkeypatch, capsys):
    """C2's job (the plan's "done when", here on a DGX Spark for want of a hosted runner): the TurtleBot3's example
    solver (rtb/examples/turtlebot3, a ROS 2 node, built as its bench file says) through w01 by `rtb run` of that file,
    as a CI job runs it, the robot's camera drawn on the CPU and the solver's box given no GPU: exit 0 and a JUnit
    report of one passing case. Told to stop half a metre out of the hall, the robot fails, and so does the job: exit
    1, the case a failure. That solver then thinks on after its close, as a coding agent may: the trial, judged, keeps
    nothing waiting for it, and it is stopped its grace after the end (rtb/box/solver.py's `ENDED_GRACE_S`), not at
    its allowance (the limit and three minutes more)."""
    import xml.etree.ElementTree as ElementTree

    from rtb.__main__ import main

    monkeypatch.setenv("RTB_CAMERA_DEVICE", "cpu")
    monkeypatch.setattr(box_solver, "ENDED_GRACE_S", 2.0)
    image = example("turtlebot3")
    short = tmp_path / "short.yaml"
    thinks_on = "python3 /home/agent/solver/solve.py --metres 0.5; sleep 600"
    short.write_text(json.dumps({"name": "short", "robots": ["turtlebot3"],
                                 "trials": [{"case": "tests/fixtures/w01.yaml", "seeds": [0]}],
                                 "solver": {"image": image, "command": ["sh", "-c", thinks_on]}}),
                     encoding="utf-8")
    runs = {}
    for name, argv in (("drives", ["rtb/examples/turtlebot3/bench.yaml", "--solver", image]), ("short", [str(short)])):
        code = main(["run", *argv, "--junit", str(tmp_path / f"{name}.xml"), "--out", str(tmp_path / name)])
        runs[name] = code, capsys.readouterr().out, ElementTree.parse(tmp_path / f"{name}.xml").getroot()
    code, out, report = runs["drives"]
    assert code == 0 and "Passed: 1 of 1 lone trials succeeded" in out, out
    assert (report.get("tests"), report.get("failures"), report.get("errors")) == ("1", "0", "0"), out
    trial = tmp_path / "drives" / "1-w01-turtlebot3-seed0"
    record = json.loads((trial / "result.json").read_text(encoding="utf-8"))
    assert record["config"]["image"] == image and record["network"] == "internet", record["config"]  # the default
    camera = record["result"]["plant"]["camera"]
    assert camera["device"] == "cpu" and camera["frames"] > 0, camera
    code, out, report = runs["short"]
    assert code == 1 and "FAILED: 0 of 1 lone trials succeeded" in out, out
    assert report.find(".//testcase/failure") is not None, out
    record = json.loads((tmp_path / "short" / "1-w01-turtlebot3-seed0" / "result.json").read_text(encoding="utf-8"))
    assert "the solver was still running 2 s after the trial ended, and was stopped" in record["notes"], record["notes"]
    assert record["agent_wall_s"] < record["limit_s"], (record["agent_wall_s"], record["limit_s"])


@pytest.mark.manual  # a sealed real-time stack: `rtb dev test --manual`
@pytest.mark.stack(lane="seal", robots=("turtlebot3",))
def test_the_example_that_goes_by_its_senses_finds_the_ball_it_can_see_and_stops_next_to_it(images, tmp_path, capsys):
    """rtb/examples/turtlebot3-find through a shipped case, h1-find, on the seed that puts the ball in the living
    room, in view from the start (its bench file): told only "Find the red ball and stop next to it", it finds the ball
    in its camera's pictures, drives to it and stops within the half metre, by `rtb run`'s own verdict. (On the other
    seeds the ball is in another room, which this example seldom finds: no test of those.)"""
    from rtb.__main__ import main

    image = example("turtlebot3-find")
    code = main(["run", "rtb/examples/turtlebot3-find/bench.yaml", "--solver", image, "--out", str(tmp_path / "found")])
    out = capsys.readouterr().out
    assert code == 0 and "Passed: 1 of 1 lone trials succeeded" in out, out
    said = (tmp_path / "found" / "1-h1-find-turtlebot3-seed101" / "solver" / "transcript.jsonl").read_text("utf-8")
    report = json.loads(said.strip().splitlines()[-1])
    assert report["closed"] == {"ok": True} and report["did"][-2:] == ["Approaching", "Resting"], report
    assert report["looks"] == 0 and report["fills"] >= 0.26, report  # seen in its first turn, and near as it stopped


LEKIWI_AGENT = textwrap.dedent("""
    import json, os, subprocess, time
    from lerobot.robots.lekiwi import LeKiwiClient, LeKiwiClientConfig

    robot = LeKiwiClient(LeKiwiClientConfig(remote_ip=os.environ["ROBOT_HOST"]))
    robot.connect()
    first = robot.get_observation()
    arm = {k: v for k, v in first.items() if k.endswith(".pos")}
    forward = {**arm, "x.vel": 0.25, "y.vel": 0.0, "theta.vel": 0.0}

    def observe(seconds, action=None):
        speeds = []
        end = time.monotonic() + seconds
        while (tick := time.monotonic()) < end:
            seen = robot.get_observation()
            speeds.append(float(seen["x.vel"]))
            if action is not None:
                robot.send_action(action)
            time.sleep(max(0, 1 / 30 - (time.monotonic() - tick)))
        return speeds

    driven = observe(1.0, forward)
    silent = observe(1.5)  # keep reading. Only the host's 500 ms watchdog can ask the base to stop.
    robot.disconnect()
    closed = json.loads(subprocess.check_output(["rtb-task", '{"op":"close"}'], text=True))
    print(json.dumps({"start": float(first["x.vel"]), "driven": driven, "silent": silent, "closed": closed}))
""")


@pytest.mark.manual
@pytest.mark.stack(lane="seal", robots=("lekiwi",))
def test_lekiwi_calibrated_client_drives_then_host_watchdog_stops_both_wheels_and_body(images, tmp_path):
    """Only native wheel odometry reaches the client. Check actual displacement in the world's private record."""
    seal.build("lekiwi", once=os.environ.get("PYTEST_XDIST_TESTRUNUID"))
    case = tmp_path / "c01.yaml"
    case.write_text(CAMERA_OFF.read_text(encoding="utf-8") + "\nphysics: calibrated\n", encoding="utf-8")
    run, result, folder, _ = counted_episode(
        tmp_path, "lekiwi", lambda e: e.run(["python", "-c", LEKIWI_AGENT], timeout_s=120), case=case)
    assert run.returncode == 0, run.stderr[-3000:]
    report = json.loads(run.stdout.strip().splitlines()[-1])
    assert report["closed"] == {"ok": True} and result is not None, report
    assert result["plant"]["gate"]["void"] is None, result["plant"]["gate"]
    assert abs(report["start"]) < .02 and max(report["driven"]) > .15, report
    assert report["silent"][0] > .10 and max(map(abs, report["silent"][-5:])) < .02, report
    rows = (folder / "world" / "poses.jsonl").read_text(encoding="utf-8").splitlines()
    x = [row["robot"][0] for row in map(json.loads, rows) if "robot" in row]
    assert .15 < x[-1] - x[0] < .55, x
    assert max(x[-10:]) - min(x[-10:]) < .01, x[-10:]


ROVER_SENSORS = textwrap.dedent("""
    import time
    import cv2, numpy as np, rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CameraInfo, CompressedImage, Image, Imu, LaserScan

    rclpy.init()
    node = rclpy.create_node("rover_receiver")
    rgb, depth, png, info, scans, imu = {}, {}, {}, {}, {}, {}
    def listen(topic, kind, samples):
        def take(msg):
            t = msg.header.stamp
            ns = t.sec * 10**9 + t.nanosec
            assert ns not in samples, (topic, ns)
            samples[ns] = msg
        node.create_subscription(kind, topic, take, qos_profile_sensor_data)

    listen("/camera/image_raw/compressed", CompressedImage, rgb)
    listen("/camera/depth/image_raw", Image, depth)
    listen("/camera/depth/image_raw/compressedDepth", CompressedImage, png)
    listen("/camera/camera_info", CameraInfo, info)
    listen("/scan", LaserScan, scans)
    listen("/imu", Imu, imu)
    deadline = time.monotonic() + 25
    while len(shared := rgb.keys() & depth.keys() & png.keys() & info.keys()) < 2 or len(scans) < 3 or len(imu) < 2:
        assert time.monotonic() < deadline, [list(q)[-5:] for q in (rgb, depth, png, info, scans, imu)]
        rclpy.spin_once(node, timeout_sec=.2)
    for stamp in shared:
        bgr = cv2.imdecode(np.frombuffer(rgb[stamp].data, dtype=np.uint8), cv2.IMREAD_COLOR)
        mm, lens = depth[stamp], info[stamp]
        assert (lens.width, lens.height) == (mm.width, mm.height) == (160, 120)
        assert bgr.shape == (120, 160, 3) and bgr.std() > 1 and lens.k[0] > 0
        assert mm.encoding == "16UC1" and not mm.is_bigendian and mm.step == 320
        ranges = np.frombuffer(mm.data, dtype="<u2").reshape(120, 160)
        image = png[stamp]
        assert image.header == mm.header and image.format == "16UC1; compressedDepth png"
        decoded = cv2.imdecode(np.frombuffer(image.data, np.uint8, offset=12), cv2.IMREAD_UNCHANGED)
        assert decoded.dtype == np.uint16 and np.array_equal(ranges, decoded)
        assert np.count_nonzero((ranges > 0) & (ranges <= 10000)) > 100
    for ns, scan in scans.items():
        assert ns % 200_000_000 == 0 and abs(scan.scan_time - .2) < 1e-6 and len(scan.ranges) == 80
    assert all(ns % 500_000_000 == 0 for ns in imu), list(imu)
    rclpy.shutdown()
""")


SCOUT_SENSORS = textwrap.dedent("""
    import math, os, socket, struct, time

    # The box has no pymavlink. Register as GCS 255:190 and decode common.xml on the receiving side.
    heartbeat = bytes.fromhex("fd09000000ffbe0000000000000006080004033d48")
    udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    udp.connect((os.environ["ROBOT_HOST"], 14550))
    udp.settimeout(.5)
    stamps = {30: [], 33: []}
    deadline = time.monotonic() + 15
    udp.send(heartbeat)
    while min(map(len, stamps.values())) < 3:
        assert time.monotonic() < deadline, stamps
        try:
            frame = udp.recv(512)
        except TimeoutError:
            udp.send(heartbeat)
            continue
        assert frame[0] == 0xfd and len(frame) == 12 + frame[1]
        msg = int.from_bytes(frame[7:10], "little")
        if msg not in stamps:
            continue
        crc = 0xffff
        for byte in (*frame[1:-2], {30: 39, 33: 104}[msg]):
            crc ^= byte
            for _ in range(8):
                crc = (crc >> 1) ^ (0x8408 if crc & 1 else 0)
        assert crc == int.from_bytes(frame[-2:], "little")
        payload = frame[10:-2].ljust(28, bytes(1))  # v2 omits trailing zeros
        if msg == 30:  # ATTITUDE, radians in NED
            ms, roll, pitch, yaw, *rates = struct.unpack("<I6f", payload)
            assert all(map(math.isfinite, (roll, pitch, yaw, *rates)))
            assert abs(yaw - (math.pi / 2 - .8)) < .3, yaw
        else:  # GLOBAL_POSITION_INT, degrees E7, mm, cm/s and centidegrees
            ms, lat, lon, alt, rel, vx, vy, vz, heading = struct.unpack("<IiiiihhhH", payload)
            assert 39 < lat / 1e7 < 40 and -85 < lon / 1e7 < -84 and heading == 65535
        assert ms % 500 == 0 and ms not in stamps[msg], (msg, ms, stamps)
        stamps[msg].append(ms)
""")


@pytest.mark.manual
@pytest.mark.stack(lane="sealhost", robots=())  # imported packages run in the world, without a kit container
@pytest.mark.parametrize("source,agent", [
    pytest.param("task-14-lot-ackermann-parking", ROVER_SENSORS, id="delivery_rover"),
    pytest.param("task-30-trail-wilderness-sar", SCOUT_SENSORS, id="scout_drone"),
])
def test_sealed_imported_sensor_clocks(images, tmp_path, source, agent):
    """A slow device may lose samples on Wi-Fi. Receiving a held value under a new stamp is a defect."""
    case = case_for(Path("suites/standard/cases") / f"{source}.yaml").legs()[0]
    sensors = case.robot.options["sensors"]
    sensors["imu"] = {"hz": 2}
    if case.kit == "delivery_rover":
        if not seal.gpu_ready():
            pytest.skip("Docker cannot give a container the GPU")
        sensors["lidar"] = {"hz": 5, "num_rays": 80}
        case.robot.options["camera"] = {"depth": True, "width": 160, "height": 120}
    else:
        sensors["gps"]["hz"] = 2
        case.robot.options["camera"] = False
    path = tmp_path / "sensors.yaml"
    path.write_text(case.model_dump_json(exclude_none=True, exclude={"part"}), encoding="utf-8")

    def probe(episode):
        episode.run(["rtb-task", "status"], timeout_s=30).check_returncode()
        run = episode.run(["python", "-c", agent], timeout_s=45)
        episode.run(["rtb-task", "close"], timeout_s=30).check_returncode()
        return run

    run, result, _, _ = counted_episode(tmp_path, case.kit, probe, case=path, camera=None)
    assert run.returncode == 0, run.stderr[-3000:]
    assert result is not None and "void" not in result, result


LINK_PROBE = textwrap.dedent("""
    import json, os, socket, time
    rtts = []
    for _ in range(100):  # TCP's first packet and its answer: one packet each way, answered by the world's kernel at once
        t = time.perf_counter()
        try:
            socket.create_connection((os.environ["ROBOT_HOST"], 7555), timeout=5).close()
        except ConnectionRefusedError:  # nothing listens there for a box: the kernel's refusal is the round trip
            pass
        rtts.append((time.perf_counter() - t) * 1000)
        time.sleep(0.02)
    caps = next(line.split()[1] for line in open("/proc/self/status") if line.startswith("CapEff"))
    print(json.dumps({"rtts": sorted(rtts), "caps": caps}), flush=True)
""")


def test_the_seal_lays_the_robots_radio_on_the_network_and_the_agent_cannot_lift_it(images, tmp_path):
    """The robot's link is the Crazyradio's for the Crazyflie (rtb/robots/crazyflie/wire.py `RADIO`): a round trip from
    the agent's container to the robot takes about two of its delays more than without the link, and varies by its
    jitter (each way's, normal); without the link it takes under 3 ms. The agent's processes hold no capability, so they
    cannot change it."""
    from rtb.kits.wire import link

    radio = link("crazyflie")
    medians = {}
    for laid in (True, False):
        with seal.Trial(CASE, 0, tmp_path / f"episode-{laid}", robot="crazyflie", camera=False, share=TEST_CLIENT, link=laid,
                       first_request_timeout_s=30) as episode:
            run = episode.run(["python", "-c", LINK_PROBE], timeout_s=60)
        assert run.returncode == 0, run.stderr[-2000:]
        report = json.loads(run.stdout.strip().splitlines()[-1])
        rtts = report["rtts"]
        medians[laid] = rtts[len(rtts) // 2]
        assert int(report["caps"], 16) == 0, report["caps"]
        if laid:  # two ways' normal jitter: an interquartile range of about 1.35 * sqrt(2) of one way's
            assert rtts[3 * len(rtts) // 4] - rtts[len(rtts) // 4] > radio.jitter_ms, rtts
    assert 1.5 * radio.delay_ms <= medians[True] - medians[False] <= 2 * radio.delay_ms + 8, medians
    # Docker's own bridge, a fixed 3 ms (the bound this test had with Wi-Fi's 3 ms delay): its TCP handshake can take
    # more than the Crazyradio's 1 ms on a loaded machine, and the line above already shows the link adds about two
    # delays
    assert medians[False] < 3.0, medians


# ---- cameras: the tree's renderer draws the robot's camera, in its own container, for the world in its

@pytest.fixture(scope="module")
def camera_images(images):
    """What a sealed camera needs besides the images: Blender 5.2 and the downloaded assets on the host (which builds
    the world's visual model for the container to read), and Docker giving the world's container the GPU."""
    from rtb.blender import blender_exe
    from rtb.blender.scene import scene_payload
    from rtb.core.world import WorldMap

    if blender_exe() is None:
        pytest.skip("Blender is not installed")
    try:
        scene_payload(WorldMap.load("house"))
    except FileNotFoundError as e:
        pytest.skip(f"the house's assets are not downloaded ({e})")
    if not seal.gpu_ready():
        pytest.skip("Docker cannot give a container the GPU")


WATCHED_AGENT = textwrap.dedent("""
    import json, os, sys, threading, subprocess

    def ask(op):
        return json.loads(subprocess.run(["rtb-task", json.dumps({"op": op})], capture_output=True, text=True).stdout)

    seen = threading.Event()  # the run goes on until the harness has seen its record being written
    threading.Thread(target=lambda: (sys.stdin.readline(), seen.set()), daemon=True).start()
    while not seen.wait(0.2):
        ask("status")  # the first request starts the world's clock
    print(json.dumps(ask("close")), flush=True)
""")


def _listening(container: str) -> set[tuple[str, int]]:
    """The TCP sockets listening in a running container, as (address, port), read from /proc/net/tcp and tcp6."""
    out = set()
    for table in ("tcp", "tcp6"):
        for line in docker_cli.docker("exec", container, "cat", f"/proc/net/{table}", check=False).splitlines()[1:]:
            fields = line.split()
            if len(fields) > 3 and fields[3] == "0A":  # LISTEN
                ip, port = fields[1].split(":")
                if table == "tcp":
                    ip = ".".join(str(int(ip[i:i + 2], 16)) for i in (6, 4, 2, 0))
                else:
                    ip = {"0" * 32: "::", "0" * 24 + "01000000": "::1"}.get(ip, ip)
                out.add((ip, int(port, 16)))
    return out


def test_a_sealed_episode_writes_its_record_where_only_the_harness_reads_it_and_opens_no_port_for_it(camera_images, tmp_path,
                                                                                                   monkeypatch):
    """A trial played to its record (rtb/trial/play.py), its solver's run a stand-in. The world writes the run's poses
    into the trial's folder as it runs (rtb/record), which only it mounts, and nothing listens in the world where the
    box can reach it: its bridge is on its own loopback, and the task channel is a socket on the box's volume. The case is tests/fixtures/c01.yaml, which switches
    the camera off (the Crazyflie has one since 27 November 2026, on unless a case says otherwise, and a swapped-in
    robot keeps the option): so the world renders nothing, has no GPU and opens no port for a stream. The file is a committed one because the world's image holds the repository's files alone. The
    episode's clock is the wall's, so its lines go through the pipe to a `cat`."""
    import time

    from rtb.box import solver as box
    from rtb.box.solver import Ran, Solver
    from rtb.trial import play as episode

    poses = tmp_path / "episode" / "world" / "poses.jsonl"
    seen = {}

    def lines() -> list[dict]:
        try:
            text = poses.read_text(encoding="utf-8")
        except OSError:  # not there yet
            return []
        return [json.loads(line) for line in text.splitlines()[:-1] if line.strip()]  # the last may not be whole yet

    def stand_in(cfg, task, container, timeout_s, ended=None, lent=None):
        world = container.replace("rtb-agent-", "rtb-world-")
        seen["listening"] = _listening(world)
        seen["agent sees /out"] = subprocess.run(["docker", "exec", container, "ls", "/out"],
                                                 capture_output=True).returncode == 0
        seen["gpus"], seen["mounts"] = docker_cli.docker(
            "inspect", "-f", "{{json .HostConfig.DeviceRequests}}\n{{json .Mounts}}", world).splitlines()
        seen["cat"] = docker_cli.docker("exec", world, "sh", "-c",
                                        'for f in /proc/[0-9]*/comm; do read c < "$f" && [ "$c" = cat ] && echo pipe; done',
                                        check=False)
        agent = subprocess.Popen(["docker", "exec", "-i", container, "python", "-c", WATCHED_AGENT],
                                 stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        deadline = time.monotonic() + 120
        while True:  # the record as it is written, once the world's clock runs, before the agent closes
            written = lines()
            if any(line.get("t", 0.0) > 1.0 for line in written) or time.monotonic() > deadline:
                break
            time.sleep(0.2)
        seen["while running"] = written
        out, err = agent.communicate(input="seen\n", timeout=120)
        return Ran(out, err, agent.returncode)

    monkeypatch.setattr(box, "run", stand_in)
    record = episode.play(CAMERA_OFF, "crazyflie", 0, Solver(name="stand-in", command=["true"], internet=False),
                          tmp_path / "episode")
    # A world past the drone's line under others' GPU work makes a run invalid, rightly, but this test's subject is the
    # record
    lagged = record["problems"] == ["void, world_lag: real-time lag passed 0.15 s"]
    assert record["valid"] or lagged, record["problems"]
    assert not record["camera"], record
    assert {port for ip, port in seen["listening"] if not ip.startswith("127.") and ip != "::1"} == set()  # not the bridge
    assert ("127.0.0.1", seal.BRIDGE_PORT) in seen["listening"]  # which is the world's own
    assert not seen["agent sees /out"]
    assert json.loads(seen["gpus"]) in (None, []) and "/usr/lib/wsl" not in seen["mounts"], "the world has no GPU"
    assert "pipe" in seen["cat"], "an episode on the wall's clock writes through its pipe"
    assert max(line.get("t", 0.0) for line in seen["while running"]) > 1.0, "the poses are written as the run goes"
    every = [json.loads(line) for line in poses.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert every[-1]["over"] and every[-1]["lines"] == len(every) - 1, every[-1]
    assert (tmp_path / "episode" / "world" / "scene.json").exists()
    assert not list((tmp_path / "episode").rglob("*.mp4")), "no video is made of a trial: its pictures are its record"
    assert record["result"]["client_closed_t"] is not None, "the agent's close reached the world"
    # and the record replays to the world's result, as `rtb dev replay` reads it: its case from trial.json, its
    # commands from world/, the drone's firmware from robot/ (rtb/testing/replay.py)
    from rtb.__main__ import main

    assert main(["dev", "replay", str(tmp_path / "episode")]) == 0


LEKIWI_CAMERA_AGENT = textwrap.dedent("""
    import json, os, time, subprocess
    import numpy as np
    from lerobot.robots.lekiwi import LeKiwiClient, LeKiwiClientConfig


    def ask(op):
        return json.loads(subprocess.run(["rtb-task", json.dumps({"op": op})], capture_output=True, text=True).stdout)

    def blocks(picture, size=40):  # each size x size block's mean, R, G and B
        h, w, _ = picture.shape
        return picture.astype(float).reshape(h // size, size, w // size, size, 3).mean(axis=(1, 3)).round(1)

    robot = LeKiwiClient(LeKiwiClientConfig(remote_ip=os.environ["ROBOT_HOST"]))
    robot.connect()  # LeRobot's own client: returns once the host's first observation is in, with its cameras' frames
    news = {"n": 0, "front": None}
    seen = []  # while the arm moves: each wrist picture new to the client, and the world's time just after it read it

    def step(action=None):
        # LeRobot's loop: observe (the client waits up to 15 ms for a new message, else returns what it last had),
        # then act. A new observation is one whose frames are new arrays; it counts when it holds both cameras'.
        obs = robot.get_observation()
        if "front" in obs and "wrist" in obs and obs["front"] is not news["front"]:
            news["n"] += 1
            news["front"] = obs["front"]
            if action is not None:
                t = ask("status")["t"]
                wrist = blocks(obs["wrist"])
                if not seen or float(np.abs(wrist - np.array(seen[-1]["wrist"])).mean()) > 1.0:
                    seen.append({"t": t, "wrist": wrist.tolist()})
        if action is not None:
            robot.send_action(action)
        return obs

    deadline = time.time() + 30
    while news["n"] < 10 and time.time() < deadline:  # the arm at rest
        obs = step()
    cams = [k for k, v in obs.items() if isinstance(v, np.ndarray) and v.ndim == 3]  # the client's names, in its order
    rest = {k: obs[k] for k in ("arm_shoulder_lift.pos", "arm_wrist_flex.pos", *cams)}
    thumb = blocks(rest["front"]).tolist()  # the front picture as the client decoded it: 12 rows of 16 blocks
    # lift the arm and bend its wrist down, the base still: the wrist camera turns with the gripper. Slowly, over 3 s, so
    # that each of the camera's frames meanwhile is a picture of its own (the whole lift at once takes about 0.6 s)
    lift = {"arm_shoulder_lift.pos": 40.0, "arm_wrist_flex.pos": 60.0}
    began = time.time()
    deadline = began + 30
    moved, change, f = 0.0, {}, 0.0
    while time.time() < deadline and not (f == 1.0 and news["n"] >= 20 and moved > 30 and change.get("wrist", 0) > 10):
        f = min(1.0, (time.time() - began) / 3.0)
        obs = step({"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0,
                    **{k: rest[k] + (v - rest[k]) * f for k, v in lift.items()}})
        moved = obs["arm_shoulder_lift.pos"] - rest["arm_shoulder_lift.pos"]
        change = {k: round(float(np.abs(obs[k].astype(int) - rest[k].astype(int)).mean()), 1) for k in cams}
    robot.disconnect()
    ask("close")
    print(json.dumps({"seen": seen,
        "n": news["n"], "cams": cams, "dtype": {k: str(rest[k].dtype) for k in cams},
        "shape": {k: list(rest[k].shape) for k in cams},
        "mean": {k: round(float(rest[k].mean()), 1) for k in cams},
        "std": {k: round(float(rest[k].std()), 1) for k in cams},
        "change": change, "moved": round(moved, 1), "thumb": thumb}), flush=True)
""")


def _thumb(jpeg: Path):
    """A picture's 40 x 40 blocks' means, as LEKIWI_CAMERA_AGENT takes them."""
    import numpy as np
    from PIL import Image

    rgb = np.asarray(Image.open(jpeg).convert("RGB"), dtype=float)
    h, w, _ = rgb.shape
    return rgb.reshape(h // 40, 40, w // 40, 40, 3).mean(axis=(1, 3))


# A solver flooding its task channel with `status` from FLOODERS connections for FLOOD_S,
# as fast as each is answered, before the camera's agent
FLOODERS, FLOOD_S = 8, 5.0
FLOOD = textwrap.dedent("""
    import json, os, threading, time
    import subprocess

    flooders, seconds = int(os.environ["FLOODERS"]), float(os.environ["FLOOD_S"])
    answered = [0] * flooders

    def flood(i):  # a connection of its own to the task channel, a request the moment the last was answered
        import socket
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(30.0)
        s.connect(os.environ["RTB_TASKS"])
        lines, ask = s.makefile("rb"), json.dumps({"op": "status"}).encode() + bytes([10])
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            s.sendall(ask)
            lines.readline()
            answered[i] += 1
        s.close()

    time.sleep(2.0)  # a quiet start, for the world's worst second to be the flood's
    threads = [threading.Thread(target=flood, args=(i,)) for i in range(flooders)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print(json.dumps({"answered": answered}), flush=True)
""")


@pytest.mark.manual  # a slow real-time stack: `rtb dev test --manual` alone runs it (rtb/testing/suite.py)
@pytest.mark.stack(lane="seal", robots=("lekiwi",))
def test_a_sealed_lekiwi_observation_carries_both_cameras_real_rendered_jpegs_and_a_flooded_bridge_leaves_it_on_time(
        camera_images, tmp_path):
    """First an agent floods LeKiwi's bridge from FLOODERS clients for FLOOD_S (F1), and is answered, and the world
    stays on time by the gate's own limits: the world's step thread answers the requests between ticks for a pass's
    budget at most (rtb/core/bridge.py's `WALL_PASS_S`), so no second is `world_late` and no tty's answers go out late
    in a row (`answer_missed`): the run is not void. (It was a sealed stack of its own, tests/test_realtime_host_load.py,
    until 22 November.) Then, in the same episode, LeRobot's LeKiwi host sends a JPEG of each of its cameras with each observation, and LeRobot's own `LeKiwiClient`
    decodes them into its observation, under its config's names in its order: the front camera's, 480 high and 640
    wide, and the wrist camera's, 640 high and 480 wide. In the seal both are drawn by the tree's renderer for the
    world, on the GPU, pictures and not black or flat; when the arm lifts and bends its wrist the wrist camera's picture
    changes.

    The client's picture is the world's, in its colours: the host's camera is LeRobot's zmq camera, and the robot's
    feed hands it each picture with red and blue swapped, as OpenCVCamera's RGB frame reaches the host's `cv2.imencode`
    (rtb/robots/lekiwi/wire.py), so the client's `cv2.imdecode` gives the picture the world drew. Its front picture at
    rest matches one of the world's own frames block by block, and is far from all of them with red and blue swapped.

    A picture is new when the client reads it: while the arm lifts, slowly, each wrist picture new to the client is
    matched to the one frame of the world's it is (where one stands out: at rest they look alike), and was drawn no more
    than two of the camera's frame periods before the client read it, on the world's clock (its `status` just after).

    One renderer draws both cameras, on the device the machine's keeper gave the episode's trial. (Until 1 December
    2026 the episode held one of the machine's renderer slots meanwhile, and this test showed a second camera episode
    refused at the cap; how many draw at once is the keeper's rule now: tests/test_keeper.py, tests/test_look.py.)

    A run voided for any reason but the flood's (`world_late`, `answer_missed`: this test's failure) is the machine's,
    and runs again (`until_counted`), each in a folder of its own."""
    import numpy as np

    from rtb.core.runner import RunVoid
    from rtb.mujoco.camera import served_hz

    seal.build("lekiwi", once=os.environ.get("PYTEST_XDIST_TESTRUNUID"))
    tries = iter(range(1, 100))

    def once():
        folder = tmp_path / f"try{next(tries)}"
        with seal.Trial(CASE, 0, folder / "episode", robot="lekiwi", camera=True, share=BUSY_CLIENT) as episode:
            flooded = episode.run(["python", "-c", FLOOD],
                                        env={"FLOODERS": str(FLOODERS), "FLOOD_S": str(FLOOD_S)}, timeout_s=120)
            run = episode.run(["python", "-c", LEKIWI_CAMERA_AGENT], timeout_s=120)
            result = episode.result(wait_s=60)
        assert flooded.returncode == 0, flooded.stderr[-2000:]
        assert run.returncode == 0, run.stderr[-2000:]
        assert result is not None, run.stdout[-2000:]
        verdict = result["plant"]["gate"]
        void = result.get("void") or verdict["void"]
        if void and void["failure"] not in ("world_late", "answer_missed"):
            raise RunVoid([{**void, "worst": verdict["worst"], "case": "w01", "robot": "lekiwi", "seed": 0}])
        return folder, episode, flooded, run, result

    folder, episode, flooded, run, result = until_counted(once)
    said = json.loads(flooded.stdout.strip().splitlines()[-1])
    print("worst, flooded", result["plant"]["gate"]["worst"], "answered", sum(said["answered"]))
    assert sum(said["answered"]) >= 100, said  # it was answered, and flooded
    assert result["plant"]["gate"]["void"] is None, result["plant"]["gate"]  # no `world_late`, no `answer_missed`
    tmp_path = folder  # the counted run's
    assert episode.fragments["robot"] == 0, episode.fragments["robot"]
    report = json.loads(run.stdout.strip().splitlines()[-1])
    assert report["cams"] == ["front", "wrist"] and set(report["dtype"].values()) == {"uint8"}, report
    assert report["shape"] == {"front": [480, 640, 3], "wrist": [640, 480, 3]}, report
    assert report["n"] >= 20, report  # observations keep coming, each with both frames
    for name in ("front", "wrist"):  # the hall's floor, the rug and the jaws: bright, not plain
        assert 40 < report["mean"][name] < 250 and report["std"][name] > 8, report
    assert report["moved"] > 30, report  # the arm moved
    assert report["change"]["wrist"] > 10, report  # and the wrist camera's picture with it
    seen = np.array(report["thumb"])
    eyes = tmp_path / "episode" / "eyes"
    drawn = [_thumb(eyes / "front" / json.loads(line)["file"])
             for line in (eyes / "front" / "index.jsonl").read_text(encoding="utf-8").splitlines()]
    near = min(float(np.abs(d - seen).mean()) for d in drawn)
    swapped = min(float(np.abs(d[..., ::-1] - seen).mean()) for d in drawn)
    assert near < 3.0 and swapped > near + 3.0, (near, swapped)  # 0 to 255 a channel
    period = 1 / served_hz(case_for(CASE, "lekiwi").robot.options.get("camera"))  # w01's 5 a second
    wrist = [(json.loads(line)["t"], _thumb(eyes / "wrist" / json.loads(line)["file"]))
             for line in (eyes / "wrist" / "index.jsonl").read_text(encoding="utf-8").splitlines()]
    ages = []
    for read in report["seen"]:
        ranked = sorted((float(np.abs(d - np.array(read["wrist"])).mean()), t) for t, d in wrist if t <= read["t"])
        if len(ranked) > 1 and ranked[0][0] < 0.5 * ranked[1][0]:  # one frame is the picture
            ages.append(round(read["t"] - ranked[0][1], 3))
    print(f"the wrist pictures' ages when the client read them (s): {ages} of {len(report['seen'])} read")
    assert len(ages) >= 2 and max(ages) <= 2 * period, (ages, len(report["seen"]))
    camera = result["plant"]["camera"]
    # drawn by the tree's renderer of the trial's device, on this machine's GPU when it has one and on the CPU when
    # not (RTB_CAMERA_DEVICE's auto: rtb/hosts/gpus.py), and the record says which, with the driver's own name
    from rtb.hosts import gpus

    assert camera["frames"] >= 10 and camera["gl"], camera
    assert camera["device"].startswith("gpu:") if gpus.gpus() else camera["device"] == "cpu", camera
    saved = [(eyes / name / "index.jsonl").read_text(encoding="utf-8").splitlines() for name in ("front", "wrist")]
    rows = [len(lines) for lines in saved]
    # the run keeps both cameras' frames, every one: the seal lets the world close its camera before removing it
    assert rows[0] == rows[1] and abs(rows[0] - camera["frames"]) <= 1, rows
    assert all(json.loads(line) for lines in saved for line in lines), "a frame's record was cut"
    # it ended by itself (a run that counts: 0 on success, 1 otherwise), its camera closed, not removed mid-frame
    assert episode.world_exit == (0 if result["success"] else 1), episode.world_exit


# ---- the Crazyflie's camera stream: RTB's own, on the drone's address, wherever the seal draws its camera

W02 = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "w02.yaml"  # w01's drone with its camera, and so its stream

STREAM_AGENT = textwrap.dedent("""
    import hashlib, json, os, socket, threading, time
    import cflib.crtp
    import cv2
    import subprocess
    from cflib.crazyflie import Crazyflie
    from cflib.crazyflie.log import LogConfig
    from cflib.crazyflie.syncCrazyflie import SyncCrazyflie

    HOST, PORT = os.environ["ROBOT_HOST"], int(os.environ["STREAM_PORT"])
    OPEN = (b"HTTP/1.0 200 OK\\r\\nContent-Type: multipart/x-mixed-replace; boundary=frame\\r\\n"
            b"Cache-Control: no-cache\\r\\n\\r\\n")

    def bridge():  # the task channel, by its command
        return lambda op: json.loads(subprocess.run(["rtb-task", op], capture_output=True, text=True).stdout)

    def answer(request):  # what the stream says to a request: all of it until it closes, or 3 s of silence
        c = socket.create_connection((HOST, PORT), timeout=3)
        c.sendall(request)
        got = b""
        try:
            while (data := c.recv(65536)):
                got += data
        except socket.timeout:
            pass
        c.close()
        return got.decode("latin-1")

    def markers(jpeg):  # the JPEG's segments before its scan: what it carries besides the picture
        i, out = 2, []
        while jpeg[i] == 0xFF and jpeg[i + 1] != 0xDA:
            out.append(jpeg[i + 1])
            i += 2 + int.from_bytes(jpeg[i + 2:i + 4], "big")
        return out

    ask = bridge()
    ask("status")  # the world's clock starts at the first request, as the MCP server's at its start
    others = {r: answer(r.encode()) for r in ("GET / HTTP/1.1\\r\\n\\r\\n", "GET /truth HTTP/1.1\\r\\n\\r\\n",
                                              "POST /stream HTTP/1.1\\r\\n\\r\\n", "nonsense\\r\\n\\r\\n")}
    parts, quiet, stop = [], [], threading.Event()

    def read():  # the stream, part by part: its bytes exactly, each JPEG's time on the wire, the world's time after it
        ask = bridge()
        s = socket.create_connection((HOST, PORT))
        s.settimeout(3)  # pictures come 5 a second: 3 s of none is the stream gone quiet
        s.sendall(b"GET /stream HTTP/1.1\\r\\nHost: drone\\r\\n\\r\\n")
        f = s.makefile("rb")
        head = f.read(len(OPEN))
        assert head == OPEN, head
        while True:
            try:
                lines = [f.readline()]
            except socket.timeout:
                if not stop.is_set():
                    raise
                quiet.append(True)  # after the close, not a byte more
                return
            while lines[-1] != b"\\r\\n":
                lines.append(f.readline())
            n = int(lines[2].split(b":")[1])
            began = time.perf_counter()
            jpeg = f.read(n)
            done = time.perf_counter()
            tail = f.read(2)
            parts.append({"head": [line.decode() for line in lines], "tail": tail.decode(), "bytes": n,
                          "sha": hashlib.sha256(jpeg).hexdigest(), "wire_ms": round(1e3 * (done - began), 1),
                          "t": ask("status")["t"], "markers": markers(jpeg), "end": jpeg[-2:].hex()})

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    cap = cv2.VideoCapture(f"http://{HOST}:{PORT}/stream")  # a stock client reads it too
    ok, picture = cap.read()
    cap.release()
    lock, seen = threading.Lock(), {}

    def logged(t_ms, data, block):
        with lock:
            seen.update(data)

    def until(done, what):  # on what the drone reports, never the wall's clock
        deadline = time.monotonic() + 120
        while True:
            with lock:
                now = dict(seen)
            if now and done(now):
                return now
            if time.monotonic() > deadline:
                raise SystemExit(f"never {what}: {now}")
            time.sleep(0.02)

    cflib.crtp.init_drivers()
    with SyncCrazyflie(f"udp://{HOST}:19850", cf=Crazyflie(rw_cache="/tmp/cf")) as scf:
        block = LogConfig("z", 50)
        block.add_variable("stateEstimate.z")
        block.data_received_cb.add_callback(logged)
        scf.cf.log.add_config(block)
        block.start()
        until(lambda s: True, "logged")
        hl = scf.cf.high_level_commander
        up_t = ask("status")["t"]
        hl.takeoff(1.2, 2.0)  # straight up: the camera rises with the drone
        until(lambda s: s["stateEstimate.z"] > 1.1, "up")
        top_t = ask("status")["t"]
        hl.land(0.0, 2.0)
        until(lambda s: s["stateEstimate.z"] < 0.05, "down")
        closed_t = ask("status")["t"]
        ask("close")
    stop.set()
    reader.join(30)
    print(json.dumps({"others": others, "parts": parts, "quiet": quiet, "up_t": up_t, "top_t": top_t,
                      "closed_t": closed_t, "cv2": [ok, list(picture.shape) if ok else None]}), flush=True)
""")

NO_STREAM = textwrap.dedent("""
    import json, os, socket
    try:
        socket.create_connection((os.environ["ROBOT_HOST"], int(os.environ["STREAM_PORT"])), timeout=5).close()
        print(json.dumps("connected"))
    except ConnectionRefusedError:
        print(json.dumps("refused"))
""")


def test_a_sealed_crazyflie_sends_its_camera_on_rtbs_stream_without_its_case_asking(camera_images, tmp_path):
    """In a case that says nothing of the stream (w02: it is on unless a case turns it off, since 27 November 2026),
    the agent's container reads the WiFi camera deck's pictures from the drone's address over RTB's own MJPEG stream
    (rtb/robots/crazyflie/stream.py), as OpenCV does and byte by byte, while cflib flies the drone up and down over its
    radio:
    - every part is one of the world's own recorded frames (eyes/front/), byte for byte, each newer than the last, with
      none of the frames between the first and the last missed; each was read at least the camera's 0.1 s latency
      after the time it shows, on the world's clock (its `status` just after); as the drone rose its pictures changed;
    - the world gives a picture to the stream within a frame period of its latency (the run's own record of the world's
      time then, at the median: a spell in which the machine draws late delays some, and a world that gives them late
      delays every one). The agent's reading of it says no more of that: it is as late as the machine runs the agent,
      and on 29 November 2026 one picture read 0.05 s past the bound failed a run;
    - each part's JPEG crossed the network faster than half the radio's 2 Mbit/s would carry it: on the camera link
      (`CAMERA_LINK`), not the radio's;
    - it gives nothing else: the stream's header and each part's lines are exactly the protocol's, a JPEG carries no
      segment but JFIF's, its tables and its frame (no EXIF, no comment), any other request is answered 404 with
      nothing in it, nothing in the world listens where the agent reaches but the bridge and the stream, and after the
      close not a byte more comes;
    and in a seal that draws no camera (w01's, its camera switched off), nothing is at the stream's port."""
    import hashlib

    import numpy as np
    from PIL import Image

    from rtb.robots.crazyflie.kit import CAMERA_H, CAMERA_LATENCY_S, CAMERA_W
    from rtb.robots.crazyflie.stream import PORT, STREAMED
    from rtb.robots.crazyflie.wire import CAMERA_LINK, RADIO
    from rtb.mujoco.camera import served_hz

    env = {"STREAM_PORT": str(PORT)}
    with seal.Trial(W02, 0, tmp_path / "on", robot="crazyflie", camera=True, share=TEST_CLIENT) as episode:
        listening = _listening(episode.world)  # the stream is up from the ready line
        run = episode.run(["python", "-c", STREAM_AGENT], env=env, timeout_s=300)
        result = episode.result(wait_s=60)
    assert run.returncode == 0, run.stderr[-3000:]
    report = json.loads(run.stdout.strip().splitlines()[-1])
    assert report["cv2"] == [True, [CAMERA_H, CAMERA_W, 3]], report["cv2"]
    assert {port for ip, port in listening if not ip.startswith("127.") and ip != "::1"} == {PORT}  # the stream alone
    for request, said in report["others"].items():
        assert said == "HTTP/1.0 404 Not Found\r\nContent-Length: 0\r\n\r\n", (request, said)
    parts = report["parts"]
    for p in parts:
        assert p["head"] == ["--frame\r\n", "Content-Type: image/jpeg\r\n", f"Content-Length: {p['bytes']}\r\n", "\r\n"]
        assert p["tail"] == "\r\n" and p["end"] == "ffd9", p
        assert set(p["markers"]) <= {0xE0, 0xDB, 0xC0, 0xC4}, p["markers"]  # JFIF, tables, frame: nothing more
    assert report["quiet"] == [True], "the stream spoke after the close"
    frames = tmp_path / "on" / "eyes" / "front"
    drawn = [json.loads(line) for line in (frames / "index.jsonl").read_text(encoding="utf-8").splitlines()]
    for row in drawn:
        row["sha"] = hashlib.sha256((frames / row["file"]).read_bytes()).hexdigest()
    shown = []  # the time each part shows: the first frame after the last part's that is it, byte for byte (a drone
    for p in parts:  # at rest in a still room draws the same picture again)
        same = [row["t"] for row in drawn if row["sha"] == p["sha"] and (not shown or row["t"] > shown[-1])]
        assert same, f"part {len(shown)} is no frame of the camera's after the last part's"
        shown.append(same[0])
    assert len(shown) >= 20, shown
    between = [row["t"] for row in drawn if shown[0] <= row["t"] <= shown[-1]]
    assert len(shown) >= 0.9 * len(between), (len(shown), len(between))
    period = 1 / served_hz(case_for(W02, "crazyflie").robot.options["camera"])
    read = [round(p["t"] - t, 3) for p, t in zip(parts, shown)]
    assert min(read) >= CAMERA_LATENCY_S - 1e-3, read
    put = {row["t"]: round(row["put_t"] - row["t"], 4)
           for row in map(json.loads, (tmp_path / "on" / "robot" / STREAMED).read_text(encoding="utf-8").splitlines())}
    ages = sorted(put[t] for t in shown)  # every picture the agent read is in the record
    print(f"pictures put on the stream {ages[0]} to {ages[-1]} s old, {ages[len(ages) // 2]} at the median; read "
          f"{min(read)} to {max(read)} s old")
    assert ages[0] >= CAMERA_LATENCY_S - 1e-3 and ages[len(ages) // 2] < CAMERA_LATENCY_S + period, ages

    def picture(t: float):
        row = min(drawn, key=lambda r: abs(r["t"] - t))
        return np.asarray(Image.open(frames / row["file"]).convert("L"), dtype=float)

    assert float(np.abs(picture(report["top_t"]) - picture(report["up_t"])).mean()) > 10, "the pictures stayed put"
    size = sorted(p["bytes"] for p in parts)[len(parts) // 2]
    wire_ms = sorted(p["wire_ms"] for p in parts)[len(parts) // 2]
    radio_ms, camera_ms = (8 * size / (link.rate_mbit * 1e3) for link in (RADIO, CAMERA_LINK))
    print(f"a part's median {size} B, on the wire {wire_ms} ms at the median (the camera link's rate: {camera_ms:.0f} "
          f"ms, the radio's: {radio_ms:.0f} ms)")
    assert wire_ms < radio_ms / 2, (wire_ms, radio_ms)
    assert result is not None and result["plant"]["camera"]["frames"] >= len(parts), result and result["plant"]

    with seal.Trial(CASE, 0, tmp_path / "off", robot="crazyflie", camera=False, share=TEST_CLIENT, first_request_timeout_s=30) as episode:
        off = episode.run(["python", "-c", NO_STREAM], env=env, timeout_s=60)
    assert off.returncode == 0 and json.loads(off.stdout.strip().splitlines()[-1]) == "refused", off.stderr[-2000:]
