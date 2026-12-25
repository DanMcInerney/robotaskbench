"""Markers for the free suite, set by file, its lanes, the order tests start in, and the per-test report that `rtb dev test`
(rtb/testing/suite.py) reads. There is one suite, every test here but the paid ones, and `rtb dev test` runs it at one of
its levels by RTB_TEST_SELECT (rtb/testing/reach.py): the tests that boot no stack (`rtb dev test`), those and the stack
tests a change can reach (`--merge`), all of it but the `manual` tests (`--full`), or the manual tests alone
(`--manual`), each part in its own pytest run; plain `pytest` runs every test.

Engine markers, set by file (FILE_MARKERS):
- `fast`: engine-free (fake plant, maps, case files, the bridge and the live path without a model).
- `mujoco`: needs MuJoCo (engine contracts, case validity and baselines, cheaters, replays).
- `blender`: needs Blender and the downloaded assets (the worlds' render scenes and visual models, which the cameras
  draw on the GPU); they skip when Blender or the assets are missing.
- `live`: paid; skipped unless RTB_PAID=1. Mark such a test `@pytest.mark.live`, or map its file to "live".

Other markers, set on a test (or a whole file with `pytestmark`, or one `pytest.param(..., marks=...)`):
- `stack`: boots containers of a robot's, in the lane `lane`, whose robots are `robots` (rtb/testing/resources.py): it
  runs with the stacks, and a test that asks the machine's keeper for a trial's room and declares none fails
  (`_a_test_that_declares_no_stack_is_given_none`).
- `contract`: a static check of what crosses responsibilities: no stack, no container, no render. It runs in the
  quick part with the rest; the summary counts the contracts apart.
- `host`: an item parametrised by a robot on the real-time host that needs no running robot (it builds the kit's
  model, reads its sheet or its options): it runs in this process, not in a stack of its own (rtb/testing/world_lane.py).
- `manual`: a slow real-time stack test that only `rtb dev test --manual` runs, never another level or `--merge`'s reach; plain `pytest`, or a test named by its node
  id, runs it.
A sweep over every seed or every pair is not a test (rtb/testing/suite.py), and no marker takes a test out of the
automatic levels but `live` and `manual`.

Every test file must be listed in FILE_MARKERS, so a new file is classified on purpose. The lanes, each a family of
xdist groups whose tests run one after another on one worker, keep what shares a machine limit in step with it (this
file makes xdist's default `load` honour groups, as `loadgroup` does). A test's family is the one it declares
(rtb/testing/resources.py):
- `seal`: every sealed stack on the real-time host, in SEAL_LANES lanes: the machine's keeper holds any that would not
  fit (rtb/keeper/);
- `sealhost`: the seal's runs of a robot on this host (the Crazyflie, a stand-in), in SEAL_HOST_LANES lanes;
- `burger`: the unsealed TurtleBot3 stacks, in one lane (the wait_ms test takes two stacks);
- `stack`: every other test that boots a robot's stack on the real-time host, in STACK_LANES lanes; beside two sealed
  stacks one unsealed fits, so a lane may wait its turn;
- `realtime`: the bridge, wire and conformance tests that depend on wall time, in REALTIME_LANES lanes;
- `linux`: the `linux` tests, each in a plain world container where this isn't Linux (given its robot's world's rtprio
  limit: the Burger's, for the test of a reader at SCHED_FIFO), in one lane: several time the devices process on the
  real clock, and a dozen such containers started at once took Docker's VM from them;
- `render`: the camera tests, in one lane, so no two of them draw on the GPU at once.
The collected tests are ordered longest first, by their time in the previous run, or for a test this checkout has not
timed (a fresh worktree has no runs/) the committed record's, tests/durations.json (rtb/testing/durations.py), so the
slow lanes start at once and the tail is short; each lane family is dealt longest first into its lightest lane by the
committed record alone, so every worktree deals the same lanes. On Windows the tests outside the
real-clock lanes run below normal priority (`pytest_runtest_setup`).

A test item parametrised by a robot that runs only in the world image (a robot on the real-time host, the TurtleBot3
Burger and the Pupper, on any host but that image) runs there, in a fresh stack of its own, and its outcome is the item's
here (`pytest_pyfunc_call`, rtb/testing/world_lane.py), unless it is marked `host`. A test about the world, the referee or
a camera's lines of sight, in which the robot does nothing, takes LeKiwi's body held still in this process instead
(`held_lekiwi`).

A sealed test whose agent is a scripted test client (a login, a flood, a probe, a stock client) gives that agent a small
operator budget, as an operator may set a box's `share` for a run (rtb/testing/budgets.py): 1 CPU and 2 GiB
(`TEST_CLIENT`), 2 CPUs and 4 GiB for the Microduck's WebRTC client, which decodes video (`VIDEO_CLIENT`), 2 CPUs and
2 GiB for the flood's 8 threads (`BUSY_CLIENT`). The keeper counts a solver's box at its limits, so smaller ones start
sooner; the gate and every limit are unchanged. A test about the caps keeps the defaults (4 CPUs,
8 GiB, no swap): the cut test, which reads them from the agent's HostConfig, and F2's agent working past them.

**The tests' stacks ask the checkout's own keeper** (rtb/keeper/), as any run's do: one room for the machine,
whatever asks, and what their trials are measured to use is kept with the machine's. So the first run on a machine
finds each kind of stack never measured, counted at the most it may use, and its stacks start two or three at a
time; from the second on they start as they fit. A test that records Docker in a seal's or a stack's place brings a
keeper in its own process, of a machine made up for it (`keeper_here`).
"""

from __future__ import annotations

import ctypes
import json
import os
import platform
import sys
from pathlib import Path

import pytest

from rtb.testing import resources
from rtb.testing.durations import committed, longest_first
from rtb.testing.resources import Lane, Resources

FILE_MARKERS = {
    "test_core.py": "fast",
    "test_adaptive.py": "fast",  # CUBIC adaptive concurrency controller, retry budgets, circuit breaker & keeper target recovery
    "test_signals.py": "fast",  # zero-MITM upstream 429/529/503/quota/auth signal detection & Retry-After parsing
    "test_parallel_robustness.py": "fast",  # multi-host adaptive scheduling, categorized retries, OAuth, HTTP fleet & resume
    "test_scoring.py": "fast",  # the graded score at the level of the State: patterns, kept and broken, safety factor, collateral
    "test_worlds.py": "fast",
    "test_boundaries.py": "fast",  # the engine-free packages import no engine, nor the hosts, the install and the keeper the run
    "test_documents.py": "fast",  # the documents name only commands, files, modules and settings there are
    "test_bridge.py": "fast",
    "test_requests.py": "fast",  # what a client sends, read once: refused, logged and replayed; the client's own half
    "test_episode_end.py": "fast",  # its owner's stop in each phase, and the run's files, the result last
    "test_px4_sitl.py": "mujoco",  # sensor-fed PX4 and motor replay
    "test_qualification.py": "mujoco",  # sealed team interfaces and simultaneous sensor clients
    "test_exposure.py": "mujoco",  # GPU exposures through ROS, depth alignment and failure isolation
    "test_counterfactuals.py": "mujoco",  # official scoring, perturbations and chain recovery
    "test_tasks.py": "fast",  # a case with several tasks, given one at a time: in process and over the bridge
    "test_compose.py": "fast",  # a case named by its blocks: chain text, the short form, the scene rule, Pickup
    "test_mission_graph.py": "fast",  # MissionGraph combinators (then/all/any/if/fallback/on/invariants) and unified floor place
    "test_packages.py": "fast",  # 7-package schema, content hashing, proof.json, catalog views, bench min_proof_level
    "test_perturbations_metrics.py": "mujoco",  # orthogonal physics perturbations (MjModel isolation) & secondary controller metrics
    "test_sharing.py": "fast",  # 1:1 Python API, .rtb bundle export/unpack/verify, rtb freeze, pinned remote refs
    "test_author_prove.py": "mujoco",  # rtb.author custom Python refs, fast soundness prove (<60s), and headless rtb see
    "test_multimodal_authoring.py": "mujoco",  # multimodal media inspect, robot match/workspace, cutlery/mesh objects, aligned check, b601 prove & sheet
    "test_autopsy_diff_mcp.py": "fast",  # rtb autopsy, rtb diff (bootstrap CIs + regressions), and stdio rtb mcp server
    "test_roster.py": "fast",  # Phase 3.1: unified N-robot Roster, topologies, heterogeneous Case, run_roster, Rung 4 admission
    "test_multirate.py": "mujoco",  # Phase 3.2: heterogeneous GCD multi-rate MuJoCo stepping & option reconciliation
    "test_radio.py": "mujoco",  # Phase 3.3: world-shaped RadioMedium, MuJoCo wall LOS raycast, anti-collusion proxy
    "test_arena_templates.py": "fast",  # Phase 3.4: mount-point attachments, World Tick API, custom rule, all 12 arena templates
    "test_tournament.py": "fast",  # Phase 3.5: multi-solver Bench, OpenSkill ratings, N-way rotation, cross-play, rtb tournament CLI
    "test_physics_truthfulness.py": "mujoco",  # zero-xfrc ground contact, 4-rotor flight, zero self-penetration, real grasping, fisheye
    "test_phase3_acceptance.py": "mujoco",  # Phase 3.6: live MuJoCo 4-robot heterogeneous handoff over radio, 4-solver tournament, 8 matches unchanged
    "test_traits_probe.py": "mujoco",  # Phase 4.1: composable RobotTraits & direct MjModel kinematic/reach/settling probing
    "test_robot_import.py": "mujoco",  # Phase 4.2: L0 URDF/MJCF importer & universal ImportedRobot adapter across all families
    "test_l1_bridges.py": "mujoco",  # Phase 4.3: L1 wire-compatible ROS2/LeRobot/ArduPilot/PX4 loopback bridges in MuJoCo
    "test_parts_bus.py": "fast",  # Phase 4.4: L2 declarative parts bus (STS3215, Dynamixel, Damiao/SocketCAN MIT codec, IMU/ToF/Lidar)
    "test_phase4_acceptance.py": "mujoco",
    "test_places_objects.py": "mujoco",
    "test_phase5_acceptance.py": "mujoco",
    "test_phase6_acceptance.py": "mujoco",
    "test_phase7_acceptance.py": "mujoco",
    "test_partial_scoring.py": "contract",
    "test_phase8_moonshot.py": "mujoco",  # Phase 8: RealismEngine, parallel batch sweep, stress AUGC, Sim2Real fidelity & copilot
    "test_phase9_dogfood.py": "mujoco",  # Phase 9: dogfood regression tests (DirectDevKit, AutoAgent, portable export, fork/diff/studio)
    "test_phase10_ecosystem_3d_worldmodel.py": "mujoco",  # Phase 10: DirectDevKit arms, RTBEnv/VecEnv, LeRobot/VLA, 3D Studio, rtb worldmodel
    "test_phase11_visual_and_standard.py": "mujoco",  # Phase 11: Gap #1 GPU RGB-D/DR stack + RTB suite, evasion, stations & MCP
    "test_direct_sensors.py": "mujoco",
    "test_phase12_flagship_robots.py": "mujoco",  # Phase 12: Flagship Menagerie robots (ALOHA, Franka Panda, Stretch 3, Unitree G1/Go2, Skydio X2)
    "test_phase13_filament_pbr_and_traffic.py": "mujoco",  # Phase 13: Shared-VRAM Google Filament PBR, Place materials, sculpted sedans & zero-collision traffic
    "test_standard_balance_and_sensors.py": "mujoco",  # RTB 36-task balance, S0-S6 sensor ladder, shared-VRAM PlacePool & live solvability
    "test_tribology_and_motors.py": "mujoco",  # Pairwise material tribology, spatial floor friction, STS3215/fleet motor limits & battery sag
    "test_sim2real_hardening.py": "mujoco",  # Comprehensive sim2real physics, LAN wire protocols, optics, scaling, coop teams & anti-cheat regressions
    "test_dexterity_suite.py": "mujoco",  # dexterity physics:calibrated fine-manipulation suite (audit, tribology, STS3215 solvability)
    "test_dynamic_grasp_suite.py": "mujoco",  # dynamic_grasp moving-object stationary-arm suite (2D & 3D driven fixtures, AGV, solvability)
    "test_chains.py": "fast",  # fair chains drawn: `rtb tasks --draw`, a bench file's `chains:`
    "test_placement.py": "fast",  # where loose objects start: no two on one spot or in one another, else a refusal
    "test_estimate.py": "fast",  # a limit from the map where no run is recorded, against every baseline; the fake plant
    "test_chain_plumbing.py": "mujoco",  # a chain's text wherever a case file's path goes: the command line, a bench file, each world, a replay
    "test_model_cache.py": "mujoco",  # compiled MjModel binary & in-memory cache: isolation, bit-exactness, speedup
    "test_native_scene.py": "mujoco",  # Blender-free native scene & glTF compiler + lazy per-asset fetch
    "test_standing_slots.py": "fast",  # standing slots, soft reset, standby pool (live Docker test marked manual)
    "test_fleet_integrity.py": "fast",  # real-time record eligibility and run identity on resume
    "test_explicit_fsms.py": "fast",  # explicit finite state machine transitions and out-of-turn refusals
    "test_review_fixes.py": "fast",  # regression tests for architectural review fixes and explicit FSMs
    "test_trial_integrity.py": "fast",  # local solver selection, telemetry, judging and result consumers
    "test_robot_model_identity.py": "mujoco",  # compiled package contents on memory and disk cache hits
    "test_tui.py": "fast",  # live ANSI TUI dashboard snapshot & redraws + --no-tui flag
    "test_stl_checks.py": "fast",  # continuous STL margins, new check leaves, and 20 Hz predicates.jsonl
    "test_chain_stack.py": "mujoco",  # `rtb up` of a chain's text on LeKiwi's stack: the world's command line, its tasks (manual)
    "test_versus.py": "fast",  # two solvers against each other on the fake plant: the case, the sides, the record, the gates
    "test_versus_stages.py": "fast",  # a match side graded by the stage it reached, on the fake plant
    "test_versus_bridge.py": "fast",  # a match over the bridge: an endpoint per solver, each bound to its side
    "test_crazyflie_stream.py": "fast",  # the Crazyflie's camera stream over TCP: the connections it serves at once
    "test_versus_mujoco.py": "mujoco",  # two Crazyflies racing in MuJoCo, unsealed: the gates, the files, the links, replay
    "test_versus_balloon.py": "mujoco",  # attachments, entities of their own, and the balloon duel
    "test_versus_hunt.py": "mujoco",  # the hunt: a supply pad loads a drone that starts empty, and the stages grade each side
    "test_versus_knife.py": "mujoco",  # the knife hunt: a held knife pops, a thrown or dropped one does not
    "test_versus_launcher.py": "mujoco",  # two Crazyflies with the launcher in MuJoCo, unsealed: a hit between them
    "test_versus_realtime.py": "mujoco",  # two robots on the real-time host racing in one world: one trial's room, one boot, one pacer
    "test_versus_starts.py": "fast",  # every race: each side as far from its own goal as the other; the duels' starts
    "test_motion.py": "fast",  # the result's `motion` block: made-up pose logs with known moves and stands; the fake plant
    "test_events.py": "fast",  # the result's `events`: truths made here with known walks, sightings and gaps, through the referee
    "test_task_channel.py": "fast",  # the task channel and rtb-task against a served world; the house as a side of one
    "test_box.py": "fast",  # the box's way out and fence, what names RTB, a solver and its run, the first task, a trial's life
    "test_live_path.py": "fast",  # a world over the bridge, what a solver is told, and a solver's runner: free
    "test_layout_worlds.py": "mujoco",  # every layout world's map against its geometry; each case's robots there
    "test_people.py": "blender",  # the baked people and pet, their visual model, and how the cameras pose them
    "test_people_library.py": "fast",  # the people's library published with its info, the bake stood in for
    "test_record.py": "blender",  # a run's record: a Crazyflie's senses; an agent's run keeping its frames and its video
    "test_pose_log.py": "fast",  # the world's part in the run's record: the writer on its pipe, which never holds an episode up
    "test_gpu_guard.py": "fast",  # the renderer cap and the GPU health check, without a GPU
    "test_scene_build.py": "fast",  # one scene build at a time when episodes start together, without Blender
    "test_render.py": "blender",  # the render scene against MuJoCo's collision; the cameras, and the CPU refused; a lens
    "test_look.py": "mujoco",  # a case's look: calibrated's rates, the Pupper's lens through the run, the prompt and the budget
    "test_camera.py": "fast",  # camera frames from the fake plant to a client over the bridge: free
    "test_run.py": "fast",  # `rtb run` with the trials stood in for: the report, machines that join and are lost, refusals
    "test_command_line.py": "fast",  # what the command line refuses, in a line, and how each command ends
    "test_install.py": "fast",  # the wheel built and run from a folder that is no checkout: its tree laid out
    "test_machine.py": "fast",  # the host adapter: hosts read from captures, and the `machine` block of every record
    "test_robots.py": "fast",  # robot packages: the manifests, the folders RTB_ROBOTS names, the tables read from them
    "test_images.py": "fast",  # the images in two parts, Docker recorded: names, one build a tree, pulls, setup and doctor
    "test_artifacts.py": "fast",  # a run's downloads: packed, fetched from a folder and an address, checked by sha256
    "test_contracts.py": "mujoco",
    "test_episode_cache.py": "mujoco",  # the episode cache: unchanged episodes reused, changed ones simulated
    "test_kits.py": "mujoco",  # every kit: its sheet against its emulation, no free truth, its pilot, its product
    "test_calibrated_physics.py": "mujoco",  # physics calibrated: the case option, each seed's own drone, LeKiwi's arm as BAM's servo
    "test_realism.py": "mujoco",  # a case's realism: a fall that fails the run, where each body was set down
    "test_wire.py": "mujoco",  # a kit's own protocol on the wire: the Crazyflie's CRTP over UDP, LeKiwi's ZeroMQ host
    "test_conform.py": "mujoco",  # rtb dev record and rtb dev conform: RTB's recordings of itself conform; broken kits do not
    "test_seal.py": "mujoco",  # the seal in Docker: an agent flies the Crazyflie by cflib and reaches nothing else
    "test_versus_seal.py": "mujoco",  # a sealed match in Docker: each side reaches its own robot and endpoint, nothing else
    "test_versus_seal_realtime.py": "fast",  # a sealed real-time match's Docker commands, verdict and room: Docker a recorder
    "test_versus_seal_realtime_stack.py": "mujoco",  # one sealed LeKiwi match on its stack, probed from each container
    "test_versus_seal_realtime_cameras.py": "mujoco",  # one sealed LeKiwi match whose agents see: each side's own cameras
    "test_versus_seal_realtime_microduck.py": "mujoco",  # one sealed Microduck match: each agent its own robot and camera
    "test_live_match.py": "fast",  # the live path's match with the seal and the agents stubbed: free
    "test_suite_runner.py": "mujoco",  # the runner's own machinery: once per run, durations, the paid-run guard's tier
    "test_cases.py": "mujoco",
    "test_cheaters.py": "mujoco",
    "test_chance.py": "fast",  # the chance sweep on the fake plant: what it keeps, and that it goes on where it stopped
    "test_staleness.py": "fast",  # the staleness sweep's reading of made-up rows: kept, dropped, the table and the proposal
    "test_city.py": "mujoco",  # the city: its script remakes it; a lone Crazyflie flies a leg of its race
    "test_references.py": "mujoco",  # the reference kinds no case uses yet (track, push, a keyed fetch), on fixtures
    "test_chain_references.py": "fast",  # LeKiwi's Carry and Push references from chains' starts, on a kinematic stand-in
    "test_inaction.py": "mujoco",  # inaction without physics: the referee over a frozen robot and the seeded movers
    "test_replay.py": "mujoco",
    "test_b601.py": "mujoco",  # the reBot B601-DM on a bare table: its motors' sag, its gripper, its feedback, its pilot
    "test_sts_profile.py": "mujoco",
    "test_loaded_arm.py": "mujoco",
    "test_lekiwi_wheels.py": "mujoco",
    "test_so101.py": "mujoco",  # the SO-101 on a bare table: limp then held, its look, its jaws' yaw, a refused point
    "test_stations.py": "mujoco",  # where the arms are bolted in each world: the map's names, the scene, their reach
    # the B601's wire in a sealed stack: a login runs LeRobot's own follower, and the camera reaches the agent (manual)
    "test_b601_stack.py": "mujoco",
    # the B601's wire with no stack: the PC's calibration and what a solver is told, the in-process stand-in's bytes,
    # the motors' law on a joint of its own
    "test_b601_realtime.py": "mujoco",
    "test_lerobot_relay.py": "fast",  # RTB's relay on an arm's PC, the B601's and the SO-101's, against a stub follower
    # the SO-101's wire with no stack: the PC's calibration, what a solver is told, LeRobot's packets and the stand-in
    "test_so101_realtime.py": "mujoco",
    # the SO-101's wire in a sealed stack: a login runs LeRobot's own follower, and the camera reaches the agent (manual)
    "test_so101_stack.py": "mujoco",
    "test_assets.py": "mujoco",  # the asset catalog and its collision json, compiled as MuJoCo meshes; no Blender needed
    "test_launcher.py": "mujoco",  # the Crazyflie's launcher deck, the world's side: tank, mechanism, pellets, referee
    "test_crazyflie_pilot.py": "mujoco",  # the pilot over a flight's phases, with the truth a stub and no firmware
    "test_crazyflie_firmware.py": "mujoco",  # the firmware in the loop: its tables, its bench in MuJoCo, its libm; the
    # key's build is made first where it is missing (a fixture), and a build that cannot be made fails, never skips
    "test_clock.py": "fast",  # the clock owner's tick and pace, with a stand-in firmware alone on its clock (rtb/hosts/clock.py)
    "test_dynamixel.py": "fast",  # the Dynamixel protocol 2.0 emulator: codec, bus timing, the XL430, ROBOTIS's tables
    "test_untrusted_ttys.py": "mujoco",  # every serial parser: one result a frame, none lost behind a refusal, no bytes that fail a model
    "test_damiao.py": "fast",  # the Damiao USB-CAN bridge and motors the B601 runs on: motorbridge 0.5.6's own bytes, the motors' rules, the bus's timing, the devices side
    "test_bno08x.py": "fast",  # the BNO08x at SHTP: the hub's rules by raw transactions, and the Pupper's driver at its pin
    "test_turtlebot3_firmware.py": "fast",  # the OpenCR's firmware alone on its bus: no engine (Docker builds it)
    "test_turtlebot3.py": "mujoco",  # the Burger whole on the real-time host: boot, sensors, the scripted drive, faults, drift
    # the Burger's camera: its sheet, its site and the ring's two sides with no stack; a sealed stack at the manual level
    "test_turtlebot3_camera.py": "mujoco",
    # LeKiwi's world and robot image agree: the cameras' ring, the calibration file (contracts); and one stack, in the world
    # lane (the physics thread held, the devices process answering on time), which is no contract: each test says so itself
    "test_lekiwi_realtime.py": "fast",
    "test_pupper_image.py": "fast",  # the Pupper v3's robot image: its launch table against the checked-in copy
    "test_microduck_build.py": "fast",  # the Microduck's daemons as the world image holds them: --help, webrtcsink
    "test_realtime_seal.py": "mujoco",  # the seal's real-time path, on a stand-in kit: the solver's view, the cut, the disk
    "test_seal_verdict.py": "fast",  # the seal's verdict on a real-time episode, the cut's and the disk's, Docker a recorder
    "test_world_endings.py": "fast",  # a world's start and end, told by type: the real entry in its own process, Docker a stand-in
    "test_realtime_gate.py": "fast",  # the real-time gate: each failure by name, void or the solver's, and the classifier's
    "test_realtime_rtdev.py": "mujoco",  # the device layer in a real robot's container: every answer is its call's after the world stalled
    "test_realtime_tables.py": "fast",  # the tables between the world's two processes: two processes on one memfd, no stack
    # a stack is a trial of the keeper's from its room to its removal, Docker a recorder; a devices process
    # that is killed or stopped makes its run void; the devices served with no break across a gap, and the Pupper's mailboxes
    # (`linux` tests)
    "test_realtime_asks.py": "fast",  # what a stack asks of its machine, as its trial and a run's plan both ask it
    "test_realtime_container.py": "fast",
    "test_void_runs.py": "mujoco",  # a void run raises where a run must count and is run again; a real-time reference's band
    "test_evidence.py": "fast",  # what a real-time stack's run tells the machine's keeper, from its world's word
    "test_gate_blind_spots.py": "mujoco",
    "test_cull.py": "mujoco",  # a view leaves out what cannot change its picture, and the picture is the same to the bit
    "test_renderer.py": "mujoco",  # a renderer's scenes, its door, its pictures on the CPU, over a socket to the bit
    "test_imported_wire_startup.py": "mujoco",  # imported robots' options, grippers and odometry on the served wire
    "test_validate.py": "mujoco",  # `rtb dev validate`: the committed tables hold, a worse plant fails them, the sources' traps
    "test_networks_and_watch.py": "fast",  # each network's /28 of RTB's range, a process's entry lasting as it does, one look at Docker's disk for every episode
    "test_world_lane.py": "mujoco",  # the world lane's own choices, Docker stubbed: a real-time robot's image built too
    "test_realtime_pupper.py": "mujoco",  # the Pupper's scripts a login runs (the other Pupper tests import them), and its stack walking with the physics thread held
    "test_realtime_microduck.py": "mujoco",  # the real-time host: the Microduck's daemons boot, and a stock client walks it, sealed
    # an operator's own program as the sealed solver, walking a Microduck and scored, and its head camera drawn raw to the
    # client: `mujoco`, not `blender`, so a missing asset fails the run rather than skipping the Microduck's sealed camera
    # path, which the suite must hold
    "test_command_solver.py": "mujoco",
    "test_microduck_camera.py": "mujoco",  # the ring's and the raw picture's contracts with the feed and mediad
    "test_picture_ring.py": "fast",  # the kits' shared camera ring, both sides, and the ROS camera node's part that needs no ROS
    "test_camera_failures.py": "mujoco",  # a camera that stops and a ring that's refused make the live record invalid
    "test_pupper_login.py": "mujoco",  # the Pupper's login on the real-time host: ssh, a walk, the e-stop, what sudo can't reach
    "test_pupper_board.py": "mujoco",  # the Pupper's boards, motors and body
    "test_microduck_tof.py": "mujoco",  # the ToF sensor's model: its optics' frame, the ULD's blocks, what it refuses
    "test_lsm6dsv16x.py": "fast",  # the LSM6DSV16X's registers and FIFO as robotd's bring-up and reads drive them
    "test_teardown.py": "fast",  # signals and a teardown, in processes of their own, a stand-in for docker
    "test_keeper.py": "fast",  # room by measured use, placing, a trial's line and what its end teaches, over the wire
    "test_recording.py": "fast",  # how baselines are recorded, the runs stood in for; a signal's stop, on real processes
    "test_child.py": "fast",  # a trial's child processes: their group, their parent's death, an operator's stop
    "test_room.py": "fast",  # which of a recording's runs starts next, and whose trial a world on the host asks for
    "test_testbed_ready.py": "fast",  # `rtb up`'s ready line for a real-time robot: each kit's wire, the tool's container
    "test_testbed.py": "mujoco",  # `rtb up` for a real-time robot: a tool attaches with the printed command; its end, nothing left
    "test_author_integrity.py": "fast",  # soundness, proof identity and failed task registration
}
MARKERS = {
    "fast": "engine-free tests",
    "mujoco": "tests that need MuJoCo",
    "blender": "tests that need Blender and the downloaded assets: render scenes, visual models, cameras (skipped "
               "without them)",
    "live": "paid live runs (skipped unless RTB_PAID=1)",
    "manual": "slow real-time stack tests run only by hand: `rtb dev test --manual`, which no other level runs",
    "stack(lane, robots)": "boots containers of a robot's: its lane, and the robots whose own change can break it "
                           "(rtb/testing/resources.py)",
    "contract": "static checks of what crosses responsibilities: no stack, no container, no render",
    "host": "parametrised by a robot on the real-time host but needs no running robot: runs in this process",
    "linux": "parametrised by a robot on the real-time host, needs Linux but no running robot: where the robot cannot "
             "run, a plain world container, no stack, given the rtprio limit of the robot's world",
}
os.environ["RTB_HOSTS"] = ""  # no test's run plays on the machines its developer named (rtb/bench/hosts.py)
REPORT = os.environ.get("RTB_TEST_REPORT")  # set by rtb.testing.suite: where the controller writes its rows
SELECT = os.environ.get("RTB_TEST_SELECT")  # set by rtb.testing.suite: the part of the suite this pytest run holds
_rows: list[dict] = []
_malloc_trim = getattr(ctypes.CDLL(None), "malloc_trim", None) if os.name == "posix" else None  # glibc's


def pytest_configure(config):
    for name, doc in MARKERS.items():
        config.addinivalue_line("markers", f"{name}: {doc}")
    # A plain `-n auto` (xdist's `load`) ignores xdist_group; make it behave as `--dist loadgroup`. The controller
    # picks the scheduler from `dist`; workers re-parse the command line, so they are told to tag grouped tests.
    if hasattr(config, "workerinput"):
        config.option.loadgroup = True
        # Pools started during collection (BLAS, graphics drivers) inherit this
        # mask. Changing just the worker thread at test setup leaves those pool
        # threads competing with the servo even after the test that started them.
        if APART is not None and SELECT == "quick":
            os.sched_setaffinity(0, APART[None])
    elif getattr(config.option, "dist", None) == "load":
        config.option.dist = "loadgroup"


# Two real-clock lanes take about 197 s each on the 20-core host. A third
# shares their CPU pool. Keep smaller hosts and manual load tests unchanged.
STARTED_ON = frozenset(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else frozenset()
WIDE = len(STARTED_ON) >= 18 and SELECT in ("quick", "stacks")
REALTIME_LANES = 3 if WIDE else 2
# Lanes of real-time stacks: the machine's keeper holds a stack that would not fit (rtb/keeper/room.py), so a lane may
# wait its turn.
# Since the `manual` tests left the automatic levels (22 November 2026), the stacks part holds five real-time stacks:
# the command solver (sealed) and the Pupper's, the Microduck's, LeKiwi's and the B601's references, and no Burger stack
# (its lane is the manual level's). The keeper decides how many run at once, so each has a
# lane of its own (two lanes for the three references put the Pupper's 131 s and the Microduck's 59 s in one, 189 s, the
# whole part, 22 November 2026; three for the four put the B601's 32 s and LeKiwi's 113 s, its image's build among it,
# in one, 145 s of the part's 166 s, 30 November). The seal's runs on this host: their one lane took
# 178 to 220 s, the whole part's length, so they have three (a second lane voided the sealed TurtleBot3's ROS 2 test
# beside it, which is now a manual test).
SEAL_LANES = 1  # sealed stacks of a robot on the real-time host
# Separate long camera tests that otherwise share the same worker. The
# keeper still admits each boot and sets the budget for concurrent trials.
SEAL_HOST_LANES = 4 if WIDE else 3
BURGER_LANES = 1  # the manual level's alone now; the wait_ms test takes two stacks
STACK_LANES = 4  # the other unsealed stacks: beside sealed ones, a lane waits its turn at the keeper's door
# One: the `linux` tests' 24 containers, each a few seconds, 86 s in all. Dealt to the quick part's workers as they came,
# about a dozen started together, and the devices' power-on test, which pings a servo on the real clock, failed in 3 runs
# of 4 beside them (an answer 13 to 25 ms where it is under 5 ms alone, 12 November 2026); alone it passed 6 of 6. The
# Burger's reader at SCHED_FIFO (tests/test_realtime_tables.py, 23 November) is one more: on a Linux host it starts its own
# world container given the Burger's rtprio limit, about 2 to 4 s, where this shell has none.
LINUX_LANES = 1
LANES = {Lane.SEAL: SEAL_LANES, Lane.SEALHOST: SEAL_HOST_LANES, Lane.BURGER: BURGER_LANES, Lane.STACK: STACK_LANES,
         Lane.LINUX: LINUX_LANES, Lane.REALTIME: REALTIME_LANES}
# What a lane's test weighs when the committed record has no time of any test of its family; with some, their mean
DEFAULT_WEIGHT_S = 60.0
NEEDS = pytest.StashKey[Resources]()  # what each collected item declares it needs
NOT_HERE_REASON = (f"the Crazyflie's and the Burger's firmware are 32-bit x86 programs, and this machine "
                   f"({platform.machine()}) has no QEMU to run them under (`rtb setup` builds it)")


@pytest.hookimpl(tryfirst=True)  # before xdist names each grouped test after its group
def pytest_collection_modifyitems(config, items):
    unknown = sorted({item.path.name for item in items if item.path.name not in FILE_MARKERS})
    if unknown:
        raise pytest.UsageError(f"classify {unknown} in tests/conftest.py FILE_MARKERS (fast, mujoco, blender or live)")
    try:
        for item in items:
            item.stash[NEEDS] = resources.of(item)  # before the lanes rename the groups
    except ValueError as e:
        raise pytest.UsageError(str(e)) from e
    if SELECT:  # `rtb dev test`'s levels, on every worker alike
        from rtb.testing.reach import keeps, select

        part = select(SELECT)
        out = {id(item) for item in items if not keeps(part, item.stash[NEEDS],
                                                       item.get_closest_marker("manual") is not None, item.nodeid)}
        if out:
            config.hook.pytest_deselected(items=[item for item in items if id(item) in out])
            items[:] = [item for item in items if id(item) not in out]
    _lanes(items)
    paid = os.environ.get("RTB_PAID") == "1"
    from rtb.install.needs import FIRMWARE
    from rtb.kits.firmware_build import runs_here

    firmware_here = runs_here()
    for item in items:
        item.add_marker(FILE_MARKERS[item.path.name])
        if item.get_closest_marker("live") and not paid:
            item.add_marker(pytest.mark.skip(reason="paid: set RTB_PAID=1 to run"))
        # A real-time stack's firmware runs in its containers, where a refusal on a machine that can't run it stays in a
        # container's log: it is skipped before it starts (`pytest_runtest_makereport` skips the other tests that meet one)
        needs = item.stash[NEEDS]
        if not firmware_here and needs.robot_stack and not needs.robots.isdisjoint(FIRMWARE):
            item.add_marker(pytest.mark.skip(reason=NOT_HERE_REASON))
    items[:] = longest_first(items, _group)
    if RELEASE is not None:
        # Start the device group immediately. Otherwise its reserved cores
        # sit idle behind a queue of longer, CPU-bound simulations.
        items.sort(key=lambda item: item.stash[NEEDS].lane is not Lane.LINUX)


def _lanes(items) -> None:
    """Deal each lane family's tests (what each declares it needs: NEEDS) into its lanes, longest first into the
    lightest, by the committed record of times alone (as every worker reads the same file and sorts the same ids, every
    worker deals them the same way, and so does every worktree). A test with no time there weighs what its family's
    others do on average."""
    seconds = committed()
    for family, lanes in LANES.items():
        mine = sorted((item for item in items if item.stash[NEEDS].lane is family), key=lambda item: item.nodeid)
        known = [seconds[item.nodeid] for item in mine if item.nodeid in seconds]
        unknown = sum(known) / len(known) if known else DEFAULT_WEIGHT_S
        load = [0.0] * lanes
        for item in sorted(mine, key=lambda item: -seconds.get(item.nodeid, unknown)):
            lane = load.index(min(load))
            load[lane] += seconds.get(item.nodeid, unknown)
            item.add_marker(pytest.mark.xdist_group(name=f"{family}{lane}"), append=False)


def _group(item) -> str | None:
    mark = item.get_closest_marker("xdist_group")
    return None if mark is None else str(mark.kwargs.get("name", mark.args[0] if mark.args else None))


# Keep the Linux device tests' fast CPUs separate. A servo ping has only 5 ms to return.
MIN_DEVICE_CPUS = 2


def _top_khz(cpu: int) -> int:
    """A CPU's top clock as Linux gives it, 0 where it gives none: a machine of two kinds of core says which is fast."""
    try:
        return int(Path(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/cpuinfo_max_freq").read_text())
    except (OSError, ValueError):
        return 0


def cpus_apart(started_on: frozenset[int]) -> dict[Lane | None, frozenset[int]]:
    """Reserve at most a third of the allowed CPUs. The keeper places stacks itself.

    A real-time worker may wake a separate firmware process every millisecond. Give those workers
    the next fastest CPUs as a pool, up to two per worker for the world and firmware.
    On smaller machines they keep sharing with the ordinary tests.
    """
    masks = dict.fromkeys([None, *Lane], started_on)
    budget = len(started_on) // 3
    if budget < MIN_DEVICE_CPUS:
        return masks
    fastest = sorted(started_on, key=lambda cpu: (_top_khz(cpu), cpu), reverse=True)
    # Give physics, the tty program and the device a core apiece when the
    # clock workers can still each keep one of their own.
    devices = 3 if WIDE and budget >= 3 + REALTIME_LANES else MIN_DEVICE_CPUS
    masks[Lane.LINUX] = frozenset(fastest[:devices])
    rest = started_on - masks[Lane.LINUX]
    # On wide runs the three real-clock workers share one fast CPU each.
    # Keep the remaining fast cores available for lockstep firmware.
    n = min(budget - devices, REALTIME_LANES if WIDE else 2 * REALTIME_LANES)
    if n >= REALTIME_LANES:
        masks[Lane.REALTIME] = frozenset(fastest[devices:devices + n])
        rest -= masks[Lane.REALTIME]
    else:
        masks[Lane.REALTIME] = rest
    masks[None] = rest
    return masks


APART = cpus_apart(STARTED_ON) if sys.platform.startswith("linux") and STARTED_ON else None


# The suite creates a unique run directory and removes it even on failure.
# Each xdist group stays on one worker. A worker crash leaves its cores
# reserved, so it cannot put the remaining timing checks under extra load.
RELEASE = (Path(os.environ["RTB_EPISODE_RUN"]) / "finished"
           if WIDE and APART is not None and SELECT == "quick" and "RTB_EPISODE_RUN" in os.environ else None)


def _available(group: str | None) -> frozenset[int]:
    cpus = APART[None]
    if RELEASE is not None:
        if all((RELEASE / f"linux{i}").exists() for i in range(LINUX_LANES)):
            cpus |= APART[Lane.LINUX]
        # Only the one renderer shares the clock pool while it is still active.
        if group == "render" or all((RELEASE / f"realtime{i}").exists() for i in range(REALTIME_LANES)):
            cpus |= APART[Lane.REALTIME]
    return cpus


def pytest_runtest_setup(item):
    """On Linux, the worker and children it starts inherit the CPUs for this item's lane.

    On Windows, an item outside the real-clock lanes runs below normal priority, and one in them at normal.

    Why Windows: there a robot's world runs inside Docker's VM, whose virtual CPUs are a handful of host threads that
    Windows weighs equally against each pytest worker; a dozen workers simulating and rendering at normal priority
    starved the whole VM at once (the Microduck's world answered its devices 30-51 ms late, past the 27 ms the robot
    waits, and voided every try, 7 November). Why not Linux: there the worlds' processes are the host's own, scheduled
    one thread beside another with the workers', so no single process stands for every world, and the hook would also
    be one-way (an unprivileged worker cannot raise its priority back for its next real-clock item).

    It cannot hide a void: it changes no gate, limit or try count, it never raises a real-clock item above normal, and
    every void is still the gate's own verdict on the robot's timing (a test that needs a run to count fails when every
    try voids). It only stops the suite's own CPU-bound tests from being what causes one."""
    lane = item.stash[NEEDS].lane
    if os.name != "nt":
        if APART is not None:
            os.sched_setaffinity(0, APART[lane] if lane is not None else _available(_group(item)))
        return
    import ctypes

    kernel32 = ctypes.windll.kernel32
    kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), 0x20 if lane is not None else 0x4000)  # NORMAL / BELOW_NORMAL


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(item, nextitem):
    """A worker hands back the heap its test freed, where the C library can. It would keep it to the run's end, and what it
    keeps comes off the room the keeper finds for a stack: on 9 November, on a 32 GB Linux machine, five workers with no
    tests left held the run's last stack out by 0.4 GB for half an hour, and asked to trim, four of them gave back 1.6 GB.
    It also notes the firmware's refusals so far, for `pytest_runtest_makereport`."""
    from rtb.core import episode_cache
    from rtb.hosts import x86

    item.cache_hits_before = episode_cache.hits()
    item.refusals_before = x86.refusals
    yield
    if _malloc_trim is not None:
        _malloc_trim(0)
    if RELEASE is not None and item.stash[NEEDS].lane in (Lane.LINUX, Lane.REALTIME):
        if nextitem is None or _group(nextitem) != _group(item):
            RELEASE.mkdir(parents=True, exist_ok=True)
            (RELEASE / _group(item)).touch()


@pytest.hookimpl(tryfirst=True)
def pytest_pyfunc_call(pyfuncitem):
    """An item about a robot that runs only in the world image (the TurtleBot3, wherever this is not that image) runs
    there, in a fresh container, and its outcome is this item's (rtb/testing/world_lane.py)."""
    from rtb.testing import world_lane

    if world_lane.needed(pyfuncitem):
        world_lane.run_item(pyfuncitem)
        return True
    return None


@pytest.fixture(autouse=True)
def _episode_cache_tests_see_no_run_store(request, monkeypatch):
    """test_episode_cache.py sets the cache's modes itself and counts what each run did; the suite's own per-run store
    (RTB_EPISODE_RUN, which reuses an episode in refresh mode) would change those counts."""
    if request.node.path.name == "test_episode_cache.py":
        monkeypatch.delenv("RTB_EPISODE_RUN", raising=False)


@pytest.fixture(autouse=True)
def _a_fast_test_asks_nothing_of_the_gpu(request, monkeypatch):
    """A `fast` or `contract` test draws nothing: one that asks the GPU how it is fails here by name. It did so
    without a word when a robot it named for having no camera got one (the TurtleBot3, 27 November 2026: eight tests
    of the test bed waited for a cool GPU). A test about the check gives the GPU's state itself. Docker is not
    refused here: `fast` tests that build an image run it, and skip without it."""
    if request.node.get_closest_marker("fast") is None and request.node.get_closest_marker("contract") is None:
        return
    from rtb.render import health

    def no_gpu(*args, **kw):
        pytest.fail("a fast or contract test asks nothing of the GPU, and this one read its state "
                    "(rtb/render/health.py): it draws a camera (tests/casefiles.py's `camera_off` switches one off; "
                    "sealed, tests/fixtures/c01.yaml), or it tests the check and must give the state itself")

    monkeypatch.setattr(health, "gpu_state", no_gpu)


@pytest.fixture(autouse=True)
def _a_test_that_declares_no_stack_is_given_none(request):
    """A test that asks the machine's keeper for a trial's room must declare a stack (rtb/testing/resources.py), or it
    fails here by name: undeclared, it would boot its stack in the quick part, beside a worker for every CPU. Until
    30 November 2026 a stack test was one whose file or name a list held, and three were in no list or the wrong one.
    A `fast` or `contract` test boots nothing: what it asks is answered by a keeper in its own process, of a machine
    made up for it (`keeper_here`), which any other test that records Docker in a stack's place takes by name. Set
    and put back directly: a test that undoes its own patches part way must not lift it."""
    from rtb.keeper import client

    if request.node.stash[NEEDS].stack:
        yield
        return
    if request.node.get_closest_marker("fast") is not None or request.node.get_closest_marker("contract") is not None:
        request.getfixturevalue("keeper_here")
        yield
        return
    real = client.ensure

    def none():
        pytest.fail("this test asks the machine's keeper for a trial's room, and declares no stack: mark it "
                    "@pytest.mark.stack(lane=..., robots=...) (rtb/testing/resources.py), or, where it records "
                    "Docker in the stack's place, take the `keeper_here` fixture")

    client.ensure = none
    yield
    client.ensure = real


@pytest.fixture
def keeper_here(tmp_path_factory, monkeypatch):
    """A keeper in this process in the machine's keeper's place (tests/keeper_standin.py's `KeeperHere`), for a test
    that records Docker in a stack's or a seal's place: every `fast` and `contract` test has one. It stands in for the
    tree's renderers too, so no such test starts one or asks a GPU about it. Put back directly, as the guard it stands
    in for is."""
    from keeper_standin import KeeperHere

    from rtb.keeper import client, wire
    from rtb.render import start

    # The stand-in has its own CPU and memory budget. Only the test can
    # impose an operator's limits on this fictional machine.
    monkeypatch.delenv(client.MOST, raising=False)
    monkeypatch.delenv(client.LEAVE, raising=False)
    folder = tmp_path_factory.mktemp("keeper")
    here = KeeperHere.active = KeeperHere(folder)
    was = client.ensure, client.ident, start.ensure
    client.ensure, client.ident = (lambda: folder / wire.SOCKET), (lambda: "rtb-keeper-test")
    start.ensure = lambda device: here.render(device, was[2])
    yield here
    client.ensure, client.ident, start.ensure = was
    KeeperHere.active = None
    here.server.close()


@pytest.fixture
def held_if_lekiwi(request):
    """`held_lekiwi` for an item whose `robot` is LeKiwi, any other robot as it is: for a per-case check in which the
    robot does nothing (doing nothing in the physics, declaring done at once), which has LeKiwi's pair among those it
    names and needs no LeRobot host behind the body: the servos hold and the base stands, as a host that is sent
    nothing keeps them."""
    if getattr(request.node, "callspec", None) is not None and request.node.callspec.params.get("robot") == "lekiwi":
        request.getfixturevalue("held_lekiwi")


@pytest.fixture
def held_lekiwi(monkeypatch):
    """LeKiwi's body held still with no robot behind it, in this process: the stand-in for a test about the world, the
    referee or a camera's lines of sight, in which the robot does nothing. LeKiwi itself runs LeRobot's host on the real-time host, a stack an episode
    (rtb/testing/world_lane.py). Here no host is met: the servos hold where power-up left them, the base stands, and the
    plant draws the cameras as each is due, as for any robot. A command the robot's host would take is refused (no relay).
    An item parametrised by `robot` stays in this process too, since the fixture is set up before the item runs.

    The servos' torque is on, as LeRobot's host has it once it has connected. At power-up it is off, and an arm's
    position servo then follows its joint (`follow_servos`): the hand sank 5.6 cm in 4 s, which the referee read as
    the robot's first move at 3.65 s in every held episode (28 November 2026). Nothing showed it while every held
    case's goal lay still, since a robot's progress to a thing that does not move stays 0; o1-find-c's visitor walks
    about, and a robot doing nothing then scored 0.0001 by their walk."""
    from rtb.robots.lekiwi import kit as lekiwi
    from rtb.kits.sts3215 import TORQUE

    real = lekiwi.Kit

    class Held(real):
        on_wall_clock = False
        unavailable = staticmethod(lambda: None)

        def ring_pictures(self, crossing):
            return None  # the plant's own camera, with no copy for a robot's container

        def start(self, case, seed):
            self.sense_servos(self.servos)
            for s in self.servos.values():
                s.hold()
                s.mem[TORQUE] = 1

        def control(self, t):
            self.sense_servos(self.servos)
            self.follow_servos()

    monkeypatch.setattr(lekiwi, "Kit", Held)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    """A test that failed by a run its host voided (`RunVoid`) says so in its report, with the voids: the world lane
    runs it again (rtb/testing/world_lane.py's `run_item`).

    On a machine that can't run the firmware programs (ARM64 with no QEMU emulator: rtb/hosts/x86.py), a test that
    failed after a firmware program was refused there (`NotHere`: counted in this process, however the test's code took
    it, or named in its error, from a container's log) is skipped, with the reason: the Crazyflie and the Burger need it. It
    never applies where the programs run (x86-64, or ARM64 with QEMU), as nothing is refused there."""
    from rtb.core import episode_cache

    outcome = yield
    if item is not None and call.when == "call" and episode_cache.hits() > item.cache_hits_before:
        outcome.get_result().user_properties.append(("episode_cache_hit", True))
    if call.excinfo is not None:
        from rtb.core.runner import RunVoid
        from rtb.hosts import x86
        from rtb.kits import firmware_build

        report = outcome.get_result()
        refused = x86.refusals > getattr(item, "refusals_before", x86.refusals)
        if call.excinfo.errisinstance(RunVoid):
            report.user_properties.append(("run_void", call.excinfo.value.voids))
        elif report.failed and not firmware_build.runs_here() and (
                refused or x86.NOT_HERE in _chain_text(call.excinfo.value)):
            report.outcome = "skipped"
            report.longrepr = (str(item.path), item.location[1] or 0, f"Skipped: {NOT_HERE_REASON}")


def _chain_text(error: BaseException) -> str:
    """An exception's text with its causes' and contexts'."""
    texts, seen = [], set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        texts.append(str(error))
        error = error.__cause__ or error.__context__
    return "\n".join(texts)


def _skip_reason(report) -> str | None:
    """Why a report's test was skipped, as the test or its marker said it (pytest's "Skipped: " left off); None for one
    that wasn't, and for a known gap (an xfail), which the summary counts apart."""
    if report.outcome != "skipped" or hasattr(report, "wasxfail"):
        return None
    said = report.longrepr  # pytest's (file, line, text) for a skip, a list once xdist has carried it
    text = str(said[2]) if isinstance(said, (tuple, list)) and len(said) == 3 else str(said)
    return text.removeprefix("Skipped: ")


def pytest_runtest_logreport(report):
    """A test's row of the run's report (`rtb dev test` reads them: rtb/testing/suite.py). A skipped test's says why
    (`skip`), and whether it is this machine's want of QEMU (`not_here`): `rtb dev test` lists every skipped test with its
    reason, and that one fails its part, where a test's own word on its platform does not."""
    if not REPORT:
        return
    if report.when == "call" or report.outcome != "passed":  # setup skips and errors count too
        marker = next((m for m in ("live", "blender", "mujoco", "fast") if m in report.keywords), None)
        skip = _skip_reason(report)
        _rows.append({"nodeid": report.nodeid, "when": report.when, "outcome": report.outcome,
                      "xfail": hasattr(report, "wasxfail"), "duration": round(report.duration, 3), "marker": marker,
                      "contract": "contract" in report.keywords, "void": dict(report.user_properties).get("run_void"),
                      "skip": skip, "not_here": skip == NOT_HERE_REASON})
        if dict(report.user_properties).get("episode_cache_hit"):
            _rows[-1]["episode_cache_hit"] = True
        if voids := dict(report.user_properties).get("world_voids"):
            _rows[-1]["world_voids"] = voids


def pytest_collectreport(report):
    """A module that skips as a whole (its `importorskip` fails) reports here, not per test."""
    if REPORT and report.outcome != "passed":
        name = report.nodeid.split("::")[0].rsplit("/", 1)[-1]
        _rows.append({"nodeid": report.nodeid, "when": "collect", "outcome": report.outcome, "xfail": False,
                      "duration": 0.0, "marker": FILE_MARKERS.get(name), "skip": _skip_reason(report),
                      "not_here": False})


def pytest_sessionfinish(session, exitstatus):
    if hasattr(session.config, "workerinput"):
        return
    if REPORT:  # the controller, or a run without workers
        with open(REPORT, "w", encoding="utf-8") as f:
            json.dump({"exitstatus": int(exitstatus), "rows": _rows}, f)
