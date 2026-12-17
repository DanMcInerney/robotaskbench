"""What a solver is told: its first task, on its stdin.

The robot is described by its datasheet (rtb/kits/, a real product): the product, its body, the position it reports,
its sensors and its own interface with its units, as its maker documents them. Then the task's sentence, how the task
channel says it is done (`rtb-task`, rtb/box/rtb_task.py), the time limit, the case's brief, the box's share of the
machine, and last the soft block (`SOFT_BLOCK`).

Never included: the success check, the reference, mover schedules, seeds or file paths.

A side of a match (a versus case, `Case.side`) is told the same, its own robot's, and after its task how the match is
decided and ends (`match_note`), with what it is told of the other side: `ABOUT_THE_OTHER`, the one place that says it.
"""

from __future__ import annotations

from ..core.case import SETTLE_S, Case
from ..core.categories import has_camera
from ..core.world import WorldMap
from ..kits import sheet_for
from ..mujoco.camera import served_hz
from .network import WayOut
from .share import Share
from .solver import ENDED_GRACE_S, WORK

# Soft anti-cheat note instructing solvers not to search for RTB answers or benchmark source code:
# enough because we want it to do web research into other agents frameworks, the robot software, stuff like that"):
# what a solver with the internet is told last. Nothing enforces it; what names RTB is noted (rtb/box/note.py).
SOFT_BLOCK = ("You may use the internet to learn about this robot and its software. Do not look up RoboTaskBench, its "
              "tasks, its maps or its code.")
NO_INTERNET = "Your computer reaches the robot and nothing else: it has no internet."


def first_task(case: Case, share: Share = Share(), way_out: WayOut = WayOut()) -> str:
    """The first task's text for the solver of `case` (a lone solver's, or a match's side's view), in a box with
    `share` and `way_out`. A robot that is no product (the fake plant's point) has no interface of its own for a
    solver to drive, so no text: its pair is not applicable (rtb/core/pairs.py)."""
    from ..bridges.imported_ros2_wire import imported_datasheet
    from ..core.categories import imported_traits
    from ..kits.wire import about, world_ros

    world = WorldMap.load(case.world)
    sheet = sheet_for(case.robot.name, case.robot.options)
    if sheet is None:
        traits = imported_traits(case.robot.name)
        if traits is None:
            raise ValueError(f"{case.robot.name} is no product with an interface of its own: a solver cannot drive it")
        close = "`rtb-task close 1`" if case.tasks else "`rtb-task close`"
        lines = [
            f"You control a `{traits.name}` ({traits.locomotion.kind} robot), through its native interface, from your "
            "own Linux computer on the robot's network. The world runs in real time and does not wait while you think.",
            "", f"Task: {case.say}", *match_note(case, traits.name), "",
            about(case.robot.name, case.robot.options, case.look), "",
            f"The command `rtb-task` speaks to whoever judges the task. `rtb-task status` prints the time and the "
            f"limit ({_limit(case)}). When you believe the task is done, run {close}. A program can do the same on the "
            "Unix socket whose path is in the environment variable RTB_TASKS, one JSON object a line each way: "
            '`{"op": "status"}`, `{"op": "close"' + (', "task": 1' if case.tasks else "") + "}`. "
            + close_note(case),
            *answer_note(case),
            "", imported_datasheet(traits, case.robot.options, case.look, ros=world_ros(case.robot.name)),
            *_brief(case, world, has_camera(case, True)),
            "", f"{share.told()} You start in {WORK}, which is empty and yours to use. If you spend money on this "
            "task, say how much with `rtb-task usage usd=...` before you close. Once the task is over (your last "
            f"close, or the limit), your programs have {ENDED_GRACE_S:g} s more, and are then stopped.",
            "", SOFT_BLOCK if way_out.internet else NO_INTERNET,
        ]
        return "\n".join(lines)
    levels = sheet.allowed(case.robot.options.get("levels"))
    close = "`rtb-task close 1`" if case.tasks else "`rtb-task close`"
    lines = [f"You control a {sheet.maker} {sheet.product}, a {sheet.category}, through its own SDK, from your own "
             "Linux computer on the robot's network. The world runs in real time and does not wait while you think; "
             "people and animals may move around the robot.",
             "", f"Task: {case.say}", *match_note(case, sheet.product), "",
             about(case.robot.name, case.robot.options, case.look), "",
             f"The command `rtb-task` speaks to whoever judges the task. `rtb-task status` prints the time and the "
             f"limit ({_limit(case)}). When you believe the task is done, run {close}. A program can do the same on the "
             "Unix socket whose path is in the environment variable RTB_TASKS, one JSON object a line each way: "
             '`{"op": "status"}`, `{"op": "close"' + (', "task": 1' if case.tasks else "") + "}`. "
             + close_note(case)]
    if sheet.cameras and case.robot.options.get("camera") is False:
        lines += ["", "Its camera is switched off in this run: it sends no frames." if len(sheet.cameras) == 1
                  else "Its cameras are switched off in this run: they send no frames."]
    camera_hz = served_hz(case.robot.options.get("camera"), case.look, sheet.cameras[0]) if sheet.cameras else None
    if sheet.cameras and case.robot.options.get("camera") is not False and not has_camera(case, True):
        camera_hz = None  # its link does not carry its camera (the Crazyflie's deck): nothing is served
        lines += ["", "Its camera's pictures do not come over its link: you get none in this run."]
    lines += answer_note(case) + ["", sheet.datasheet(levels, tools=False, camera_hz=camera_hz, look=case.look)]
    lines += _brief(case, world, has_camera(case, True))
    lines += ["", f"{share.told()} You start in {WORK}, which is empty and yours to use. If you spend money on this "
              "task, say how much with `rtb-task usage usd=...` before you close. Once the task is over (your last "
              f"close, or the limit), your programs have {ENDED_GRACE_S:g} s more, and are then stopped.",
              "", SOFT_BLOCK if way_out.internet else NO_INTERNET]
    return "\n".join(lines)


# What each side of a match is told about the other side (minimal symmetric disclosure): another robot of its kind, another agent with the same prompt,
# neither able to reach the other; not which model drives it, nor whether it is the house. `{product}` is the kit's.
ABOUT_THE_OTHER = ("Another {product} like yours is in the same world at the same time, from a start of its own, driven "
                   "by another agent from a computer of its own, which was told what you are told. You cannot reach it, "
                   "its computer or that agent from yours, and it cannot reach yours.")


def match_note(case: Case, product: str) -> list[str]:
    """For a side of a match (`Case.side`): what it is told of the other (`ABOUT_THE_OTHER`) and how the match is decided
    and ends (rtb/core/episode.py's `_decide`); nothing for a lone solver. A duel's side is told the same as a race's
    (`Match.kind`): the first side done wins in both, and what its game is its sentence and brief say."""
    if case.side is None:
        return []
    if case.match is None:
        note = f"You control only the robot named {case.side}. Use its controls and sensors for this task."
        if case.radio is not None:
            note += (" Use `rtb-task radio TEXT` to broadcast and `rtb-task radio` to read up to 32 new messages."
                     " Range, obstacles and bandwidth can affect delivery.")
        return ["", note]
    return ["", ABOUT_THE_OTHER.format(product=product) + " This is a race: the first robot whose task is done wins, "
            "and the match ends there for both: from that moment both links go quiet and nothing more is judged. You "
            "need not `close` to win. If neither is done by the limit, or both at the same moment, it is a draw. A "
            "`close` ends your part alone, and it is judged as below; the other robot's part goes on, and it may still "
            "win."]


def _limit(case: Case) -> str:
    """The limit as the prompt names it: the case's, or the first task's for a case that gives several."""
    return f"{case.limit_s:g} s" if not case.tasks else f"{case.legs()[0].limit_s:g} s for this first task"


def several_note(case: Case, ask: str) -> str:
    """In place of the close note, for a case with several tasks (`Case.tasks`): that this is the first, how a close
    goes while more follow, and how the next is given. Never a later sentence, nor how many there are: each is said
    when the one before it is over. `ask`: how this agent asks for the status.

    Nothing here is read from a later task: the first is the only leg this looks at. How long a close is judged depends
    on the task's kind (`Case.claim_window_s`: a Follow's is 3 s longer than a Go's), so the one number given is the
    first task's, as the first's, and the last task's is not said (it was, and told a solver at t = 0 whether its last
    task was a Follow). Each close's reply gives its own time (`next_t`), and after the last the link is cut, so
    nothing the solver can act on is lost."""
    first = case.legs()[0]
    stopped = "its link to your computer goes quiet both ways"
    return ("This is the first of several tasks, given one at a time, as someone would give them through a day. "
            f"Each has a number: 1 for this one, and then the `n` {ask} gives with it. Every close gives its task's "
            "number (`rtb-task close 2`; on the socket, as `task`): any other is refused and closes nothing, so a "
            "close that got no answer can be sent again. "
            f"When you `close` a task the robot has {SETTLE_S:g} s to come to rest and is then judged as it stands "
            f"a while more ({first.claim_window_s - SETTLE_S:g} s for this one). Stop sending commands before closing. "
            "The link stays up for observation. Wait until the time the reply gives (`next_t`) to act again. "
            f"Then the next task is given: {ask} names it (`task`), with "
            "the time by which it must be closed (`limit_s`). A task you have not closed by its limit is ended there, "
            f"judged the same way, and the next is given, so look at {ask} now and then. Nothing is put back between "
            "tasks: the robot is where you left it, in the same place, with the same people going about. After the "
            f"last task's `close` nothing follows: {stopped}, it is judged as it stands the same way (a drone that "
            f"needs your commands to keep flying should land first), and {ask} says over.")


def close_note(case: Case) -> str:
    """What `close` means for the robot: no more commands, and how long it is judged as it stands. Every claim is judged
    so (rtb/core/referee.py), and a robot that cannot keep its place unattended (a Crazyflie streaming setpoints)
    otherwise learns it only by failing. And what the limit does to a solver that has not closed: the same, from the
    limit, after which the robot answers no more (an agent that was not told kept retrying a silent robot). The
    robot's own link is cut then, both ways (rtb/kits/wire.py's `Wire.cut`). A program a login left running on the
    robot's own computer is on the far side of the cut, so the sentence doesn't deny it."""
    if case.tasks:
        return several_note(case, "`rtb-task status`")
    return ("After the close its link to your computer goes quiet both ways: nothing more you send reaches the robot "
            f"and it sends you nothing back, and it is judged as it stands for {case.claim_window_s:g} s: it has "
            f"{SETTLE_S:g} s to come to rest, then must stay as it is by itself (a drone that needs your commands to "
            "keep flying should land first). If you have not closed by the limit, the task ends there all the same "
            "and the robot is judged the same way: from then on its link is quiet, and `rtb-task status` says over.")


def answer_note(case: Case) -> list[str]:
    """For a case that asks a question (an Inspect case): how to answer it. The answers are the ones its sentence
    names; how each is checked is not said."""
    if not case.answer:
        return []
    answers = ", ".join(f'"{a}"' for a in case.answer)
    return ["", f"The task asks a question. Give your answer with `rtb-task report ANSWER`, the answer one of "
                f"{answers}, then close. Your answer is judged against what is true at the moment you give it, and "
                "only your first answer counts."]


def _brief(case: Case, world: WorldMap, camera: bool) -> list[str]:
    """The case's standing facts: a map (which breaks the sensors-only rule), any text, and the owner's directions
    for a body with no camera, which cannot find the place by sight."""
    lines = []
    if case.brief.map != "none":
        lines += ["", "Known map of this place:"]
        for name, r in world.regions.items():
            if name not in world.per_seed:  # a thing placed per seed is for the agent to find
                lines.append(f"- {name}: x {r.min[0]:g} to {r.max[0]:g}, y {r.min[1]:g} to {r.max[1]:g}")
        if case.brief.map == "spots":
            lines += ["Named places (x, y):"]
            lines += [f"- {name}: ({p[0]:g}, {p[1]:g})" for name, p in world.spots.items()
                      if name not in world.per_seed]
    if case.brief.text:
        lines += ["", case.brief.text]
    if case.brief.directions and not camera:
        lines += ["", case.brief.directions]
    return lines
