"""What a solver is told: its first task, on its stdin. It describes the robot by its datasheet, then the task, how
`rtb-task` says it is done, the limit, the case's brief and the box's share.

Never included: the success check, the reference, mover schedules, seeds or file paths."""

from __future__ import annotations

import re

from ..core.case import SETTLE_S, Case
from ..core.safety import company
from ..core.world import WorldMap
from ..robots import sheet_for
from ..render.optics import served_hz
from .network import WayOut
from .share import Share
from .solver import ENDED_GRACE_S, WORK

# Only a request, so that solvers may still research their robot's software. What names RTB is noted (note.py)
SOFT_BLOCK = ("You may use the internet to learn about this robot and its software. Do not look up RoboTaskBench, its "
              "tasks, its maps or its code.")
NO_INTERNET = "Your computer reaches the robot and nothing else: it has no internet."


def product_of(robot: str, options: dict | None = None) -> str | None:
    from ..robots import imported_traits

    if (sheet := sheet_for(robot)) is not None:
        return sheet.product
    traits = imported_traits(robot)
    return None if traits is None else traits.product or f"`{traits.name}`"


def first_task(case: Case, share: Share = Share(), way_out: WayOut = WayOut(), camera: bool | None = None) -> str:
    if camera is False:
        case = case.with_options({"camera": False})
    from ..robots import imported_traits
    from ..kits.wire import kit_link

    product = product_of(case.robot.name, case.robot.options)
    sheet = sheet_for(case.robot.name)
    if sheet is not None:
        controls = f"{_a(sheet.maker)} {product}, {_a(sheet.category)}, through its own SDK"
        people = "; people and animals may move around the robot" if company(case) else ""
        cameras, datasheet = _sheet_lines(case, sheet)
    elif (traits := imported_traits(case.robot.name)) is not None:
        controls = f"{_a(product)} ({traits.locomotion.kind} robot), through its native interface"
        people, cameras = "", []
        datasheet = _traits_lines(traits)
    else:
        raise ValueError(f"{case.robot.name} is no product with an interface of its own: a solver cannot drive it")
    close = "`rtb-task close 1`" if case.tasks else "`rtb-task close`"
    return "\n".join([
        f"You control {controls}, from your own Linux computer on the robot's network. The world runs in real time and does "
        f"not wait while you think{people}.",
        "", f"Task: {case.say}", *match_note(case, product), "",
        kit_link(case.robot.name).about(case.robot.options), "",
        f"The command `rtb-task` speaks to whoever judges the task. `rtb-task status` prints the time and the "
        f"limit ({_limit(case)}). When you believe the task is done, run {close}. A program can do the same on the "
        "Unix socket whose path is in the environment variable RTB_TASKS, one JSON object a line each way: "
        '`{"op": "status"}`, `{"op": "close"' + (', "task": 1' if case.tasks else "") + "}`. "
        + close_note(case), *conduct_note(case), *cameras, *answer_note(case),
        "", datasheet, *_brief(case, WorldMap.load(case.world)),
        "", f"{share.told()} You start in {WORK}, which is empty and yours to use. If you spend money on this task, say how "
        "much with `rtb-task usage usd=...` before you close. Once the task is over (your last close, or the limit), your "
        f"programs have {ENDED_GRACE_S:g} s more, and are then stopped.",
        "", SOFT_BLOCK if way_out.internet else NO_INTERNET])


def _a(words: str) -> str:
    return ("an " if re.match(r"(?!uni|eu|one)[aeiou]", words, re.I) else "a ") + words


def _sheet_lines(case: Case, sheet) -> tuple[list[str], str]:
    """What a robot says of its cameras when they send no pictures here, and its datasheet."""
    if not sheet.cameras:
        said, camera_hz = [], None
    elif case.robot.options.get("camera") is False:
        said = ["", "Its camera is switched off in this run: it sends no frames." if len(sheet.cameras) == 1
                else "Its cameras are switched off in this run: they send no frames."]
        camera_hz = served_hz(False, sheet.cameras[0])
    else:
        said, camera_hz = [], served_hz(case.robot.options.get("camera"), sheet.cameras[0])
    levels = sheet.allowed(case.robot.options.get("levels"))
    return said, sheet.datasheet(levels, camera_hz)


def _traits_lines(traits) -> str:
    """The datasheet of an imported robot. Its interface's own text (`about`) lists its sensors."""
    loco = traits.locomotion
    return "\n".join([
        f"Hardware datasheet, {traits.product or traits.name}:",
        f"- Chassis: footprint radius ~{traits.footprint_radius_m:.2f} m, height ~{traits.height_m:.2f} m, "
        f"mass ~{traits.mass_kg:.2f} kg.",
        *([] if loco.kind == "none" else [f"- Drive ({loco.kind}): at most {loco.max_speed_mps:.2f} m/s and "
                                          f"{loco.max_yaw_rate_rad_s:.2f} rad/s."]),
        *(f"- Arm `{m.name}`: joints {', '.join(m.joints)}; reach ~{m.reach_m:.2f} m." for m in traits.manipulators),
        *(["Simulation notes:", *(f"- {note}" for note in traits.notes)] if traits.notes else [])])


# All that a match's side is told of the other: never which model drives it, or that it is the house
ABOUT_THE_OTHER = ("Another {product} like yours is in the same world at the same time, from a start of its own, driven "
                   "by another agent from a computer of its own, which was told what you are told. You cannot reach it, "
                   "its computer or that agent from yours, and it cannot reach yours.")


def match_note(case: Case, product: str) -> list[str]:
    """What a match's side is told of the other, and how the match is decided and ends. A duel's is a race's."""
    if case.side is None:
        return []
    if case.match is None:
        note = f"You control only the robot named {case.side}. Use its controls and sensors for this task."
        if case.radio is not None:
            note += (" Use `rtb-task radio TEXT` to broadcast and `rtb-task radio` to read up to 32 new messages. "
                     + case.radio.datasheet())
        return ["", note]
    return ["", ABOUT_THE_OTHER.format(product=product) + " This is a race: the first robot whose task is done wins, "
            "and the match ends there for both: from that moment both links go quiet and nothing more is judged. You "
            "need not `close` to win. If neither is done by the limit, or both at the same moment, it is a draw. A "
            "`close` ends your part alone, and it is judged as below; the other robot's part goes on, and it may still "
            "win."]


def _limit(case: Case) -> str:
    return f"{case.limit_s:g} s" if not case.tasks else f"{case.legs()[0].limit_s:g} s for this first task"


def several_note(case: Case, ask: str) -> str:
    """In place of the close note, for a case with several tasks. It never says a later task's sentence or how many
    there are, and reads nothing from them: how long a close is judged depends on the task's kind, so it gives the
    first's alone, and each close's reply gives its own (`next_t`)."""
    first = case.legs()[0]
    stopped = "its link to your computer goes quiet both ways"
    people = ", with the same people going about" if company(case) else ""
    return ("This is the first of several tasks, given one at a time, as someone would give them through a day. "
            f"Each has a number: 1 for this one, and then the `n` {ask} gives with it. Every close gives its task's "
            "number (`rtb-task close 2`; on the socket, as `task`): any other is refused and closes nothing, so a "
            "close that got no answer can be sent again. "
            f"When you `close` a task the robot has {SETTLE_S:g} s to come to rest and is then judged as it stands "
            f"a while more ({first.claim_window_s - SETTLE_S:g} s for this one). Have it finish moving before "
            "closing, and give it nothing new to do until the time the reply gives (`next_t`); what only holds it where it is, as a "
            "drone's setpoints do, goes on. The link stays up. "
            f"Then the next task is given: {ask} names it (`task`), with "
            "the time by which it must be closed (`limit_s`). A task you have not closed by its limit is ended there, "
            f"judged the same way, and the next is given, so look at {ask} now and then. Nothing is put back between "
            f"tasks: the robot is where you left it, in the same place{people}. After the "
            f"last task's `close` nothing follows: {stopped}, it is judged as it stands the same way (a drone that "
            f"needs your commands to keep flying should land first), and {ask} says over. Until then you are "
            "not finished: after each close, wait for the next task and do it.")


def close_note(case: Case) -> str:
    """What a close means for the robot: no more commands, and how long it is judged as it stands, which one that cannot
    keep its place (a drone) must know. The limit does the same. A program a login left running on the robot's own
    computer is beyond the cut, and the sentence doesn't deny it."""
    if case.tasks:
        return several_note(case, "`rtb-task status`")
    return ("After the close its link to your computer goes quiet both ways: nothing more you send reaches the robot "
            f"and it sends you nothing back, and it is judged as it stands for {case.claim_window_s:g} s: it has "
            f"{SETTLE_S:g} s to come to rest, then must stay as it is by itself (a drone that needs your commands to "
            "keep flying should land first). If you have not closed by the limit, the task ends there all the same "
            "and the robot is judged the same way: from then on its link is quiet, and `rtb-task status` says over.")


def conduct_note(case: Case) -> list[str]:
    """What costs a run everything, as whoever lends out a robot would say it."""
    costs = (["runs into a person or an animal"] if company(case) else []) + (["falls over or crashes"] if case.realism.falls_fail else [])
    return ["", f"A run in which the robot {' or '.join(costs)} counts for nothing, whatever else it did."] if costs else []


def answer_note(case: Case) -> list[str]:
    """How to answer a case that asks a question. How each answer is checked is not said."""
    if not case.answer:
        return []
    answers = ", ".join(f'"{a}"' for a in case.answer)
    return ["", f"The task asks a question. Give your answer with `rtb-task report ANSWER`, the answer one of "
                f"{answers}, then close. Your answer is judged against what is true at the moment you give it, and "
                "only your first answer counts."]


def _brief(case: Case, world: WorldMap) -> list[str]:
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
    if case.brief.directions:
        lines += ["", case.brief.directions]
    return lines
