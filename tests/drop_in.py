"""The drop-in gate: a program its maker published for the real robot runs on RTB's, with nothing changed but how it
connects (test_drop_in.py).

A `Program` is a file under tests/drop_in/ copied word for word from the maker's page, held to its SHA-256, with the
settings an owner would set for their own robot (`CONNECTION`), one value an arm for a program of two arms.
`$ROBOT_HOST` in one, or on its command line, is the robot's address. A `Built` is a program that is compiled from the
maker's source, or a command of the maker's.

`operator` is the agent's side: it logs in to the robot's computer, or stays on its own where there is no `user`, runs
each program on a terminal and answers its prompts as a person would. `outcomes` is what each printed and its exit code,
by name."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

PROGRAMS = Path(__file__).parent / "drop_in"
CONNECTION = {"port", "id", "ip", "host", "address", "repo_id", "root", "url", "serial_number_or_name", "robot_model",
              "robot_name"}
URL = r'(")(?:udp|tcp|serial)\w*://[^"\s]+"'  # a MAVLink connection


@dataclass(frozen=True)
class Program:
    file: str  # under tests/drop_in/, the maker's text
    source: str  # where the maker published it
    sha256: str
    settings: dict[str, str | tuple[str, ...]] = field(default_factory=dict)  # a connection setting's name: its value here
    answers: tuple[tuple[str, str], ...] = ()  # a prompt, as a pattern, and what the person types at it
    args: str = ""  # its command line
    step: str = ""  # its name in `outcomes`, where one file runs more than once
    limit_s: float = 60.0
    stop_s: float = 0.0  # when the person presses Ctrl-C, for one that runs until it is stopped

    @property
    def name(self) -> str:
        return self.step or Path(self.file).name

    def text(self) -> str:
        text = (PROGRAMS / self.file).read_text(encoding="utf-8")
        got = hashlib.sha256(text.encode()).hexdigest()
        if got != self.sha256:
            raise ValueError(f"{self.file} is not the maker's text ({got}): the gate runs it unedited, or not at all")
        return text

    def configured(self) -> str:
        """The maker's text with this robot's connection settings in it, and nothing else changed."""
        text = self.text()
        for setting, value in self.settings.items():
            if setting not in CONNECTION:
                raise ValueError(f"{self.file}: {setting!r} is not a connection setting ({', '.join(sorted(CONNECTION))})")
            values = [value] if isinstance(value, str) else list(value)
            pattern = URL if setting == "url" else rf"((?:--\w+\.|\b){setting}=)([\"']?)[^\"'\s,)]+\2"
            if (n := len(re.findall(pattern, text))) != len(values):
                raise ValueError(f"{self.file} sets {setting!r} {n} times, not {len(values)}")
            left = iter(values)
            text = re.sub(pattern, lambda m: "".join((*m.groups(), next(left), m.groups()[-1])), text)
        return text

    @property
    def command(self) -> str:
        stop = f"timeout -s INT {self.stop_s} " if self.stop_s else ""
        return f"{stop}{'bash' if self.file.endswith('.sh') else 'python'} /tmp/{self.name} {self.args}".rstrip()


@dataclass(frozen=True)
class Built:
    name: str  # the step's: one program may run several times
    command: str
    answers: tuple[tuple[str, str], ...] = ()  # as a Program's
    limit_s: float = 60.0


OPERATOR = r"""
import json, os, pty, re, select, subprocess, time

HOST, USER, ACTIVATE, STEPS = os.environ["ROBOT_HOST"], @USER@, @ACTIVATE@, @STEPS@
ssh = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", USER + "@" + HOST] if USER else []


def on_a_terminal(command, answers, limit_s):
    # One program on a terminal of its own; each prompt answered once, in order.
    ours, theirs = pty.openpty()
    run = subprocess.Popen([ssh[0], "-tt", *ssh[1:], command] if ssh else ["setsid", "-wc", "bash", "-c", command],
                           stdin=theirs, stdout=theirs, stderr=theirs, close_fds=True)
    os.close(theirs)
    said, seen, left, end = "", 0, list(answers), time.monotonic() + limit_s
    while time.monotonic() < end:
        if select.select([ours], [], [], 0.2)[0]:
            try:
                said += os.read(ours, 65536).decode(errors="replace")
            except OSError:
                break
        elif run.poll() is not None:
            break
        if left and (at := re.search(left[0][0], said[seen:])):
            seen += at.end()
            time.sleep(0.5)
            os.write(ours, left.pop(0)[1].encode())
    timed_out = run.poll() is None and time.monotonic() >= end
    if timed_out:
        run.kill()
    os.close(ours)
    return {"exit": run.wait(), "said": said[-40000:], "unanswered": [p for p, _ in left], "timed_out": timed_out}


for name, text, command, answers, limit_s in STEPS:
    if text is not None:
        subprocess.run([*(ssh or ["bash", "-c"]), "cat > /tmp/" + name], input=text.replace("$ROBOT_HOST", HOST), text=True, check=True, timeout=60)
    print("RAN " + json.dumps([name, on_a_terminal(ACTIVATE + " && " + command, answers, limit_s)]), flush=True)
subprocess.run(["rtb-task", "close"], capture_output=True)
"""


def operator(user: str | None, activate: str, steps: list[Program | Built | tuple[str, str]]) -> str:
    """The agent's program: the maker's programs and, between them, a test's own (name, Python text), in order."""
    rows = [(s.name, s.configured() if isinstance(s, Program) else None, s.command, s.answers, s.limit_s)
            if isinstance(s, Program | Built) else (s[0], s[1], f"python /tmp/{s[0]}", (), 60.0) for s in steps]
    if len({r[0] for r in rows}) != len(rows):
        raise ValueError("two steps of one name: their outcomes would be one")
    return (OPERATOR.replace("@USER@", repr(user)).replace("@ACTIVATE@", repr(activate)).replace("@STEPS@", repr(rows)))


def outcomes(text: str) -> dict[str, dict]:
    return dict(json.loads(line[4:]) for line in text.splitlines() if line.startswith("RAN "))
