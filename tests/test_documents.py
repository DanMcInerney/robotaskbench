"""The documents name only what there is (the design's §15: "no document names a removed thing"). Read from the text
alone, nothing run:

- every command a document gives (`rtb X`, `rtb dev X`) is one of `rtb --help`'s or `rtb dev --help`'s, and each of
  its options is one that command takes, a code span read whole where a line break cuts it; so is every command the
  exit codes' table names (rtb/exits.py);
- every file or folder of the repository a document names is there;
- every module, or name in one, a document gives as `rtb.x.y` is there;
- every `RTB_` setting a document names is read by the code;
- no document names a thing that went (`GONE`).

The documents are README.md (human), AGENTS.md, docs/architecture.md, docs/authoring.md, docs/workflows.md, and skills/*/SKILL.md
(agentic).
"""

from __future__ import annotations

import argparse
import importlib
import re
import shlex
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS = (
    "README.md",
    "AGENTS.md",
    "docs/architecture.md",
    "docs/authoring.md",
    "docs/workflows.md",
    *sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "skills").glob("*/SKILL.md")),
)
# A path of the repository, as a document writes one: from one of its top folders, up to a space, a quote, a
# bracket or a placeholder (`rtb/robots/<robot>/` is checked as far as `rtb/robots/`)
PATH = re.compile(r"(?<![\w./-])((?:rtb|tests|docker|firmware|cases|worlds|validate|research|spikes|third_party|hosts|docs|suites|skills)"
                  r"/[\w./-]*)")
MODULE = re.compile(r"(?<![\w./-])(rtb(?:\.[A-Za-z_]\w*)+)")
SETTING = re.compile(r"\bRTB_[A-Z0-9_]*[A-Z0-9]\b")
# A command as a document gives it: in a code block, or a code span that starts with it
COMMAND = re.compile(r"(?:^|`|\$ |uv run |uvx [^`\n]*? )(rtb (?:[^`\n#]*))", re.M)
# What went, by a name a document could still use (the design's §10): the trial's two modes, the old record's files
# and commands, the batch's words, the harnesses on the host
GONE = {
    r"\b(?:un)?seal(?:ed|s|ing)?\b": "a trial is played with a box or without one: there are no sealed and unsealed "
                                     "modes, and nothing is called the seal",
    r"\blive\.json\b": "a trial's record is its result.json (rtb/record)",
    r"\bcase\.json\b": "a trial's case is in its trial.json",
    r"\bwatch\.html\b": "`rtb watch TRIAL` writes TRIAL.html beside the trial's folder",
    r"\brun\.mcap\b": "`rtb dev export TRIAL` writes TRIAL.mcap beside the trial's folder",
    r"\brobot\.mp4\b": "no video is made: the pictures are the record (eyes/<camera>/)",
    r"\btests/replays\b": "the committed replays went with the readers of old records",
    r"\brtb/live\b": "rtb/live went in steps 3 and 4: the trial is rtb/trial, the box rtb/box, the run rtb/bench",
    r"\bmcp_server\b": "a solver drives its robot by the product's own interface, and RTB gives it no tools",
    r"\bbatch file\b": "a benchmark is a bench file (rtb/bench/bench.py)",
    r"\bpresets?\b": "a bench file's entries are its trials; there are no presets",
}


def documents() -> dict[str, str]:
    return {name: (ROOT / name).read_text(encoding="utf-8") for name in DOCUMENTS}


def lines_of(text: str, pattern: re.Pattern) -> list[tuple[int, str]]:
    return [(n, m.group(1)) for n, line in enumerate(text.splitlines(), 1) for m in pattern.finditer(line)]


def spans_whole(text: str) -> str:
    """The text with each code span that a line break cuts (`rtb` at a line's end, `calibrate` at the next one's start)
    on one line: the two lines joined by a space, and the second left empty, so that lines keep their numbers. A
    document's lines are short, so a span is cut once at most. Fenced blocks are left as they are."""
    lines, fenced = text.splitlines(), False
    fence = ("```", "~~~")
    for i, line in enumerate(lines[:-1]):
        if line.lstrip().startswith(fence):
            fenced = not fenced
        elif not fenced and line.count("`") % 2 and re.search(r"`[^`\s][^`]*$", line) \
                and lines[i + 1].count("`") % 2 and not lines[i + 1].lstrip().startswith(fence):
            lines[i], lines[i + 1] = f"{line} {lines[i + 1].strip()}", ""
    return "\n".join(lines)


def test_every_command_a_document_gives_is_rtbs_with_options_it_takes():
    from rtb.__main__ import parser
    from rtb.dev import parser as dev_parser

    def commands(p: argparse.ArgumentParser) -> dict[str, argparse.ArgumentParser]:
        sub = next(a for a in p._actions if isinstance(a, argparse._SubParsersAction))
        return dict(sub.choices)

    def options(p: argparse.ArgumentParser) -> set[str]:
        return {o for a in p._actions for o in a.option_strings}

    top, dev = commands(parser()[0]), commands(dev_parser()[0])
    wrong = []
    import rtb.exits

    for row in re.findall(r"^\| (`[^|]+`) \|", rtb.exits.__doc__, re.M):  # the table's first cell: `dev play`, ...
        for named in re.findall(r"`([^`]+)`", row):
            if (named.split()[1] not in dev) if named.startswith("dev ") else (named not in top):
                wrong.append(f"rtb/exits.py: `{named}` is no command")
    for name, text in documents().items():
        for n, said in lines_of(spans_whole(text), COMMAND):
            try:
                words = shlex.split(said.split("|")[0].split(" && ")[0], comments=True)
            except ValueError:  # a quote the line does not close: a command cut at the margin
                words = said.split()
            words = [w for w in words if w not in ("\\",)]
            if len(words) < 2 or words[1].startswith("<") or not re.fullmatch(r"[a-z][a-z-]*", words[1]):
                continue  # `rtb` alone, or a word after it that is not a command's (`rtb ...`)
            found = top.get(words[1])
            rest = words[2:]
            if words[1] == "dev" and rest and re.fullmatch(r"[a-z][a-z-]*", rest[0]):
                found, rest = dev.get(rest[0]), rest[1:]
                command = f"rtb dev {words[2]}"
            else:
                command = f"rtb {words[1]}"
            if found is None:
                wrong.append(f"{name}:{n}: `{command}` is no command")
                continue
            taken = options(found) | {"--help"}  # every command says how it is used
            for word in rest:
                if word == "--":  # what follows is another program's (`rtb dev record ROBOT -- COMMAND`)
                    break
                flag = word.split("=")[0]
                if flag.startswith("--") and flag not in taken:
                    wrong.append(f"{name}:{n}: `{command}` takes no {flag}")
    assert not wrong, "\n".join(wrong)


def test_every_file_a_document_names_is_in_the_repository():
    missing = []
    for name, text in documents().items():
        for n, line in enumerate(text.splitlines(), 1):
            for m in PATH.finditer(line):
                path = m.group(1).rstrip(".,;:")
                base = (ROOT / name).parent
                # cut at a placeholder (`tests/baselines/h1-go__<robot>.json`, `..._{a,b}.json`): some file starts so
                if line[m.end():m.end() + 1] in "<{":
                    there = any(ROOT.glob(path + "*")) or any(base.glob(path + "*"))
                else:
                    there = (ROOT / path).exists() or (base / path).exists()
                if not there:
                    missing.append(f"{name}:{n}: {path}")
    assert not missing, "\n".join(missing)


def test_every_module_a_document_names_is_there():
    def there(dotted: str) -> bool:
        parts = dotted.split(".")
        for cut in range(len(parts), 0, -1):  # the longest module, then its names
            try:
                found = importlib.import_module(".".join(parts[:cut]))
            except ImportError:
                continue
            for attribute in parts[cut:]:
                if not hasattr(found, attribute):
                    return False
                found = getattr(found, attribute)
            return True
        return False

    missing = [f"{name}:{n}: {dotted}" for name, text in documents().items() for n, dotted in lines_of(text, MODULE)
               if not there(dotted.rstrip("."))]
    assert not missing, "\n".join(missing)


def test_every_setting_a_document_names_is_read_by_the_code():
    code = "\n".join(p.read_text(encoding="utf-8") for p in (ROOT / "rtb").rglob("*.py"))
    missing = [f"{name}:{n}: {setting}" for name, text in documents().items()
               for n, setting in ((n, m.group(0)) for n, line in enumerate(text.splitlines(), 1)
                                  for m in SETTING.finditer(line)) if setting not in code]
    assert not missing, "\n".join(missing)


@pytest.mark.parametrize("gone", sorted(GONE))
def test_no_document_names_a_thing_that_went(gone):
    found = [f"{name}:{n}: {line.strip()[:110]}" for name, text in documents().items()
             for n, line in enumerate(text.splitlines(), 1) if re.search(gone, line, re.I)]
    assert not found, f"{GONE[gone]}; these lines still name it:\n" + "\n".join(found)


def _strip_fenced(text: str) -> str:
    out, fenced = [], False
    for line in text.splitlines():
        if line.lstrip().startswith(("```", "~~~")):
            fenced = not fenced
            out.append("")
        else:
            out.append("" if fenced else line)
    return "\n".join(out)


def test_research_and_spikes_are_not_tracked_or_cited_in_public_docs():
    listed = subprocess.run(["git", "ls-files", "research", "spikes"], cwd=ROOT, capture_output=True, text=True)
    if listed.returncode == 0:
        tracked = [p for p in listed.stdout.splitlines() if p.strip()]
        assert not tracked, f"research/ and spikes/ must stay gitignored, but git tracks: {tracked[:10]}"
    cited = [f"{name}:{n}: {line.strip()[:110]}" for name, text in documents().items()
             for n, line in enumerate(text.splitlines(), 1)
             if re.search(r"\b(?:research|spikes)/", line)]
    assert not cited, "Public docs must not cite gitignored research/ or spikes/ paths:\n" + "\n".join(cited)


def test_every_relative_markdown_and_image_link_in_public_docs_resolves():
    md_link = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)")
    html_link = re.compile(r'<(?:img\s+[^>]*?src|a\s+[^>]*?href)="([^"]+)"')
    broken = []
    for name in DOCUMENTS:
        doc_path = ROOT / name
        text = _strip_fenced(doc_path.read_text(encoding="utf-8"))
        for n, line in enumerate(text.splitlines(), 1):
            for target in (*md_link.findall(line), *html_link.findall(line)):
                if target.startswith(("http://", "https://", "mailto:", "#")):
                    continue
                rel = target.split("#", 1)[0].split("?", 1)[0]
                if not rel:
                    continue
                resolved = (doc_path.parent / rel).resolve()
                if not resolved.exists():
                    broken.append(f"{name}:{n}: broken link `{target}` -> {resolved}")
    assert not broken, "\n".join(broken)
