"""The documents a person or an agent reads name only what there is: each command with options it takes, each file,
module, link and setting, and nothing that went. Read from their text; nothing is run."""

import importlib
import re
import shlex
import subprocess
from pathlib import Path

import pytest
import yaml

from rtb import exits
from rtb.__main__ import command as rtb_command
from rtb.__main__ import main
from rtb.dev import command as dev_command

ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS = (
    "README.md",
    "AGENTS.md",
    *sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "docs").glob("*.md")),
    *sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "skills").glob("*/SKILL.md")),
)
# A path of the repository, from one of its top folders up to a space, a quote, a bracket or a placeholder: of
# `rtb/robots/<robot>/`, `rtb/robots/` is checked.
PATH = re.compile(r"(?<![\w./-])((?:rtb|tests|docker|firmware|cases|worlds|validate|research|spikes|third_party|hosts"
                  r"|docs|suites|skills)/[\w./-]*)")
MODULE = re.compile(r"(?<![\w./-])(rtb(?:\.[A-Za-z_]\w*)+)")
SETTING = re.compile(r"\bRTB_[A-Z0-9_]*[A-Z0-9]\b")
# A command as a document gives it: in a code block, or a code span that starts with it
COMMAND = re.compile(r"(?:^|`|\$ |uv run |uvx [^`\n]*? )(rtb (?:[^`\n#]*))", re.M)
# What went, by a name a document could still use, and what there is in its place
GONE = {
    r"\b(?:un)?seal(?:ed|s|ing)?\b": "a trial is played with a box or without one: there are no sealed and unsealed "
                                     "modes, and nothing is called the seal",
    r"\blive\.json\b": "a trial's record is its result.json (rtb/record)",
    r"\bcase\.json\b": "a trial's case is in its trial.json",
    r"\bwatch\.html\b": "`rtb watch TRIAL` writes TRIAL.html beside the trial's folder",
    r"\brun\.mcap\b": "`rtb dev export TRIAL` writes TRIAL.mcap beside the trial's folder",
    r"\brobot\.mp4\b": "no video is made: the pictures are the record (eyes/<camera>/)",
    r"\btests/replays\b": "no recorded trial is committed",
    r"\brtb/live\b": "the trial is rtb/trial, the box rtb/box, the run rtb/bench",
    r"\bmcp_server\b": "a solver drives its robot by the product's own interface, and RTB gives it no tools",
    r"\bbatch file\b": "a benchmark is a bench file (rtb/bench/bench.py)",
    r"\bpresets?\b": "a bench file's entries are its trials; there are no presets",
}


def documents() -> dict[str, str]:
    return {name: (ROOT / name).read_text(encoding="utf-8") for name in DOCUMENTS}


def lines_of(text: str, pattern: re.Pattern) -> list[tuple[int, str]]:
    return [(n, m.group(1)) for n, line in enumerate(text.splitlines(), 1) for m in pattern.finditer(line)]


def spans_whole(text: str) -> str:
    """The text with each code span that a line break cuts put on one line, and the second line left empty: lines keep
    their numbers. Fenced blocks are left as they are."""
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
    """And every command that the exit codes' table names (rtb/exits.py)."""
    top, dev = ({name: {o for a in commands.parser(name)._actions for o in a.option_strings} for name in commands.all}
                for commands in (rtb_command, dev_command))
    wrong = []
    for row in re.findall(r"^\| (`[^|]+`) \|", exits.__doc__, re.M):  # the table's first cell: `dev play`, ...
        for named in re.findall(r"`([^`]+)`", row):
            if (named.split()[1] not in dev) if named.startswith("dev ") else (named not in top):
                wrong.append(f"rtb/exits.py: `{named}` is no command")
    for name, text in documents().items():
        for n, said in lines_of(spans_whole(text), COMMAND):
            try:
                words = shlex.split(said.split("|")[0].split(" && ")[0], comments=True)
            except ValueError:  # a quote the line does not close: a command cut at the margin
                words = said.split()
            words = [w for w in words if w != "\\"]
            if len(words) < 2 or words[1].startswith("<") or not re.fullmatch(r"[a-z][a-z-]*", words[1]):
                continue  # `rtb` alone, or a word after it that is not a command's (`rtb ...`)
            found = top.get(words[1])
            rest = words[2:]
            if words[1] == "dev" and rest and re.fullmatch(r"[a-z][a-z-]*", rest[0]):
                found, rest = dev.get(rest[0]), rest[1:]
                command = f"rtb dev {words[2]}"
            elif rest and f"{words[1]} {rest[0]}" in top:  # `rtb tasks add`
                command = f"rtb {words[1]} {rest[0]}"
                found, rest = top[command.removeprefix("rtb ")], rest[1:]
            else:
                command = f"rtb {words[1]}"
            if found is None:
                wrong.append(f"{name}:{n}: `{command}` is no command")
                continue
            for word in rest:
                flag = word.split("=")[0]
                if flag.startswith("--") and flag not in found:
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
    sources = (*(ROOT / "rtb").rglob("*.py"), *(ROOT / "tests").glob("*.py"))
    code = "\n".join(p.read_text(encoding="utf-8") for p in sources)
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


def test_research_and_spikes_are_neither_tracked_nor_cited():
    """They are one person's notes, which git ignores."""
    listed = subprocess.run(["git", "ls-files", "research", "spikes"], cwd=ROOT, capture_output=True, text=True)
    assert not listed.stdout.strip(), listed.stdout[:500]
    cited = [f"{name}:{n}: {line.strip()[:110]}" for name, text in documents().items()
             for n, line in enumerate(text.splitlines(), 1) if re.search(r"\b(?:research|spikes)/", line)]
    assert not cited, "\n".join(cited)


def _headings(file: Path) -> set[str]:
    """What a link can name in a document, as GitHub writes them."""
    titles = re.findall(r"^#+ (.+)$", _strip_fenced(file.read_text(encoding="utf-8")), re.M)
    return {re.sub(r"[^\w\- ]", "", title.lower()).replace(" ", "-") for title in titles}


def test_every_relative_markdown_and_image_link_in_public_docs_resolves():
    md_link = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)")
    img_src = re.compile(r'<img\s+[^>]*src="([^"]+)"')
    broken = []
    for name, text in documents().items():
        for n, line in enumerate(_strip_fenced(text).splitlines(), 1):
            for target in (*md_link.findall(line), *img_src.findall(line)):
                if target.startswith(("http://", "https://", "mailto:")):
                    continue
                path, _, heading = target.partition("#")
                file = (ROOT / name).parent / path if path else ROOT / name
                if not file.exists() or heading and heading not in _headings(file):
                    broken.append(f"{name}:{n}: {target}")
    assert not broken, "\n".join(broken)


def test_the_guides_example_of_a_case_has_nothing_in_its_way(tmp_path, capsys):
    text = (ROOT / "docs" / "authoring.md").read_text(encoding="utf-8")
    (tmp_path / "case.yaml").write_text(re.search(r"```yaml\n(id: .*?)```", text, re.DOTALL)[1], encoding="utf-8")
    assert main(["scene", "audit", str(tmp_path / "case.yaml")]) == 0, capsys.readouterr()


def test_every_skill_says_what_it_is_for_where_an_agent_looks_it_up():
    skills = list((ROOT / "skills").glob("*/SKILL.md"))
    assert {"rtb-add-robot", "rtb-new-team", "rtb-debug-failure"} <= {path.parent.name for path in skills}
    for path in skills:
        front = yaml.safe_load(path.read_text(encoding="utf-8").split("---", 2)[1])
        assert front["name"] == path.parent.name and len(front["description"]) >= 20, path
