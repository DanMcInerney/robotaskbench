"""A command line said once: each command's name, help and arguments stand on the function that does it."""

from __future__ import annotations

import argparse
import json
import textwrap
from collections.abc import Callable

from .exits import Exit


def arg(*names: str, **how) -> tuple[tuple, dict]:
    """An argument, as argparse's `add_argument` takes it."""
    return names, how


def either(*args) -> list:
    """Options of which one at most may be given."""
    return list(args)


JSON = arg("--json", action="store_true", help="print the result, or a refusal, as JSON")


class Commands:
    """The commands of `prog`, in the order they are written, each under the `section` it is written in. One is called
    with its arguments `a`; `a.error(why)` refuses them with the command's own usage."""

    def __init__(self, prog: str, about: str):
        self.prog, self.about = prog, about
        self.section = ""
        self.all: dict[str, tuple] = {}

    def __call__(self, name: str, help: str, *args) -> Callable:
        """A name may be two words, `tasks add`."""
        def add(does: Callable) -> Callable:
            self.all[name] = self.section, help, args, does
            return does
        return add

    def parser(self, name: str) -> argparse.ArgumentParser:
        _, help, args, _ = self.all[name]
        p = argparse.ArgumentParser(prog=f"{self.prog} {name}", description=help)
        p.set_defaults(error=p.error)
        for one in args:
            alone = isinstance(one, tuple)
            group = p if alone else p.add_mutually_exclusive_group()
            for names, how in [one] if alone else one:
                group.add_argument(*names, **how)
        return p

    def _listed(self) -> str:
        lines, last = [], None
        for name, (section, help, _, _) in self.all.items():
            if section != last:
                lines += ["", f"{section}:"]
                last = section
            lines += textwrap.wrap(help, 79, initial_indent=f"  {name:<16} ", subsequent_indent=" " * 19)
        return "\n".join(lines[1:])

    def run(self, argv: list[str]) -> int:
        for name in (" ".join(argv[:2]), *argv[:1]):
            if name in self.all:
                return self.all[name][-1](self.parser(name).parse_args(argv[len(name.split()):]))
        p = argparse.ArgumentParser(prog=self.prog, usage=f"{self.prog} [-h] COMMAND ...", description=self.about,
                                    epilog=self._listed(), formatter_class=argparse.RawDescriptionHelpFormatter)
        p.add_argument("command", metavar="COMMAND", choices=list(self.all), help=argparse.SUPPRESS)
        p.parse_args(argv[:1])  # which prints the help, or refuses it
        raise AssertionError(argv)


def said(a: argparse.Namespace, found, text: str, passed: bool = True) -> Exit:
    """Print what a command found, as `text` or with `--json`."""
    print(json.dumps(found, indent=2) if a.json else text)
    return Exit.PASSED if passed else Exit.FAILED
