"""The machines that `rtb dev test --on` hands tests: this one (`here`), and others by SSH destination and checkout
(`lab-a:robotics/rtb`)."""

from __future__ import annotations

from dataclasses import dataclass

HERE = "here"
# What a machine gets of this process's settings, so that it names its images and its keeper alike.
FORWARDED = ("RTB_SEAL_TAG", "RTB_REGISTRY")
SSH_OPTIONS = ("-o", "BatchMode=yes",  # no prompt: a host SSH cannot reach without one is lost
               "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=4")


@dataclass(frozen=True)
class Host:
    """`here`, or an SSH destination and its RTB checkout (relative to the login's home, or absolute)."""

    name: str
    checkout: str = ""

    @classmethod
    def parse(cls, text: str) -> Host:
        if text == HERE:
            return cls(HERE)
        name, sep, checkout = text.partition(":")
        if not sep or not name or not checkout or name.startswith("-"):  # a name SSH would read as its option
            raise ValueError(f"a host is `{HERE}`, or NAME:CHECKOUT, an SSH destination and its RTB checkout, not "
                             f"{text!r}")
        return cls(name, checkout.removeprefix("~/"))

    @property
    def here(self) -> bool:
        return self.name == HERE
