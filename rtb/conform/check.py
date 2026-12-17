"""`rtb dev conform`: a recording replayed to RTB's wire (rtb/conform/replay.py), and what came back compared with what the
robot sent.

The robot's module says what each packet is (rtb/conform/protocol.py). **Compared**, within the robot's `Tolerance`
(`rtb/kits/wire.py`), each difference reported on a line:
- each request's reply: whether there is one, and its form (the robot's module says what must match: CRTP's bytes
  exactly, or as many of them as cflib's expected replies match);
- replies that answer no request, by key;
- the latency of each group of replies (the module's groups: the Crazyflie's ports), median and 95th percentile, and
  each stream's rate (from its median interval). RTB answers at its own step (the module's `STEP_S`), so its latency
  depends on where in the step a request lands, and two runs differ. A figure differs when the two sides' figures are
  further apart than the tolerance and their 95% confidence intervals, from the order statistics, do not overlap. A
  figure whose interval the replies cannot bound is **unchecked**, and the report lists it: a median needs 6 replies on
  each side, a 95th percentile 72 (`needed`);
- each stream: that both sent it, when it began after the packet the SDK's main thread sent before it (one time on
  each side: within the stream's period, RTB's step and the 95th percentile's tolerance), and the forms of its
  packets (LeKiwi's header keys and pictures, a log block's length);
- where the link answers commands with nothing but the robot's state (LeKiwi), what each command did to it (the
  module's `effects`: which reported values moved beyond noise, and which way). A command whose window the recording
  ends inside is unchecked on both sides: the recording decides which, not the replay's timing.
Other values (the state's numbers, positions, speeds) are not compared: they are the motion's, which the motion scripts
measure against a camera.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field
from functools import cache
from itertools import pairwise

from .protocol import pair, protocol
from .recording import ROBOT, Packet, Recording
from .replay import Replayed, replay, served

CONFIDENCE = 0.95  # of each figure's interval


def stats(xs: list[float]) -> tuple[float, float]:
    """(median, 95th percentile by nearest rank)."""
    s = sorted(xs)
    return statistics.median(s), s[max(0, -(-95 * len(s) // 100) - 1)]


def interval(xs: list[float], q: float) -> tuple[float, float]:
    """A CONFIDENCE interval for the q-quantile of what `xs` were drawn from, from their order statistics: the k-th
    smallest is at or below the quantile when at least k of the n samples are, a binomial count. An end the samples
    cannot bound is infinite."""
    s, n, tail = sorted(xs), len(xs), (1 - CONFIDENCE) / 2
    below, cdf = 0.0, []  # cdf[k]: the chance that at most k samples fall below the quantile
    for k in range(n + 1):
        below += math.exp(math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
                          + k * math.log(q) + (n - k) * math.log(1 - q))
        cdf.append(below)
    lo = max((k for k in range(1, n + 1) if 1 - cdf[k - 1] >= 1 - tail), default=0)
    hi = min((k for k in range(1, n + 1) if cdf[k - 1] >= 1 - tail), default=0)
    return s[lo - 1] if lo else -math.inf, s[hi - 1] if hi else math.inf


@cache
def needed(q: float) -> int:
    """The fewest samples whose interval for the q-quantile is bounded at both ends (6 for the median, 72 for the 95th
    percentile)."""
    return next(n for n in range(1, 10_000) if all(map(math.isfinite, interval(list(range(n)), q))))


def bounded(*intervals: tuple[float, float]) -> bool:
    return all(math.isfinite(x) for i in intervals for x in i)


def overlap(a: tuple[float, float], b: tuple[float, float]) -> bool:
    return a[0] <= b[1] and b[0] <= a[1]


@dataclass
class Report:
    robot: str
    mismatches: list[str] = field(default_factory=list)
    unchecked: list[str] = field(default_factory=list)  # figures too few replies could bound; commands cut short
    latency: dict = field(default_factory=dict)  # group: {"robot"|"rtb": {"n", "median"|"p95": [ms, low, high]}}
    rates: dict = field(default_factory=dict)  # stream: {"robot"|"rtb": Hz}
    durations: dict = field(default_factory=dict)  # "robot"|"rtb": s, when the SDK's last packet went

    @property
    def ok(self) -> bool:
        return not self.mismatches

    def text(self) -> str:
        lines = [f"rtb dev conform: {self.robot}"]
        if self.durations:
            lines.append(f"  the last packet sent at {self.durations['rtb']:.2f} s (recorded at "
                         f"{self.durations['robot']:.2f} s)")
        for group, sides in self.latency.items():
            lines.append(f"  latency, {group}: " + "; ".join(
                f"{who} " + ", ".join(f"{what} {_ms(*fig[what])}" for what in ("median", "p95")) + f" (n={fig['n']})"
                for who, fig in sides.items()))
        for stream, sides in self.rates.items():
            lines.append(f"  rate, {stream}: " + "; ".join(f"{who} {hz:.2f}/s" for who, hz in sides.items()))
        lines += [f"UNCHECKED {u}" for u in self.unchecked]
        lines += [f"MISMATCH {m}" for m in self.mismatches]
        verdict = f"{len(self.mismatches)} mismatches" if self.mismatches else "conforms"
        lines.append(verdict + (f" ({len(self.unchecked)} figures unchecked)" if self.unchecked else ""))
        return "\n".join(lines)


def _ms(figure: float, low: float, high: float) -> str:
    """A latency figure in ms with its confidence interval, `25.8 ms (24.1-27.0)`; `?` for an unbounded end."""
    return f"{figure:.1f} ms (" + "-".join(f"{x:.1f}" if math.isfinite(x) else "?" for x in (low, high)) + ")"


def compare(rec: Recording, replayed: Replayed | list[Packet], tolerance) -> Report:
    """What RTB sent back (`replayed`) against what the robot sent (`rec`), within `tolerance`. A plain list of
    packets is taken to hold the SDK's packets in the recording's order."""
    if not isinstance(replayed, Replayed):
        replayed = Replayed(list(replayed), [i for i, p in enumerate(replayed) if p.to == ROBOT])
    module = protocol(rec.meta.robot)
    sides = {"robot": list(rec.packets), "rtb": replayed.packets}
    roles = {who: [module.role(p) for p in ps] for who, ps in sides.items()}
    answers = {who: pair(roles[who]) for who in sides}
    requests = {"robot": [i for i, p in enumerate(rec.packets) if p.to == ROBOT], "rtb": replayed.sent}
    report = Report(rec.meta.robot, durations={who: max((sides[who][i].t for i in requests[who]), default=0.0)
                                               for who in sides})
    if len(requests["robot"]) != len(requests["rtb"]):
        raise ValueError("the replay did not send every packet of the recording")
    say = report.mismatches.append
    samples: dict[str, dict[str, list[float]]] = {}
    for k, (i, j) in enumerate(zip(requests["robot"], requests["rtb"])):
        role = roles["robot"][i]
        if role.kind != "request":
            continue
        got = {who: answers[who].get(n) for who, n in (("robot", i), ("rtb", j))}
        name = f"{role.label} (#{k + 1}, at {rec.packets[i].t:.2f} s)"
        if got["robot"] is None and got["rtb"] is not None:
            say(f"{name}: the robot did not answer; RTB answered {roles['rtb'][got['rtb']].form!r}")
        elif got["robot"] is not None and got["rtb"] is None:
            say(f"{name}: RTB did not answer; the robot answered {roles['robot'][got['robot']].form!r}")
        elif got["robot"] is not None:
            a, b = roles["robot"][got["robot"]].form, roles["rtb"][got["rtb"]].form
            if a != b:
                say(f"{name}: the robot answered {a!r}, RTB {b!r}")
        for who, n in (("robot", i), ("rtb", j)):
            if got[who] is not None:
                latency = sides[who][got[who]].t - sides[who][n].t
                samples.setdefault(role.group, {"robot": [], "rtb": []})[who].append(latency)
    for group, by in samples.items():
        if by["robot"] and by["rtb"]:
            _latency(group, by, tolerance, report)
    _unanswering(sides, roles, answers, say)
    _streams(module, sides, roles, requests, tolerance, report)
    if hasattr(module, "effects"):  # over as long after the SDK's last packet on both sides
        end = report.durations["rtb"] + rec.duration - report.durations["robot"]
        _effects(module, {"robot": sides["robot"], "rtb": [p for p in sides["rtb"] if p.t <= end]}, report)
    return report


def _latency(group: str, by: dict[str, list[float]], tolerance, report: Report) -> None:
    report.latency[group] = {}
    for who, xs in by.items():
        figures = dict(zip(("median", "p95"), stats(xs)))
        report.latency[group][who] = {"n": len(xs), **{
            what: [1000 * x for x in (figures[what], *interval(xs, q))]
            for what, q in (("median", 0.5), ("p95", 0.95))}}
    for what, q, name, allowed_ms in (("median", 0.5, "median", tolerance.median_ms),
                                      ("p95", 0.95, "95th percentile", tolerance.p95_ms)):
        (robot_ms, *robot_ci), (rtb_ms, *rtb_ci) = (report.latency[group][who][what] for who in ("robot", "rtb"))
        figure = f"latency of {group} replies, {name}"
        if not bounded(robot_ci, rtb_ci):
            report.unchecked.append(f"{figure}: n={len(by['robot'])} and {len(by['rtb'])}, needs {needed(q)} on each "
                                    f"side (the robot {robot_ms:.1f} ms, RTB {rtb_ms:.1f} ms)")
            continue
        if abs(rtb_ms - robot_ms) > allowed_ms and not overlap(robot_ci, rtb_ci):
            report.mismatches.append(f"{figure}: the robot {_ms(robot_ms, *robot_ci)}, RTB {_ms(rtb_ms, *rtb_ci)} "
                                     f"(allowed {allowed_ms:.0f} ms)")


def _unanswering(sides, roles, answers, say) -> None:
    """Replies that answer no request, counted by key, where the two sides differ."""
    stray = {}
    for who in sides:
        paired = set(answers[who].values())
        counts: dict[str, int] = {}
        for i, role in enumerate(roles[who]):
            if role.kind == "reply" and i not in paired:
                counts[role.key] = counts.get(role.key, 0) + 1
        stray[who] = counts
    for key in sorted(set(stray["robot"]) | set(stray["rtb"])):
        a, b = stray["robot"].get(key, 0), stray["rtb"].get(key, 0)
        if a != b:
            say(f"replies to no request on {key}: the robot sent {a}, RTB {b}")


def _streams(module, sides, roles, requests, tolerance, report: Report) -> None:
    say = report.mismatches.append
    streams: dict[str, dict[str, list[tuple[float, str]]]] = {}
    for who in sides:
        for p, role in zip(sides[who], roles[who]):
            if role.kind == "stream":
                streams.setdefault(role.key, {"robot": [], "rtb": []})[who].append((p.t, role.form))
    for name, by in sorted(streams.items()):
        if not by["robot"] or not by["rtb"]:
            missing, sender = ("RTB", "the robot") if by["robot"] else ("the robot", "RTB")
            say(f"stream {name}: {sender} sent {len(by['robot'] or by['rtb'])} packets, {missing} none")
            continue
        gaps = {who: [b - a for (a, _), (b, _) in pairwise(pts)] for who, pts in by.items()}
        rates = {who: 1 / statistics.median(xs) if xs and statistics.median(xs) > 0 else None
                 for who, xs in gaps.items()}
        if rates["robot"] and rates["rtb"]:
            report.rates[name] = rates
            cis = {who: interval(xs, 0.5) for who, xs in gaps.items()}
            if not bounded(*cis.values()):
                report.unchecked.append(f"stream {name}'s rate: {len(gaps['robot'])} and {len(gaps['rtb'])} intervals, "
                                        f"needs {needed(0.5)} on each side")
            elif (abs(1 / rates["rtb"] - 1 / rates["robot"]) > tolerance.rate_pct / 100 / rates["robot"]
                  and not overlap(cis["robot"], cis["rtb"])):
                say(f"stream {name}: the robot sent {rates['robot']:.2f} a second, RTB {rates['rtb']:.2f} (allowed "
                    f"{tolerance.rate_pct:g}%)")
        # when it began, after the packet the SDK's main thread sent before the robot's first (the same packet on both
        # sides; a timer's packets keep their own pace, so they say nothing of what started the stream)
        k = sum(sides["robot"][i].t <= by["robot"][0][0] for i in requests["robot"])
        while k and roles["robot"][requests["robot"][k - 1]].thread != "main":
            k -= 1
        after = {who: by[who][0][0] - (sides[who][requests[who][k - 1]].t if k else 0.0) for who in by}
        # one time on each side, which may fall anywhere in the stream's period and in RTB's step
        allowed = (1 / rates["robot"] if rates["robot"] else 0.0) + module.STEP_S + tolerance.p95_ms / 1000
        if abs(after["rtb"] - after["robot"]) > allowed:
            what = f"packet #{k} the SDK sent" if k else "the start"
            say(f"stream {name}: began {after['robot']:.3f} s after {what} from the robot, {after['rtb']:.3f} s from "
                f"RTB (allowed {1000 * allowed:.0f} ms)")
        forms = {who: {f for _, f in pts} for who, pts in by.items()}
        if forms["robot"] != forms["rtb"]:
            only_robot, only_rtb = sorted(forms["robot"] - forms["rtb"]), sorted(forms["rtb"] - forms["robot"])
            say(f"stream {name}: forms only the robot sent {only_robot[:3]}{' ...' if len(only_robot) > 3 else ''}; "
                f"only RTB {only_rtb[:3]}{' ...' if len(only_rtb) > 3 else ''}")


def _effects(module, sides, report: Report) -> None:
    """What each command did, by the module's `effects`, on both sides; one whose window the recording does not hold
    whole is unchecked on both."""
    by = {who: module.effects(ps) for who, ps in sides.items()}
    if len(by["robot"]) != len(by["rtb"]):
        report.mismatches.append(f"commands: the robot's recording has {len(by['robot'])}, the replay "
                                 f"{len(by['rtb'])}")
        return
    for (label, a, whole), (_, b, _) in zip(by["robot"], by["rtb"]):
        if not whole:
            report.unchecked.append(f"{label}: the recording ends before the next action would come")
        elif a != b:
            report.mismatches.append(f"{label}: the robot's state moved {a}, RTB's {b}")


def conform(rec: Recording, host: str = "127.0.0.2", client: str = "127.0.0.1", wire=None) -> Report:
    """Serve RTB from the recording's start state with the robot's wire at `host` (or `wire`, already bound there),
    replay the recording to it from `client`, and compare."""
    from ..kits.wire import tolerance

    with served(rec.meta.robot, rec.meta.start, host, 2 * rec.duration + 60.0, wire):
        replayed = replay(rec, host, client)
    return compare(rec, replayed, tolerance(rec.meta.robot))
