"""What lies between a solver and its robot, and the internet: the robot's radio and cable, the solver's proxy, and the
cut that parts solver and robot at the end.

Nothing here is done from inside a container a solver's program runs in: another container joins that one's network, and
alone holds the capability to change it (`beside`)."""

from __future__ import annotations

import ipaddress
import json
import shlex
import time
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from ..box.network import (
    HOME_CONFIG,
    HOST_NAME,
    REACH_CONFIG,
    WayOut,
    fence_rules,
    host_address,
    reach_files,
    resolver_upstreams,
)
from ..hosts import docker_cli
from ..hosts.docker_cli import LABEL
from ..install import images
from ..kits.wire import CABLE_IF

NET_DEVICES = "/sys/class/net"
JOINING = ("--cap-add", "NET_ADMIN", "--entrypoint", "sh")


def beside(container: str, commands: Sequence[Sequence[str]], *options: str, image: str = "world") -> None:
    """Run commands in a container's network. The world's image has `ip` and `tc`, the proxy's `iptables`."""
    if commands:
        docker_cli.docker("run", "--rm", *options, "--network", f"container:{container}", *JOINING, images.ref(image),
                          "-c", " && ".join(map(shlex.join, commands)))


def address_on(container: str, network: str) -> tuple[str, str]:
    """Its IP address there and its hardware one, each "" where Docker gave none."""
    on = f'(index .NetworkSettings.Networks "{network}")'
    ip, _, mac = docker_cli.docker("inspect", "-f", f"{{{{{on}.IPAddress}}}} {{{{{on}.MacAddress}}}}", container).partition(" ")
    return ip, mac


def world_rules(interfaces: dict[str, str], addresses: dict[str, str], ros: str | None = None) -> list[list[str]]:
    """The `iptables` rules of a world on several sides' networks: drop what arrives on a side's interface for any other
    address, and forward nothing, so the sides cannot meet through the world."""
    rules = []
    for side, dev in interfaces.items():
        if side == ros:
            # DDS domain 0 discovery, on this robot's interface only
            rules.append(["-A", "INPUT", "-i", dev, "-p", "udp", "-d", "239.255.0.1", "--dport", "7400", "-j", "ACCEPT"])
        elif ros is not None:
            for chain, direction, port in (("INPUT", "-i", "--dport"), ("OUTPUT", "-o", "--sport")):
                rules.append(["-A", chain, direction, dev, "-p", "udp", port, "7400:7649", "-j", "DROP"])
        rules.append(["-A", "INPUT", "-i", dev, "!", "-d", addresses[side], "-j", "DROP"])
    return [*rules, ["-P", "FORWARD", "DROP"]]


def interface_on(container: str, network: str) -> str:
    """The container's one interface on `network`, by the hardware address Docker gave it there: the cut must be of that
    one and no other."""
    _, mac = address_on(container, network)
    found = docker_cli.docker("exec", container, "sh", "-c", f"grep -lix {shlex.quote(mac)} {NET_DEVICES}/*/address",
                              check=False) if mac else ""
    names = [path[len(NET_DEVICES) + 1:-len("/address")] for path in found.split()
             if path.startswith(f"{NET_DEVICES}/") and path.endswith("/address")]
    if len(names) != 1 or len(found.split()) != 1:
        raise RuntimeError(f"{container} hasn't one interface with its address on {network} ({mac!r}): {found!r}")
    return names[0]


def shaping(link, stream, dev: str = "eth0") -> list[list[str]]:
    """The `tc` arguments that lay two links on an interface: all goes by the robot's `link`, but for TCP to or from the
    camera stream's port, which has the stream's own."""
    port = str(stream.port)
    return [["qdisc", "add", "dev", dev, "root", "handle", "1:", "prio", "bands", "2", "priomap", *["0"] * 16],
            ["qdisc", "add", "dev", dev, "parent", "1:1", "handle", "10:", "netem", *link.netem()],
            ["qdisc", "add", "dev", dev, "parent", "1:2", "handle", "20:", "netem", *stream.link.netem()],
            *[["filter", "add", "dev", dev, "parent", "1:", "protocol", "ip", "prio", "1", "u32",
               "match", "ip", "protocol", "6", "0xff", "match", "ip", way, port, "0xffff", "flowid", "1:2"]
              for way in ("sport", "dport")]]


def laying(link, stream, dev: str = "eth0") -> list[list[str]]:
    """The commands that lay a robot's link on an interface, and its camera stream's own where it has one."""
    if link is None:
        return []
    if stream is None:
        return [["tc", "qdisc", "add", "dev", dev, "root", "netem", *link.netem()]]
    return [["tc", *args] for args in shaping(link, stream, dev)]


def solver_address(network: str) -> str:
    """A solver's box's address where its robot must know it beforehand: the subnet's last, since Docker gives them out
    from the first."""
    subnet = docker_cli.docker("network", "inspect", "-f", "{{(index .IPAM.Config 0).Subnet}}", network)
    return str(ipaddress.ip_network(subnet).broadcast_address - 1)


def cabling(cable, addresses: tuple[str, ...], *, local: str, remote: str) -> list[list[str]]:
    """The `ip` commands that plug one end of a robot's own wired network into a container: a VXLAN tunnel from `local`
    to `remote`, multicast included. It rides on the trial's own interface, whose link and cut are then the cable's
    too."""
    prefix = cable.network.rpartition("/")[2]
    return [["ip", "link", "add", CABLE_IF, "type", "vxlan", "id", "1", "dstport", "4789", "local", local, "remote", remote],
            *(["ip", "address", "add", f"{address}/{prefix}", "dev", CABLE_IF] for address in addresses),
            ["ip", "link", "set", CABLE_IF, "up"]]


def start_proxy(name: str, network: str, way_out: WayOut, *options: str) -> None:
    """Start a solver's proxy, on Docker's default network and then on the solver's. With the internet it forwards to
    any address its fence allows; otherwise only to those the run names."""
    image = images.ref("proxy")
    if way_out.internet:
        started = [image, HOME_CONFIG]
    else:
        written = " && ".join(f"printf %s {shlex.quote(text)} > {path}"
                              for path, text in reach_files(way_out.reach).items())
        started = ["--entrypoint", "sh", image, "-c", f"{written} && exec tinyproxy -d -c {REACH_CONFIG}"]
    docker_cli.docker("run", "-d", "--name", name, *options, "--pids-limit", "128", "--memory", "128m",
                      "--sysctl", "net.ipv6.conf.all.disable_ipv6=1",
                      "--sysctl", "net.ipv4.ip_forward=0",  # it is on two networks, and routes nothing between them
                      *(["--add-host", f"{HOST_NAME}:host-gateway"] if way_out.to_host else []), *started)
    docker_cli.docker("network", "connect", "--alias", "proxy", network, name)


def fence(name: str, way_out: WayOut, *options: str) -> None:
    upstreams = resolver_upstreams(docker_cli.docker("exec", name, "cat", "/etc/resolv.conf"))
    host = host_address(docker_cli.docker("exec", name, "cat", "/etc/hosts")) if way_out.to_host else None
    beside(name, [["iptables", *rule] for rule in fence_rules(upstreams, way_out, host)], *options, image="proxy")


# ---------------------------------------------------------------- the cut
# Once the world marks it in the run's folder (/out), every frame on the box's interface is dropped but the proxy's, and
# the cutter writes when, on the machine's boot clock, and how. A delay past CUT_WAIT_S is a void, and so is a cut that
# failed, or no word from the cutter CUT_GONE_S after the world's result.
CUT_IF = "RTB_CUT_IF"
CUT_LOOK_S, CUT_WAIT_S, CUT_GONE_S = 0.05, 1.0, 5.0
# /proc/uptime gives hundredths of a second, cut down. `cut_done` takes the latest it could have been, so a cut is never
# "before" the world's mark, and a delay never judged shorter than it was
UPTIME_TICK_S = 0.01


class CutHow(StrEnum):
    APART = "apart"  # only the proxy's frames pass
    DOWN = "down"  # the interface taken down: a box with no proxy, or a kernel that couldn't tell the proxy's frames
    GONE = "gone"
    FAILED = "failed"


def cutter_script(cut: str, done: str, proxy: tuple[str, str] | None = None) -> str:
    """The cutter's program: it waits for the world's mark `cut`, cuts, and writes `done`. `proxy` is the IP and
    hardware address of the box's proxy, whose frames still pass, so that the solver hears its model's last answer and
    can count its tokens. That rule is laid before the mark, so the cut itself is only the two that drop the rest."""
    dev = f'"${CUT_IF}"'
    rule = f"tc filter add dev {dev} %s protocol %s prio %d %s action %s"
    laid = cuts = "false"
    if proxy is not None:
        ip, mac = proxy
        laid = " && ".join([f"tc qdisc add dev {dev} clsact",
                            rule % ("egress", "ip", 1, f"flower dst_mac {mac} dst_ip {ip}", "pass"),
                            rule % ("ingress", "ip", 1, f"flower src_mac {mac} src_ip {ip}", "pass"),
                            f"ip neigh replace {ip} lladdr {mac} nud permanent dev {dev}"])  # its ARP is dropped too
        cuts = " && ".join(["[ $laid = yes ]", *(rule % (way, "all", 2, "matchall", "drop") for way in ("egress", "ingress"))])
    return (f"laid=no; {laid} && laid=yes; until [ -e /out/{cut} ]; do sleep {CUT_LOOK_S:g}; done; "
            f"if {cuts}; then how={CutHow.APART}; "
            f"elif ip link set {dev} down; then how={CutHow.DOWN}; "
            f"elif [ ! -e \"{NET_DEVICES}/${CUT_IF}\" ]; then how={CutHow.GONE}; "
            f"else how={CutHow.FAILED}; fi; "
            f"echo \"$(cut -d' ' -f1 /proc/uptime) $how\" > /out/{done}; exec sleep 2147483647")


def boot_time(path: Path) -> float | None:
    """A time on the machine's boot clock, or None while there is none or it is half written."""
    try:
        return float(path.read_text(encoding="ascii"))
    except (OSError, ValueError):
        return None


def cut_done(path: Path) -> tuple[float, CutHow] | None:
    """When the cutter cut, on the machine's boot clock, and how; None while there is no whole word."""
    try:
        when, how = path.read_text(encoding="ascii").split()
        return float(when) + UPTIME_TICK_S, CutHow(how)
    except (OSError, ValueError):
        return None


@dataclass(frozen=True)
class Cut:
    """One solver's cut: its cutter, the world's mark, and the cutter's word. `whose` names a match's side."""
    cutter: str
    mark: Path
    done: Path
    whose: str = ""

    def start(self, box: str, network: str, proxy: str | None, *options: str,
              first: Sequence[Sequence[str]] = ()) -> None:
        """Start the cutter in the box's network. It runs `first`, the link's commands, then waits for the mark."""
        script = cutter_script(self.mark.name, self.done.name, None if proxy is None else address_on(proxy, network))
        if first:  # in one container, which saves a start's 0.35 s (measured); if they fail it never cuts: a void
            script = f"{{ {' && '.join(map(shlex.join, first))}; }} || exit 1; {script}"
        docker_cli.run_container(
            self.cutter, "--label", f"{LABEL}={self.cutter}", *options, "--network", f"container:{box}", *JOINING[:2],
            "-v", f"{self.mark.parent}:/out", "-e", f"{CUT_IF}={interface_on(box, network)}", *JOINING[2:],
            images.ref("world"), "-c", script)

    def judge(self, record: Path) -> tuple[float | None, dict | None]:
        """The cut's delay, from the world's mark, and the void it makes, if any. Called once the world's result is in:
        the world marks the cut before that."""
        mark = boot_time(self.mark)
        if mark is None:
            return None, None
        deadline = time.monotonic() + CUT_GONE_S
        while (done := cut_done(self.done)) is None and time.monotonic() < deadline:
            time.sleep(CUT_LOOK_S)
        missed = {"failure": "cut_missed", "container": "cutter", "name": self.cutter}
        if done is None:
            return None, {**missed, "why": f"{self.whose}the cutter hadn't cut {CUT_GONE_S:g} s after the world's "
                                           "result: the robot may have reached the box "
                                           f"{'after its side was cut' if self.whose else 'through the hold window'}"}
        at, how = done
        delay = round(at - mark, 3)
        record.parent.mkdir(parents=True, exist_ok=True)
        record.write_text(json.dumps({"delay_s": delay, "how": how}), encoding="utf-8")
        if how is CutHow.FAILED:
            return delay, {**missed, "why": f"{self.whose}the cutter couldn't take the box's interface on the robot's "
                                            "network down, and it was still there: the robot may have reached the box "
                                            "after the cut"}
        if delay > CUT_WAIT_S:
            return delay, {**missed, "why": f"{self.whose}the cut took {delay:g} s from the world's mark, past the "
                                            f"{CUT_WAIT_S:g} s it may: the robot may have reached the box in that time"}
        return delay, None
