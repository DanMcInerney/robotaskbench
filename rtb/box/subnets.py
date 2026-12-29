"""RTB's networks, and their subnets. Docker's own address pools hold about 31 networks and every project shares them, so
each network of RTB's gets a small subnet from a range of RTB's own (`RTB_NETWORKS`).

The default range is private, so a box's fence refuses it as it does every Docker network, and is none of Docker's
pools. It holds 4096 subnets. Two processes may pick the same one: Docker refuses the second, which tries the next
(`taken`). RTB keeps no list: a subnet is free again when its network goes."""

from __future__ import annotations

import hashlib
import ipaddress
import os
import subprocess
from collections.abc import Iterator, Sequence

from ..hosts import docker_cli
from ..hosts.docker_cli import LABEL
from ..hosts.room import MachineUnready

RANGE = "172.16.0.0/16"
PREFIX = 28  # 16 addresses, 13 of them for containers
TRIES = 64
ROUTES = "/proc/net/route"


def rtb_range() -> ipaddress.IPv4Network:
    text = os.environ.get("RTB_NETWORKS") or RANGE
    try:
        found = ipaddress.ip_network(text)
    except ValueError as bad:
        raise ValueError(f"RTB_NETWORKS is {text!r}, which is no range of addresses ({bad}): give a private IPv4 "
                         f"range as a CIDR, as {RANGE}") from None
    if found.version != 4 or found.prefixlen > PREFIX:
        raise ValueError(f"RTB_NETWORKS is {text}, which holds no IPv4 network of /{PREFIX}: give a private IPv4 range "
                         f"at least that large, as {RANGE}")
    return found


def host_routes() -> list[ipaddress.IPv4Network]:
    """The networks this host routes to, but its default route. None where Docker's machine is another (Docker Desktop's
    VM), whose routes can't be read here: Docker's refusal is then the only check."""
    routes = []
    try:
        with open(ROUTES, encoding="ascii") as f:
            rows = [line.split() for line in f.read().splitlines()[1:]]
    except OSError:
        return []
    for row in rows:
        try:  # the destination and the mask, each 8 hex digits, little-endian
            destination, mask = (int.from_bytes(bytes.fromhex(row[i]), "little") for i in (1, 7))
            if mask:
                routes.append(ipaddress.ip_network((destination, bin(mask).count("1")), strict=False))
        except (IndexError, ValueError):
            continue
    return routes


def candidates(name: str) -> Iterator[ipaddress.IPv4Network]:
    """The subnets to try for the network `name`, from a place its name gives and by a stride of its own, so networks
    made at once seldom collide twice. One that overlaps a route of the host's (a VPN, a LAN) is passed over."""
    whole, routes = rtb_range(), host_routes()
    count = 2 ** (PREFIX - whole.prefixlen)
    digest = hashlib.sha256(name.encode("utf-8")).digest()
    first = int.from_bytes(digest[:8], "big") % count
    stride = (int.from_bytes(digest[8:16], "big") % max(1, count)) | 1  # odd, so it visits every one of a power of two
    size, base, given = 2 ** (32 - PREFIX), int(whole.network_address), 0
    for i in range(count):
        subnet = ipaddress.ip_network((base + ((first + i * stride) % count) * size, PREFIX))
        if any(subnet.overlaps(route) for route in routes):
            continue
        yield subnet
        given += 1
        if given == TRIES:
            return


def taken(why: str) -> bool:
    """Whether Docker refused a network because another has its subnet: the next is worth a try."""
    return "overlap" in why.lower()


class NetworkUnavailable(MachineUnready):
    failure = "network_unavailable"


NO_HOST_ADDRESS = "com.docker.network.bridge.inhibit_ipv4=true"  # the host has no address on the network


def make_network(name: str, labels: Sequence[str] = ()) -> None:
    """Make a network, `--internal` and with no address for the host, on a free subnet of RTB's range. Every network of
    RTB's is made here."""
    tried, why = 0, ""
    for subnet in candidates(name):
        try:
            docker_cli.patiently("network", "create", "--internal", "-o", NO_HOST_ADDRESS, "--subnet", str(subnet),
                                 "--label", f"{LABEL}={name}", *labels, name)
            return
        except subprocess.CalledProcessError as failed:
            tried, why = tried + 1, docker_cli.refusal(failed)
        if not taken(why):
            raise NetworkUnavailable(f"the network {name} could not be made: {why}")
    held = f"Docker has a network on each of the {tried} tried" if tried else "the host routes every one of them"
    raise NetworkUnavailable(f"the network {name} could not be made: RTB's range for its networks, {rtb_range()}, had no "
                             f"free /{PREFIX} for it ({held}; `docker network ls` and `ip route` list them): set "
                             f"RTB_NETWORKS to a private range this machine and its Docker don't use. {why}".strip())
