"""The addresses of RTB's networks: each network RTB makes
(`trial.make_network`) has a small subnet of its own from a range RTB manages, named to Docker as the network is made.

Before 29 November 2026 Docker chose: a subnet from its default address pools (172.17.0.0/16 to 172.31.0.0/16, and
192.168.0.0/16 in /20s), which hold about 31 networks on a machine and are shared with every project's. On 4 November
15 leftovers of cut-short runs filled them and made a paid batch's sealed episodes invalid, and no batch could have
run 40 episodes at once however large the machine. Now:

- **The range** is `RTB_NETWORKS` (a CIDR), by default RANGE, 172.16.0.0/16: private, so the `home` profile's fence
  refuses it as it does every Docker network (network.py's `PRIVATE`); none of Docker's default pools, so RTB's
  networks take nothing from them and theirs nothing from RTB's; and not in 10.0.0.0/8, which the seal's own test of
  the fence keeps for a pinned name (tests/test_seal.py).
- **Each network** has a /PREFIX of it: at /28, 16 addresses, of which 13 are containers' (Docker keeps one for a
  gateway, though with no address for its machine none answers there): an episode's robot or world, its agent, the
  way out's proxy and a test bed's tools. The default range holds 4096 of them.
- **Which one** (`candidates`): the range's subnets in order, from a place the network's name gives, so episodes that
  start together seldom try the same one. One that overlaps a route of the host's (`host_routes`: a VPN's, a LAN's,
  another project's bridge) is passed over. Docker refuses one that overlaps a network it has, which is the check
  against Docker's existing networks, and the one two processes can't both pass: the next is tried (`taken`), TRIES
  in all.
- **Released when the network goes.** The subnet is the network's and nothing else's: once the machine's keeper has
  removed the network with its trial's other things (rtb/keeper/cleaning.py), Docker holds it no more and
  the next network may have it. RTB keeps no list of its own that could go stale.

A range that doesn't parse, or is smaller than one network, is refused by name; so is one the host routes whole.
"""

from __future__ import annotations

import hashlib
import ipaddress
import os
from collections.abc import Iterator

RANGE = "172.16.0.0/16"  # where RTB_NETWORKS doesn't say (the module's text)
PREFIX = 28  # each network's: 13 containers
TRIES = 64  # subnets tried for one network before it isn't made: each a refusal of Docker's, a moment
ROUTES = "/proc/net/route"  # Linux's routes, as the kernel prints them


def rtb_range() -> ipaddress.IPv4Network:
    """The range RTB's networks' subnets come from: RTB_NETWORKS, or RANGE."""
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
    """The networks this host routes to, but its default route: Linux's own table (`ROUTES`); none where there is no
    such file, or where Docker's machine is another (Docker Desktop's VM), whose routes can't be read from here: there
    Docker's own refusal is the only check."""
    routes = []
    try:
        with open(ROUTES, encoding="ascii") as f:
            rows = [line.split() for line in f.read().splitlines()[1:]]
    except OSError:
        return []
    for row in rows:
        try:  # the destination and the mask, each 8 hex digits in the machine's byte order: Linux's are little-endian
            destination, mask = (int.from_bytes(bytes.fromhex(row[i]), "little") for i in (1, 7))
            if mask:
                routes.append(ipaddress.ip_network((destination, bin(mask).count("1")), strict=False))
        except (IndexError, ValueError):
            continue
    return routes


def candidates(name: str) -> Iterator[ipaddress.IPv4Network]:
    """The subnets to try for the network `name`, TRIES at the most: starts at the deterministic hash slot for `name`
    and advances with a coprime (odd) hash stride across the power-of-two range so concurrent network creations that
    collide on slot 0 diverge immediately instead of convoying linearly, skipping host-routed subnets."""
    whole, routes = rtb_range(), host_routes()
    count = 2 ** (PREFIX - whole.prefixlen)
    digest = hashlib.sha256(name.encode("utf-8")).digest()
    first = int.from_bytes(digest[:8], "big") % count
    stride = (int.from_bytes(digest[8:16], "big") % max(1, count)) | 1  # odd -> coprime to power-of-two `count`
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
    """Whether Docker's refusal of a network says its subnet overlaps one Docker has ("Pool overlaps with other one on
    this address space"): another network's, so the next subnet is tried."""
    return "overlap" in why.lower()
