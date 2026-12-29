"""A box's way out, beyond its robot:

- **The internet,** by default, through a proxy beside the box that logs every request. A fence in the proxy's network
  namespace refuses every private address by address, whatever name was resolved: this machine, other trials, the LAN.
  Another container lays it, so the proxy never holds the capability to change it.
- **`reach`:** addresses a run names as exceptions to the fence, through the same proxy: `ADDRESS:PORT`, or `host:PORT`
  for this machine, as for a model server its owner runs. With no internet the proxy forwards to those alone.
- **None:** no proxy, and the box reaches only its robot.

Inside HTTPS the proxy sees a host's name, and not what was fetched."""

from __future__ import annotations

import ipaddress
import re
from dataclasses import dataclass

HOST = "host"  # in a `reach` entry: this machine
HOST_NAME = "host.docker.internal"  # this machine, as a box and its proxy name it
HOME_CONFIG = "/etc/tinyproxy/home.conf"  # in the proxy's image: any address
REACH_CONFIG, REACH_ALLOW = "/etc/tinyproxy/reach.conf", "/etc/tinyproxy/reach-allow"  # written as the proxy starts
PROXY = "http://proxy:8888"


@dataclass(frozen=True)
class Reach:
    """An address a box may reach: `host` is an IPv4 address, or HOST for this machine."""

    host: str
    port: int

    @classmethod
    def of(cls, text: str) -> Reach:
        host, colon, port = str(text).rpartition(":")
        if not colon or not port.isdigit() or not 0 < int(port) < 65536:
            raise ValueError(f"reach {text!r}: an entry is ADDRESS:PORT, or host:PORT for this machine")
        if host != HOST:
            try:
                if ipaddress.ip_address(host).version != 4:
                    raise ValueError
            except ValueError:
                raise ValueError(f"reach {text!r}: its address is an IPv4 address, or `host` for this machine: a "
                                 "name is resolved by nothing the fence can hold it to") from None
        return cls(host, int(port))

    @property
    def name(self) -> str:
        return HOST_NAME if self.host == HOST else self.host

    def __str__(self) -> str:
        return f"{self.host}:{self.port}"


@dataclass(frozen=True)
class WayOut:
    internet: bool = True
    reach: tuple[Reach, ...] = ()

    @classmethod
    def of(cls, internet: bool = True, reach=()) -> WayOut:
        if not isinstance(internet, bool):
            raise ValueError(f"internet is true or false, not {internet!r}")
        if isinstance(reach, str):
            raise ValueError(f"reach is a list of ADDRESS:PORT entries, not the text {reach!r}")
        return cls(internet, tuple(dict.fromkeys(Reach.of(entry) for entry in reach)))

    @property
    def proxied(self) -> bool:
        return self.internet or bool(self.reach)

    @property
    def to_host(self) -> bool:
        """Whether it reaches this machine, which the proxy then needs a name for."""
        return any(r.host == HOST for r in self.reach)

    @property
    def name(self) -> str:
        said = [*(["internet"] if self.internet else []), *(["reach"] if self.reach else [])]
        return "+".join(said) or "none"

    def block(self) -> dict:
        return {"internet": self.internet, "reach": [str(r) for r in self.reach]}

    def env(self, robot_host: str) -> dict[str, str]:
        if not self.proxied:
            return {}
        return {"HTTPS_PROXY": PROXY, "HTTP_PROXY": PROXY, "NO_PROXY": f"{robot_host},localhost,127.0.0.1"}


def reach_files(reach: tuple[Reach, ...]) -> dict[str, str]:
    """The proxy's configuration and allow list with no internet, by path. A request is matched on its whole URL, so
    plain HTTP and a CONNECT tunnel to one of `reach` pass, and nothing else."""
    conf = "\n".join(["# A box with no internet and some addresses it may reach (rtb/box/network.py).",
                      "User tinyproxy", "Group tinyproxy", "Port 8888", "Listen 0.0.0.0", "Timeout 900",
                      "MaxClients 50", "LogLevel Info", *dict.fromkeys(f"ConnectPort {r.port}" for r in reach),
                      f'Filter "{REACH_ALLOW}"', "FilterType ere", "FilterDefaultDeny Yes", "FilterURLs On",
                      "DisableViaHeader Yes", ""])
    allow = "".join(f"^(http://)?{re.escape(r.name)}:{r.port}(/|$)\n" for r in reach)
    return {REACH_CONFIG: conf, REACH_ALLOW: allow}


# Not the public internet: private (RFC 1918), link-local, CGNAT, "this network", multicast and reserved. Every Docker
# network is among them.
PRIVATE = ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "169.254.0.0/16", "100.64.0.0/10", "0.0.0.0/8",
           "224.0.0.0/4", "240.0.0.0/4")


def resolver_upstreams(resolv_conf: str) -> list[str]:
    """The IPv4 servers that Docker's resolver (127.0.0.11) forwards to from the container's own namespace, by the line
    Docker writes in /etc/resolv.conf. One marked `host(...)` is asked from the host's, outside any rule here."""
    found = re.search(r"^# ExtServers: \[(.*)\]$", resolv_conf, re.MULTILINE)
    if found is None:
        raise ValueError("the container's /etc/resolv.conf has no '# ExtServers:' line: it is not using Docker's "
                         "embedded resolver, so its upstream servers are unknown")
    servers = [s for s in found.group(1).split() if not s.startswith("host(")]
    return [s for s in servers if ipaddress.ip_address(s).version == 4]  # the proxy has no IPv6


def host_address(hosts: str) -> str:
    """This machine's address, as Docker wrote it in the proxy's /etc/hosts."""
    for line in hosts.splitlines():
        fields = line.split("#")[0].split()
        if HOST_NAME in fields[1:] and ipaddress.ip_address(fields[0]).version == 4:
            return fields[0]
    raise ValueError(f"the proxy's /etc/hosts has no IPv4 address for {HOST_NAME}")


def fence_rules(upstreams: list[str], way_out: WayOut = WayOut(), host: str | None = None) -> list[list[str]]:
    """The `iptables` rules of the proxy's namespace, in order. Nothing is forwarded: tinyproxy does that. Let out are
    loopback (Docker's resolver), replies, DNS to each upstream, and what the run names. Every private address is then
    refused, and everything else too with no internet."""
    allowed = [["-o", "lo", "-j", "ACCEPT"], ["-m", "conntrack", "--ctstate", "ESTABLISHED,RELATED", "-j", "ACCEPT"]]
    allowed += [["-p", proto, "-d", server, "--dport", "53", "-j", "ACCEPT"] for server in upstreams
                for proto in ("udp", "tcp")]
    for r in way_out.reach:
        if r.host == HOST and host is None:
            raise ValueError(f"reach {r}: this machine's address in the proxy's container is not known")
        allowed.append(["-p", "tcp", "-d", host if r.host == HOST else r.host, "--dport", str(r.port), "-j", "ACCEPT"])
    refused = [["-d", net, "-j", "REJECT"] for net in PRIVATE] + ([] if way_out.internet else [["-j", "REJECT"]])
    return [["-P", "FORWARD", "DROP"], *(["-A", "OUTPUT", *rule] for rule in allowed + refused)]
