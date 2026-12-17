"""A box's network beyond its robot's: the way out, which a `WayOut` names and the
trial builds.

- **The internet,** by default: through a proxy beside the box (docker/proxy.Dockerfile, tinyproxy), which the box
  reaches as `proxy` by `HTTPS_PROXY` and `HTTP_PROXY`. The proxy logs every request, and a fence in its network
  namespace (`fence_rules`), laid by a sidecar so the proxy never holds the capability to change it, refuses every
  private address by address, whatever name was resolved: this machine, other trials, the local network. A solver
  researches its robot and its software there as its owner would at home. `internet: false` gives a box none.
- **`reach`:** addresses a run names that the box may also reach, each an exception to the fence, through the same
  proxy and in the same log: `ADDRESS:PORT`, an IPv4 address and a TCP port, or `host:PORT` for this machine, which a
  box names `host.docker.internal`. It is how a solver uses a model server its owner runs; RTB starts none. With no
  internet the proxy forwards to those and to nothing else (`reach_files`).
- **None:** `internet: false` and no `reach`. No proxy: the box reaches its robot and nothing else.

What a box asked for is the proxy's log, kept in the trial's record, and a host there that names RTB is noted
(rtb/box/note.py). Inside HTTPS the proxy sees a host's name and not what was fetched.
"""

from __future__ import annotations

import ipaddress
import re
from dataclasses import dataclass

HOST = "host"  # in a `reach` entry: this machine
HOST_NAME = "host.docker.internal"  # this machine, as a box and its proxy name it (`--add-host ...:host-gateway`)
HOME_CONFIG = "/etc/tinyproxy/home.conf"  # the proxy image's: any address (docker/tinyproxy-home.conf)
REACH_CONFIG, REACH_ALLOW = "/etc/tinyproxy/reach.conf", "/etc/tinyproxy/reach-allow"  # written as the proxy starts
PROXY = "http://proxy:8888"  # the proxy, as a box reaches it

# Default model-provider API hostnames permitted when `anti_collusion=True` restricts egress so separate solver boxes
# in a multi-robot match or tournament cannot rendezvous through arbitrary third-party relay servers.
MODEL_API_HOSTS: tuple[str, ...] = (
    "api.anthropic.com",
    "api.openai.com",
    "generativelanguage.googleapis.com",
    "aiplatform.googleapis.com",
    "api.x.ai",
    "openrouter.ai",
    "api.together.xyz",
    "api.mistral.ai",
    "api.deepseek.com",
    "api.groq.com",
)


@dataclass(frozen=True)
class Reach:
    """One address a box may reach beside the internet: `host` is an IPv4 address, or HOST for this machine."""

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
        """As a box names it in a URL."""
        return HOST_NAME if self.host == HOST else self.host

    def __str__(self) -> str:
        return f"{self.host}:{self.port}"


@dataclass(frozen=True)
class WayOut:
    """How far a box reaches beyond its robot (the module's text)."""

    internet: bool = True
    reach: tuple[Reach, ...] = ()
    anti_collusion: bool = False
    allow_hosts: tuple[str, ...] = ()

    @classmethod
    def of(
        cls,
        internet: bool = True,
        reach=(),
        *,
        anti_collusion: bool = False,
        allow_hosts=(),
    ) -> WayOut:
        if not isinstance(internet, bool):
            raise ValueError(f"internet is true or false, not {internet!r}")
        if isinstance(reach, str):
            raise ValueError(f"reach is a list of ADDRESS:PORT entries, not the text {reach!r}")
        return cls(
            internet,
            tuple(dict.fromkeys(Reach.of(entry) for entry in reach)),
            bool(anti_collusion),
            tuple(dict.fromkeys(str(h).strip().lower() for h in allow_hosts if str(h).strip())),
        )

    @property
    def proxied(self) -> bool:
        """Whether a proxy stands beside the box."""
        return self.internet or bool(self.reach)

    @property
    def to_host(self) -> bool:
        """Whether it reaches this machine: the proxy then needs its name for it."""
        return any(r.host == HOST for r in self.reach)

    @property
    def name(self) -> str:
        """In a word, for a record and a report's rows."""
        said = [
            *(["internet"] if self.internet else []),
            *(["reach"] if self.reach else []),
            *(["anti-collusion"] if self.anti_collusion else []),
        ]
        return "+".join(said) or "none"

    def block(self) -> dict:
        out = {"internet": self.internet, "reach": [str(r) for r in self.reach]}
        if self.anti_collusion:
            out["anti_collusion"] = True
            if self.allow_hosts:
                out["allow_hosts"] = list(self.allow_hosts)
        return out

    def env(self, robot_host: str) -> dict[str, str]:
        """What a box's environment says of it: the proxy, and that its robot is reached directly."""
        if not self.proxied:
            return {}
        return {"HTTPS_PROXY": PROXY, "HTTP_PROXY": PROXY, "NO_PROXY": f"{robot_host},localhost,127.0.0.1"}


def is_host_allowed(
    host: str,
    *,
    anti_collusion: bool = True,
    extra_hosts: tuple[str, ...] = (),
) -> bool:
    """Whether `host` (with optional `:port`) is permitted under anti-collusion egress allowlisting."""
    if not anti_collusion:
        return True
    bare = host.strip().lower().split(":", 1)[0]
    allowed = set(MODEL_API_HOSTS) | {h.strip().lower() for h in extra_hosts}
    return bare in allowed


def anti_collusion_files(
    reach: tuple[Reach, ...] = (),
    extra_hosts: tuple[str, ...] = (),
) -> dict[str, str]:
    """Tinyproxy configuration enforcing `FilterDefaultDeny Yes` with an explicit allowlist of model API endpoints
    (`MODEL_API_HOSTS` + `extra_hosts` over HTTPS 443) plus any explicit `reach` entries."""
    hosts = tuple(dict.fromkeys([*MODEL_API_HOSTS, *(h.strip().lower() for h in extra_hosts if h.strip())]))
    connect_ports = list(dict.fromkeys([443, *(r.port for r in reach)]))
    conf = "\n".join([
        "# Anti-collusion egress allowlist (rtb/box/network.py).",
        "User tinyproxy", "Group tinyproxy", "Port 8888", "Listen 0.0.0.0", "Timeout 900",
        "MaxClients 50", "LogLevel Info",
        *(f"ConnectPort {p}" for p in connect_ports),
        f'Filter "{REACH_ALLOW}"', "FilterType ere", "FilterDefaultDeny Yes", "FilterURLs On",
        "DisableViaHeader Yes", "",
    ])
    lines = [f"^(https?://)?{re.escape(h)}(:443)?(/|$)\n" for h in hosts]
    lines += [f"^(http://)?{re.escape(r.name)}:{r.port}(/|$)\n" for r in reach]
    return {REACH_CONFIG: conf, REACH_ALLOW: "".join(lines)}


def reach_files(reach: tuple[Reach, ...]) -> dict[str, str]:
    """A proxy's configuration with no internet, and its allow list, by their paths in its container: a request is
    matched on its whole URL, so plain HTTP to one of `reach` and a CONNECT tunnel to it pass, and anything else is
    refused."""
    conf = "\n".join(["# A box with no internet and some addresses it may reach (rtb/box/network.py).",
                      "User tinyproxy", "Group tinyproxy", "Port 8888", "Listen 0.0.0.0", "Timeout 900",
                      "MaxClients 50", "LogLevel Info", *dict.fromkeys(f"ConnectPort {r.port}" for r in reach),
                      f'Filter "{REACH_ALLOW}"', "FilterType ere", "FilterDefaultDeny Yes", "FilterURLs On",
                      "DisableViaHeader Yes", ""])
    allow = "".join(f"^(http://)?{re.escape(r.name)}:{r.port}(/|$)\n" for r in reach)
    return {REACH_CONFIG: conf, REACH_ALLOW: allow}


# Addresses that are not the public internet: private (RFC 1918), link-local, shared (CGNAT), "this network", multicast
# and reserved. Docker Desktop's own network (192.168.65.0/24) and every Docker network are among them.
PRIVATE = ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "169.254.0.0/16", "100.64.0.0/10", "0.0.0.0/8",
           "224.0.0.0/4", "240.0.0.0/4")


def resolver_upstreams(resolv_conf: str) -> list[str]:
    """The IPv4 upstreams that Docker's embedded resolver (127.0.0.11) forwards to from the container's own network
    namespace, from the `# ExtServers:` line Docker writes into /etc/resolv.conf. An upstream marked `host(...)` is
    queried from the host's namespace, outside any rule here."""
    found = re.search(r"^# ExtServers: \[(.*)\]$", resolv_conf, re.MULTILINE)
    if found is None:
        raise ValueError("the container's /etc/resolv.conf has no '# ExtServers:' line: it is not using Docker's "
                         "embedded resolver, so its upstream servers are unknown")
    servers = [s for s in found.group(1).split() if not s.startswith("host(")]
    return [s for s in servers if ipaddress.ip_address(s).version == 4]  # the proxy has no IPv6


def host_address(hosts: str) -> str:
    """This machine's address as the proxy's container has it: the line Docker wrote for HOST_NAME in its
    /etc/hosts (`--add-host`)."""
    for line in hosts.splitlines():
        fields = line.split("#")[0].split()
        if HOST_NAME in fields[1:] and ipaddress.ip_address(fields[0]).version == 4:
            return fields[0]
    raise ValueError(f"the proxy's /etc/hosts has no IPv4 address for {HOST_NAME}")


def fence_rules(upstreams: list[str], way_out: WayOut = WayOut(), host: str | None = None) -> list[list[str]]:
    """The fence's `iptables` rules (arguments, in order) for the proxy's namespace: nothing forwarded (the proxy
    forwards in tinyproxy alone, and its kernel forwards nothing: `Trial._start_proxy`); then, of what it sends,
    loopback (Docker's resolver at 127.0.0.11 among it), replies to what came in, and DNS to each upstream are let out
    first; then each address the run names (`way_out.reach`, `host` being this machine's address there); then every
    private address is refused, and with no internet everything else too."""
    allowed = [["-o", "lo", "-j", "ACCEPT"], ["-m", "conntrack", "--ctstate", "ESTABLISHED,RELATED", "-j", "ACCEPT"]]
    allowed += [["-p", proto, "-d", server, "--dport", "53", "-j", "ACCEPT"] for server in upstreams
                for proto in ("udp", "tcp")]
    for r in way_out.reach:
        if r.host == HOST and host is None:
            raise ValueError(f"reach {r}: this machine's address in the proxy's container is not known")
        allowed.append(["-p", "tcp", "-d", host if r.host == HOST else r.host, "--dport", str(r.port), "-j", "ACCEPT"])
    refused = [["-d", net, "-j", "REJECT"] for net in PRIVATE] + ([] if way_out.internet else [["-j", "REJECT"]])
    return [["-P", "FORWARD", "DROP"], *(["-A", "OUTPUT", *rule] for rule in allowed + refused)]
