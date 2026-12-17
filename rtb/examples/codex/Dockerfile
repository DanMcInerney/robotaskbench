# Codex as a solver: the coding agent whole in its box, with every tool it has.
#
# The base is this machine's copy of the image a solver runs in (ROS 2 Jazzy, each robot's client library, Node,
# Claude Code and Codex). `rtb setup` names it rtb-solver-base; give another with --build-arg BASE=...
#
#     docker build -t codex-solver rtb/examples/codex
#     rtb run rtb/examples/codex/bench.yaml           # on a machine signed in with `codex login`
ARG BASE=rtb-solver-base
FROM ${BASE}
COPY --chown=agent:agent solve.sh /home/agent/solve.sh
CMD ["sh", "/home/agent/solve.sh"]
