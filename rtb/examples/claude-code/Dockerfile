# Claude Code as a solver: the coding agent whole in its box, with every tool it has.
#
# The base is this machine's copy of the image a solver runs in (ROS 2 Jazzy, each robot's client library, Node,
# Claude Code and Codex). `rtb setup` names it rtb-solver-base; give another with --build-arg BASE=...
#
#     docker build -t claude-solver rtb/examples/claude-code
#     rtb run rtb/examples/claude-code/bench.yaml           # ANTHROPIC_API_KEY set: the file names it as a secret
ARG BASE=rtb-solver-base
FROM ${BASE}
COPY --chown=agent:agent solve.sh /home/agent/solve.sh
CMD ["sh", "/home/agent/solve.sh"]
