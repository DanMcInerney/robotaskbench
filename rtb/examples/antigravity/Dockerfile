# Antigravity as a solver: Google's coding agent whole in its box, with every tool it has. bench.yaml says how to sign in.
#
# The base is this machine's copy of the image a solver runs in (ROS 2 Jazzy, each robot's client library). `rtb setup`
# names it rtb-solver-base; give another with --build-arg BASE=...
ARG BASE=rtb-solver-base
FROM ${BASE}
USER root
RUN curl -fsSL https://antigravity.google/cli/install.sh | bash -s -- --dir /usr/local/bin
USER agent
COPY --chown=agent:agent solve.sh /home/agent/solve.sh
CMD ["sh", "/home/agent/solve.sh"]
