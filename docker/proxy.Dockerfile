# The base of the seal's way out: an HTTP(S) proxy on the episode's network, the agent's container's
# only route off it. Under the `sealed` profile it tunnels only to the model providers' APIs (docker/tinyproxy.conf,
# docker/proxy-allow); under `home` it forwards to any public address (docker/tinyproxy-home.conf), behind a fence of
# iptables rules that a sidecar installs in its network namespace (rtb/live/network.py), so this image carries
# `iptables` for the sidecar and the proxy itself never holds the capability to change them. The three files of
# tinyproxy's are RTB's, and the tree's layer brings them (docker/tree.Dockerfile's `proxy`, rtb/install/images.py).
FROM alpine:3.20
RUN apk add --no-cache tinyproxy iptables
EXPOSE 8888
ENTRYPOINT ["tinyproxy", "-d", "-c"]
CMD ["/etc/tinyproxy/tinyproxy.conf"]
