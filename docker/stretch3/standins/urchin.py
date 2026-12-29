"""RTB's stand-in for the Python package `urchin`: what stretch_body's self-collision guard asks of the robot's URDF. Its
links with their collision meshes' names, and where each is at given joints, as `URDF.link_fk` gives it."""

import xml.etree.ElementTree as ElementTree
from types import SimpleNamespace

import numpy as np


def _placed(xyz, rpy) -> np.ndarray:
    (cr, cp, cy), (sr, sp, sy) = np.cos(rpy), np.sin(rpy)
    m = np.eye(4)
    m[:3, :3] = [[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                 [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                 [-sp, cp * sr, cp * cr]]
    m[:3, 3] = xyz
    return m


def _turned(axis, angle: float) -> np.ndarray:
    x, y, z = axis
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    m = np.eye(4)
    m[:3, :3] += np.sin(angle) * k + (1 - np.cos(angle)) * (k @ k)
    return m


def _numbers(element, name: str, default: str) -> np.ndarray:
    return np.array([float(v) for v in (element.get(name, default) if element is not None else default).split()])


class URDF:
    def __init__(self, root):
        self.link_map = {}
        for link in root.findall("link"):
            meshes = [SimpleNamespace(geometry=SimpleNamespace(mesh=SimpleNamespace(filename=m.get("filename"))))
                      for m in link.findall("collision/geometry/mesh")]
            self.link_map[link.get("name")] = SimpleNamespace(name=link.get("name"), collisions=meshes)
        self.joints = {}  # by the link each carries
        for joint in root.findall("joint"):
            origin, axis = joint.find("origin"), _numbers(joint.find("axis"), "xyz", "1 0 0")
            norm = np.linalg.norm(axis)
            self.joints[joint.find("child").get("link")] = (
                joint.get("name"), joint.get("type"), joint.find("parent").get("link"),
                _placed(_numbers(origin, "xyz", "0 0 0"), _numbers(origin, "rpy", "0 0 0")), axis / norm if norm else axis)

    @classmethod
    def load(cls, path: str) -> "URDF":
        return cls(ElementTree.parse(path).getroot())

    def link_fk(self, cfg=None, links=None, use_names=False) -> dict:
        cfg, poses = cfg or {}, {}

        def pose(link: str) -> np.ndarray:
            if link not in poses:
                if link not in self.joints:
                    poses[link] = np.eye(4)
                else:
                    name, kind, parent, placed, axis = self.joints[link]
                    at = pose(parent) @ placed
                    q = float(cfg.get(name, 0.0))
                    if q and kind == "prismatic":
                        at = at @ _placed(axis * q, (0.0, 0.0, 0.0))
                    elif q and kind in ("revolute", "continuous"):
                        at = at @ _turned(axis, q)
                    poses[link] = at
            return poses[link]

        return {link: pose(link) for link in (links or self.link_map)}
