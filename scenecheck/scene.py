"""Neutral scene description that every loader fills and build.py turns into a MuJoCo model. Units: metres, kilograms, Z up. A pose is a 4x4 matrix."""
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np


@dataclass
class Geom:
    name: str
    kind: str                                   # mesh | box | sphere | cylinder
    pose: np.ndarray                            # in the link frame
    size: tuple = ()                            # box: full sizes; sphere: (radius,); cylinder: (radius, length)
    path: Path | None = None                    # mesh file
    scale: np.ndarray = field(default_factory=lambda: np.ones(3))
    friction: float | None = None
    y_up: bool = False                          # glTF files are Y up: rotated to Z up when loaded


@dataclass
class Inertial:
    mass: float
    pose: np.ndarray                            # centre of mass and axes, in the link frame
    inertia: tuple                              # ixx iyy izz ixy ixz iyz


@dataclass
class Link:
    name: str
    pose: np.ndarray                            # in the model frame
    inertial: Inertial | None = None
    relative_to: str | None = None
    visuals: list = field(default_factory=list)
    collisions: list = field(default_factory=list)


@dataclass
class Joint:
    name: str
    kind: str                                   # revolute | prismatic | continuous | ball | fixed
    parent: str
    child: str
    pose: np.ndarray                            # in the child link frame
    axis: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0]))
    axis_in_model: bool = False
    lower: float | None = None
    upper: float | None = None
    damping: float = 0.0
    friction: float = 0.0
    stiffness: float = 0.0                      # spring of the joint, N/m or N m/rad
    spring_reference: float = 0.0


@dataclass
class Model:
    name: str
    links: list
    joints: list = field(default_factory=list)
    pose: np.ndarray = field(default_factory=lambda: np.eye(4))      # world pose of the model frame
    fixed: bool = False                         # welded to the world
    excluded: list = field(default_factory=list)      # pairs of link names that must not collide
    make_collision: bool = False                # plain meshes: build.py makes the collision shape from the drawn mesh
    friction: float | None = None               # of such a made collision shape


@dataclass
class Scene:
    models: list
    notes: list = field(default_factory=list)   # everything a loader had to skip or assume


def transform(xyz=(0, 0, 0), R=None):
    T = np.eye(4); T[:3, 3] = xyz
    if R is not None:
        T[:3, :3] = R
    return T
