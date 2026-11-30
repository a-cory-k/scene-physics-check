"""Meshes without a physical description (SAM 3D, or any GLB / OBJ) listed in a small YAML file -> Scene.

    objects:
      - name: bowl
        mesh: bowl.glb                 # relative to the YAML file
        position: [0.4, 0.0, 0.76]     # of the mesh origin, metres, Z up
        rpy_deg: [0, 0, 0]
        scale: 1.0
        up: z                          # 'y' for a file whose up axis is Y (glTF default)
        fixed: false
        mass: 0.3                      # optional: without it the mass is ASSUMED from the volume (reported)
        friction: 0.5                  # optional
      - name: table
        box: [1.2, 0.8, 0.05]          # a primitive instead of a mesh
        position: [0.4, 0.0, 0.735]
        fixed: true
"""
from pathlib import Path
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from .scene import Geom, Inertial, Link, Model, Scene, transform


def load_manifest(path):
    path = Path(path); data = yaml.safe_load(path.read_text())
    models = []
    for o in data["objects"]:
        pose = transform(o.get("position", (0, 0, 0)), Rotation.from_euler("xyz", o.get("rpy_deg", (0, 0, 0)), degrees=True).as_matrix())
        link = Link("base_link", np.eye(4))
        if "box" in o:
            link.visuals = [Geom("visual", "box", np.eye(4), size=tuple(o["box"]))]
            link.collisions = [Geom("collision", "box", np.eye(4), size=tuple(o["box"]), friction=o.get("friction"))]
        else:
            mesh = (path.parent / o["mesh"]).resolve()
            up = o.get("up", "y" if mesh.suffix.lower() in (".glb", ".gltf") else "z")
            scale = np.ones(3) * np.asarray(o.get("scale", 1.0), float)
            link.visuals = [Geom("visual", "mesh", np.eye(4), path=mesh, scale=scale, y_up=up == "y")]
            link.collisions = []                                # made from the visual mesh by build.py (hull, or convex parts for a container)
        if "mass" in o:
            link.inertial = Inertial(float(o["mass"]), None, ())
        models.append(Model(o["name"], [link], pose=pose, fixed=bool(o.get("fixed")), make_collision="mesh" in o, friction=o.get("friction")))
    return Scene(models)
