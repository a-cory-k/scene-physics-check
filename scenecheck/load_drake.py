"""Drake model directives (house.dmd.yaml of SceneSmith) -> Scene. Supported: add_frame, add_model (SDF, default_free_body_pose), add_weld (with X_PC), add_directives."""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from .load_sdf import load_sdf, resolve
from .scene import Scene, transform


class _Loader(yaml.SafeLoader):
    pass


def _tag(kind):
    def make(loader, node):
        return {"_type": kind, **(loader.construct_mapping(node, deep=True) if isinstance(node, yaml.MappingNode) else {"value": loader.construct_sequence(node, deep=True)})}
    return make


for _k in ("AngleAxis", "Rpy"):
    _Loader.add_constructor(f"!{_k}", _tag(_k))


def _rotation(r):
    if r is None:
        return np.eye(3)
    if isinstance(r, dict) and r.get("_type") == "AngleAxis":
        ax = np.array(r["axis"], float); ax /= np.linalg.norm(ax)
        return Rotation.from_rotvec(ax * np.radians(r["angle_deg"])).as_matrix()
    if isinstance(r, dict) and "deg" in r:                     # !Rpy {deg: [r, p, y]}
        return Rotation.from_euler("xyz", r["deg"], degrees=True).as_matrix()
    raise ValueError(f"unsupported rotation {r!r}")


def _X(spec):
    spec = spec or {}
    return transform(spec.get("translation", (0, 0, 0)), _rotation(spec.get("rotation")))


def find_packages(start):
    """package name -> directory, from the package.xml files in the folder of the directives and above it"""
    out = {}
    for d in [Path(start).resolve(), *Path(start).resolve().parents][:5]:
        f = d / "package.xml"
        if f.exists():
            name = ET.parse(f).getroot().findtext("name")
            out.setdefault(name.strip(), d)
    return out


def load_drake(dmd, packages=None):
    dmd = Path(dmd).resolve()
    packages = {**find_packages(dmd.parent), **(packages or {})}
    scene = Scene([]); frames = {"world": np.eye(4)}; models = {}; welds = []; free_poses = {}

    def run(path):
        for d in yaml.load(path.read_text(), Loader=_Loader)["directives"]:
            (kind, body), = d.items()
            if kind == "add_frame":
                X = body.get("X_PF", {})
                frames[body["name"]] = frame(X.get("base_frame", "world")) @ _X(X)
            elif kind == "add_model":
                m = load_sdf(resolve(body["file"], path.parent, packages), body["name"], packages, scene.notes)
                free_poses[m.name] = body.get("default_free_body_pose") or {}
                models[m.name] = m
            elif kind == "add_weld":
                welds.append(body)
            elif kind == "add_directives":
                run(resolve(body["file"], path.parent, packages))
            else:
                scene.notes.append(f"directive '{kind}' is not supported and was ignored")

    def frame(name):
        if name in frames:
            return frames[name]
        if "::" in name:
            mn, ln = name.rsplit("::", 1)
            if mn in models:
                m = models[mn]
                link = next((l for l in m.links if l.name == ln), None)
                if link is not None:
                    return m.pose @ link.pose
        raise KeyError(f"unknown frame '{name}'")

    run(dmd)
    for m in models.values():                                   # free bodies: the pose is given for a link
        for link_name, p in free_poses[m.name].items():
            link = next(l for l in m.links if l.name == link_name)
            m.pose = frame(p.get("base_frame", "world")) @ _X(p) @ np.linalg.inv(link.pose)
    for w in welds:
        child = w["child"]; mn, _, ln = child.rpartition("::")
        if mn not in models:
            scene.notes.append(f"weld of '{child}' skipped: not a link of a model"); continue
        m = models[mn]; link = next(l for l in m.links if l.name == ln)
        parent = w["parent"]
        m.pose = frame(parent) @ _X(w.get("X_PC")) @ np.linalg.inv(link.pose)
        m.fixed = True
        if "::" in parent and not models[parent.rsplit("::", 1)[0]].fixed:
            scene.notes.append(f"{mn} is welded to the free model {parent}: it is fixed to the WORLD here (it will not move with it)")
    for m in models.values():                                   # drawn only (a towel, a decal): it stays where it is, as in SceneSmith's own MuJoCo export
        if not m.fixed and not any(l.collisions for l in m.links):
            m.fixed = True
            scene.notes.append(f"{m.name} has NO collision geometry in the file: it is only drawn and is not simulated")
    scene.models = list(models.values())
    return scene
