"""One SDF file (the Drake flavour that SceneSmith writes) -> Model."""
import re
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

from .scene import Geom, Inertial, Joint, Link, Model, transform


def _floats(text, n=None):
    v = [float(x) for x in (text or "").split()]
    if n and len(v) != n:
        raise ValueError(f"expected {n} numbers, got {text!r}")
    return v


def _relative_to(el):
    p = el.find("pose") if el is not None else None
    return None if p is None else p.get("relative_to")


def _pose(el, notes, where, used_relative=False):
    """the numbers of <pose> as a transform; the CALLER places a pose that is relative_to another frame (links and joints), elsewhere it is reported"""
    p = el.find("pose") if el is not None else None
    if p is None or not (p.text or "").strip():
        return np.eye(4)
    if p.get("relative_to") and not used_relative:
        notes.append(f"{where}: <pose relative_to> on this element is not supported, read as relative to the parent")
    v = _floats(p.text, 6)
    deg = p.get("degrees") in ("true", "1")
    return transform(v[:3], Rotation.from_euler("xyz", v[3:], degrees=deg).as_matrix())


def _geom(el, base, packages, notes, where):
    g = el.find("geometry")
    if g is None:
        return None
    pose = _pose(el, notes, where)
    mu = el.findtext("surface/friction/ode/mu")
    if mu is None:                                            # Drake's own tag, if a file uses it
        mu = next((c.text for c in el.iter() if c.tag.split("}")[-1].split(":")[-1] == "mu_dynamic"), None)
    common = dict(name=el.get("name", "geom"), pose=pose, friction=float(mu) if mu else None)
    if (m := g.find("mesh")) is not None:
        uri = m.findtext("uri").strip()
        path = resolve(uri, base, packages)
        scale = np.array(_floats(m.findtext("scale") or "1 1 1", 3))
        return Geom(kind="mesh", path=path, scale=scale, y_up=path.suffix.lower() in (".gltf", ".glb"), **common)
    if (b := g.find("box")) is not None:
        return Geom(kind="box", size=tuple(_floats(b.findtext("size"), 3)), **common)
    if (s := g.find("sphere")) is not None:
        return Geom(kind="sphere", size=(float(s.findtext("radius")),), **common)
    if (c := g.find("cylinder")) is not None:
        return Geom(kind="cylinder", size=(float(c.findtext("radius")), float(c.findtext("length"))), **common)
    notes.append(f"{where}: geometry '{list(g)[0].tag}' is not supported and was skipped")
    return None


def resolve(uri, base, packages):
    if uri.startswith("package://"):
        name, _, rest = uri[len("package://"):].partition("/")
        if name not in packages:
            raise FileNotFoundError(f"unknown package '{name}' in {uri}: pass --package {name}=DIR")
        return Path(packages[name]) / rest
    if uri.startswith("file://"):
        return Path(uri[len("file://"):])
    return (Path(base) / uri).resolve()


def load_sdf(path, name=None, packages=None, notes=None):
    path = Path(path); notes = [] if notes is None else notes; packages = packages or {}
    text = path.read_text()
    if "drake:" in text and "xmlns:drake" not in text:        # the prefix is often used without being declared
        text = re.sub(r"<sdf\b", '<sdf xmlns:drake="drake.mit.edu"', text, count=1)
    root = ET.fromstring(text)
    m = root.find("model")
    if m is None:
        m = root.find("world/model")                      # articulated assets wrap the model in a <world>
    if m is None:
        raise ValueError(f"{path}: no <model>")
    name = name or m.get("name")
    links = []
    for l in m.findall("link"):
        where = f"{name}/{l.get('name')}"
        link = Link(l.get("name"), _pose(l, notes, where, used_relative=True))
        link.relative_to = _relative_to(l)
        if (i := l.find("inertial")) is not None:
            I = i.find("inertia")
            vals = tuple(float(I.findtext(k, "0")) for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")) if I is not None else (0,) * 6
            link.inertial = Inertial(float(i.findtext("mass", "1")), _pose(i, notes, where), vals)
        for tag, dst in (("visual", link.visuals), ("collision", link.collisions)):
            for el in l.findall(tag):
                g = _geom(el, path.parent, packages, notes, where)
                if g is not None:
                    dst.append(g)
        links.append(link)
    # frames: "__model__", links, joints. A pose may be given relative to any of them; a joint pose without relative_to is in the child link frame
    elements = {j.get("name"): j for j in m.findall("joint")}
    frames = {"__model__": np.eye(4)}
    by_name = {l.name: l for l in links}

    def frame(n, seen=()):
        if n in frames:
            return frames[n]
        if n in seen:
            raise ValueError(f"{path}: poses refer to each other in a circle at '{n}'")
        if n in by_name:
            l = by_name[n]
            frames[n] = (frame(l.relative_to, (*seen, n)) if l.relative_to else np.eye(4)) @ l.pose
        elif n in elements:
            j = elements[n]
            frames[n] = frame(_relative_to(j) or j.findtext("child").strip(), (*seen, n)) @ _pose(j, notes, f"{name}/{n}", used_relative=True)
        else:
            raise ValueError(f"{path}: unknown frame '{n}' in relative_to")
        return frames[n]

    for l in links:
        frame(l.name)
    for l in links:
        l.pose = frames[l.name]                            # every link pose in the model frame
    joints = []
    for j in m.findall("joint"):
        ax = j.find("axis")
        child = j.findtext("child").strip()
        joint = Joint(j.get("name"), j.get("type"), j.findtext("parent").strip(), child, np.linalg.inv(frames[child]) @ frame(j.get("name")))
        if ax is not None:
            xyz = ax.find("xyz")
            joint.axis = np.array(_floats(ax.findtext("xyz", "0 0 1"), 3))
            joint.axis_in_model = (xyz is not None and xyz.get("expressed_in") == "__model__") or ax.findtext("use_parent_model_frame") in ("1", "true")
            lo, hi = ax.findtext("limit/lower"), ax.findtext("limit/upper")
            joint.lower = float(lo) if lo else None; joint.upper = float(hi) if hi else None
            joint.damping = float(ax.findtext("dynamics/damping", "0")); joint.friction = float(ax.findtext("dynamics/friction", "0"))
            joint.stiffness = float(ax.findtext("dynamics/spring_stiffness", "0")); joint.spring_reference = float(ax.findtext("dynamics/spring_reference", "0"))
        joints.append(joint)
    static = (m.findtext("static") or "").strip() in ("1", "true")
    # Drake collision filter groups: the members of a group do not collide with the members of the groups it ignores (furniture assets use "no_self_collision":
    # neighbouring doors and drawers overlap by a few mm and would lock each other)
    tag = lambda e: e.tag.split("}")[-1].split(":")[-1]
    groups = {}
    for g in m.iter():
        if tag(g) == "collision_filter_group":
            groups[g.get("name")] = ([c.text.strip() for c in g if tag(c) == "member"], [c.text.strip() for c in g if tag(c) == "ignored_collision_filter_group"])
    excluded = set()
    for members, ignored in groups.values():
        for other in ignored:
            for a in members:
                for b in groups.get(other, ([], []))[0]:
                    if a != b:
                        excluded.add(tuple(sorted((a, b))))
    return Model(name, links, joints, fixed=static, excluded=sorted(excluded))
