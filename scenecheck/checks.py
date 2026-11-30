"""The checks. Every limit is a choice, collected in Limits so that it can be changed and is written into the report."""
from dataclasses import dataclass, replace
import mujoco
import numpy as np

from . import geometry as G
from .build import build


@dataclass
class Limits:
    penetration_mm: float = 2.0          # deeper overlap at the start is reported
    fix_max_cm: float = 3.0              # the start-pose repair never moves an object further than this
    moved_cm: float = 1.0                # after settling: moved further
    tilted_deg: float = 5.0
    toppled_deg: float = 45.0
    fallen_cm: float = 10.0              # centre of mass dropped further
    moving_cm_s: float = 1.0             # still moving at the end
    seconds: float = 5.0
    density_lo: float = 30.0             # kg/m3: mass / volume of the collision shapes outside this range is called doubtful (30 ~ light foam, 8000 ~ steel)
    density_hi: float = 8000.0
    kick_m_s: float = 0.15               # second run: every free object gets this horizontal start speed (containers must keep their contents)


def _owner(m, geom):
    return m.body(int(m.geom_bodyid[geom])).name.split("/")[0] or "world"


class _Overlaps:
    """one model with every body free and no gravity, built once; moving a model only changes its start position"""

    def __init__(self, scene, opt, lim):
        self.scene, self.lim = scene, lim
        self.m, info = build(scene, replace(opt, visuals=False), all_free=True, gravity=False)
        self.d = mujoco.MjData(self.m)
        self.base = self.d.qpos.copy()
        self.roots = {}                                  # model name -> addresses of the positions of its free joints
        for name, rec in info["bodies"].items():
            for body in rec["bodies"]:
                i = self.m.body(body).id
                if self.m.body_jntnum[i]:
                    self.roots.setdefault(name, []).append(int(self.m.jnt_qposadr[self.m.body_jntadr[i]]))

    def find(self, shifts):
        d = self.d; d.qpos[:] = self.base
        for name, s in shifts.items():
            for adr in self.roots.get(name, []):
                d.qpos[adr:adr + 3] += s
        mujoco.mj_forward(self.m, d)
        pairs = {}
        for i in range(d.ncon):
            c = d.contact[i]
            a, b = _owner(self.m, c.geom1), _owner(self.m, c.geom2)
            depth = -1000 * float(c.dist)
            if a == b or depth <= self.lim.penetration_mm:
                continue
            key = tuple(sorted((a, b))); n = np.array(c.frame[:3]) * (1 if key == (a, b) else -1)
            if key not in pairs or depth > pairs[key]["depth_mm"]:
                pairs[key] = dict(a=key[0], b=key[1], depth_mm=round(depth, 2), normal_a_to_b=n.round(4).tolist())
        by = {mm.name: mm for mm in self.scene.models}
        for p in pairs.values():
            p["both_welded"] = bool(by.get(p["a"]) and by.get(p["b"]) and by[p["a"]].fixed and by[p["b"]].fixed)
        return sorted(pairs.values(), key=lambda p: -p["depth_mm"])


def start_check(scene, opt, lim, repair_it=True, iterations=12):
    """-> (overlaps of the file, shift of every moved model in cm, overlaps left).
    Repair: move the lighter FREE object of every overlapping pair along the contact normal (depth + 0.5 mm) until nothing overlaps or the limit is reached. Changes the poses of the scene."""
    test = _Overlaps(scene, opt, lim)
    start = left = test.find({})
    if not repair_it:
        return start, {}, left
    by = {m.name: m for m in scene.models}
    mass = {m.name: sum(l.inertial.mass for l in m.links if l.inertial) or 1.0 for m in scene.models}
    total = {}
    for _ in range(iterations):
        step = {}
        for p in left:
            free = [n for n in (p["a"], p["b"]) if n in by and not by[n].fixed]
            if not free:
                continue
            n = min(free, key=lambda x: mass[x])
            d = np.array(p["normal_a_to_b"]) * (p["depth_mm"] + 0.5) / 1000 * (1 if n == p["b"] else -1)
            if n not in step or np.linalg.norm(d) > np.linalg.norm(step[n]):
                step[n] = d
        moved = False
        for n, d in step.items():
            new = total.get(n, np.zeros(3)) + d
            if np.linalg.norm(new) <= lim.fix_max_cm / 100:
                total[n] = new; moved = True
        if not moved:
            break
        left = test.find(total)
    for n, v in total.items():
        T = by[n].pose.copy(); T[:3, 3] += v; by[n].pose = T
    return start, {n: (100 * v).round(2).tolist() for n, v in total.items()}, left


def settle(m, info, lim, kick=0.0, seed=0):
    """let everything fall for lim.seconds -> per free model what happened"""
    d = mujoco.MjData(m); rng = np.random.default_rng(seed)
    roots = {n: m.body(r["bodies"][0]).id for n, r in info["bodies"].items() if not r["fixed"]}
    if kick:
        for n, b in roots.items():
            adr = m.jnt_dofadr[m.body_jntadr[b]]; a = rng.uniform(0, 2 * np.pi)
            d.qvel[adr:adr + 3] = kick * np.array([np.cos(a), np.sin(a), 0])
    mujoco.mj_forward(m, d)
    start = {n: (d.xipos[b].copy(), d.xmat[b].reshape(3, 3).copy()) for n, b in roots.items()}
    peak = {n: 0.0 for n in roots}; bad = set()
    steps = int(lim.seconds / m.opt.timestep)
    for k in range(steps):
        mujoco.mj_step(m, d)
        if k % 20 == 0:
            for n, b in roots.items():
                dist = float(np.linalg.norm(d.xipos[b] - start[n][0]))
                if not np.isfinite(dist) or dist > 20:
                    bad.add(n)
                else:
                    peak[n] = max(peak[n], dist)
        if d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number:
            bad |= {"(solver became unstable)"}; break
    mujoco.mj_forward(m, d)
    out = {}
    for n, b in roots.items():
        p0, R0 = start[n]; p1, R1 = d.xipos[b].copy(), d.xmat[b].reshape(3, 3).copy()
        vel = np.zeros(6); mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, b, vel, 0)
        tilt = float(np.degrees(np.arccos(np.clip((R1 @ R0.T)[2, 2], -1, 1))))          # angle between the world Z axis and the same axis turned with the object
        r = dict(moved_cm=round(100 * float(np.linalg.norm(p1 - p0)), 2), peak_cm=round(100 * peak[n], 2), drop_cm=round(100 * float(p0[2] - p1[2]), 2),
                 tilt_deg=round(tilt, 1), speed_cm_s=round(100 * float(np.linalg.norm(vel[3:])), 2), unstable_solver=n in bad)
        flags = []
        if n in bad: flags.append("BLOWN UP")
        if r["drop_cm"] > lim.fallen_cm: flags.append("fell")
        if r["tilt_deg"] > lim.toppled_deg: flags.append("toppled")
        elif r["tilt_deg"] > lim.tilted_deg: flags.append("tilted")
        if r["moved_cm"] > lim.moved_cm: flags.append("moved")
        if r["speed_cm_s"] > lim.moving_cm_s: flags.append("still moving")
        r["flags"] = flags; out[n] = r
    return out, d, "(solver became unstable)" in bad


def _placed(rec, kind):
    return [mesh for _, mesh in rec[kind]]


def containers(scene, info):
    """for single-link models whose DRAWN mesh has an open cavity: does the COLLISION shape have it too?"""
    out = {}
    for model in scene.models:
        rec = info["bodies"][model.name]
        if len(model.links) != 1 or not rec["visual_meshes"]:
            continue
        cv = G.cavity(_placed(rec, "visual_meshes"))
        if not G.is_container(cv):
            continue
        cc = G.cavity(_placed(rec, "collision_meshes")) if rec["collision_meshes"] else None
        ratio = 0.0 if cc is None else max(cc["depth"], 0) / cv["depth"]
        verdict = "hollow" if ratio >= 0.6 else "partly filled" if ratio >= 0.25 else "SOLID in collision"
        out[model.name] = dict(verdict=verdict, cavity_depth_visual_cm=round(100 * cv["depth"], 2), cavity_depth_collision_cm=None if cc is None else round(100 * cc["depth"], 2), cavity=cv)
    return out


# ---- what is in a container: the same rules for the report and for the card of the viewer
def body_id(m, info, name):
    """the first body of a model"""
    return m.body(info["bodies"][name]["bodies"][0]).id


def content_candidates(scene, info, name, cav):
    """free models that could be the content of container `name`: a thing wider than the container cannot be.
    The width is the middle extent, so that a long thin thing (a stick in a vase) still counts."""
    by = {x.name: x for x in scene.models}
    out = []
    for n, rec in info["bodies"].items():
        if n == name or by[n].fixed:
            continue
        ms = _placed(rec, "collision_meshes")
        if ms:
            lo = np.min([x.bounds[0] for x in ms], 0); hi = np.max([x.bounds[1] for x in ms], 0)
            if sorted(hi - lo)[1] / 2 >= 0.95 * cav["radius"]:
                continue
        out.append(n)
    return out


def _local(data, obj, box):
    """centre of mass of body obj in the frame of body box"""
    return data.xmat[box].reshape(3, 3).T @ (data.xipos[obj] - data.xpos[box])


def is_inside(data, obj, box, cav):
    local = _local(data, obj, box)
    return bool(np.linalg.norm(local[:2] - cav["centre"]) < cav["radius"] and cav["floor_z"] - 0.02 < local[2] < cav["rim_z"] + 0.5 * cav["height"])


def pushed_up(data, start, obj, box):
    """higher in the container by more than 2 cm than at the start: pushed out of a cavity that the collision shape does not have"""
    return bool(_local(data, obj, box)[2] - _local(start, obj, box)[2] > 0.02)


def contents(scene, info, cont, m, d_end):
    """objects that START inside a container: are they still inside at the end?"""
    d0 = mujoco.MjData(m); mujoco.mj_forward(m, d0)
    for name, c in cont.items():
        box = body_id(m, info, name)
        held = [n for n in content_candidates(scene, info, name, c["cavity"]) if is_inside(d0, body_id(m, info, n), box, c["cavity"])]
        c["contents_start"] = held
        c["contents_left"] = [n for n in held if not is_inside(d_end, body_id(m, info, n), box, c["cavity"]) or pushed_up(d_end, d0, body_id(m, info, n), box)]
    return cont


def masses(scene, info, lim=Limits()):
    """masses as the files give them (no table of our own): missing ones are reported, with the density of the collision shapes for orientation"""
    out = {}
    for model in scene.models:
        rec = info["bodies"][model.name]
        if model.fixed:
            continue
        assumed = rec["mass_assumed"]
        mass = None if assumed else sum(l.inertial.mass for l in model.links if l.inertial)
        r = dict(mass_kg=None if mass is None else round(mass, 4), verdict="NO MASS in the input: the simulation assumed a density" if assumed else "from the file")
        if mass and rec.get("volume_m3", 0) > 0:
            rho = mass / rec["volume_m3"]
            r["density_of_collision_shape"] = round(rho)
            if not lim.density_lo <= rho <= lim.density_hi:
                r["verdict"] = f"DOUBTFUL: too {'light' if rho < lim.density_lo else 'heavy'} for its volume"
        out[model.name] = r
    return out
