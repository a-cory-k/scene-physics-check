"""Scene -> MuJoCo model. Collision geoms are in group 3, visual geoms in group 2 (no contacts)."""
from dataclasses import dataclass
import mujoco
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from . import geometry as G


@dataclass
class Options:
    timestep: float = 0.002
    solref: float = 0.004                # s: contact time constant (hard contacts; MuJoCo's default 0.02 lets light objects sink into each other)
    friction: float = 0.5                # used where a geometry has no friction of its own
    torsional: float = 0.005
    impratio: float = 10.0               # MuJoCo's soft friction creeps: resting things slide slowly (a sprig left a vase in 20 s with 1)
    noslip: int = 5                      # no-slip iterations against the same creep
    rolling: float = 0.0001
    density: float = 300.0               # kg/m3, ONLY for objects without a mass (reported as assumed)
    max_parts: int = 32
    decompose: str = "auto"              # for meshes WITHOUT collision geometry: auto (containers) | all | none
    visuals: bool = True
    cache: str = ".cache/coacd"


def _quat(R):
    return np.roll(Rotation.from_matrix(R).as_quat(), 1)


def _add_mesh(spec, name, V, F):
    m = spec.add_mesh(name=name)
    m.uservert = np.asarray(V, float).ravel().tolist()
    if F is not None:
        m.userface = np.asarray(F, int).ravel().tolist()
    return name


def _flat(V, tol=2e-4):
    """a convex piece without volume cannot be a MuJoCo mesh"""
    if len(V) < 4:
        return True
    s = np.linalg.svd(V - V.mean(0), compute_uv=False)
    return s[-1] / np.sqrt(len(V)) < tol / 4


def build(scene, opt=Options(), all_free=False, gravity=True):
    """-> (MjModel, info). all_free: every model gets a free joint (for the penetration test: MuJoCo does not report contacts between two welded bodies)."""
    spec = mujoco.MjSpec()
    spec.option.timestep = opt.timestep
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = opt.impratio
    spec.option.noslip_iterations = opt.noslip
    if not gravity:
        spec.option.gravity = [0, 0, 0]
    spec.memory = 512 * 1024 * 1024
    spec.visual.global_.offwidth = 1280; spec.visual.global_.offheight = 960
    spec.visual.headlight.ambient = [0.45, 0.45, 0.45]
    spec.worldbody.add_light(pos=[0, 0, 4], dir=[0.2, 0.2, -1])
    info = {"bodies": {}, "notes": list(scene.notes)}
    n_mesh = 0
    for model in scene.models:
        fixed = model.fixed and not all_free
        kids = {j.child: j for j in model.joints}
        roots = [l for l in model.links if l.name not in kids]
        bodies = {}
        rec = dict(fixed=model.fixed, bodies=[], collision_meshes=[], visual_meshes=[], mass_assumed=False, collision_source="file", skipped_pieces=0, joints=[])
        info["bodies"][model.name] = rec

        def make(link, parent_body, parent_pose, is_root):
            nonlocal n_mesh
            if is_root:
                T = model.pose @ link.pose
                body = spec.worldbody.add_body(name=f"{model.name}/{link.name}", pos=T[:3, 3], quat=_quat(T[:3, :3]))
                if not fixed:
                    body.add_freejoint(name=f"{model.name}/free{len(bodies)}")
            else:
                T = np.linalg.inv(parent_pose) @ link.pose
                body = parent_body.add_body(name=f"{model.name}/{link.name}", pos=T[:3, 3], quat=_quat(T[:3, :3]))
                j = kids[link.name]
                if j.kind != "fixed" and not all_free:
                    kind = {"revolute": mujoco.mjtJoint.mjJNT_HINGE, "continuous": mujoco.mjtJoint.mjJNT_HINGE, "prismatic": mujoco.mjtJoint.mjJNT_SLIDE, "ball": mujoco.mjtJoint.mjJNT_BALL}[j.kind]
                    axis = j.axis
                    if j.axis_in_model:
                        axis = link.pose[:3, :3].T @ axis
                    else:
                        axis = j.pose[:3, :3] @ axis
                    kw = dict(name=f"{model.name}/{j.name}", type=kind, pos=j.pose[:3, 3], axis=axis, damping=j.damping, frictionloss=j.friction)
                    if j.kind in ("revolute", "prismatic") and j.lower is not None and j.upper is not None and j.upper > j.lower and abs(j.lower) < 1e10:
                        kw.update(limited=True, range=[np.degrees(j.lower), np.degrees(j.upper)] if j.kind == "revolute" else [j.lower, j.upper])
                    if j.stiffness and j.kind in ("revolute", "continuous", "prismatic"):
                        kw.update(stiffness=j.stiffness, springref=np.degrees(j.spring_reference) if j.kind != "prismatic" else j.spring_reference)
                    body.add_joint(**kw)
                    rec["joints"].append(f"{model.name}/{j.name}")
            bodies[link.name] = body; rec["bodies"].append(f"{model.name}/{link.name}")
            vis_meshes = []
            for g in link.visuals if opt.visuals or not link.collisions else ():
                if g.kind != "mesh":
                    continue
                mesh, raw = G.load_mesh(g)
                mesh_in_link = mesh.copy(); mesh_in_link.apply_transform(g.pose)
                vis_meshes.append(mesh_in_link)
            rec["visual_meshes"] += [(link.name, m_) for m_ in vis_meshes]
            # ---- collision geometry
            pieces = []                                    # (kind, vertices | size, faces, pose, friction)
            for g in link.collisions:
                if g.kind == "mesh":
                    mesh, _ = G.load_mesh(g)
                    pieces.append(("mesh", np.asarray(mesh.vertices), np.asarray(mesh.faces), g.pose, g.friction))
                else:
                    pieces.append((g.kind, g.size, None, g.pose, g.friction))
            if not link.collisions and vis_meshes and model.make_collision:      # a plain mesh (manifest)
                whole = vis_meshes[0] if len(vis_meshes) == 1 else __import__("trimesh").util.concatenate(vis_meshes)
                parts_wanted = opt.decompose == "all" or (opt.decompose == "auto" and G.is_container(G.cavity([whole])))
                if parts_wanted:
                    pieces = [("mesh", v, f, np.eye(4), model.friction) for v, f in G.convex_parts(whole, opt.cache, opt.max_parts)]
                    rec["collision_source"] = "CoACD of the mesh"
                else:
                    h = whole.convex_hull
                    pieces = [("mesh", np.asarray(h.vertices), np.asarray(h.faces), np.eye(4), model.friction)]
                    rec["collision_source"] = "convex hull of the mesh"
            solids = []
            for i, (kind, data, faces, pose, mu) in enumerate(pieces):
                kw = dict(name=f"{model.name}/{link.name}/col{i}", pos=pose[:3, 3], quat=_quat(pose[:3, :3]), group=3, contype=1, conaffinity=1, condim=4,
                          friction=[mu if mu is not None else opt.friction, opt.torsional, opt.rolling], solref=[max(opt.solref, 2 * opt.timestep), 1], rgba=[0.2, 0.6, 1, 0.4])
                if kind == "mesh":
                    if _flat(data):
                        rec["skipped_pieces"] += 1; continue
                    try:
                        hull = ConvexHull(data)
                    except Exception:
                        rec["skipped_pieces"] += 1; continue
                    idx = np.unique(hull.simplices)
                    name = _add_mesh(spec, f"c{n_mesh}", data[idx], None); n_mesh += 1
                    body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name, **kw)
                    P = data[idx] @ pose[:3, :3].T + pose[:3, 3]
                    rec["collision_meshes"].append((link.name, __import__("trimesh").Trimesh(P, process=False).convex_hull))
                    solids.append(hull.volume)
                else:
                    t = {"box": mujoco.mjtGeom.mjGEOM_BOX, "sphere": mujoco.mjtGeom.mjGEOM_SPHERE, "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER}[kind]
                    size = [data[0] / 2, data[1] / 2, data[2] / 2] if kind == "box" else [data[0], 0, 0] if kind == "sphere" else [data[0], data[1] / 2, 0]
                    body.add_geom(type=t, size=size, **kw)
                    solids.append(np.prod(data) if kind == "box" else 4 / 3 * np.pi * data[0] ** 3 if kind == "sphere" else np.pi * data[0] ** 2 * data[1])
            rec["volume_m3"] = rec.get("volume_m3", 0.0) + float(sum(solids))
            # ---- mass
            I = link.inertial
            if I is not None and I.pose is not None:
                ix, iy, iz, ixy, ixz, iyz = I.inertia
                M = np.array([[ix, ixy, ixz], [ixy, iy, iyz], [ixz, iyz, iz]])
                M = I.pose[:3, :3] @ M @ I.pose[:3, :3].T
                w = np.linalg.eigvalsh(M)
                body.explicitinertial = 1; body.mass = max(I.mass, 1e-4); body.ipos = I.pose[:3, 3]
                if w[0] <= 0 or w[0] + w[1] < w[2] * (1 - 1e-6):
                    info["notes"].append(f"{model.name}/{link.name}: the inertia in the file is not physically possible (principal values {np.round(w, 8).tolist()}); a sphere-like value of the same size is used")
                    M = np.eye(3) * max(float(np.mean(np.abs(w))), 1e-7)
                body.fullinertia = [M[0, 0], M[1, 1], M[2, 2], M[0, 1], M[0, 2], M[1, 2]]
            elif I is not None and pieces:                  # mass given, no inertia: from the collision shapes
                body.mass = I.mass
                for g_ in body.geoms:
                    g_.mass = I.mass * 1.0 / max(len(body.geoms), 1)
            elif pieces:
                for g_ in body.geoms:
                    g_.density = opt.density
                rec["mass_assumed"] = True
            elif not fixed:
                body.mass = 0.1; body.inertia = [1e-4] * 3; body.explicitinertial = 1; rec["mass_assumed"] = True
            if not pieces and not fixed:
                info["notes"].append(f"{model.name}/{link.name}: a free body WITHOUT collision geometry (it will fall through everything)")
            # ---- drawing
            if opt.visuals:
                for g in link.visuals:
                    kw = dict(group=2, contype=0, conaffinity=0, mass=0, density=0, pos=g.pose[:3, 3], quat=_quat(g.pose[:3, :3]))
                    if g.kind == "mesh":
                        mesh, raw = G.load_mesh(g)
                        if len(mesh.faces) < 4 or _flat(np.asarray(mesh.vertices)):
                            continue
                        name = _add_mesh(spec, f"v{n_mesh}", mesh.vertices, mesh.faces); n_mesh += 1
                        spec.mesh(name).inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
                        body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name, rgba=G.mean_colour(raw), **kw)
                    elif g.kind == "box":
                        body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[s / 2 for s in g.size], rgba=[0.75, 0.7, 0.65, 1], **kw)
            for child in model.links:
                if child.name in kids and kids[child.name].parent == link.name:
                    make(child, body, link.pose, False)

        for r in roots:
            make(r, spec.worldbody, np.eye(4), True)
        # two links joined by a joint do not collide (as in Drake; MuJoCo would let them if the parent is welded), nor do pairs the file filters out
        pairs = {tuple(sorted((j.parent, j.child))) for j in model.joints} | set(model.excluded)
        for p, q in sorted(pairs):
            if p in bodies and q in bodies:
                spec.add_exclude(bodyname1=f"{model.name}/{p}", bodyname2=f"{model.name}/{q}")
    floor_needed = not any(m.fixed for m in scene.models)
    if floor_needed:
        spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[5, 5, 0.1], rgba=[0.5, 0.5, 0.5, 1])
        info["notes"].append("no welded model in the scene: a floor plane at z = 0 was added")
    return spec.compile(), info
