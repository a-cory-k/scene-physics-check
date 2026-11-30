"""Interactive viewer in the browser (viser) with live MuJoCo physics.

    scenecheck-view PATH/house.dmd.yaml [--weld REGEX] [--port 8095]

  drag an object with the mouse      it follows the pointer (a spring at the grabbed point); let go and it falls. Drawers and doors move along their joint.
  drag the empty space               turn the camera
  click an object                    its card: mass, inertia, friction, collision shapes, container test, contacts, joints
While the physics runs the panel checks overlaps (optionally drawn as contact points, red = too deep), free objects touching nothing and fallen objects.
The card of a container says what is in it at that moment.
"""
import argparse
import re
import threading
import time
from pathlib import Path

import mujoco
import numpy as np
import trimesh
import viser

from . import checks
from . import geometry as G
from .build import Options, build
from .cli import load

GRAB_K, GRAB_D = 250.0, 32.0            # spring of the mouse grab per kg: stiffness 1/s2, damping 1/s
JOINT_K, JOINT_D = 80.0, 18.0           # drive of a joint slider
MAX_ACC = 80.0                          # m/s2: limit of the grab force per kg
FRAME = 1 / 30                          # s of wall time between two pictures
MAX_LAG = 0.25                          # s: the physics catches up a pause of the program up to this long; a longer one is dropped
PIECE_COLOURS = [(230, 80, 80), (80, 180, 90), (70, 120, 230), (230, 170, 40), (170, 90, 200), (40, 190, 200), (200, 200, 60), (230, 110, 170)]


class Viewer:
    def __init__(self, scene, opt, lim, repair=True, port=8095):
        self.scene, self.opt, self.lim = scene, opt, lim
        self.start_overlaps, self.shifts, self.left = checks.start_check(scene, opt, lim, repair_it=repair)
        self.m, self.info = build(scene, opt)
        self.d = mujoco.MjData(self.m)
        mujoco.mj_forward(self.m, self.d)
        self.start = mujoco.MjData(self.m); mujoco.mj_forward(self.m, self.start)      # the start state, for the checks
        self.by = {x.name: x for x in scene.models}
        self.containers = checks.containers(scene, self.info)
        self.body = {n: self.m.body(n).id for r in self.info["bodies"].values() for n in r["bodies"]}      # "model/link" -> id
        self.name_of = {i: n for n, i in self.body.items()}
        self.lock = threading.RLock()
        self.geom_lock = threading.Lock()      # the spatial index behind trimesh (rtree) crashes the process when two threads query it
        self.grab = None                 # dict(body, local, target)
        self.drive = {}                  # joint id -> target
        self.selected = None
        self.hidden = set()
        self._fit = {}
        self._clock = None               # (wall time, simulated time) at which the two clocks were set together
        self.speed = None                # simulated seconds per wall second over the last second
        self.masses = checks.masses(scene, self.info, lim)
        self.server = viser.ViserServer(port=port)
        self.server.scene.set_up_direction("+z")
        self._scene_nodes()
        self._gui()
        self._camera()

    # ------------------------------------------------------------------ drawing
    def _scene_nodes(self):
        s = self.server.scene
        self.frames, self.visual, self.collision = {}, {}, {}
        for model in self.scene.models:
            rec = self.info["bodies"][model.name]
            links = {l.name: l for l in model.links}
            for full in rec["bodies"]:
                link = links[full.split("/", 1)[1]]
                i = self.body[full]
                path = f"/bodies/{full}"
                self.frames[full] = s.add_frame(path, show_axes=False, position=self.d.xpos[i], wxyz=self.d.xquat[i])
                draggable = self._movable(i)
                for k, g in enumerate(link.visuals):
                    mesh = self._visual_mesh(g)
                    if mesh is None:
                        continue
                    h = s.add_mesh_trimesh(f"{path}/visual{k}", mesh)
                    self.visual.setdefault(full, []).append(h)
                    self._bind(h, full, draggable)
                pieces = [x for l, x in rec["collision_meshes"] if l == link.name]
                for k, mesh in enumerate(pieces):
                    h = s.add_mesh_simple(f"{path}/collision{k}", np.asarray(mesh.vertices), np.asarray(mesh.faces), color=PIECE_COLOURS[k % len(PIECE_COLOURS)], opacity=0.55, visible=False)
                    self.collision.setdefault(full, []).append(h)
                    self._bind(h, full, draggable)
                for k, g in enumerate(x for x in link.collisions if x.kind == "box"):          # primitive collision shapes
                    box = trimesh.creation.box(g.size, transform=g.pose)
                    h = s.add_mesh_simple(f"{path}/box{k}", np.asarray(box.vertices), np.asarray(box.faces), color=(120, 120, 200), opacity=0.35, visible=False)
                    self.collision.setdefault(full, []).append(h)
                    self._bind(h, full, draggable)

    def _visual_mesh(self, g):
        if g.kind == "box":
            mesh = trimesh.creation.box(g.size, transform=g.pose); mesh.visual.face_colors = [190, 175, 160, 255]
            return mesh
        if g.kind != "mesh":
            return None
        mesh = G.read_mesh(str(g.path)).copy()                  # read once for the physics and the picture
        T = np.eye(4); T[:3, :3] = np.diag(g.scale) @ (G.Y_UP_TO_Z_UP if g.y_up else np.eye(3))
        mesh.apply_transform(g.pose @ T)
        return mesh

    def _movable(self, i):
        """can this body move: it or one of its parents has a joint"""
        while i > 0:
            if self.m.body_jntnum[i]:
                return True
            i = self.m.body_parentid[i]
        return False

    def _bind(self, handle, full, draggable):
        @handle.on_click
        async def _click(_):
            self.select(full)

        if draggable:
            @handle.on_drag("left")
            async def _drag(ev):
                if ev.phase == "start":
                    self.start_grab(full, np.array(ev.start_position))
                elif ev.phase == "update":
                    self.move_grab(np.array(ev.end_position))
                else:
                    self.end_grab()

    def _camera(self):
        pts = np.array([self.d.xpos[i] for n, i in self.body.items() if self._movable(i)] or [self.d.xpos[i] for i in self.body.values()])
        c = np.median(pts, 0)
        r = max(1.2, float(np.percentile(np.linalg.norm(pts - c, axis=1), 80)) * 1.5)
        self.server.initial_camera.position = tuple(c + r * np.array([0.55, -0.55, 1.15]))      # steep: looks into a room over its walls
        self.server.initial_camera.look_at = tuple(c)

    def _free(self, i):
        """is body i a free object (not fixed, not on a joint)"""
        return bool(self.m.body_jntnum[i]) and self.m.jnt_type[self.m.body_jntadr[i]] == mujoco.mjtJoint.mjJNT_FREE

    # ------------------------------------------------------------------ interaction (also usable from a script)
    def start_grab(self, full, world_point):
        with self.lock:
            i = self.body[full]
            local = self.d.xmat[i].reshape(3, 3).T @ (world_point - self.d.xpos[i])
            self.grab = dict(body=i, local=local, target=world_point.copy())
            j = self.m.body_jntadr[i]
            if self.m.body_jntnum[i]:
                for k in range(j, j + self.m.body_jntnum[i]):
                    self.drive.pop(k, None)                       # the mouse wins over a slider
        self.select(full)
        self.run.value = True

    def move_grab(self, target):
        with self.lock:
            if self.grab:
                self.grab["target"] = target

    def end_grab(self):
        with self.lock:
            self.grab = None

    def _forces(self):
        m, d = self.m, self.d
        d.qfrc_applied[:] = 0
        if self.grab:
            i = self.grab["body"]
            R = d.xmat[i].reshape(3, 3)
            p = d.xpos[i] + R @ self.grab["local"]
            vel = np.zeros(6); mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, i, vel, 0)
            w, v = vel[:3], vel[3:] + np.cross(vel[:3], p - d.xpos[i])
            acc = GRAB_K * (self.grab["target"] - p) - GRAB_D * v
            n = np.linalg.norm(acc)
            if n > MAX_ACC:
                acc *= MAX_ACC / n
            mass = float(m.body_subtreemass[i])
            force = mass * (acc - m.opt.gravity)
            torque = -4.0 * float(np.mean(m.body_inertia[i])) * w * 4
            mujoco.mj_applyFT(m, d, force, torque, p, i, d.qfrc_applied)
        for j, target in self.drive.items():
            q, v = m.jnt_qposadr[j], m.jnt_dofadr[j]
            inertia = max(float(m.dof_M0[v]), 1e-3)
            d.qfrc_applied[v] += inertia * (JOINT_K * (target - d.qpos[q]) - JOINT_D * d.qvel[v]) + d.qfrc_bias[v] - d.qfrc_passive[v]      # the slider overrides gravity and the spring of the joint

    def advance(self, now=None):
        """step until the simulated time has caught up with the wall clock, for at most one frame of computing"""
        now = time.perf_counter() if now is None else now
        with self.lock:
            sim = self.d.time
            if self._clock is None or sim < self._clock[1]:                   # start, pause or reset: the clocks begin together
                self._clock = (now, sim)
            wall0, sim0 = self._clock
            target = sim0 + (now - wall0)
            if target - sim > MAX_LAG:                                        # too far behind: that time is lost, not caught up
                target = sim + MAX_LAG; self._clock = (now - (target - sim0), sim0)
        t = time.perf_counter()
        while self.d.time + 0.5 * self.m.opt.timestep < target and time.perf_counter() - t < FRAME:
            self.step()

    def step(self, n=1):
        with self.lock:
            for _ in range(n):
                self._forces()
                mujoco.mj_step(self.m, self.d)

    def reset(self):
        with self.lock:
            mujoco.mj_resetData(self.m, self.d); mujoco.mj_forward(self.m, self.d)
            self.grab = None; self.drive.clear()
        self.sync()

    def push(self, full, speed=0.4):
        with self.lock:
            i = self.body[full]
            if self._free(i):
                a = np.random.uniform(0, 2 * np.pi); adr = self.m.jnt_dofadr[self.m.body_jntadr[i]]
                self.d.qvel[adr:adr + 3] = speed * np.array([np.cos(a), np.sin(a), 0])

    def lift(self, full, height=0.2):
        """put a free object higher and let it fall"""
        with self.lock:
            i = self.body[full]
            if self._free(i):
                q = self.m.jnt_qposadr[self.m.body_jntadr[i]]; v = self.m.jnt_dofadr[self.m.body_jntadr[i]]
                self.d.qpos[q + 2] += height; self.d.qvel[v:v + 6] = 0
                mujoco.mj_forward(self.m, self.d)

    # ------------------------------------------------------------------ checks
    def contacts(self):
        """-> list of dict(a, b, depth_mm, force_N, point) of the present state"""
        out = []
        f = np.zeros(6)
        for k in range(self.d.ncon):
            c = self.d.contact[k]
            a = self.name_of.get(int(self.m.geom_bodyid[c.geom1]), "world"); b = self.name_of.get(int(self.m.geom_bodyid[c.geom2]), "world")
            mujoco.mj_contactForce(self.m, self.d, k, f)
            out.append(dict(a=a, b=b, depth_mm=-1000 * float(c.dist), force_N=float(abs(f[0])), point=c.pos.copy()))
        return out

    def live_checks(self):
        with self.lock:
            cs = self.contacts()
            pos = self.d.xpos.copy()
        deep = {}
        for c in cs:
            key = tuple(sorted((c["a"], c["b"])))
            if c["depth_mm"] > self.lim.penetration_mm:
                deep[key] = max(deep.get(key, 0), c["depth_mm"])
        touching = {c["a"] for c in cs} | {c["b"] for c in cs}
        free = [n for n, i in self.body.items() if self._free(i)]
        floating = [n for n in free if n not in touching]
        fallen = [n for n in free if self.start.xpos[self.body[n]][2] - pos[self.body[n]][2] > self.lim.fallen_cm / 100]
        return dict(deep=deep, floating=floating, fallen=fallen, contacts=cs)

    def container_state(self, model):
        """-> (inside now, pushed out): of the objects within the cavity now, those that started in it and are higher now count as pushed out"""
        c = self.containers.get(model)
        if not c:
            return None
        cav = c["cavity"]; box = checks.body_id(self.m, self.info, model)
        inside, out = [], []
        with self.lock:
            for name in checks.content_candidates(self.scene, self.info, model, cav):
                i = checks.body_id(self.m, self.info, name)
                if checks.is_inside(self.d, i, box, cav):
                    started = checks.is_inside(self.start, i, box, cav)
                    (out if started and checks.pushed_up(self.d, self.start, i, box) else inside).append(name)
        return inside, out

    def shape_fit(self, full):
        """how far the DRAWN surface is from the collision surface (95th percentile and maximum over 1500 points), mm; cached"""
        with self.geom_lock:
            return self._shape_fit(full)

    def _shape_fit(self, full):
        if full not in self._fit:
            model, link = full.split("/", 1)
            rec = self.info["bodies"][model]
            vis = [x for l, x in rec["visual_meshes"] if l == link]
            col = [x for l, x in rec["collision_meshes"] if l == link]
            if not vis or not col:
                self._fit[full] = None
            else:
                pts, _ = trimesh.sample.sample_surface(trimesh.util.concatenate(vis), 1500, seed=0)
                dist = np.full(len(pts), np.inf)
                for piece in col:                                        # distance to the nearest piece
                    near = np.all((pts > piece.bounds[0] - 0.05) & (pts < piece.bounds[1] + 0.05), axis=1) | ~np.isfinite(dist)
                    if near.any():
                        _, dd, _ = trimesh.proximity.closest_point(piece, pts[near])
                        dist[near] = np.minimum(dist[near], dd)
                self._fit[full] = (1000 * float(np.percentile(dist, 95)), 1000 * float(dist.max()))
        return self._fit[full]

    def card(self, full):
        """markdown card of one body"""
        model, link = full.split("/", 1)
        mdl, rec, i = self.by[model], self.info["bodies"][model], self.body[full]
        l = next(x for x in mdl.links if x.name == link)
        m = self.m
        with self.lock:
            pos = self.d.xpos[i].copy(); vel = np.zeros(6); mujoco.mj_objectVelocity(m, self.d, mujoco.mjtObj.mjOBJ_BODY, i, vel, 0)
        kind = "fixed to the world" if not self._movable(i) else "free" if self._free(i) else "moves on a joint" if m.body_jntnum[i] else "carried by its parent"
        mus = sorted({round(float(m.geom_friction[g][0]), 3) for g in range(m.ngeom) if m.geom_bodyid[g] == i and m.geom_group[g] == 3})
        meshes = [x for k, x in rec["collision_meshes"] if k == link]
        L = [f"### {model}", f"`{link}` · **{kind}**", "", "| property | value |", "|---|---|"]
        if l.inertial is None:
            L.append("| mass | **missing in the file** |")
        else:
            L.append(f"| mass (file) | {l.inertial.mass:.4g} kg |")
            if l.inertial.inertia:
                ix, iy, iz = l.inertial.inertia[:3]
                L.append(f"| inertia xx yy zz | {ix:.3g} / {iy:.3g} / {iz:.3g} kg m² |")
        L.append(f"| mass in the simulation | {float(m.body_mass[i]):.4g} kg |")
        com = m.body_ipos[i]
        L.append(f"| centre of mass (own frame) | {com[0]:.3f}, {com[1]:.3f}, {com[2]:.3f} m |")
        L.append(f"| friction | {', '.join(map(str, mus)) or '-'} |")
        L.append(f"| collision pieces | {len(meshes) + sum(g.kind != 'mesh' for g in l.collisions)} ({rec['collision_source']}{', ' + str(rec['skipped_pieces']) + ' flat skipped' if rec['skipped_pieces'] else ''}) |")
        mc = self.masses.get(model)
        if mc and "density_of_collision_shape" in mc:
            L.append(f"| mass / collision volume (whole object) | {mc['density_of_collision_shape']} kg/m³ — {'plausible' if mc['verdict'] == 'from the file' else '**' + mc['verdict'] + '**'} |")
        if meshes:
            lo = np.min([x.bounds[0] for x in meshes], 0); hi = np.max([x.bounds[1] for x in meshes], 0)
            L.append("| size (collision, own axes) | " + " × ".join(f"{100 * v:.1f}" for v in hi - lo) + " cm |")
        c = self.containers.get(model)
        if c:
            inside, out = self.container_state(model)
            L.append(f"| container | **yes**: {c['verdict']} |")
            L.append(f"| cavity depth drawn / collision | {c['cavity_depth_visual_cm']} / {c['cavity_depth_collision_cm']} cm |")
            L.append(f"| inside now | {', '.join(inside) or 'nothing'} |")
            if out:
                L.append(f"| pushed out since the start | {', '.join(out)} |")
        else:
            L.append("| container | no open cavity seen from above |")
        fit = self.shape_fit(full)
        if fit:
            L.append(f"| drawn surface to collision surface | 95 %: {fit[0]:.1f} mm, max {fit[1]:.1f} mm |")
        L.append(f"| position | {pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f} m |")
        L.append(f"| speed | {100 * np.linalg.norm(vel[3:]):.1f} cm/s |")
        if model in self.shifts:
            L.append(f"| moved by the start repair | {self.shifts[model]} cm |")
        near = {}
        for c_ in self.live_checks()["contacts"]:
            if full in (c_["a"], c_["b"]):
                o = c_["b"] if c_["a"] == full else c_["a"]
                e = near.setdefault(o, [0.0, 0.0]); e[0] = max(e[0], c_["depth_mm"]); e[1] += c_["force_N"]
        L += ["", "**Touching now**" if near else "**Touching nothing now**"]
        L += [f"- {o.split('/')[0]}: depth {e[0]:.2f} mm, force {e[1]:.2f} N" for o, e in sorted(near.items(), key=lambda kv: -kv[1][1])[:8]]
        return "\n".join(L)

    # ------------------------------------------------------------------ panel
    def _gui(self):
        g = self.server.gui
        g.configure_theme(control_width="large")
        g.add_markdown("**Drag** an object to move it, let go to drop it. **Click** it for its card. Drag the empty space to turn the camera.")
        self.run = g.add_checkbox("physics running", True)
        reset = g.add_button("reset the scene")
        reset.on_click(lambda _: self.reset())
        self.clockbox = g.add_markdown("simulation speed: -")
        self.show = g.add_dropdown("collision shapes", ("hidden", "selected object", "all"), initial_value="hidden")
        self.show.on_update(lambda _: self._visibility())
        self.points = g.add_checkbox("show contact points (red = too deep)", False)
        with g.add_folder("Selected object"):
            self.pick = g.add_dropdown("object", ("-", *sorted(self.body)), initial_value="-")
            self.pick.on_update(lambda ev: self.select(self.pick.value) if ev.client is not None and self.pick.value != "-" else None)
            push = g.add_button("push it")
            push.on_click(lambda _: self.selected and self.push(self.selected))
            up = g.add_button("lift 20 cm and drop")
            up.on_click(lambda _: self.selected and self.lift(self.selected))
            hide = g.add_button("hide it (e.g. a wall in the way)")
            hide.on_click(lambda _: self.selected and self.hide(self.selected.split("/")[0]))
            unhide = g.add_button("show everything")
            unhide.on_click(lambda _: self.hide(None))
            self.cardbox = g.add_markdown("nothing selected")
        self.sliders = {}
        joints = [j for j in range(self.m.njnt) if self.m.jnt_type[j] in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE)]
        if joints:
            with g.add_folder(f"Joints ({len(joints)})"):
                for j in joints:
                    hinge = self.m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE
                    lo, hi = (self.m.jnt_range[j] if self.m.jnt_limited[j] else ((-np.pi, np.pi) if hinge else (-0.5, 0.5)))
                    k = 180 / np.pi if hinge else 100
                    s = g.add_slider(f"{self.m.joint(j).name} ({'deg' if hinge else 'cm'})", float(np.floor(lo * k)), float(np.ceil(hi * k)), 0.5, float(np.clip(self.d.qpos[self.m.jnt_qposadr[j]] * k, np.floor(lo * k), np.ceil(hi * k))))

                    def moved(ev, j=j, k=k):
                        if ev.client is not None:
                            with self.lock:
                                self.drive[j] = ev.target.value / k
                            self.run.value = True

                    s.on_update(moved)
                    self.sliders[j] = (s, k)
                free = g.add_button("let go of the joints")
                free.on_click(lambda _: self.drive.clear())
        with g.add_folder("Geometry checks (live)"):
            self.checkbox = g.add_markdown("...")
        with g.add_folder("At the start", expand_by_default=False):
            lines = [f"{len(self.start_overlaps)} overlaps deeper than {self.lim.penetration_mm} mm in the file, {len(self.left)} left after the repair."]
            lines += [f"- {p['a']} / {p['b']}: {p['depth_mm']} mm" for p in self.start_overlaps[:20]]
            odd = {n: r for n, r in self.masses.items() if r["verdict"] != "from the file"}
            lines += ["", f"**Doubtful masses** ({len(odd)})"] + [f"- {n}: {r['mass_kg']} kg, {r['verdict']}" for n, r in odd.items()]
            lines += ["", "**Containers**"] + [f"- {n}: {c['verdict']}" for n, c in self.containers.items()]
            lines += ["", f"**Notes of the loader** ({len(self.info['notes'])})"] + [f"- {x}" for x in self.info["notes"][:20]]
            g.add_markdown("\n".join(lines))
        self._cloud = None

    def select(self, full):
        self.selected = full
        if self.pick.value != full:
            self.pick.value = full
        self._visibility()
        self.cardbox.content = self.card(full)

    def hide(self, model):
        """drawing only: the object stays in the physics"""
        if model is None:
            self.hidden.clear()
        else:
            self.hidden.add(model)
        for full, fr in self.frames.items():
            fr.visible = full.split("/")[0] not in self.hidden

    def _visibility(self):
        for full, hs in self.collision.items():
            on = self.show.value == "all" or (self.show.value == "selected object" and full == self.selected)
            for h in hs:
                h.visible = on
        for full, hs in self.visual.items():                 # the drawn mesh is hidden where the collision shapes are shown
            on = not (self.collision.get(full) and (self.show.value == "all" or (self.show.value == "selected object" and full == self.selected)))
            for h in hs:
                h.visible = on

    def sync(self):
        with self.lock:
            pos, quat = self.d.xpos.copy(), self.d.xquat.copy()
        with self.server.atomic():
            for full, f in self.frames.items():
                i = self.body[full]
                if np.abs(pos[i] - f.position).max() > 1e-5 or np.abs(quat[i] - f.wxyz).max() > 1e-5:
                    f.position = pos[i]; f.wxyz = quat[i]

    def _panel(self):
        if not self.run.value:
            self.clockbox.content = f"simulation time {self.d.time:.1f} s · paused"
        elif self.speed is not None:
            slow = "" if self.speed > 0.95 else " — **slower than real time**: this computer cannot compute this scene fast enough"
            self.clockbox.content = f"simulation time {self.d.time:.1f} s · speed **{100 * self.speed:.0f} %** of real time{slow}"
        r = self.live_checks()
        short = lambda n: n.split("/")[0]
        L = [f"**Overlaps deeper than {self.lim.penetration_mm} mm:** {len(r['deep'])}"]
        L += [f"- {short(a)} / {short(b)}: {v:.1f} mm" for (a, b), v in sorted(r["deep"].items(), key=lambda kv: -kv[1])[:8]]
        L += ["", f"**Free objects touching nothing:** {', '.join(map(short, r['floating'])) or 'none'}",
              "", f"**Fallen more than {self.lim.fallen_cm:g} cm:** {', '.join(map(short, r['fallen'])) or 'none'}"]
        self.checkbox.content = "\n".join(L)
        if self.points.value and r["contacts"]:
            P = np.array([c["point"] for c in r["contacts"]])
            col = np.array([(255, 30, 30) if c["depth_mm"] > self.lim.penetration_mm else (40, 200, 60) for c in r["contacts"]], np.uint8)
            self._cloud = self.server.scene.add_point_cloud("/contacts", P, col, point_size=0.006)
        elif self._cloud is not None:
            self._cloud.remove(); self._cloud = None
        for j, (s, k) in self.sliders.items():               # a slider that is not driving shows where the joint is
            if j not in self.drive:
                v = float(np.clip(round(float(self.d.qpos[self.m.jnt_qposadr[j]]) * k * 2) / 2, s.min, s.max))
                if v != s.value:
                    s.value = v
        if self.selected:
            self.cardbox.content = self.card(self.selected)

    def loop(self, seconds=None):
        t_end = None if seconds is None else time.time() + seconds; last = 0.0
        mark = (time.perf_counter(), self.d.time)
        while t_end is None or time.time() < t_end:
            t = time.perf_counter()
            if self.run.value:
                self.advance(t)
            else:
                self._clock = None
            self.sync()
            if t - mark[0] >= 1.0 or self.d.time < mark[1]:
                if self.d.time >= mark[1] and t > mark[0]:
                    self.speed = (self.d.time - mark[1]) / (t - mark[0])
                mark = (t, self.d.time)
            if t - last > 0.5:
                self._panel(); last = t
            time.sleep(max(0.0, FRAME - (time.perf_counter() - t)))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="scenecheck-view", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scene", type=Path)
    ap.add_argument("--weld", default=None, metavar="REGEX", help="models whose name matches are fixed to the world")
    ap.add_argument("--package", action="append", default=[], metavar="NAME=DIR")
    ap.add_argument("--no-fix", action="store_true", help="do not repair overlaps of the start poses")
    ap.add_argument("--port", type=int, default=8095)
    a = ap.parse_args(argv)
    scene = load(a.scene, dict(p.split("=", 1) for p in a.package))
    if a.weld:
        for m in scene.models:
            if re.search(a.weld, m.name):
                m.fixed = True
    print("preparing the scene (overlap test, containers) ...")
    v = Viewer(scene, Options(), checks.Limits(), repair=not a.no_fix, port=a.port)
    print(f"open http://localhost:{a.port}   (Ctrl+C to stop)")
    try:
        v.loop()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
