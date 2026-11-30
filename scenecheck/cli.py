"""scenecheck SCENE [options]    SCENE = a Drake directives file (*.dmd.yaml), one SDF file, or a mesh manifest (*.yaml)."""
import argparse, json, time
from dataclasses import asdict
from pathlib import Path
import mujoco

from . import checks
from .build import Options, build
from .load_drake import load_drake
from .load_manifest import load_manifest
from .load_sdf import load_sdf
from .scene import Scene, transform


def load(path, packages):
    path = Path(path)
    if path.suffix == ".sdf":
        notes = []
        m = load_sdf(path, packages=packages, notes=notes); m.pose = transform((0, 0, 0.01))
        return Scene([m], notes)
    if path.name.endswith(".dmd.yaml") or "directives:" in path.read_text()[:2000]:
        return load_drake(path, packages)
    return load_manifest(path)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="scenecheck", description=__doc__)
    ap.add_argument("scene", type=Path)
    ap.add_argument("--out", type=Path, default=Path("out"))
    ap.add_argument("--package", action="append", default=[], metavar="NAME=DIR", help="a package:// root (found automatically from package.xml)")
    ap.add_argument("--weld", default=None, metavar="REGEX", help="models whose name matches are welded to the world (e.g. furniture)")
    ap.add_argument("--no-fix", action="store_true", help="do not repair overlaps of the start poses before settling")
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--timestep", type=float, default=0.002)
    ap.add_argument("--solref", type=float, default=0.004)
    ap.add_argument("--friction", type=float, default=0.5, help="for geometries without their own friction")
    ap.add_argument("--penetration-mm", type=float, default=2.0)
    ap.add_argument("--decompose", choices=["auto", "all", "none"], default="auto", help="for meshes without collision geometry")
    ap.add_argument("--no-render", action="store_true")
    a = ap.parse_args(argv)
    t0 = time.time()
    packages = dict(p.split("=", 1) for p in a.package)
    scene = load(a.scene, packages)
    if a.weld:
        import re
        for m in scene.models:
            if re.search(a.weld, m.name):
                m.fixed = True
    opt = Options(timestep=a.timestep, solref=a.solref, friction=a.friction, decompose=a.decompose)
    lim = checks.Limits(seconds=a.seconds, penetration_mm=a.penetration_mm)
    a.out.mkdir(parents=True, exist_ok=True)
    print(f"{len(scene.models)} models ({sum(not m.fixed for m in scene.models)} free)")
    start_overlaps, shifts, left = checks.start_check(scene, opt, lim, repair_it=not a.no_fix)
    print(f"overlaps at the start deeper than {lim.penetration_mm} mm: {len(start_overlaps)}")
    if not a.no_fix:
        print(f"repair: moved {len(shifts)} objects, {len(left)} overlaps remain")
    model, info = build(scene, opt)
    res, d_end, blown = checks.settle(model, info, lim)
    print(f"settled {lim.seconds} s: {sum(bool(r['flags']) for r in res.values())} of {len(res)} free objects flagged")
    kicked, d_kick, _ = checks.settle(model, info, lim, kick=lim.kick_m_s, seed=1)
    cont = checks.containers(scene, info)
    cont_kick = {n: dict(c) for n, c in cont.items()}
    checks.contents(scene, info, cont, model, d_end); checks.contents(scene, info, cont_kick, model, d_kick)
    for n, c in cont.items():
        c["contents_left_after_kick"] = cont_kick[n]["contents_left"]; c.pop("cavity")
    mass = checks.masses(scene, info, lim)
    joints = {n: r["joints"] for n, r in info["bodies"].items() if r["joints"]}
    report = dict(scene=str(a.scene), mujoco=mujoco.__version__, options=asdict(opt), limits=asdict(lim), notes=info["notes"],
                  collision={n: dict(source=r["collision_source"], pieces=len(r["collision_meshes"]), skipped_flat_pieces=r["skipped_pieces"], fixed=r["fixed"]) for n, r in info["bodies"].items()},
                  overlaps_start=start_overlaps, repair_shifts_cm=shifts, overlaps_after_repair=left, settle=res, settle_with_kick=kicked, solver_unstable=blown, containers=cont, masses=mass, joints=joints,
                  final_poses={n: dict(position=d_end.xpos[model.body(r["bodies"][0]).id].round(5).tolist(), quat_wxyz=d_end.xquat[model.body(r["bodies"][0]).id].round(6).tolist()) for n, r in info["bodies"].items()})
    (a.out / "report.json").write_text(json.dumps(report, indent=1))
    (a.out / "report.md").write_text(markdown(report))
    mujoco.mj_saveModel(model, str(a.out / "scene.mjb"))
    if not a.no_render:
        try:
            from .render import render
            q0 = mujoco.MjData(model).qpos.copy()
            render(model, [q0, d_end.qpos.copy()], ["start", f"after {lim.seconds:g} s"], a.out / "views.png")
        except Exception as e:
            print(f"no pictures: {e}")
    print(f"report: {a.out / 'report.md'}  ({time.time() - t0:.0f} s)")


def markdown(r):
    L = [f"# Physics check: `{r['scene']}`", "", f"MuJoCo {r['mujoco']}, time step {r['options']['timestep']} s, contact time constant {r['options']['solref']} s. All limits are choices (see `limits` in report.json).", ""]
    L += ["## Overlaps at the start", "", f"{len(r['overlaps_start'])} pairs deeper than {r['limits']['penetration_mm']} mm; after the repair: {len(r['overlaps_after_repair'])}.", "", "| a | b | depth mm | both welded |", "|---|---|---|---|"]
    L += [f"| {p['a']} | {p['b']} | {p['depth_mm']} | {'yes' if p['both_welded'] else ''} |" for p in r["overlaps_start"][:40]]
    if r["repair_shifts_cm"]:
        L += ["", "Repair moved (cm, xyz): " + "; ".join(f"{n} {v}" for n, v in r["repair_shifts_cm"].items())]
    L += ["", "## Stability", ""]
    if r["solver_unstable"]:
        L += ["**The solver became unstable: the numbers below are not meaningful.**", ""]
    L += ["| object | flags | moved cm | tilt deg | drop cm | after a push: flags |", "|---|---|---|---|---|---|"]
    for n, s in sorted(r["settle"].items(), key=lambda kv: (not kv[1]["flags"], kv[0])):
        L.append(f"| {n} | {', '.join(s['flags']) or 'ok'} | {s['moved_cm']} | {s['tilt_deg']} | {s['drop_cm']} | {', '.join(r['settle_with_kick'][n]['flags']) or 'ok'} |")
    L += ["", "## Containers", "", "| object | collision shape | cavity drawn / collision cm | held at start | left after settling | left after a push |", "|---|---|---|---|---|---|"]
    for n, c in r["containers"].items():
        L.append(f"| {n} | {c['verdict']} | {c['cavity_depth_visual_cm']} / {c['cavity_depth_collision_cm']} | {', '.join(c['contents_start']) or '-'} | {', '.join(c['contents_left']) or '-'} | {', '.join(c['contents_left_after_kick']) or '-'} |")
    L += ["", "## Masses of the free objects", "", "| object | mass kg | density of the collision shape kg/m3 | verdict |", "|---|---|---|---|"]
    for n, m in r["masses"].items():
        L.append(f"| {n} | {m['mass_kg']} | {m.get('density_of_collision_shape', '-')} | {m['verdict']} |")
    if r["joints"]:
        L += ["", "## Joints", ""] + [f"- {n}: {', '.join(j)}" for n, j in r["joints"].items()] + ["", "Joints are loaded but NOT tested yet."]
    if r["notes"]:
        L += ["", "## Notes of the loader", ""] + [f"- {n}" for n in r["notes"]]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
