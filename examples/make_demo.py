"""Writes examples/demo_scene/: a scene with KNOWN faults, to see that every check reports what it should.
  - a bowl whose collision shape is one convex hull (solid) with a ball inside it  -> SOLID in collision, overlap
  - a block that starts 25 cm above the table                                     -> fell
  - two blocks that overlap by 5 mm                                               -> overlap, repaired
  - a cabinet with a drawer and a door                                            -> joints to pull in the viewer
and manifest.yaml: the same bowl as a plain mesh (like a SAM 3D output), decomposed automatically."""
from pathlib import Path
import numpy as np
import trimesh

D = Path(__file__).resolve().parent / "demo_scene"
D.mkdir(exist_ok=True)

# a bowl as a surface of revolution (open at the top)
profile = np.array([[0.0, 0.0], [0.06, 0.0], [0.10, 0.07], [0.092, 0.07], [0.055, 0.008], [0.0, 0.008]])
bowl = trimesh.creation.revolve(profile, sections=48)
bowl.export(D / "bowl.obj")


def sdf(name, body):
    (D / f"{name}.sdf").write_text(f'<?xml version="1.0"?>\n<sdf version="1.7">\n <model name="{name}">\n\n{body}\n </model>\n</sdf>\n')


def link(name, geometry, mass=None, pose="0 0 0 0 0 0", visual=None, mu=0.6):
    inertial = f"<inertial><mass>{mass}</mass><inertia><ixx>{mass * 1e-3}</ixx><iyy>{mass * 1e-3}</iyy><izz>{mass * 1e-3}</izz></inertia></inertial>" if mass else ""
    return (f'  <link name="{name}"><pose>{pose}</pose>{inertial}\n   <visual name="v"><geometry>{visual or geometry}</geometry></visual>\n'
            f'   <collision name="c"><surface><friction><ode><mu>{mu}</mu></ode></friction></surface><geometry>{geometry}</geometry></collision>\n  </link>')


box = lambda x, y, z: f"<box><size>{x} {y} {z}</size></box>"
mesh = lambda f: f"<mesh><uri>{f}</uri></mesh>"
sdf("table", link("base_link", box(1.2, 0.8, 0.05)))
sdf("bowl", link("base_link", mesh("bowl.obj"), 0.5))                      # ONE collision mesh: MuJoCo takes its convex hull -> a solid bowl
sdf("ball", link("base_link", "<sphere><radius>0.025</radius></sphere>", 0.05))
sdf("cup", link("base_link", box(0.07, 0.07, 0.09), 2.0))
sdf("block", link("base_link", box(0.06, 0.06, 0.06), 0.2))
def panels(name, parts, mass, pose="0 0 0 0 0 0"):
    """a link made of several boxes: parts = [(sx, sy, sz, x, y, z)]"""
    geo = "".join(f'<{tag} name="{tag}{i}"><pose>{x} {y} {z} 0 0 0</pose><geometry>{box(sx, sy, sz)}</geometry></{tag}>' for i, (sx, sy, sz, x, y, z) in enumerate(parts) for tag in ("visual", "collision"))
    return f'  <link name="{name}"><pose>{pose}</pose><inertial><mass>{mass}</mass><inertia><ixx>{mass * 0.02}</ixx><iyy>{mass * 0.02}</iyy><izz>{mass * 0.02}</izz></inertia></inertial>{geo}</link>'


shell = [(0.4, 0.3, 0.02, 0, 0, -0.24), (0.4, 0.3, 0.02, 0, 0, 0.24), (0.4, 0.3, 0.02, 0, 0, 0.0), (0.02, 0.3, 0.46, -0.19, 0, 0), (0.02, 0.3, 0.46, 0.19, 0, 0), (0.36, 0.02, 0.46, 0, 0.14, 0)]
drawer = [(0.34, 0.26, 0.012, 0, 0, -0.07), (0.012, 0.26, 0.12, -0.164, 0, -0.004), (0.012, 0.26, 0.12, 0.164, 0, -0.004), (0.34, 0.012, 0.12, 0, 0.124, -0.004), (0.34, 0.012, 0.14, 0, -0.136, 0.006), (0.08, 0.02, 0.015, 0, -0.152, 0.02)]
sdf("cabinet", panels("body", shell, 8.0)
    + "\n" + panels("drawer", drawer, 0.9, pose="0 -0.015 0.13 0 0 0")
    + "\n" + panels("door", [(0.38, 0.016, 0.21, 0, 0, 0), (0.02, 0.025, 0.08, 0.15, -0.018, 0)], 0.6, pose="0 -0.16 -0.12 0 0 0")
    + '\n  <joint name="drawer_slide" type="prismatic"><parent>body</parent><child>drawer</child><axis><xyz>0 -1 0</xyz><limit><lower>0</lower><upper>0.22</upper></limit><dynamics><damping>2.0</damping></dynamics></axis></joint>'
    + '\n  <joint name="door_hinge" type="revolute"><parent>body</parent><child>door</child><pose>-0.19 0 0 0 0 0</pose><axis><xyz>0 0 1</xyz><limit><lower>-1.6</lower><upper>0</upper></limit><dynamics><damping>0.3</damping></dynamics></axis></joint>')

top = 0.75
models = [("table", "table", (0, 0, top - 0.025), True), ("bowl_0", "bowl", (-0.25, 0, top), False), ("ball_0", "ball", (-0.25, 0, top + 0.04), False),
          ("cup_0", "cup", (0.1, 0.2, top + 0.045), False), ("block_floating", "block", (0.3, -0.2, top + 0.28), False),
          ("block_a", "block", (0.2, 0.0, top + 0.03), False), ("block_b", "block", (0.255, 0.0, top + 0.03), False), ("cabinet_0", "cabinet", (-0.48, 0.32, top + 0.25), True)]
lines = ["directives:"]
for name, f, p, weld in models:
    root = "body" if f == "cabinet" else "base_link"
    if weld:
        lines += [f"- add_model: {{name: {name}, file: 'package://demo/{f}.sdf'}}", f"- add_weld: {{parent: world, child: '{name}::{root}', X_PC: {{translation: {list(p)}}}}}"]
    else:
        lines += ["- add_model:", f"    name: {name}", f"    file: package://demo/{f}.sdf", "    default_free_body_pose:", f"      {root}: {{base_frame: world, translation: {list(p)}}}"]
(D / "scene.dmd.yaml").write_text("\n".join(lines) + "\n")
(D / "package.xml").write_text('<?xml version="1.0"?>\n<package format="2"><name>demo</name><version>0.1</version></package>\n')
(D / "manifest.yaml").write_text(f"""objects:
  - name: table
    box: [1.2, 0.8, 0.05]
    position: [0, 0, {top - 0.025}]
    fixed: true
  - name: bowl
    mesh: bowl.obj
    position: [0, 0, {top}]
    mass: 0.5
  - name: lump            # no mass given: assumed from the volume and reported
    mesh: bowl.obj
    scale: 0.3
    position: [0, 0, {top + 0.012}]
""")
print("written", D)
