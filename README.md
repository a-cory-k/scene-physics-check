# scene-physics-check

Physics sanity checks in MuJoCo for generated scenes **before** they are ported to Isaac Lab.

Two tools read the same input:

| tool | what it is | use it to |
|---|---|---|
| `scenecheck` | command line, no window | run all checks and write a report |
| `scenecheck-view` | viewer in the web browser, physics runs live | look at the scene, pick things up, pull drawers, inspect objects |

The viewer on the demo scene (72 s, real time; the yellow circle is the mouse, red while the button is held):

[![Viewer demo: picking objects up, pulling a drawer, opening a door, inspecting collision shapes](docs/viewer_demo.gif)](docs/viewer_demo.mp4)

Click the animation for the [full-quality video](docs/viewer_demo.mp4).

Neither tool changes your scene files.

## Install

Needs [uv](https://docs.astral.sh/uv/) and Python >= 3.12. All package versions are pinned in `pyproject.toml` / `uv.lock`.
Tested on macOS (Apple Silicon) only.

```bash
cd scene-physics-check
uv sync
```

## Quick start

```bash
uv run python examples/make_demo.py                          # writes a demo scene with known faults
uv run scenecheck examples/demo_scene/scene.dmd.yaml --out out/demo
uv run scenecheck-view examples/demo_scene/scene.dmd.yaml    # then open http://localhost:8095
```

The demo scene has a bowl that is hollow when drawn but solid in collision (with a ball inside), a block floating 25 cm above the table,
two blocks overlapping by 5 mm, and a cabinet with a drawer and a door.

## Inputs

One path: a Drake directives file, a single SDF file, or a mesh manifest. Units are metres and kilograms, Z is up.

### 1. Scene from SceneSmith (Drake model directives)

```
scene_000/
  package.xml                          names the package:// root
  combined_house/
    house.dmd.yaml                     furniture is free
    house_furniture_welded.dmd.yaml    furniture is welded to the world
  ...                                  one SDF per object, its GLTF (drawn) and OBJ (collision) files
```

```bash
uv run scenecheck PATH/scene_000/combined_house/house_furniture_welded.dmd.yaml --out out/scene_000
uv run scenecheck PATH/scene_000/combined_house/house.dmd.yaml --weld "(table|chair|rug|cabinet|room_geometry)"
```

| directive | support |
|---|---|
| `add_model` | SDF file, name, `default_free_body_pose` |
| `add_weld` | with `X_PC` (`translation`, `!Rpy`, `!AngleAxis`) |
| `add_frame`, `add_directives` | yes |
| anything else | ignored and listed in the notes of the report |

`package://` paths are found from `package.xml` files in the folder of the directives file and up to four folders above, or given with `--package NAME=DIR`.

### 2. One SDF file

```bash
uv run scenecheck PATH/object.sdf --out out/object
```

What is read from an SDF:

| element | used as |
|---|---|
| `link` pose (also `relative_to`) | position of the part |
| `inertial`: mass, inertia, pose | **taken as given**; physically impossible inertia is replaced and reported |
| `collision`: mesh (OBJ, GLTF), box, sphere, cylinder | collision shape; each mesh is used as its **convex hull**; flat pieces without volume are skipped and counted |
| `surface/friction/ode/mu` (or Drake `mu_dynamic`) | friction; 0.5 if absent |
| `visual`: mesh, box | drawing and the container test, no collisions |
| `joint`: revolute, continuous, prismatic, ball, fixed; limits, damping, friction, spring | moving parts |
| `static` | the model is fixed to the world |
| Drake collision filter groups | the listed parts do not collide with each other |

A model without any collision geometry is only drawn.

### 3. Plain meshes (SAM 3D, or any GLB / OBJ): a manifest

```yaml
objects:
  - name: table
    box: [1.2, 0.8, 0.05]        # a box instead of a mesh
    position: [0, 0, 0.725]
    fixed: true
  - name: bowl
    mesh: bowl.glb               # relative to this file
    position: [0.0, 0.0, 0.75]   # of the mesh origin
    rpy_deg: [0, 0, 0]           # optional
    scale: 1.0                   # optional
    up: y                        # optional; default: y for GLB/GLTF, z otherwise
    mass: 0.5                    # optional; without it a density of 300 kg/m3 is ASSUMED and reported
    friction: 0.5                # optional
```

The collision shape is made from the mesh: one convex hull, or convex parts by CoACD for an object with a cavity open at the top
(cached in `.cache/`; `--decompose all|none` overrides).

If no model of a scene is fixed, a floor plane at z = 0 is added.

## `scenecheck`: command line

```bash
uv run scenecheck SCENE [options]
```

| option | default | meaning |
|---|---|---|
| `--out DIR` | `out` | where the results go |
| `--weld REGEX` | | models whose name matches are fixed to the world |
| `--package NAME=DIR` | | a `package://` root (repeatable) |
| `--no-fix` | | do not repair overlaps of the start poses |
| `--seconds S` | 5 | length of the settling run |
| `--timestep S` | 0.002 | simulation step |
| `--solref S` | 0.004 | contact time constant (smaller is harder) |
| `--friction MU` | 0.5 | for shapes without their own friction |
| `--penetration-mm MM` | 2 | deeper overlaps are reported |
| `--decompose auto\|all\|none` | auto | only for meshes without collision geometry |
| `--no-render` | | skip `views.png` (use it on a machine without OpenGL) |

Large scenes with moving furniture take several minutes. The exit code does not depend on the findings.

## Outputs

The terminal prints a short summary. `--out DIR` receives:

| file | content |
|---|---|
| `report.md` | tables: start overlaps, repair shifts, stability, containers, masses, joints, notes |
| `report.json` | the same and more, for scripts (below) |
| `views.png` | start and end state from three cameras |
| `scene.mjb` | the compiled MuJoCo model (load with `mujoco.MjModel.from_binary_path`, same MuJoCo version) |

| key of `report.json` | content |
|---|---|
| `scene`, `mujoco`, `options`, `limits` | what was run, with every setting and limit |
| `notes` | everything the loader ignored, replaced or assumed |
| `collision` | per model: source of the collision shape, number of pieces, skipped flat pieces, fixed or free |
| `overlaps_start` | pairs: `a`, `b`, `depth_mm`, `normal_a_to_b`, `both_welded` |
| `repair_shifts_cm` | model: shift [x, y, z] made by the repair |
| `overlaps_after_repair` | pairs that remain |
| `settle`, `settle_with_kick` | per free model: `moved_cm`, `peak_cm`, `drop_cm`, `tilt_deg`, `speed_cm_s`, `flags` |
| `solver_unstable` | true: the settling numbers are meaningless |
| `containers` | per container: `verdict`, cavity depth drawn / collision, contents at the start and what left |
| `masses` | per free model: `mass_kg`, density of the collision shape, `verdict` |
| `joints` | the moving joints of every model |
| `final_poses` | per model: position and quaternion (wxyz) of its first link after settling |

## What is checked

| check | how | default limit |
|---|---|---|
| overlaps at the start | all models made free, gravity off, deepest contact of every pair (welded pairs too) | > 2 mm |
| stability | 5 s of simulation: moved, tilted, toppled, fell, still moving, solver blow-up | 1 cm, 5°, 45°, drop 10 cm, 1 cm/s |
| robustness | the same again with a horizontal push of 0.15 m/s on every free object | |
| containers | rays from above on the drawn mesh and on the collision shapes: is the cavity there in the physics too? | hollow >= 60 % of the drawn depth, solid < 25 % |
| contents | objects that start inside a container: still inside, not pushed out? | |
| masses | taken from the files; flagged when mass / collision volume is implausible, or when there is no mass | < 30 or > 8000 kg/m3 |

All limits are choices, not measured values. Change them in `scenecheck/checks.py` (`Limits`) or on the command line.

## Collisions: what is repaired and what is only reported

1. All pairs of models whose collision shapes overlap by more than the limit are listed.
2. **Repair** (on by default, `--no-fix` switches it off): the lighter free model of a pair is moved along the contact normal, at most 3 cm in total.
   Only the simulated start poses change, never the files.
3. Overlaps that this cannot solve (both models welded, or too deep) **stay and are only reported**.
4. Collision shapes that come with the files are never rebuilt.

Not checked: overlaps between parts of one model, pairs filtered out by the file, and intersections of the drawn meshes (only collision shapes count).

## `scenecheck-view`: the viewer

```bash
uv run scenecheck-view SCENE [--weld REGEX] [--package NAME=DIR] [--no-fix] [--port 8095]
# wait for "open http://localhost:8095", then open that address in a browser; Ctrl+C stops it
```

It runs in the browser, so it also works on a server through a forwarded port: `ssh -L 8095:localhost:8095 user@server`.

| action | what happens |
|---|---|
| drag an object | it follows the mouse (a spring at the grabbed point, so it still collides); let go and it falls. The mouse moves it in the plane facing the camera: turn the camera to move in depth |
| drag a drawer or a door, or use the "Joints" sliders | it moves along its joint |
| drag the empty space | turns the camera |
| click an object | card: mass and its density check, inertia, centre of mass, friction, collision pieces, size, container test, what is inside now and what was pushed out since the start (the same rule as in the report), drawn-to-collision surface distance, speed, contacts with depth and force |
| "collision shapes" | hidden / selected object / all; every convex piece has its own colour |
| "show contact points" | green; red where deeper than the limit |
| "Geometry checks (live)" | overlaps deeper than the limit, free objects touching nothing, fallen objects |
| "At the start" | overlaps found in the file and how many remain, doubtful masses, containers, notes of the loader |
| "push it", "lift 20 cm and drop" | free objects only |
| "hide it" | removes the selected object from the picture (a wall in the way); it stays in the physics |
| "physics running", "reset the scene" | pause; back to the start |

Fixed objects cannot be dragged.

### Time and speed

One second of simulation is one second on your clock. The panel shows the simulation time and the speed.
If the computer cannot compute a scene fast enough, the speed is below 100 % and the scene moves in slow motion; every step is still computed in the same way.

Measured on a MacBook (Apple M3), time of one 2 ms physics step (it must be below 2 ms for real time):

| scene | one step | real time? |
|---|---|---|
| demo scene | 0.05 ms | yes |
| SceneSmith `scene_024` (bedroom) | 2 ms | at the limit |
| SceneSmith `scene_154` (kitchen, ~2900 shapes) | 88 ms | no, a few per cent. Measured before collision filter groups were honoured; not measured since |

## Comparing with Isaac Lab

Results will not be identical:

| | here (MuJoCo) | check on the Isaac side |
|---|---|---|
| time step / contacts | 2 ms, soft-contact model, time constant 4 ms | PhysX uses a different contact model: set step and solver iterations explicitly |
| friction of a pair | the **larger** of the two coefficients | the combine mode of the PhysX materials (often average) |
| static = dynamic friction | yes, one number (`mu` of the SDF) | set both |
| friction creep | MuJoCo's default lets resting things slide slowly; `impratio 10` and 5 no-slip iterations are set (on a SceneSmith example a sprig left its vase within 20 s without them, 0.02 cm in 60 s with them) | PhysX behaves differently here: compare long runs too (`--seconds 60`) |
| convex pieces | the hull of every piece, no vertex limit applied here | PhysX may simplify hulls when it cooks them |
| masses and inertia | taken from the SDF | make sure the importer does not recompute them from the density |

`report.json` holds the final pose of every model, so the same scene settled in Isaac can be compared object by object.

## Known limits

* Tried on three public SceneSmith examples (`Room/scene_036`, `scene_154`, `scene_024` of `nepfaff/scenesmith-example-scenes`) and on the demo scene. On `scene_154` the positions of the compared bodies and the start overlaps agree with SceneSmith's own MuJoCo export.
* There is **no automatic joint test** in the report yet: joints can only be moved in the viewer.
* Not supported: `<pose relative_to>` on visual / collision / inertial elements, mimic joints, hydroelastic properties, welds to a free model (fixed to the world instead, reported).
* The density check only catches gross errors. The volume is the sum of the convex pieces, so overlapping or hollow shapes make it rough. A mass that is wrong by a factor of two will pass.
* The container test only finds cavities that are open from above, and only in models with one link.
* SceneSmith ships its own MuJoCo export (`scripts/export_scene_to_mujoco.py`). This project does not use it; it reads the directives and SDF files directly and adds the checks.
