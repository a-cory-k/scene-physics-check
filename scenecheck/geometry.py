"""Meshes: loading, the cavity test of containers, convex decomposition (CoACD) with a cache."""
import functools
import hashlib
import warnings
from pathlib import Path
import numpy as np
import trimesh

Y_UP_TO_Z_UP = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)        # glTF (x, y, z) -> (x, -z, y)


@functools.lru_cache(maxsize=None)
def read_mesh(path):
    """the mesh of a file as it is (shared: copy it before changing it); every file is read once (a scene is built several times; meshes repeat between objects)"""
    return trimesh.load(path, force="mesh", process=False)


def load_mesh(geom):
    m = read_mesh(str(geom.path))
    V = np.asarray(m.vertices, float)
    if geom.y_up:
        V = V @ Y_UP_TO_Z_UP.T
    return trimesh.Trimesh(V * geom.scale, np.asarray(m.faces), process=False), m


def mean_colour(raw):
    """one RGBA per mesh (MuJoCo draws no glTF material): the mean of the texture or of the base colour"""
    try:
        mat = raw.visual.material
        img = getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None)
        if img is not None:
            c = np.asarray(img.convert("RGB").resize((32, 32)), float).reshape(-1, 3).mean(0) / 255
            return [*c, 1.0]
        c = getattr(mat, "baseColorFactor", None)
        if c is None:
            c = mat.main_color
        c = np.asarray(c, float)
        return [*(c[:3] / (255 if c.max() > 1 else 1)), 1.0]
    except Exception:
        return [0.7, 0.7, 0.7, 1.0]


def cavity(meshes):
    """Open cavity seen from above, in the frame of the object (Z up): rays straight down.
    -> dict(depth, rim_z, floor_z, height, radius, centre) ; depth = rim height minus the height hit in the middle. A ring around the middle must be high (walls)."""
    m = trimesh.util.concatenate(meshes) if len(meshes) > 1 else meshes[0]
    lo, hi = m.bounds
    c = (lo + hi)[:2] / 2; half = (hi - lo)[:2] / 2; H = hi[2] - lo[2]
    if H <= 1e-4 or half.min() <= 1e-4:
        return None

    def down(points):
        o = np.c_[points, np.full(len(points), hi[2] + 0.05)]
        loc, ray, _ = m.ray.intersects_location(o, np.tile([0, 0, -1.0], (len(o), 1)), multiple_hits=True)
        z = np.full(len(o), np.nan)
        for p, r in zip(loc, ray):
            if np.isnan(z[r]) or p[2] > z[r]:
                z[r] = p[2]
        return z

    ang = np.linspace(0, 2 * np.pi, 48, endpoint=False); ring = np.c_[np.cos(ang), np.sin(ang)]
    inner = np.concatenate([[c]] + [c + ring[::4] * half * f for f in (0.15, 0.3)])
    z_in = down(inner)
    if np.isfinite(z_in).sum() < len(inner) // 2:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)                  # a direction without any hit stays NaN
        walls = np.nanmax(np.stack([down(c + ring * half * f) for f in (0.99, 0.95, 0.9, 0.85, 0.78, 0.7, 0.6)]), axis=0)      # highest hit of every direction
    if np.isfinite(walls).mean() < 0.9:
        return None
    rim = float(np.nanpercentile(walls, 20)); floor = float(np.nanmedian(z_in))
    return dict(depth=rim - floor, rim_z=rim, floor_z=floor, height=float(H), radius=float(half.min()), centre=c.tolist())


def is_container(cav):
    """open container: the middle lies >= 25 % of the height (and >= 1 cm) under the wall ring all around (both limits are choices)"""
    return cav is not None and cav["depth"] >= max(0.25 * cav["height"], 0.01)


def convex_parts(mesh, cache_dir, max_parts=32, threshold=0.05, faces=6000):
    import coacd
    key = hashlib.sha1(np.round(mesh.vertices, 6).tobytes() + mesh.faces.tobytes() + f"{max_parts}-{threshold}-{faces}".encode()).hexdigest()[:16]
    f = Path(cache_dir) / f"{key}.npz"
    if f.exists():
        z = np.load(f)
        return [(z[f"v{i}"], z[f"f{i}"]) for i in range(int(z["n"]))]
    m = trimesh.Trimesh(mesh.vertices, mesh.faces, process=True)
    if len(m.faces) > faces:
        m = m.simplify_quadric_decimation(face_count=faces)
    coacd.set_log_level("error")
    parts = coacd.run_coacd(coacd.Mesh(m.vertices, m.faces), threshold=threshold, max_convex_hull=max_parts, preprocess_mode="auto", merge=True)
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, n=len(parts), **{f"v{i}": v for i, (v, _) in enumerate(parts)}, **{f"f{i}": fc for i, (_, fc) in enumerate(parts)})
    return [(np.asarray(v), np.asarray(fc)) for v, fc in parts]
