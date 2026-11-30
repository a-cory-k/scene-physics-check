import mujoco
import numpy as np
from PIL import Image, ImageDraw


def render(model, qpos_list, labels, path):
    """one row per camera, one column per state"""
    d = mujoco.MjData(model)
    r = mujoco.Renderer(model, 480, 640)
    opt = mujoco.MjvOption(); opt.geomgroup[:] = 0; opt.geomgroup[0] = 1; opt.geomgroup[2] = 1
    mujoco.mj_forward(model, d)
    pts = d.xpos[1:] if model.nbody > 1 else np.zeros((1, 3))
    centre = np.median(pts, 0); dist = max(2.0, 2.0 * float(np.percentile(np.linalg.norm(pts - centre, axis=1), 80)))
    rows = []
    for az, el in ((45, -35), (135, -35), (90, -75)):
        cam = mujoco.MjvCamera(); cam.lookat[:] = centre; cam.distance = dist; cam.azimuth = az; cam.elevation = el
        row = []
        for q, label in zip(qpos_list, labels):
            d.qpos[:] = q; mujoco.mj_forward(model, d)
            r.update_scene(d, cam, opt)
            img = Image.fromarray(r.render()); ImageDraw.Draw(img).text((8, 8), label, fill=(255, 255, 0))
            row.append(np.asarray(img))
        rows.append(np.hstack(row))
    Image.fromarray(np.vstack(rows)).save(path)
    r.close()
