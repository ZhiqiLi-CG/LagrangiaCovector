"""Render .vtu frames written by run.py to PNG images.

    python tools/render.py <run_dir> <out_dir> [--frames 1,50,100 | --every N] [options]

2D runs: vorticity image (blue = negative, grey = zero, red = positive), solids in black.
3D runs: fluid particles drawn as shaded spheres coloured by speed (blue = slow, white = fast), solids inside the tank in dark grey.
"""
import argparse, glob, os
import numpy as np
import meshio
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.image as mpimg

BGR = LinearSegmentedColormap.from_list("bgr", ["#2a4fd0", "#7f9be6", "#d9d9d9", "#e08a7a", "#c8281e"])
WATER = LinearSegmentedColormap.from_list("water", ["#0a3fa8", "#1e78d2", "#3fb4e6", "#a8e4f4", "#ffffff"])


def load(path):
    m = meshio.read(path)
    d = {k: (v.ravel() if v.ndim == 2 and v.shape[1] == 1 else v) for k, v in m.point_data.items()}
    return m.points, d


def render_2d(p, d, a, state):
    fl = d["is_dynamic"] == 1; so = (d["is_dynamic"] == 0) | (d["is_dynamic"] == 3)
    lo, hi = p[fl, :2].min(0), p[fl, :2].max(0)
    if a.xlim: lo[0], hi[0] = a.xlim
    if a.ylim: lo[1], hi[1] = a.ylim
    W = a.width; H = max(8, int(round(W * (hi[1] - lo[1]) / (hi[0] - lo[0]))))
    c = d[a.field][fl]
    if state.get("vmax") is None: state["vmax"] = a.vmax or max(np.percentile(np.abs(c), 99.7), 1e-12)
    rng = [[lo[0], hi[0]], [lo[1], hi[1]]]
    num, _, _ = np.histogram2d(p[fl, 0], p[fl, 1], bins=[W, H], range=rng, weights=c)
    cnt, _, _ = np.histogram2d(p[fl, 0], p[fl, 1], bins=[W, H], range=rng)
    val = np.where(cnt > 0, num / np.maximum(cnt, 1), np.nan)
    for _ in range(3):                                  # fill pixels that contain no particle from their neighbours
        nanm = np.isnan(val)
        if not nanm.any(): break
        pad = np.pad(val, 1, constant_values=np.nan)
        nb = np.stack([pad[1:-1, :-2], pad[1:-1, 2:], pad[:-2, 1:-1], pad[2:, 1:-1]])
        ok = ~np.isnan(nb); s = np.where(ok, nb, 0).sum(0); k = ok.sum(0)
        val = np.where(nanm & (k > 0), s / np.maximum(k, 1), val)
    img = BGR(np.clip(0.5 + 0.5 * val / state["vmax"], 0, 1))[..., :3]
    img[np.isnan(val)] = (0.85, 0.85, 0.85)
    if so.any():
        scnt, _, _ = np.histogram2d(p[so, 0], p[so, 1], bins=[W, H], range=rng)
        img[scnt > 0] = (0.0, 0.0, 0.0)
    return np.flipud(img.transpose(1, 0, 2))


def camera(elev, azim):
    e, z = np.radians(elev), np.radians(azim)
    fwd = -np.array([np.cos(e) * np.cos(z), np.cos(e) * np.sin(z), np.sin(e)])    # viewing direction
    right = np.cross(fwd, [0, 0, 1.0]); right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    return right, up, fwd


def splat(img, zbuf, P, col, rad_px, R, U, F, scale, origin, light):
    """z-buffered sphere splatting (orthographic)."""
    H, W = zbuf.shape
    u = (P @ R - origin[0]) * scale; v = (P @ U - origin[1]) * scale; depth = P @ F
    r = int(np.ceil(rad_px))
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            rr = (dx * dx + dy * dy) / (rad_px * rad_px)
            if rr > 1: continue
            nz = np.sqrt(1 - rr)                           # sphere normal in camera space: (dx, dy, nz) / rad
            x = np.round(u).astype(int) + dx; y = np.round(v).astype(int) + dy
            ok = (x >= 0) & (x < W) & (y >= 0) & (y < H)
            z = depth[ok] - nz * rad_px / scale
            idx = y[ok] * W + x[ok]
            order = np.lexsort((z, idx)); idx_s = idx[order]
            first = np.ones(len(idx_s), bool); first[1:] = idx_s[1:] != idx_s[:-1]
            sel = order[first]; pix = idx[sel]; zz = z[sel]
            win = zz < zbuf.ravel()[pix]
            pix, zz, sel = pix[win], zz[win], sel[win]
            n_cam = np.array([dx / rad_px, dy / rad_px, nz])
            shade = 0.35 + 0.65 * max(0.0, float(n_cam @ light))
            zbuf.ravel()[pix] = zz
            img.reshape(-1, 3)[pix] = np.clip(col[ok][sel] * shade + 0.25 * max(0.0, float(n_cam @ light)) ** 12, 0, 1)


def render_3d(p, d, a, state):
    fl = d["is_dynamic"] == 1; mov = d["is_dynamic"] == 0; sta = d["is_dynamic"] == 3
    R, U, F = camera(a.elev, a.azim)
    if "box" not in state:                                  # fixed framing from the first frame: fluid + solids
        q = p[fl | mov | sta]; state["box"] = (q.min(0), q.max(0)); up = p[fl][p[fl][:, 2] >= np.median(p[fl][:, 2])]; state["fluid_box"] = (np.append(up[:, :2].min(0), p[fl][:, 2].min()) - 1e-6, up.max(0) + 1e-6)
        state["vmax"] = a.vmax or max(np.percentile(d["v_scalar"][fl], 99.5), 1e-9)
        state["h"] = np.median(np.sort(np.linalg.norm(p[fl][:2000, None] - p[fl][None, :2000], axis=2), axis=1)[:, 1])
    lo, hi = state["box"]
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    cu, cv = corners @ R, corners @ U
    W = a.width; scale = 0.92 * W / (cu.max() - cu.min()); H = int((cv.max() - cv.min()) * scale / 0.92) + 2
    origin = (cu.min() - 0.04 * W / scale, cv.min() - 0.04 * H / scale)
    img = np.ones((H, W, 3)) * np.linspace(0.93, 0.80, H)[:, None, None]      # light grey backdrop
    zbuf = np.full((H, W), np.inf)
    light = np.array([-0.35, 0.55, 0.76]); light /= np.linalg.norm(light)
    # solids: particles outside the initial fluid box are tank walls; walls facing the camera are removed (as in the
    # paper renders), the far walls and the floor are drawn light, solids inside the tank (boards, pillars) dark
    so = mov | sta
    if so.any():
        ps_ = p[so]; flo, fhi = state["fluid_box"]; wall = np.zeros(len(ps_), bool); keep = np.ones(len(ps_), bool)
        for ax in range(2):
            for side, on in ((-1, ps_[:, ax] < flo[ax]), (1, ps_[:, ax] > fhi[ax])):
                wall |= on
                if side * F[ax] <= 0: keep &= ~on                    # wall between the camera and the fluid: culled
        wall |= ps_[:, 2] < flo[2]                                   # floor
        zr = np.round(ps_[:, 2], 2)                                 # a closed lid (a layer above the water covering the footprint): culled
        for z in np.unique(zr[zr > fhi[2]]):
            top = zr == z
            if np.count_nonzero(np.histogram2d(ps_[top, 0], ps_[top, 1], bins=12, range=[[lo[0], hi[0]], [lo[1], hi[1]]])[0]) > 0.6 * 144: wall |= top; keep &= ~top
        if mov.any() and "mov_ref" in state:                         # solids that have moved since the first frame (boards, paddles) are always drawn
            ref = state["mov_ref"]; box = np.concatenate([p[mov].min(0), p[mov].max(0)])
            if ref.shape == box.shape and np.abs(ref - box).max() > 1e-3: wall &= ~mov[so]
        w = wall & keep
        if w.any() and not a.no_walls: splat(img, zbuf, ps_[w], np.tile([0.80, 0.80, 0.78], (w.sum(), 1)), state["h"] * scale * 0.9, R, U, F, scale, origin, light)
        inner = ~wall
        if inner.any(): splat(img, zbuf, ps_[inner], np.tile([0.16, 0.16, 0.18], (inner.sum(), 1)), state["h"] * scale * 0.6, R, U, F, scale, origin, light)
    col = WATER(np.clip(d["v_scalar"][fl] / state["vmax"], 0, 1))[:, :3]
    splat(img, zbuf, p[fl], col, state["h"] * scale * 0.62, R, U, F, scale, origin, light)
    return img[::-1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run"); ap.add_argument("out")
    ap.add_argument("--frames", default=""); ap.add_argument("--every", type=int, default=0)
    ap.add_argument("--width", type=int, default=900)
    ap.add_argument("--vmax", type=float, default=0, help="colour range (default: from the first rendered frame)")
    ap.add_argument("--field", default="curl", help="2D: point field to draw")
    ap.add_argument("--xlim", type=float, nargs=2); ap.add_argument("--ylim", type=float, nargs=2)
    ap.add_argument("--elev", type=float, default=35); ap.add_argument("--azim", type=float, default=-55)
    ap.add_argument("--no-walls", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    files = sorted(glob.glob(os.path.join(a.run, "frame_*.vtu")))
    if a.frames: want = {int(x) for x in a.frames.split(",")}; files = [f for f in files if int(f[-10:-4]) in want]
    elif a.every: files = files[::a.every]
    state = {}
    first = sorted(glob.glob(os.path.join(a.run, "frame_*.vtu")))[:1]
    if first:
        p0, d0 = load(first[0]); m0 = d0["is_dynamic"] == 0
        if m0.any(): state["mov_ref"] = np.concatenate([p0[m0].min(0), p0[m0].max(0)])
    for f in files:
        p, d = load(f)
        img = render_2d(p, d, a, state) if np.ptp(p[:, 2]) == 0 else render_3d(p, d, a, state)
        mpimg.imsave(os.path.join(a.out, os.path.basename(f)[:-4] + ".png"), np.clip(img, 0, 1))
        print("wrote", os.path.basename(f), flush=True)


if __name__ == "__main__":
    main()
