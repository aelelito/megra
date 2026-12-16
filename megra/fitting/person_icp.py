"""
Person depth correction: projective ICP along SAM 3D Body's own ray, LiDAR only.

SAM 3D Body returns the mesh plus cam_t (the body origin, a ground point between the feet). Its image placement is
good, its depth is a monocular guess. The mesh is moved along the model's own ray (the direction of cam_t), size and
pose fixed: each selected LiDAR return is paired with the mesh surface the camera sees at the same pixel (a z-buffer of
the mesh vertices), the trimmed median of (LiDAR depth - mesh depth) is the step; re-render, repeat until the step is
below 1 cm. A step changes which returns fall on the mesh, so some people (~8 %) never get there: the depth enters a
cycle (mostly two depths, A, B, A, B, ...). As soon as a depth repeats, the result is the mean of the cycle's depths.
Everything in the OpenCV camera frame of the image (x right, y down, z forward).

Also used by the analysis scripts (evaluation/analysis/selection_1123/pedestrian_depth.py).
"""
import numpy as np
from scipy.ndimage import binary_erosion, minimum_filter

TRIM = 0.5            # m: returns further than this from the median residual are dropped (background, occluders)
ICP_ITERS = 30        # at most; stops earlier once a step is below ICP_TOL or the depth repeats (all observed: <= 8)
CYCLE_TOL = 1e-6      # m: a depth this close to an earlier one is a repeat
ICP_TOL = 0.01        # m


def project(V, K):
    z = V[:, 2]
    ok = z > 0.1
    u = np.full(len(V), -1.0)
    v = np.full(len(V), -1.0)
    u[ok] = K[0, 0] * V[ok, 0] / z[ok] + K[0, 2]
    v[ok] = K[1, 1] * V[ok, 1] / z[ok] + K[1, 2]
    return u, v, z, ok


def splat_depth(V, K, H, W, fill=1, interior=False):
    """Camera depth of the mesh's visible surface per pixel from its vertices (z-buffer, then a (2 fill + 1)^2 min
    filter closes the gaps between vertices). Returns (depth crop with NaN = empty, u0, v0)."""
    u, v, z, ok = project(V, K)
    ui, vi = np.round(u).astype(int), np.round(v).astype(int)
    ok &= (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
    if not ok.any():
        return np.full((1, 1), np.nan), 0, 0
    ui, vi, z = ui[ok], vi[ok], z[ok]
    u0, v0 = max(ui.min() - fill, 0), max(vi.min() - fill, 0)
    w, h = min(ui.max() + fill + 1, W) - u0, min(vi.max() + fill + 1, H) - v0
    D = np.full(h * w, np.inf)
    np.minimum.at(D, (vi - v0) * w + (ui - u0), z)
    D = D.reshape(h, w)
    if fill:
        D = np.where(np.isfinite(D), D, minimum_filter(D, size=2 * fill + 1, mode='constant', cval=np.inf))
    D[~np.isfinite(D)] = np.nan
    if interior:              # drop the silhouette rim: there the min filter takes the depth of nearer neighbours
        D[~binary_erosion(np.isfinite(D), iterations=fill + 1)] = np.nan
    return D, u0, v0


def sample(Dc, u0, v0, u, v):
    """Mesh depth at the pixels (u, v); NaN outside the crop or where the mesh is not."""
    ui, vi = np.round(u).astype(int) - u0, np.round(v).astype(int) - v0
    out = np.full(len(u), np.nan)
    ok = (ui >= 0) & (ui < Dc.shape[1]) & (vi >= 0) & (vi < Dc.shape[0])
    out[ok] = Dc[vi[ok], ui[ok]]
    return out


def trimmed_median(r, trim=TRIM):
    r = r[np.isfinite(r)]
    if not len(r):
        return None, 0
    m = np.median(r)
    keep = np.abs(r - m) <= trim
    return float(np.median(r[keep])), int(keep.sum())


def fill_of(t):
    """z-buffer gap filling: closer people have more pixels between vertices."""
    return 1 if t > 15 else 2 if t > 6 else 3


def icp_translate(shape, ray, t0, Pc, K, H, W, iters=ICP_ITERS, tol=ICP_TOL, interior=False):
    """Mesh = shape + ray * t (ray with z = 1), start t0; Pc = the selected returns (camera frame). Returns (t, info);
    info['cycle'] = number of depths in the cycle the result is the mean of (0 = converged / no step)."""
    u, v, zl, ok = project(Pc, K)
    u, v, zl = u[ok], v[ok], zl[ok]
    t, hist, n, ts, cycle = float(t0), [], 0, [float(t0)], 0
    for _ in range(iters):
        Dc, u0, v0 = splat_depth(shape + ray * t, K, H, W, fill_of(t), interior)
        d, n = trimmed_median(zl - sample(Dc, u0, v0, u, v))
        if d is None or not np.isfinite(d) or t + d < 0.5:    # no pairs / degenerate step: keep the last depth
            break
        t += d
        hist.append(d)
        if abs(d) < tol:
            break
        rep = [j for j, tj in enumerate(ts) if abs(tj - t) < CYCLE_TOL]
        if rep:                                                # the depth repeats: a cycle ts[j], ..., ts[-1]
            cycle = len(ts) - rep[-1]
            t = float(np.mean(ts[rep[-1]:]))
            break
        ts.append(t)
    if not np.isfinite(t):
        t = float(t0)
    return t, dict(n_pairs=n, iters=len(hist), steps=hist, cycle=cycle,
                   converged=(bool(hist) and abs(hist[-1]) < tol) or cycle > 0)
