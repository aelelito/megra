"""
MeGRA's object stage: SAM 3D Objects on an LDCM point map, then a measurement-constrained post-hoc fit.

For every object detection of a camera frame (vehicles and two-wheelers):

1. Evidence (FrameEvidence). The object's own LiDAR returns in its eroded SAM3 mask (anchor sweep, TerraSeg
   ground removed, DBSCAN on x, y with a per-class eps, biggest cluster), grown beyond the image border for cut-off
   objects (region growing over the ground-free returns outside the image, step selection.growth_eps, rejected when
   the object gets longer than a per-class maximum), glass handled with SAM3 'window' masks. The mask-term
   labels: the object's mask (1), a ring around it (0, minus occluders: nearer masks and nearer returns), unknown (-1),
   for the main camera and, for cut-off objects, the matching detection of a neighbour camera.
2. SAM 3D Objects runs once (seed 42) on an LDCM point map whose anchors are the selected + grown returns of every
   object of the frame and every full-cloud return outside all object masks. An object without a selection takes the
   in-mask returns of the neighbouring sweeps (the window) as its anchors instead: their cluster, else all of them.
3. Post-hoc fit (ObjectFit._posthoc, run on SAM 3D's Stage-1 output before Stage 2): the decoded occupancy of the
   finished object is moved by one transform -- one scale per object axis in [0.85, 1.6], a shift and a turn about
   the vertical axis -- to minimise
       L = L_depth + L_surf + L_cont + L_free + L_mask  +  prior * |log s|^2
   (LiDAR beams marched through the occupancy: first-hit depth at the returns, attraction to the returns, returns
   inside the cube, certified free space in front of the returns; the camera tunnels of the mask labels) with
   prior = 0.1 x max(1, 100 / number of the object's returns). Adam, 300 iterations, best iterate kept. The
   transform is applied to SAM 3D's mesh (SAM 3D's shape is not changed).

An object whose run fails, or a frame without LiDAR, gets plain SAM 3D (SAM3DObjectsModel.run_frame) without the fit.
"""
import contextlib
import dataclasses
import itertools
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree

from ..utils.lidar import load_lidar_rays, project_lidar_to_camera, select_dbscan_xy

# ── Evidence ───────────────────────────────────────────────────────────────────────────────────────────────────────
MC_RING_FRAC, MC_RING_MIN_PX = 0.25, 15              # mask-term ring: 25 % of the mask diagonal, >= 15 px
MC_OCC_DEPTH_GAP, MC_OCC_DILATE_PX, MC_OCC_MASK_DILATE_PX = 1.0, 6, 10   # occluders removed from the ring
MC_FOUR_WHEEL = ('car', 'truck', 'bus', 'trailer', 'construction vehicle')  # may match each other across cameras
MC_GROW_CLASSES = MC_FOUR_WHEEL + ('bicycle', 'motorcycle')                  # grown beyond the image when cut off
MC_GROW_BORDER_PX = 20                               # mask pixels on the image border that make an object "cut off"
MC_GROW_MAX_EXTENT = {'car': 6.0, 'truck': 12.0, 'bus': 15.0, 'trailer': 15.0, 'construction vehicle': 12.0,
                      'bicycle': 3.0, 'motorcycle': 3.0}  # [m] search radius and longest accepted grown object
MC_GLASS_SURF_TOL, MC_GLASS_REF_PX = 0.35, 60        # glass returns within 0.35 m of the body count as surface
MC_WINDOW_PROMPTS = ('window', 'car window')         # SAM3 prompts of the glass masks
MC_WINDOW_SCORE, MC_WINDOW_MIN_PX, MC_WINDOW_DILATE_PX, MC_WINDOW_IN_OBJ = 0.3, 20, 3, 0.5
MC_NB_MIN_PTS, MC_NB_MIN_SHARE = 5, 0.3              # neighbour-camera match of a cut-off object
FREE_SEE_THROUGH_PX, FREE_SEE_THROUGH_M = 5, 0.3     # beams through the mask that end behind the object: dropped
# ── Loss ───────────────────────────────────────────────────────────────────────────────────────────────────────────
MARCH_STEP, BEAM_BOX_PAD = 0.05, 1.0                # [m] beam-marching step; padding of the box the beams must cross
HUBER_DELTA, MISS_DIST, ATT_BAND = 0.20, 1.0, 0.10    # [m] depth Huber; depth error of a missed return; L_surf band
MC_FREE_MARGIN, OCC_TEMP = 0.20, 3.0                  # [m] free space ends this far in front of a return; logit temp.
MASK_NEAR_PX, MASK_STRIDE, MASK_NPIX, MASK_EDGE_PX, MASK_EDGE_VOX = 30, 2, 600, 3, 1.0   # mask-term pixel rays
SMAX_TAU, MASK_POS_BAND = 0.05, 0.30                  # smooth-max temperature; [m] band around a mask ray's first hit
# ── Post-hoc fit ───────────────────────────────────────────────────────────────────────────────────────────────────
FIT_TERMS = dict(obj=1.0, att=1.0, free=1.0, mask=1.0)   # L_depth, L_surf, L_free, L_mask (L_cont = max(obj, att))
FIT_S_MIN, FIT_S_MAX = 0.85, 1.6                     # per-axis scale bounds
FIT_PRIOR, FIT_PRIOR_N0 = 0.1, 100                   # scale prior x max(1, FIT_PRIOR_N0 / object returns)
FIT_ITERS, FIT_LR, FIT_LR_YAW = 300, 0.02, 0.01

DEFAULT_CLASSES = MC_GROW_CLASSES


# ── geometry helpers ───────────────────────────────────────────────────────────────────────────────────────────────
def cam_to_ego_pts(P_cam, frame):
    return np.asarray(P_cam, np.float64) @ frame.R_c2e.T + frame.t_c2e


def ego_to_cam_pts(P_ego, frame):
    return (np.asarray(P_ego, np.float64) - frame.t_c2e) @ frame.R_c2e


def ego_to_ego(P, f_src, f_dst):
    """Points in the ego frame of f_src -> ego frame of f_dst, through the global frame."""
    Pg = np.asarray(P, float) @ f_src.R_e2g.T + f_src.t_e2g
    return (Pg - f_dst.t_e2g) @ f_dst.R_e2g


def cam_to_cam(f_src, f_dst):
    """(R, t) with P_dst = R @ P_src + t: camera f_src -> camera f_dst, through the global frame."""
    R_s, t_s = f_src.R_e2g @ f_src.R_c2e, f_src.R_e2g @ f_src.t_c2e + f_src.t_e2g
    R_d, t_d = f_dst.R_e2g @ f_dst.R_c2e, f_dst.R_e2g @ f_dst.t_c2e + f_dst.t_e2g
    return R_d.T @ R_s, R_d.T @ (t_s - t_d)


def _uv(f, Pc):
    z = np.maximum(Pc[:, 2], 1e-6)
    u, v = f.K[0, 0] * Pc[:, 0] / z + f.K[0, 2], f.K[1, 1] * Pc[:, 1] / z + f.K[1, 2]
    ok = (Pc[:, 2] > 0.5) & (u >= 0) & (u < f.img_width) & (v >= 0) & (v < f.img_height)
    return u, v, ok


def _project_uv(frame, P_ego):
    return _uv(frame, ego_to_cam_pts(P_ego, frame))


def rays_through_box(sensor, P, lo, hi):
    d = P - sensor
    d = np.where(np.abs(d) < 1e-12, 1e-12, d)
    t0, t1 = (lo - sensor) / d, (hi - sensor) / d
    tmin, tmax = np.minimum(t0, t1).max(1), np.maximum(t0, t1).min(1)
    return (tmax >= np.maximum(tmin, 0.0)) & (tmin <= 1.0)


def _inmask_idx(frame, mask, P_ego, erode_px=0):
    m = mask.astype(np.uint8)
    if erode_px > 0:
        m = cv2.erode(m, np.ones((2 * erode_px + 1, 2 * erode_px + 1), np.uint8))
    H, W = m.shape
    Pc = ego_to_cam_pts(P_ego, frame)
    idx = np.flatnonzero(Pc[:, 2] > 0.5)
    uv = Pc[idx] @ frame.K.T
    u, v = np.round(uv[:, 0] / uv[:, 2]).astype(int), np.round(uv[:, 1] / uv[:, 2]).astype(int)
    ok = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    idx, u, v = idx[ok], u[ok], v[ok]
    return idx[m[v, u] > 0]


def _inmask(frame, mask, P_ego, erode_px=0):
    P, u, v, Z, H, W = project_lidar_to_camera(frame, P_ego)
    m = mask.astype(np.uint8)
    if erode_px > 0:
        m = cv2.erode(m, np.ones((2 * erode_px + 1, 2 * erode_px + 1), np.uint8))
    ui = np.clip(np.round(u).astype(int), 0, W - 1)
    vi = np.clip(np.round(v).astype(int), 0, H - 1)
    sel = m[vi, ui] > 0
    return P[sel].astype(np.float64), Z[sel]


def mask_bands(lab, edge_px):
    tgt = (lab == 1).astype(np.uint8)
    d_in = cv2.distanceTransform(tgt, cv2.DIST_L2, 3)
    d_out = cv2.distanceTransform(1 - tgt, cv2.DIST_L2, 3)
    pos, neg = lab == 1, lab == 0
    return pos & (d_in > edge_px), neg & (d_out > edge_px)


def window_segmentor(sam3_ckpt, device):
    """SAM3 with the window prompts (glass), no cross-class dedup."""
    from .sam3_segmentor import SAM3Segmentor
    return SAM3Segmentor(checkpoint_path=sam3_ckpt, prompts={p: 'objects' for p in MC_WINDOW_PROMPTS},
                         score_thresh=MC_WINDOW_SCORE, min_mask_px=MC_WINDOW_MIN_PX, device=device)


# ── evidence of one camera frame ───────────────────────────────────────────────────────────────────────────────────
class FrameEvidence:
    """
    frame / sam3: the camera; nb_frames / nb_sam3: its neighbour cameras of the same keyframe (mask tunnels of cut-off
    objects); pts_ng: TerraSeg ground-free anchor-sweep cloud (this camera's ego frame); windows: SAM3 window masks;
    objs: (prompt, idx) of every object detection; pts_fb_fn() -> ground-free window cloud (fallback anchors).
    """

    def __init__(self, frame, sam3, prompts, sel_eps, sel_min_samples, erode_px, grow_eps, nusc, ego_kw, pts_ng,
                 windows, objs, nb_frames, nb_sam3, nb_cams_of, pts_fb_fn=None):
        self.frame, self.cam = frame, frame.camera_name
        self.frames = {self.cam: frame, **nb_frames}
        self.sam3 = {self.cam: sam3, **nb_sam3}
        self.prompts, self.sel_eps, self.sel_ms, self.erode = prompts, sel_eps, sel_min_samples, erode_px
        self.grow_eps = float(grow_eps)
        self.pts_ng, self.nb_cams_of = pts_ng, nb_cams_of
        self.pts_fb_fn, self._pts_fb = pts_fb_fn, None
        self._mask_depth, self._pts_ng_in = {}, {}
        P, SW, ORG, REL = load_lidar_rays(nusc, frame, 0, 0, **ego_kw)    # the anchor sweep with its ray origins
        self.ok = P is not None and len(P) > 0
        if not self.ok:
            return
        self.RAY_P, self.RAY_ORIGINS, self.RAY_REL = P, ORG, REL
        self.RAY_O = ORG[SW]
        self.RAY_NONGROUND = self._nonground(P, pts_ng)
        self.RAY_GLASS = np.zeros(len(P), bool)
        veh = np.zeros((frame.img_height, frame.img_width), bool)
        for p_, dets in sam3.items():
            if prompts.get(p_) == 'objects':
                for d in dets:
                    veh |= d['binary_mask'].astype(bool)
        wm = np.zeros(veh.shape, np.uint8)
        for dets in (windows or {}).values():
            for d in dets:
                b = d['binary_mask'].astype(bool)
                if b.any() and (b & veh).sum() / b.sum() >= MC_WINDOW_IN_OBJ:
                    wm |= b.astype(np.uint8)
        wm = cv2.dilate(wm, np.ones((2 * MC_WINDOW_DILATE_PX + 1,) * 2, np.uint8)) > 0
        self.RAY_GLASS[_inmask_idx(frame, wm.astype(np.uint8), P)] = True
        self.EVID = {(self.cam, p, i): self._object_evidence(p, i) for (p, i) in objs}
        self.NB_EVID = {}

    @staticmethod
    def _nonground(P, pts_ng):
        """Non-ground rays = rays whose return is in TerraSeg's ground-free cloud (same points, same frame)."""
        if pts_ng is not None and len(pts_ng):
            d, _ = cKDTree(np.asarray(pts_ng, np.float64)).query(P, distance_upper_bound=1e-3)
            ng = np.isfinite(d)
            if ng.any():
                return ng
        print('      warning: the ground-free cloud does not match the LiDAR rays; no ground test')
        return np.ones(len(P), bool)

    def _window_inmask(self, mask):
        """Returns of the window's ground-free cloud in this mask (eroded like the anchor-sweep selection)."""
        if self._pts_fb is None:
            w = self.pts_fb_fn() if self.pts_fb_fn is not None else None
            self._pts_fb = np.zeros((0, 3), np.float32) if w is None else w
        if not len(self._pts_fb):
            return np.zeros((0, 3))
        P, _ = _inmask(self.frame, mask, self._pts_fb, self.erode)
        return P

    def select_object_cluster(self, P, prompt):
        return select_dbscan_xy(P, self.sel_eps[prompt], self.sel_ms)

    def object_returns(self, frame, mask, prompt):
        """The object's selected returns (+ growth beyond the image when cut off), glass returns removed.
        -> (flag over RAY_P, median range or None, info)."""
        RP = self.RAY_P
        flag = np.zeros(len(RP), bool)
        idx = _inmask_idx(frame, mask, RP, self.erode)
        idx = idx[self.RAY_NONGROUND[idx]]
        if len(idx) >= 3:
            keep = self.select_object_cluster(RP[idx], prompt)
            if keep is not None:
                flag[idx[keep]] = True
        m = mask.astype(bool)
        border_px = int(m[0].sum() + m[-1].sum() + m[:, 0].sum() + m[:, -1].sum())
        info = dict(seed=int(flag.sum()), grown=0, grow_rejected=False, truncated=border_px >= MC_GROW_BORDER_PX,
                    flag_pre_glass=flag.copy())
        if not flag.any():
            return flag, None, info
        if prompt in MC_GROW_CLASSES and info['truncated']:
            # growth beyond the image: region growing from the selected returns over the ground-free returns outside
            # the image within L of them, in steps of grow_eps
            seed = flag.copy()
            L = MC_GROW_MAX_EXTENT.get(prompt, 6.0)
            d_seed, _ = cKDTree(RP[seed]).query(RP, distance_upper_bound=L)
            cidx = np.flatnonzero(np.isfinite(d_seed) & ~flag & self.RAY_NONGROUND & ~_project_uv(frame, RP)[2])
            tree = cKDTree(RP[cidx]) if len(cidx) else None
            frontier = RP[flag]
            while tree is not None and len(frontier):
                hit = set()
                for lst in tree.query_ball_point(frontier, self.grow_eps):
                    hit.update(lst)
                new = [cidx[j] for j in hit if not flag[cidx[j]]]
                flag[new] = True
                frontier = RP[new]
            xy = RP[flag, :2] - RP[flag, :2].mean(0)
            length = float(np.ptp(xy @ np.linalg.svd(xy, full_matrices=False)[2][0])) if flag.sum() > 2 else 0.0
            if length > L:
                flag, info['grow_rejected'] = seed, True
            info['grown'] = int(flag.sum() - seed.sum())
        info['flag_pre_glass'] = flag.copy()
        flag &= ~self.RAY_GLASS
        if not flag.any():
            return flag, None, info
        rng = np.linalg.norm(RP[flag] - self.RAY_O[flag], axis=1)
        return flag, float(np.median(rng)), info

    def classify_glass(self, frame, mask, obj_flag):
        """Glass returns in the mask: 'surface' (within MC_GLASS_SURF_TOL of the body's returns nearby), 'through'
        (behind it: no evidence), 'front', 'undecided'."""
        empty = np.zeros(0, int)
        out = dict(surface=empty, through=empty, front=empty, undecided=empty)
        RP = self.RAY_P
        g = _inmask_idx(frame, mask, RP)
        g = g[self.RAY_GLASS[g]]
        if not len(g):
            return out
        ref = np.flatnonzero(obj_flag)
        ur, vr, okr = _project_uv(frame, RP[ref])
        ref = ref[okr]
        if not len(ref):
            out['undecided'] = g
            return out
        ug, vg, _ = _project_uv(frame, RP[g])
        o_anchor = self.RAY_ORIGINS[self.RAY_REL == 0][0]
        rng = lambda i: np.linalg.norm(RP[i] - o_anchor, axis=1)
        r_ref = rng(ref)
        nb = cKDTree(np.stack([ur[okr], vr[okr]], 1)).query_ball_point(np.stack([ug, vg], 1), MC_GLASS_REF_PX)
        dr = np.array([rng(g[i:i + 1])[0] - np.median(r_ref[l]) if l else np.nan for i, l in enumerate(nb)])
        out['undecided'] = g[np.isnan(dr)]
        out['surface'] = g[np.abs(dr) <= MC_GLASS_SURF_TOL]
        out['through'] = g[dr > MC_GLASS_SURF_TOL]
        out['front'] = g[dr < -MC_GLASS_SURF_TOL]
        return out

    def _object_evidence(self, prompt, idx):
        mask = self.sam3[self.cam][prompt][idx]['binary_mask']
        obj_flag, obj_range, ginfo = self.object_returns(self.frame, mask, prompt)
        ray_ok = ~self.RAY_GLASS
        glass = self.classify_glass(self.frame, mask, obj_flag)
        ray_ok[glass['surface']] = ray_ok[glass['front']] = True
        obj_flag = obj_flag.copy()
        obj_flag[glass['surface']] = True
        if obj_flag.any():
            obj_range = float(np.median(np.linalg.norm(self.RAY_P[obj_flag] - self.RAY_O[obj_flag], axis=1)))
        return dict(obj_flag=obj_flag, obj_range=obj_range, grow=ginfo, ray_ok=ray_ok, labels=None)

    # -- mask-term labels --
    def _pts_ng_of(self, cam):
        if cam not in self._pts_ng_in:
            self._pts_ng_in[cam] = (self.pts_ng if cam == self.cam
                                    else ego_to_ego(self.pts_ng, self.frame, self.frames[cam]))
        return self._pts_ng_in[cam]

    def mask_depth(self, cam, prompt, idx):
        """Median depth of a detection's selected in-mask returns (None with fewer than 3 returns)."""
        key = (cam, prompt, idx)
        if key not in self._mask_depth:
            m = self.sam3[cam][prompt][idx]['binary_mask']
            P, Z = _inmask(self.frames[cam], m, self._pts_ng_of(cam), self.erode)
            if len(Z) >= 3:
                keep = self.select_object_cluster(P, prompt)
                if keep is not None and keep.sum() >= 3:
                    Z = Z[keep]
            self._mask_depth[key] = float(np.median(Z)) if len(Z) >= 3 else None
        return self._mask_depth[key]

    def visibility_labels(self, cam, prompt, idx):
        """(H, W) int8: 1 = the object's mask, 0 = ring around it where nothing nearer occludes, -1 = unknown."""
        frame = self.frames[cam]
        target = self.sam3[cam][prompt][idx]['binary_mask'].astype(bool)
        H, W = target.shape
        ys, xs = np.nonzero(target)
        diag = np.hypot(np.ptp(ys) + 1, np.ptp(xs) + 1)
        r = int(max(MC_RING_MIN_PX, MC_RING_FRAC * diag))
        ring = cv2.dilate(target.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0
        ring &= ~target
        lab = np.full((H, W), -1, np.int8)
        lab[ring] = 0
        z_t = self.mask_depth(cam, prompt, idx)
        for p2, dets in self.sam3[cam].items():
            for j, d in enumerate(dets):
                if (p2, j) == (prompt, idx) or 'binary_mask' not in d:
                    continue
                z_o = self.mask_depth(cam, p2, j)
                if z_t is None or z_o is None or z_o < z_t:
                    m = cv2.dilate(d['binary_mask'].astype(np.uint8), np.ones((2 * MC_OCC_MASK_DILATE_PX + 1,) * 2, np.uint8))
                    lab[(m > 0) & ring] = -1
        if z_t is not None:
            P, u, v, Z, _, _ = project_lidar_to_camera(frame, self._pts_ng_of(cam))
            ui, vi = np.round(u).astype(int), np.round(v).astype(int)
            ok = (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
            ui, vi, Z = ui[ok], vi[ok], Z[ok]
            near = ring[vi, ui] & (Z < z_t - MC_OCC_DEPTH_GAP)
            occ = np.zeros((H, W), np.uint8)
            occ[vi[near], ui[near]] = 1
            occ = cv2.dilate(occ, np.ones((2 * MC_OCC_DILATE_PX + 1,) * 2, np.uint8))
            lab[(occ > 0) & ring] = -1
        lab[target] = 1
        return lab

    def prepare_target(self, key):
        """Mask labels of one object, and for a cut-off object the matching detections of the neighbour cameras."""
        ev = self.EVID[key]
        if ev['labels'] is None:
            ev['labels'] = self.visibility_labels(*key)
        if key in self.NB_EVID or not ev['obj_flag'].any() or not ev['grow'].get('truncated'):
            return
        compat = lambda p, q: p == q or (p in MC_FOUR_WHEEL and q in MC_FOUR_WHEEL)
        P = self.RAY_P[ev['obj_flag']]
        for n in self.nb_cams_of.get(self.cam, []):
            if n not in self.frames or n not in self.sam3:
                continue
            fn = self.frames[n]
            u, v, ok = _uv(fn, ego_to_cam_pts(ego_to_ego(P, self.frame, fn), fn))
            if ok.sum() < MC_NB_MIN_PTS:
                continue
            ui, vi = u[ok].astype(int), v[ok].astype(int)
            best = None
            for p2, dets in self.sam3[n].items():
                if not compat(p2, key[1]):
                    continue
                for j, d in enumerate(dets):
                    c_ = int(d['binary_mask'][vi, ui].sum())
                    if best is None or c_ > best[0]:
                        best = (c_, p2, j)
            if best and best[0] >= MC_NB_MIN_PTS and best[0] / ok.sum() >= MC_NB_MIN_SHARE:
                self.NB_EVID.setdefault(key, []).append(dict(cam=n, prompt=best[1], idx=best[2], n_pts=best[0],
                                                             labels=self.visibility_labels(n, best[1], best[2])))

    # -- SAM 3D's input: LDCM anchors --
    def same_points_anchors(self, model, frame, img_rgb, frame_sam3):
        """LDCM anchors: every object's selected + grown returns (glass kept), every anchor-sweep return outside all
        object masks; an object without a selection: its in-mask window returns (their cluster, else all)."""
        RP = self.RAY_P
        H, W = img_rgb.shape[:2]
        obj = np.zeros(len(RP), bool)
        for ev in self.EVID.values():
            obj |= ev['obj_flag'] | ev['grow'].get('flag_pre_glass', ev['obj_flag'])
        u_o, v_o, Z_o, _ = model._project_lidar(frame, img_rgb, RP[obj])
        u_a, v_a, Z_a, _ = model._project_lidar(frame, img_rgb, RP)
        am = model._any_mask_image(frame_sam3, H, W)
        bg = ~am[np.clip(np.round(v_a).astype(int), 0, H - 1), np.clip(np.round(u_a).astype(int), 0, W - 1)]
        extra = []
        for k, ev in self.EVID.items():
            if (ev['obj_flag'] | ev['grow'].get('flag_pre_glass', ev['obj_flag'])).any():
                ev['input_fallback'] = 'none'
                continue
            Pw = self._window_inmask(frame_sam3[k[1]][k[2]]['binary_mask'].astype(bool))
            ev['input_fallback'] = 'none_found'
            if len(Pw):
                keep = self.select_object_cluster(Pw, k[1])
                ok = keep is not None and keep.any()
                u_g, v_g, Z_g, _ = model._project_lidar(frame, img_rgb, Pw[keep] if ok else Pw)
                if u_g is not None and len(u_g):
                    extra.append((u_g, v_g, Z_g))
                    ev['input_fallback'] = 'window_cluster' if ok else 'window_raw'
        us, vs, Zs = [u_o, u_a[bg]], [v_o, v_a[bg]], [Z_o, Z_a[bg]]
        for u_g, v_g, Z_g in extra:
            us.append(u_g); vs.append(v_g); Zs.append(Z_g)
        return np.concatenate(us), np.concatenate(vs), np.concatenate(Zs), 'ldcm_same'


# ── SAM 3D Stage-1 hooks ───────────────────────────────────────────────────────────────────────────────────────────
class Stage1Hooks:
    """Access to SAM 3D Objects' Stage 1 (sparse structure): its latents, decoders and pose convention."""

    def __init__(self, obj_model):
        from pytorch3d.renderer import look_at_view_transform
        from pytorch3d.transforms import Transform3d, quaternion_to_matrix
        from sam3d_objects.data.dataset.tdfy.transforms_3d import compose_transform
        import sam3d_objects.data.dataset.tdfy.pose_target as pose_target
        self.Transform3d, self.q2m, self.compose_transform, self._pose_target = \
            Transform3d, quaternion_to_matrix, compose_transform, pose_target
        self.PIPE = obj_model._inference._pipeline
        self.GEN = self.PIPE.models['ss_generator']
        for p in self.GEN.parameters():
            p.requires_grad_(False)
        self.R_r3_to_p3d, _ = look_at_view_transform(eye=torch.tensor([[0., 0., -1.]]), at=torch.tensor([[0., 0., 0.]]),
                                                     up=torch.tensor([[0., -1., 0.]]))

    def recorder(self, post_ss):
        return _Stage1Recorder(self, post_ss)

    def local_to_r3(self, pose, device):
        sq = lambda t: t.reshape(-1, t.shape[-1])[:1].float()
        l2c = self.compose_transform(scale=sq(pose['scale']), rotation=self.q2m(sq(pose['rotation'])),
                                     translation=sq(pose['translation']))
        return l2c.compose(self.Transform3d(device=device).rotate(self.R_r3_to_p3d.to(device)).inverse())

    @contextlib.contextmanager
    def no_copy_pose_decoder(self):
        orig = self._pose_target.asdict
        self._pose_target.asdict = lambda o: {f.name: getattr(o, f.name) for f in dataclasses.fields(o)}
        try:
            yield
        finally:
            self._pose_target.asdict = orig

    def decode_x(self, x, ss_input):
        """Stage-1 latents -> occupancy logits (64^3) and pose (metric, with the point map's scale / shift)."""
        dec = self.PIPE.models['ss_decoder']
        sh = x['shape']
        with torch.autocast('cuda', dtype=self.PIPE.shape_model_dtype):
            logits = dec(sh.permute(0, 2, 1).contiguous().view(sh.shape[0], 8, 16, 16, 16))
        with self.no_copy_pose_decoder():
            pose = self.PIPE.pose_decoder(dict(x), scene_scale=ss_input.get('pointmap_scale'),
                                          scene_shift=ss_input.get('pointmap_shift'))
        return logits.float()[0, 0], pose


class _Stage1Recorder:
    """Within the block: records SAM 3D's Stage-1 input (ss_input) and latent names, and calls post_ss(out, self) on
    the Stage-1 output (before Stage 2)."""

    def __init__(self, H, post_ss):
        self.H, self.post_ss = H, post_ss
        self.ss_input, self.lat_keys = None, None

    def __enter__(self):
        GEN, PIPE = self.H.GEN, self.H.PIPE
        orig_dyn, orig_pre, orig_sss = GEN._generate_dynamics, PIPE.preprocess_image, PIPE.sample_sparse_structure

        def dyn(x_t, t, *a, **k):
            if self.lat_keys is None:
                self.lat_keys = list(x_t) if isinstance(x_t, dict) else ['shape']
            return orig_dyn(x_t, t, *a, **k)

        def pre(image, preprocessor, *a, **k):
            o = orig_pre(image, preprocessor, *a, **k)
            if preprocessor is PIPE.ss_preprocessor:
                self.ss_input = o
            return o

        def sss(*a, **k):
            out = orig_sss(*a, **k)
            return self.post_ss(out, self) if self.post_ss is not None else out

        GEN._generate_dynamics, PIPE.preprocess_image, PIPE.sample_sparse_structure = dyn, pre, sss
        return self

    def __exit__(self, *exc):
        for obj, name in ((self.H.GEN, '_generate_dynamics'), (self.H.PIPE, 'preprocess_image'),
                          (self.H.PIPE, 'sample_sparse_structure')):
            if name in vars(obj):
                delattr(obj, name)
        return False


# ── loss ───────────────────────────────────────────────────────────────────────────────────────────────────────────
def huber_t(x, delta=HUBER_DELTA):
    a = x.abs()
    return torch.where(a <= delta, 0.5 * a ** 2, delta * (a - 0.5 * delta))


def first_hit(p, valid):
    p = p * valid
    T = torch.cumprod(1 - p, dim=1)
    T_before = torch.cat([torch.ones_like(T[:, :1]), T[:, :-1]], 1)
    return p * T_before, T[:, -1]


def smooth_max(p, valid=None, tau=SMAX_TAU):
    z = p / tau
    if valid is not None:
        z = z.masked_fill(~valid, -1e4)
    w = torch.softmax(z, -1)
    out = (w * p).sum(-1)
    return out if valid is None else torch.where(valid.any(-1), out, torch.zeros_like(out))


def part_weights(terms):
    """Loss-part weights: L_cont ('obj_out') = max(L_depth, L_surf); all mask parts = the mask weight."""
    m = terms.get('mask', 0.0)
    return {**terms, 'obj_out': max(terms.get('obj', 0.0), terms.get('att', 0.0)),
            'mask_pos': m, 'mask_neg': m, 'mask_nb_pos': m, 'mask_nb_neg': m}


def _nearest(A, B, chunk=2048):
    return torch.cat([torch.cdist(A[j:j + chunk], B).argmin(1) for j in range(0, len(A), chunk)])


def sample_logits(logits, P_r3, T_r3_to_loc):
    L = T_r3_to_loc.transform_points(P_r3[None])[0]          # voxel axes = local axes
    g = (2 * L)[:, [2, 1, 0]].view(1, -1, 1, 1, 3)
    s = F.grid_sample(logits[None, None], g, align_corners=False, padding_mode='border').view(-1)
    inside = (L.abs() <= 0.5).all(1)
    return torch.where(inside, s, torch.full_like(s, -10.0)), L


def sample_occ(logits, P_r3, T_r3_to_loc):
    lg, L = sample_logits(logits, P_r3, T_r3_to_loc)
    inside = (L.abs() <= 0.5).all(1)
    return torch.sigmoid(lg / OCC_TEMP) * inside, L


class ObjectFit:
    """Evidence + loss + post-hoc fit of ONE object (key = (camera, prompt, idx)) in one frame."""

    def __init__(self, H, C: FrameEvidence, key, dev):
        self.H, self.C, self.key, self.dev = H, C, key, dev
        self.f = C.frames[key[0]]
        self.ev = C.EVID[key]
        self.log = {}
        self.posthoc_M = None                          # (4, 4) camera-frame transform of SAM 3D's mesh
        u, v, ok = _project_uv(self.f, C.RAY_P)        # returns in the mask or its ring (labels >= 0)
        self.in_lab = np.zeros(len(C.RAY_P), bool)
        self.in_lab[ok] = self.ev['labels'][v[ok].astype(int), u[ok].astype(int)] >= 0

    def cube_geom(self, pose):
        """SAM 3D's object cube: corners + centre in the camera frame, longest edge [m]."""
        with torch.no_grad(), torch.autocast('cuda', enabled=False):
            pose = {k: (v.float() if torch.is_tensor(v) else v) for k, v in pose.items()}
            Cn = torch.tensor(list(itertools.product((-0.5, 0.5), repeat=3)), dtype=torch.float32, device=self.dev)[None]
            Cc = self.H.local_to_r3(pose, self.dev).transform_points(Cn)[0].cpu().numpy().astype(np.float64)
        side = max(float(np.linalg.norm(Cc[j] - Cc[0])) for j in (1, 2, 4))
        return dict(corners=Cc, centre=Cc.mean(0), side=side)

    def _edge_px(self, K, side, depth):
        """Edge band [px] left out of the mask term: >= one voxel (cube edge / 64) at the depth, >= MASK_EDGE_PX."""
        return max(float(MASK_EDGE_PX), MASK_EDGE_VOX * float(K[0, 0]) * (side / 64) / max(float(depth), 1.0))

    @staticmethod
    def _tunnel_sets(lab, K, f32, edge_px):
        """Pixel rays of the mask (pos) and of the ring (neg), edge bands left out; all near the boundary (stride 2),
        up to MASK_NPIX more further inside / outside (fixed random choice)."""
        pos_core, neg_core = mask_bands(lab, edge_px)
        tgt = (lab == 1).astype(np.uint8)
        d_in = cv2.distanceTransform(tgt, cv2.DIST_L2, 3)
        d_out = cv2.distanceTransform(1 - tgt, cv2.DIST_L2, 3)
        H, W = lab.shape
        grid = np.zeros((H, W), bool)
        grid[::MASK_STRIDE, ::MASK_STRIDE] = True
        rng = np.random.default_rng(0)
        out = {}
        for name, core, dist in (('pos', pos_core, d_in), ('neg', neg_core, d_out)):
            near = core & (dist <= MASK_NEAR_PX) & grid
            ys_f, xs_f = np.nonzero(core & (dist > MASK_NEAR_PX))
            pk = rng.choice(len(ys_f), min(MASK_NPIX, len(ys_f)), replace=False) if len(ys_f) else np.array([], int)
            ys_n, xs_n = np.nonzero(near)
            ys, xs = np.concatenate([ys_n, ys_f[pk]]), np.concatenate([xs_n, xs_f[pk]])
            dirs = np.stack([xs, ys, np.ones(len(xs))], 1) @ np.linalg.inv(K).T
            out[name] = dict(dirs=f32(dirs), w=f32(np.ones(len(xs))), uv=f32(np.stack([xs, ys], 1)))
        return out

    def mask_evidence(self, f32, geom):
        return self._tunnel_sets(self.ev['labels'], self.f.K, f32,
                                 self._edge_px(self.f.K, geom['side'], geom['centre'][2]))

    def nb_mask_evidence(self, f32, geom):
        out = []
        for ent in self.C.NB_EVID.get(self.key, []):
            fn = self.C.frames[ent['cam']]
            R, t = cam_to_cam(fn, self.f)
            Vn = (geom['corners'] - t) @ R
            sets = self._tunnel_sets(ent['labels'], fn.K, f32, self._edge_px(fn.K, geom['side'], np.median(Vn[:, 2])))
            for nm in ('pos', 'neg'):
                sets[nm]['dirs'] = sets[nm]['dirs'] @ f32(R).T
            out.append(dict(cam=ent['cam'], o=f32(t), a=f32(R[:, 2]), **sets))
        return out

    def n_obj_returns(self):
        return int((self.ev['obj_flag'] & self.ev['ray_ok']).sum())

    def _see_through_beams(self, P_e, O_e, is_obj):
        """Beams through the (dilated) mask that end more than FREE_SEE_THROUGH_M behind the object (glass, gaps)."""
        ev = self.ev
        if ev.get('obj_range') is None:
            return np.zeros(len(P_e), bool)
        m = self.C.sam3[self.key[0]][self.key[1]][self.key[2]]['binary_mask'].astype(np.uint8)
        m = cv2.dilate(m, np.ones((2 * FREE_SEE_THROUGH_PX + 1,) * 2, np.uint8)).astype(bool)
        u, v, ok = _project_uv(self.f, P_e)
        inm = np.zeros(len(P_e), bool)
        inm[ok] = m[np.round(v[ok]).astype(int).clip(0, m.shape[0] - 1), np.round(u[ok]).astype(int).clip(0, m.shape[1] - 1)]
        rng = np.linalg.norm(P_e - O_e, axis=1)
        return inm & ~is_obj & (rng > ev['obj_range'] + FREE_SEE_THROUGH_M)

    def lidar_evidence(self, geom):
        """Beams through SAM 3D's cube + the object's returns (padded by BEAM_BOX_PAD), every beam whose return lands
        in the mask or its ring, and the object's returns; marched in MARCH_STEP steps where they pass that region."""
        C, frame, ev, dev = self.C, self.f, self.ev, self.dev
        f32 = lambda a: torch.as_tensor(np.asarray(a, np.float64), dtype=torch.float32, device=dev)
        Rc2e, tc2e = f32(frame.R_c2e), f32(frame.t_c2e)
        to_cam = lambda Pe: (Pe - tc2e) @ Rc2e
        V_ego = np.vstack([cam_to_ego_pts(geom['corners'], frame), C.RAY_P[ev['obj_flag']]])
        lo, hi = V_ego.min(0) - BEAM_BOX_PAD, V_ego.max(0) + BEAM_BOX_PAD
        sel = (rays_through_box(C.RAY_O, C.RAY_P, lo, hi) | ev['obj_flag'] | self.in_lab) & ev['ray_ok']
        P_e, O_e, is_obj = C.RAY_P[sel], C.RAY_O[sel], ev['obj_flag'][sel]
        st = self._see_through_beams(P_e, O_e, is_obj)
        P_e, O_e, is_obj = P_e[~st], O_e[~st], is_obj[~st]
        d = np.linalg.norm(P_e - O_e, axis=1)
        U = (P_e - O_e) / d[:, None]
        Us = np.where(np.abs(U) < 1e-12, 1e-12, U)
        t0, t1 = (lo - O_e) / Us, (hi - O_e) / Us
        t_entry, t_exit = np.minimum(t0, t1).max(1), np.maximum(t0, t1).min(1)
        t_in = np.maximum(np.where(is_obj, np.minimum(t_entry, d - MISS_DIST), t_entry), 1.0)
        t_out = np.where(is_obj, np.maximum(t_exit, d + MISS_DIST), np.minimum(t_exit, d))
        keep = t_out > t_in
        O_e, U, d, is_obj, t_in, t_out, P_e = O_e[keep], U[keep], d[keep], is_obj[keep], t_in[keep], t_out[keep], P_e[keep]
        K = int(min(400, np.ceil((t_out - t_in).max() / MARCH_STEP) + 1)) if len(d) else 1
        tt = t_in[:, None] + np.arange(K)[None] * MARCH_STEP
        valid = tt <= t_out[:, None]
        Pb = O_e[:, None, :] + U[:, None, :] * tt[..., None]
        return dict(dev=dev, mask=self.mask_evidence(f32, geom), mask_nb=self.nb_mask_evidence(f32, geom),
                    Pb=to_cam(f32(Pb.reshape(-1, 3))), tb=f32(tt), vb=torch.as_tensor(valid, device=dev),
                    db=f32(d), is_obj=torch.as_tensor(is_obj, device=dev), P_obj=to_cam(f32(P_e[is_obj])))

    def fit_loss(self, dec, E, pre=None, post=None):
        """Loss parts of the decoded object (dec = (logits, pose)) placed by pre / post transforms."""
        dev = E['dev']
        logits, pose = dec
        T = self.H.local_to_r3(pose, dev)
        if pre is not None:
            T = pre.compose(T)
        if post is not None:
            T = T.compose(post)
        Tinv = T.inverse()
        parts = {}
        if len(E['db']):
            p, Lb = sample_occ(logits, E['Pb'], Tinv)
            shp = E['vb'].shape
            p = p.view(shp)
            w, miss = first_hit(p, E['vb'])
            tb, db = E['tb'], E['db'][:, None]
            in_cube = ((Lb.abs() <= 0.5).all(1).view(shp) & E['vb']).any(1)
            o, b = E['is_obj'], ~E['is_obj'] & in_cube
            if o.any():
                parts['obj'] = ((w[o] * huber_t(tb[o] - db[o])).sum(1)
                                + miss[o] * huber_t(torch.tensor(MISS_DIST, device=dev))).mean()      # L_depth
                band = (tb[o] - db[o]).abs() <= ATT_BAND
                parts['att'] = (1 - smooth_max(p[o], band & E['vb'][o])).mean()                            # L_surf
            if b.any():
                parts['free'] = (w[b] * huber_t(torch.relu(db[b] - MC_FREE_MARGIN - tb[b]))).sum(1).mean()  # L_free
        if len(E['P_obj']):
            _, L0 = sample_logits(logits, E['P_obj'], Tinv)
            parts['obj_out'] = torch.relu(L0.abs() - 0.5).sum(1).mean()                                    # L_cont
        if E.get('mask'):                                                                                    # L_mask
            with torch.no_grad():
                corners = T.transform_points(torch.tensor(list(itertools.product((-0.5, 0.5), repeat=3)), device=dev,
                                                          dtype=torch.float32)[None])[0]
                ctr = T.transform_points(torch.zeros(1, 1, 3, device=dev))[0, 0]
            o0, a0 = torch.zeros(3, device=dev), torch.tensor([0.0, 0.0, 1.0], device=dev)
            views = [('', dict(o=o0, a=a0, **E['mask']))] + [('_nb', v) for v in E.get('mask_nb', [])]
            acc = {}
            for tag, vw in views:
                o, a = vw['o'], vw['a']
                with torch.no_grad():
                    sc = (corners - o) @ a
                    z0, z1 = sc.min().clamp_min(0.5), sc.max()
                if float(z1) <= float(z0):     # the cube lies entirely behind this camera
                    continue
                with torch.no_grad():
                    nz = int(min(400, float((z1 - z0) / MARCH_STEP) + 2))
                    zs = z0 + torch.arange(nz, device=dev, dtype=torch.float32) * MARCH_STEP
                    z_ctr = (ctr - o) @ a
                for name in ('neg', 'pos'):
                    M = vw[name]
                    if not len(M['w']):
                        continue
                    Q = (o + M['dirs'][:, None, :] * zs[None, :, None]).reshape(-1, 3)
                    lq, Lq = sample_logits(logits, Q, Tinv)
                    p = (torch.sigmoid(lq / OCC_TEMP) * (Lq.abs() <= 0.5).all(1)).view(len(M['w']), nz)
                    if name == 'neg':                  # ring rays must stay empty
                        num = (M['w'] * smooth_max(p)).sum()
                    else:                              # mask rays must hit the object (near their first hit)
                        with torch.no_grad():
                            w_, miss_ = first_hit(p, torch.ones_like(p, dtype=torch.bool))
                            hp = 1 - miss_
                            z_hit = (w_ * zs[None]).sum(1) / hp.clamp_min(1e-6)
                            ok = hp > 0.5
                            z_ref = torch.where(ok, z_hit, z_ctr.expand_as(z_hit))
                            if ok.any() and (~ok).any():
                                z_ref[~ok] = z_hit[ok][_nearest(M['uv'][~ok], M['uv'][ok])]
                            band = (zs[None] - z_ref[:, None]).abs() <= MASK_POS_BAND
                        num = (M['w'] * (1 - smooth_max(p * band))).sum()
                    k_ = f'mask{tag}_{name}'
                    n0, d0 = acc.get(k_, (0.0, 0.0))
                    acc[k_] = (n0 + num, d0 + M['w'].sum())
            for k_, (num, den) in acc.items():
                parts[k_] = num / den.clamp_min(1e-6)
        return parts

    def post_ss(self, out, rcd):
        """Hook on SAM 3D's Stage-1 output: run the fit (failure: SAM 3D's own placement is kept). Output unchanged."""
        try:
            self._posthoc(out, rcd)
        except Exception as e:
            self.posthoc_M = None
            self.log['fit_note'] = f'failed: {e}'
        return out

    def _pose_post(self, c, up, yaw, dt):
        """Turn by yaw about the vertical axis `up` through c, then shift by dt (row-vector 4x4)."""
        u = up / up.norm()
        z = torch.zeros_like(u[0])
        K = torch.stack([torch.stack([z, -u[2], u[1]]), torch.stack([u[2], z, -u[0]]), torch.stack([-u[1], u[0], z])])
        R = torch.eye(3, device=c.device) + torch.sin(yaw) * K + (1 - torch.cos(yaw)) * K @ K
        mt = torch.cat([torch.cat([R.T, torch.zeros(3, 1, device=c.device)], 1),
                        torch.cat([c - R @ c + dt, torch.ones(1, device=c.device)])[None]], 0)
        return self.H.Transform3d(matrix=mt[None])

    def _posthoc(self, out, rcd):
        H = self.H
        dev_ = out['coords'].device
        x = {k: out[k].detach().float() for k in rcd.lat_keys if k in out}
        with torch.no_grad(), torch.autocast('cuda', enabled=False):
            lg, pose = H.decode_x(x, rcd.ss_input)     # the latents are fixed: decode once
            dec = (lg.detach(), {k: (v.detach() if torch.is_tensor(v) else v) for k, v in pose.items()})
            T0 = H.local_to_r3(pose, dev_)
            ctr = T0.transform_points(torch.zeros(1, 1, 3, device=dev_))[0, 0]
            E = self.lidar_evidence(self.cube_geom(pose))
        w_ = part_weights(FIT_TERMS)
        up = torch.tensor(np.asarray(self.f.R_c2e, np.float64).T @ np.array([0.0, 0.0, 1.0]),
                          dtype=torch.float32, device=dev_)
        lo, hi = float(np.log(FIT_S_MIN)), float(np.log(FIT_S_MAX))
        n_obj = self.n_obj_returns()
        prior = FIT_PRIOR * max(1.0, FIT_PRIOR_N0 / max(n_obj, 1))
        s_log = torch.zeros(3, device=dev_, requires_grad=True)
        dt = torch.zeros(3, device=dev_, requires_grad=True)
        yaw = torch.tensor(0.0, device=dev_, requires_grad=True)
        opt = torch.optim.Adam([{'params': [s_log, dt], 'lr': FIT_LR}, {'params': [yaw], 'lr': FIT_LR_YAW}])
        best = None
        for it in range(FIT_ITERS + 1):
            with torch.enable_grad(), torch.autocast('cuda', enabled=False):
                parts = self.fit_loss(dec, E, pre=H.Transform3d(device=dev_).scale(s_log.exp()[None]),
                                      post=self._pose_post(ctr, up, yaw, dt))
                L = sum(w_.get(k, 0.0) * p_ for k, p_ in parts.items()) + prior * (s_log ** 2).sum()
            if best is None or float(L) < best[0]:
                best = (float(L), s_log.detach().clone(), dt.detach().clone(), yaw.detach().clone(), it)
            if it == FIT_ITERS:
                break
            opt.zero_grad(); L.backward(); opt.step()
            with torch.no_grad():
                s_log.clamp_(lo, hi)
        L_b, s_b, dt_b, yaw_b, it_b = best
        with torch.no_grad(), torch.autocast('cuda', enabled=False):
            # camera -> object axes -> per-axis scale -> camera -> turn + shift
            M = T0.inverse().compose(H.Transform3d(device=dev_).scale(s_b.exp()[None])).compose(T0) \
                .compose(self._pose_post(ctr, up, yaw_b, dt_b))
            self.posthoc_M = M.get_matrix()[0].detach().cpu()
        self.log.update(n_obj=n_obj, fit_prior=prior, fit_loss=L_b, fit_best_iter=it_b, fit_scale=s_b.exp().tolist(),
                        fit_shift_m=float(dt_b.norm()), fit_yaw_deg=float(torch.rad2deg(yaw_b)))

    def apply_posthoc(self, V):
        """SAM 3D's mesh (camera frame) -> the fitted mesh. Without a fit: unchanged."""
        if self.posthoc_M is None:
            return V
        M = self.posthoc_M.double().numpy()            # pytorch3d row-vector convention: p' = p @ M[:3, :3] + M[3, :3]
        return (np.asarray(V, np.float64) @ M[:3, :3] + M[3, :3]).astype(np.float32)


# ── per frame (pipeline entry point) ───────────────────────────────────────────────────────────────────────────────
@contextlib.contextmanager
def _patched(obj, name, fn):
    """Instance attribute obj.name = fn for the block; the previous instance attribute (if any) is restored."""
    had, prev = name in vars(obj), vars(obj).get(name)
    setattr(obj, name, fn)
    try:
        yield
    finally:
        if had:
            setattr(obj, name, prev)
        else:
            delattr(obj, name)


class MEGRAObjects:
    """
    Object stage of one camera frame: g = MEGRAObjects(obj_model); g.run_frame(...) -> list of result dicts in SAM3
    order (same format as SAM3DObjectsModel.run_frame), vertices = the fitted mesh.
    """

    def __init__(self, obj_model, classes=DEFAULT_CLASSES):
        self.M, self.classes = obj_model, tuple(classes)
        self.H = Stage1Hooks(obj_model)

    @contextlib.contextmanager
    def _ldcm_input(self, C):
        """SAM 3D's input for every object of this frame: the evidence's anchors, ONE LDCM pass per anchor set."""
        M, memo = self.M, {}
        ldcm = M._compute_dense_ldcm_pointmap

        def ldcm_memo(img_rgb, K, u, v, Z):
            k = (img_rgb.shape, np.asarray(K).tobytes(), len(u), float(np.sum(u)), float(np.sum(Z)))
            if k not in memo:
                memo[k] = ldcm(img_rgb, K, u, v, Z)
            return memo[k]

        anchors = lambda frame, img_rgb, pts_ego, pts_ego_full, frame_sam3: \
            C.same_points_anchors(M, frame, img_rgb, frame_sam3)
        with _patched(M, '_build_completion_anchors', anchors), _patched(M, '_compute_dense_ldcm_pointmap', ldcm_memo):
            yield

    def _run_object(self, C, frame, frame_sam3, pts_ng, pts_full, prompt, idx, dev):
        """-> the object's result with the fitted mesh, or None."""
        key = (C.cam, prompt, idx)
        C.prepare_target(key)
        og = ObjectFit(self.H, C, key, dev)
        with self.H.recorder(post_ss=og.post_ss):
            res = self.M.run_frame(frame, frame_sam3, pts_ng, only={(prompt, idx)}, pts_ego_full=pts_full)
        if not res:
            return None
        r = res[0]
        r['vertices'] = og.apply_posthoc(np.asarray(r['vertices'], np.float32))
        r['fit'] = dict(og.log, input_fallback=C.EVID[key].get('input_fallback'),
                        truncated=bool(C.EVID[key]['grow'].get('truncated')),
                        n_nb_views=len(C.NB_EVID.get(key, [])))
        return r

    def run_frame(self, frame, frame_sam3, pts_ng, pts_full, *, nusc, ego_kw, windows, nb_frames, nb_sam3,
                  nb_cams_of, sel_eps, sel_min_samples, erode_px, grow_eps, pts_fb_fn=None):
        """Every object detection of the frame runs SAM 3D once: objects of `classes` with the fit, any other object
        class (and a failed fitted run, or a frame without LiDAR) plain."""
        objs = [(p, i) for p, t in self.M.prompts.items() if t == 'objects' for i in range(len(frame_sam3.get(p, [])))]
        targets = [k for k in objs if k[0] in self.classes]
        out = {}

        def plain(keys, why):
            if keys:
                for r in self.M.run_frame(frame, frame_sam3, pts_ng, only=set(keys), pts_ego_full=pts_full):
                    r['fit'] = dict(fallback=why)
                    out[(r['prompt'], r['sam3_index'])] = r

        plain([k for k in objs if k not in targets], 'class not fitted')
        C = None
        if targets and pts_ng is not None:
            C = FrameEvidence(frame, frame_sam3, self.M.prompts, sel_eps, sel_min_samples, erode_px, grow_eps, nusc,
                              ego_kw, pts_ng, windows, objs, nb_frames, nb_sam3, nb_cams_of, pts_fb_fn=pts_fb_fn)
        if C is None or not C.ok:
            plain(targets, 'no LiDAR in this frame')
            return [out[k] for k in objs if k in out]
        dev = torch.device(self.M.device)
        failed = []
        print(f'    frame {frame.frame_idx}: {len(targets)} objects', flush=True)
        with self._ldcm_input(C):
            for j, (prompt, idx) in enumerate(targets, 1):
                t0 = time.time()
                try:
                    r = self._run_object(C, frame, frame_sam3, pts_ng, pts_full, prompt, idx, dev)
                except Exception as e:
                    print(f'    [fit] {prompt} #{idx}: failed ({e}) -> plain SAM 3D')
                    r = None
                if r is None:
                    failed.append((prompt, idx))
                    continue
                g = r['fit']
                print(f'      {j:>2}/{len(targets)} {prompt} #{idx}: {g.get("n_obj", 0)} returns, start depth: '
                      f'{g.get("input_fallback")}' + (', fit failed' if 'fit_note' in g else '')
                      + f'  {time.time() - t0:.0f} s', flush=True)
                out[(prompt, idx)] = r
        plain(failed, 'fitted run failed')
        return [out[k] for k in objs if k in out]
