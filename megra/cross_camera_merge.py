"""
Cross-camera duplicate suppression.

Two adjacent cameras often both see an object near their shared border. Per adjacent camera pair and keyframe, the
border candidates (mask within `border_threshold` of the image width from the shared edge) of compatible classes are
matched greedily by BEV box overlap (intersection / area of the smaller box, footprints in the global frame, since
each camera has its own ego pose), overlap >= `bev_overlap_thresh`. Of a matched pair the detection with the smaller
SAM3 mask is dropped. All settings: config section cross_camera_merge.
"""
from typing import Dict, List, Tuple

import numpy as np
from shapely.geometry import Polygon as _ShapelyPolygon


def _bev_overlap(corners_a: np.ndarray, corners_b: np.ndarray) -> float:
    """BEV overlap / area of the smaller footprint of two boxes ((8, 3) corners, global frame)."""
    poly_a = _ShapelyPolygon(corners_a[:, :2]).convex_hull
    poly_b = _ShapelyPolygon(corners_b[:, :2]).convex_hull
    smaller = min(poly_a.area, poly_b.area)
    if smaller < 1e-6:
        return 0.0
    return float(poly_a.intersection(poly_b).area / smaller)


def _corners_global(r: dict, frame, kind: str) -> np.ndarray:
    """Box corners in the global frame (person boxes are in the camera frame, object boxes in the ego frame)."""
    corners = np.array(r['obb_corners'], dtype=np.float64)
    if kind == 'body':
        corners = (frame.R_c2e @ corners.T).T + frame.t_c2e
    return (frame.R_e2g @ corners.T).T + frame.t_e2g


def _compatible(a: str, b: str, groups: List[set]) -> bool:
    return a == b or any(a in g and b in g for g in groups)


def _label(r: dict) -> str:
    return r.get('prompt', 'pedestrian')


def cross_camera_merge(people_all: Dict[str, dict], objs_all: Dict[str, dict], frames_per_cam: Dict[str, list],
                       cfg) -> Tuple[Dict, Dict]:
    """people_all / objs_all: {cam: {sample_token: [result dicts with boxes]}} -> the same with duplicates removed."""
    border = float(cfg.border_threshold)
    thresh = float(cfg.bev_overlap_thresh)
    groups = [set(g) for g in cfg.compatible_class_groups]
    pairs = [tuple(p) for p in cfg.adjacent_cam_pairs]
    by_tok = {cam: {f.sample_token: f for f in frames} for cam, frames in frames_per_cam.items()}
    tokens = [f.sample_token for f in next(iter(frames_per_cam.values()))]
    res = {'body': people_all, 'object': objs_all}
    total = 0
    for tok in tokens:
        suppress = set()                               # (cam, kind, index)
        for cam_l, cam_r in pairs:
            if cam_l not in by_tok or cam_r not in by_tok:
                continue
            f_l, f_r = by_tok[cam_l][tok], by_tok[cam_r][tok]
            W_l, W_r = f_l.img_width or int(f_l.K[0, 2] * 2), f_r.img_width or int(f_r.K[0, 2] * 2)
            cands = {}
            for side, cam, W in (('l', cam_l, W_l), ('r', cam_r, W_r)):
                cands[side] = []
                for kind in ('body', 'object'):
                    for j, r in enumerate(res[kind].get(cam, {}).get(tok, [])):
                        if (cam, kind, j) in suppress or r.get('binary_mask') is None:
                            continue
                        xs = np.where(r['binary_mask'])[1]
                        if len(xs) and (xs.max() / W >= 1.0 - border if side == 'l' else xs.min() / W <= border):
                            cands[side].append((kind, j, r))
            if not cands['l'] or not cands['r']:
                continue
            scored = []
            for li, (lk, _, lr) in enumerate(cands['l']):
                for ri, (rk, _, rr) in enumerate(cands['r']):
                    if _compatible(_label(lr), _label(rr), groups):
                        scored.append((_bev_overlap(_corners_global(lr, f_l, lk), _corners_global(rr, f_r, rk)), li, ri))
            scored.sort(key=lambda x: -x[0])
            used_l, used_r = set(), set()
            for ov, li, ri in scored:
                if ov < thresh:
                    break
                if li in used_l or ri in used_r:
                    continue
                used_l.add(li)
                used_r.add(ri)
                (lk, lj, lr), (rk, rj, rr) = cands['l'][li], cands['r'][ri]
                if int(lr['binary_mask'].sum()) >= int(rr['binary_mask'].sum()):
                    suppress.add((cam_r, rk, rj))
                else:
                    suppress.add((cam_l, lk, lj))
        for kind, d in res.items():
            for cam in d:
                if tok in d[cam]:
                    n0 = len(d[cam][tok])
                    d[cam][tok] = [r for j, r in enumerate(d[cam][tok]) if (cam, kind, j) not in suppress]
                    total += n0 - len(d[cam][tok])
    print(f'Cross-camera merge: {total} duplicate(s) removed over {len(tokens)} keyframe(s).')
    return people_all, objs_all
