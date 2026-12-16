"""
LiDAR utilities: loading nuScenes-format sweeps (.pcd.bin, 5 float32 per point: x, y, z, intensity, ring), the ego-body
filter, ego-motion compensation into a camera's ego pose, TerraSeg ground masks, camera projection and the in-mask
return selection (DBSCAN on x, y).

Every cloud is compensated into the ego pose of the CAMERA's timestamp (frame.R_e2g / t_e2g): LiDAR sensor -> sweep
ego -> global -> camera-time ego. The ego-body filter and TerraSeg run on each sweep in its own ego frame.
"""
from __future__ import annotations
from typing import List, Optional, Tuple
import numpy as np

def filter_lidar_pts(
    pts_ego: np.ndarray,
    use_ego_body_filter: bool = True,
    ego_box_half_x: float = 4.0,
    ego_box_half_y: float = 1.5,
    ego_box_z_min: float = 0.5,
    ego_box_z_max: float = 2.5,
) -> np.ndarray:
    """
    Ego-body exclusion filter -- the only LiDAR pre-filter in the pipeline.

    Removes returns that hit the ego vehicle's own roof, windshield, and LiDAR
    mount hardware.  These appear at a fixed position in ego space and form a
    dense horizontal strip after sweep aggregation, which can dominate the clustering
    when an object happens to overlap that region.  Only points inside the box
    *and* within the Z band are removed:
        |x| < ego_box_half_x  AND  |y| < ego_box_half_y
        AND  ego_box_z_min < z < ego_box_z_max
    (The Z band preserves close ground-level returns and tall objects above.)

    Must be applied in the ego frame of the sweep the points came from (the
    vehicle is at the origin there) -- both aggregation loaders below do this
    per sweep, before any transform into the anchor frame.

    Parameters
    ----------
    pts_ego           : (N, 3) float  ego-frame XYZ
    use_ego_body_filter : bool         enable ego-body box filter
    ego_box_half_x    : float         half-length fore/aft [m]
    ego_box_half_y    : float         half-width left/right [m]
    ego_box_z_min     : float         lower Z cutoff of ego box [m]
    ego_box_z_max     : float         upper Z cutoff of ego box [m]

    Returns
    -------
    pts_ego_filtered : (M, 3) float  filtered point cloud (M <= N)
    """
    if not use_ego_body_filter:
        return pts_ego
    in_ego_box = (
        (np.abs(pts_ego[:, 0]) < ego_box_half_x) &
        (np.abs(pts_ego[:, 1]) < ego_box_half_y) &
        (pts_ego[:, 2] > ego_box_z_min) &
        (pts_ego[:, 2] < ego_box_z_max)
    )
    return pts_ego[~in_ego_box]


def select_dbscan_xy(pts_ego_inmask, eps_xy, min_samples=2):
    """
    In-mask return selection (as VESPA's cluster denoising, with eps tuned per class): DBSCAN on the ego
    x, y of the in-mask returns (scan lines of one object fall together in BEV), the biggest cluster; if every return is
    noise, the closest return. keep (N,) bool, or None without returns.
    """
    from sklearn.cluster import DBSCAN
    P = np.asarray(pts_ego_inmask, dtype=np.float64)
    if len(P) == 0:
        return None
    labels = DBSCAN(eps=float(eps_xy), min_samples=int(min_samples)).fit_predict(P[:, :2])
    if (labels >= 0).any():
        return labels == np.argmax(np.bincount(labels[labels >= 0]))
    keep = np.zeros(len(P), dtype=bool)
    keep[np.argmin(np.linalg.norm(P, axis=1))] = True
    return keep


def _walk_lidar_tokens(nusc, anchor_token: str, n_before: int, n_after: int) -> List[Tuple[int, str]]:
    """
    Walk the nuScenes sample_data linked list around an anchor LiDAR sweep.

    Skips sweeps that share the same file path as already-seen sweeps (handles
    ECP where adjacent entries sometimes point to the same .bin file).

    Parameters
    ----------
    nusc         : NuScenes instance
    anchor_token : sample_data token of the anchor (keyframe-aligned) LiDAR sweep
    n_before     : maximum number of sweeps to collect before the anchor
    n_after      : maximum number of sweeps to collect after the anchor

    Returns
    -------
    tokens : list of (rel_idx, token) tuples in chronological order.
             rel_idx = 0 for anchor, negative for before, positive for after.
    """
    anchor_path = nusc.get_sample_data_path(anchor_token)
    seen_paths  = {anchor_path}

    # Collect sweeps before anchor (walk backward).
    backward = []
    tok = nusc.get('sample_data', anchor_token)['prev']
    while tok and len(backward) < n_before:
        path = nusc.get_sample_data_path(tok)
        if path not in seen_paths:
            backward.append(tok)
            seen_paths.add(path)
        tok = nusc.get('sample_data', tok)['prev']

    tokens: List[Tuple[int, str]] = []
    for i, t in enumerate(reversed(backward)):
        tokens.append((-(len(backward) - i), t))
    tokens.append((0, anchor_token))

    # Collect sweeps after anchor (walk forward).
    count = 0
    tok   = nusc.get('sample_data', anchor_token)['next']
    while tok and count < n_after:
        path = nusc.get_sample_data_path(tok)
        if path not in seen_paths:
            count += 1
            tokens.append((count, tok))
            seen_paths.add(path)
        tok = nusc.get('sample_data', tok)['next']

    return tokens


def _load_sweep_own_frame(nusc, tok: str):
    """
    Load one LiDAR sweep in ITS OWN ego frame (vehicle at the origin at that
    sweep's own timestamp) -- i.e. before any transform toward the anchor frame.

    This is the frame TerraSeg must see (its height/range features are relative to
    the scan's own sensor origin), and the frame the ego-body filter must run in.

    Returns
    -------
    pts_ego_sw : (N, 3) float64  points in the sweep's own ego frame
    R_e2g_sw   : (3, 3) float64  rotation  sweep ego -> global
    t_e2g_sw   : (3,)   float64  translation sweep ego -> global
    """
    from pyquaternion import Quaternion as _Quaternion

    sd       = nusc.get('sample_data', tok)
    lid_cal  = nusc.get('calibrated_sensor', sd['calibrated_sensor_token'])
    ego_pose = nusc.get('ego_pose', sd['ego_pose_token'])
    lid_path = nusc.get_sample_data_path(tok)

    R_l2e    = _Quaternion(lid_cal['rotation']).rotation_matrix.astype(np.float64)
    t_l2e    = np.array(lid_cal['translation'], dtype=np.float64)
    R_e2g_sw = _Quaternion(ego_pose['rotation']).rotation_matrix.astype(np.float64)
    t_e2g_sw = np.array(ego_pose['translation'], dtype=np.float64)

    pts_raw    = np.fromfile(lid_path, dtype=np.float32).reshape(-1, 5)[:, :3].astype(np.float64)
    pts_ego_sw = (R_l2e @ pts_raw.T).T + t_l2e
    return pts_ego_sw, R_e2g_sw, t_e2g_sw


def _sweep_ego_to_anchor(
    pts_ego_sw: np.ndarray, R_e2g_sw: np.ndarray, t_e2g_sw: np.ndarray,
    R_e2g_anchor: np.ndarray, t_e2g_anchor: np.ndarray,
) -> np.ndarray:
    """Sweep ego -> global -> anchor ego (ego-motion compensation)."""
    pts_global = (R_e2g_sw @ pts_ego_sw.T).T + t_e2g_sw
    return (R_e2g_anchor.T @ (pts_global - t_e2g_anchor).T).T


def _load_sweep_ego(
    nusc, tok: str, R_e2g_anchor: np.ndarray, t_e2g_anchor: np.ndarray,
    use_ego_body_filter: bool = True,
    ego_box_half_x: float = 4.0,
    ego_box_half_y: float = 1.5,
    ego_box_z_min: float = 0.5,
    ego_box_z_max: float = 2.5,
) -> np.ndarray:
    """
    Load one LiDAR sweep and transform it into the anchor ego frame.

    Chain: LiDAR sensor -> sweep ego -> (ego-body filter) -> global -> anchor ego.

    The ego-body filter is applied in the sweep's own ego frame (vehicle always
    at the origin) before the global transform, so ego-body returns are removed
    regardless of the temporal offset between this sweep and the anchor.

    Returns
    -------
    pts_ego_anc : (N, 3) float64 in anchor ego frame
    """
    pts_ego_sw, R_e2g_sw, t_e2g_sw = _load_sweep_own_frame(nusc, tok)
    pts_ego_sw = filter_lidar_pts(
        pts_ego_sw, use_ego_body_filter=use_ego_body_filter,
        ego_box_half_x=ego_box_half_x, ego_box_half_y=ego_box_half_y,
        ego_box_z_min=ego_box_z_min, ego_box_z_max=ego_box_z_max,
    )
    return _sweep_ego_to_anchor(pts_ego_sw, R_e2g_sw, t_e2g_sw, R_e2g_anchor, t_e2g_anchor)


def load_lidar_pts_aggregated(
    nusc, frame, n_before: int, n_after: int,
    use_ego_body_filter: bool = True,
    ego_box_half_x: float = 4.0,
    ego_box_half_y: float = 1.5,
    ego_box_z_min: float = 0.5,
    ego_box_z_max: float = 2.5,
) -> Optional[np.ndarray]:
    """
    FULL multi-sweep aggregation (ground INCLUDED) around the anchor frame.

    All sweeps are ego-motion compensated to the anchor ego frame before
    concatenation.  The ego-body filter is applied per-sweep in each sweep's own
    ego frame (and in the single-sweep fallbacks, so every path is filtered).

    n_before = n_after = 0 gives the anchor sweep alone, still compensated into the frame's ego pose (the CAMERA's
    timestamp), exactly as `load_lidar_rays` (nuScenes LiDAR and camera timestamps differ: uncompensated, the sweep
    would be off by up to ~0.6 m when driving). Falls back to the uncompensated single sweep only when the frame has
    no lidar_sd_token.

    Returns
    -------
    pts_ego : (N, 3) float64 aggregated point cloud in anchor ego frame,
              or None if no LiDAR available for this frame.
    """
    _filter_kw = dict(
        use_ego_body_filter=use_ego_body_filter,
        ego_box_half_x=ego_box_half_x,
        ego_box_half_y=ego_box_half_y,
        ego_box_z_min=ego_box_z_min,
        ego_box_z_max=ego_box_z_max,
    )

    if frame.lidar_sd_token is None:   # no sweep chain: plain single sweep (no compensation possible)
        pts = load_lidar_pts(frame)
        return None if pts is None else filter_lidar_pts(pts, **_filter_kw)

    sweep_tokens = _walk_lidar_tokens(nusc, frame.lidar_sd_token, n_before, n_after)
    all_pts = [
        _load_sweep_ego(nusc, tok, frame.R_e2g, frame.t_e2g, **_filter_kw)
        for _, tok in sweep_tokens
    ]
    return np.concatenate(all_pts, axis=0)


def load_lidar_rays(
    nusc, frame, n_before: int, n_after: int,
    use_ego_body_filter: bool = True,
    ego_box_half_x: float = 4.0,
    ego_box_half_y: float = 1.5,
    ego_box_z_min: float = 0.5,
    ego_box_z_max: float = 2.5,
):
    """
    Same points as `load_lidar_pts_aggregated` (ground INCLUDED, ego-body filtered, anchor ego frame), plus where each
    one was measured from -- so every return is a ray origin -> point, also after ego-motion compensation.

    The origin of sweep k is that sweep's LiDAR position (t_l2e in its own ego frame) carried into the anchor frame
    by the same sweep-ego -> global -> anchor-ego transform as its points. Only the SENSOR motion is compensated:
    free space seen by a non-anchor sweep is true at that sweep's time, so near a moving object it can contradict
    the anchor-time scene (use rel_idx == 0 there).

    n_before = n_after = 0 gives the anchor sweep alone, but -- unlike `load_lidar_pts` / the single-sweep fallback
    of `load_lidar_pts_aggregated` -- still compensated into the frame's ego pose (frame.R_e2g, the CAMERA's
    timestamp). On nuScenes the LiDAR and camera timestamps differ, which is ~0.3 m of ego motion when driving;
    the uncompensated single sweep is offset from the cameras by exactly that.

    Returns
    -------
    pts_ego   : (N, 3) float64  points, anchor ego frame          (None if the frame has no LiDAR)
    sweep_idx : (N,)   int32    index into `origins` / `rel_idx` of the sweep each point came from
    origins   : (S, 3) float64  LiDAR origin of each sweep, anchor ego frame
    rel_idx   : (S,)   int32    sweep offset from the anchor (0 = anchor, <0 before, >0 after)
    """
    _filter_kw = dict(
        use_ego_body_filter=use_ego_body_filter,
        ego_box_half_x=ego_box_half_x,
        ego_box_half_y=ego_box_half_y,
        ego_box_z_min=ego_box_z_min,
        ego_box_z_max=ego_box_z_max,
    )
    if frame.lidar_sd_token is None:   # no sweep chain: plain single sweep (no compensation possible)
        pts = load_lidar_pts(frame)
        if pts is None:
            return None, None, None, None
        pts = filter_lidar_pts(pts, **_filter_kw)
        return (pts, np.zeros(len(pts), np.int32),
                np.asarray(frame.t_l2e, np.float64)[None], np.zeros(1, np.int32))

    pts_all, idx_all, origins, rel = [], [], [], []
    for k, (rel_idx, tok) in enumerate(_walk_lidar_tokens(nusc, frame.lidar_sd_token, n_before, n_after)):
        pts_ego_sw, R_e2g_sw, t_e2g_sw = _load_sweep_own_frame(nusc, tok)
        pts_ego_sw = filter_lidar_pts(pts_ego_sw, **_filter_kw)
        sd = nusc.get('sample_data', tok)
        t_l2e_sw = np.array(nusc.get('calibrated_sensor', sd['calibrated_sensor_token'])['translation'], np.float64)
        pts_all.append(_sweep_ego_to_anchor(pts_ego_sw, R_e2g_sw, t_e2g_sw, frame.R_e2g, frame.t_e2g))
        origins.append(_sweep_ego_to_anchor(t_l2e_sw[None], R_e2g_sw, t_e2g_sw, frame.R_e2g, frame.t_e2g)[0])
        idx_all.append(np.full(len(pts_ego_sw), k, np.int32))
        rel.append(rel_idx)
    return (np.concatenate(pts_all, axis=0), np.concatenate(idx_all),
            np.stack(origins), np.asarray(rel, np.int32))


def nonground_mask_aggregated(
    nusc, frame, n_before: int, n_after: int, ground_filter,
    use_ego_body_filter: bool = True,
    ego_box_half_x: float = 4.0,
    ego_box_half_y: float = 1.5,
    ego_box_z_min: float = 0.5,
    ego_box_z_max: float = 2.5,
) -> Optional[np.ndarray]:
    """
    TerraSeg's per-sweep labels as a (N,) bool mask (True = non-ground) aligned row for row with
    `load_lidar_pts_aggregated(nusc, frame, ...)`, so that  full[mask]  is the ground-free cloud.

    Same sweeps, same order, same per-sweep ego-body filter, and TerraSeg sees each sweep in its own
    ego frame (PTv3 was trained on single scans) -- but no anchor transform is applied,
    so the mask does NOT depend on the anchor. That matters because the anchor is the ego pose at the
    CAMERA's timestamp (frame.R_e2g/t_e2g): on nuScenes the six cameras of one keyframe fire up to ~35 ms
    apart, so a ground-free cloud cached in one camera's anchor is off by the ego motion in between
    (up to ~0.5 m) when another camera reuses it. The mask can be shared across cameras; each camera
    applies it to its own full cloud.
    """
    _filter_kw = dict(
        use_ego_body_filter=use_ego_body_filter,
        ego_box_half_x=ego_box_half_x,
        ego_box_half_y=ego_box_half_y,
        ego_box_z_min=ego_box_z_min,
        ego_box_z_max=ego_box_z_max,
    )

    if frame.lidar_sd_token is None or (n_before == 0 and n_after == 0):
        pts = load_lidar_pts(frame)
        if pts is None:
            return None
        return ground_filter.segment(filter_lidar_pts(pts, **_filter_kw))

    masks = []
    for _, tok in _walk_lidar_tokens(nusc, frame.lidar_sd_token, n_before, n_after):
        pts_ego_sw, _, _ = _load_sweep_own_frame(nusc, tok)
        masks.append(ground_filter.segment(filter_lidar_pts(pts_ego_sw, **_filter_kw)))
    return np.concatenate(masks, axis=0)


def load_lidar_pts(frame) -> Optional[np.ndarray]:
    """
    Load the full LiDAR sweep for a frame into ego frame coordinates.

    Parameters
    ----------
    frame : FrameRecord  (needs lidar_path, R_l2e, t_l2e)

    Returns
    -------
    pts_ego : (N, 3) float64  ego-frame XYZ, or None if no LiDAR available
    """
    if frame.lidar_path is None or frame.R_l2e is None:
        return None
    pts_raw = np.fromfile(frame.lidar_path, dtype=np.float32).reshape(-1, 5)[:, :3]
    return (frame.R_l2e @ pts_raw.astype(np.float64).T).T + frame.t_l2e


def project_lidar_to_camera(
    frame, pts_ego: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]:
    """
    Project ego-frame LiDAR points into the camera, keeping only visible points.

    Parameters
    ----------
    frame    : FrameRecord  (needs K, R_c2e, t_c2e, img_path)
    pts_ego  : (N, 3) float64  full LiDAR sweep in ego frame

    Returns
    -------
    pts_ego_vis : (M, 3) float32  ego-frame coords of visible points
    u_vis       : (M,)   float32  pixel column
    v_vis       : (M,)   float32  pixel row
    Z_vis       : (M,)   float32  camera-space depth [m]
    H, W        : int    image height and width
    """
    from PIL import Image as _PIL
    with _PIL.open(frame.img_path) as _img:
        W, H = _img.size

    pts_cam = (frame.R_c2e.T @ (pts_ego - frame.t_c2e).T).T
    Z_cam   = pts_cam[:, 2]
    front   = Z_cam > 0

    fx, fy, cx, cy = frame.K[0, 0], frame.K[1, 1], frame.K[0, 2], frame.K[1, 2]
    u_proj = pts_cam[front, 0] / Z_cam[front] * fx + cx
    v_proj = pts_cam[front, 1] / Z_cam[front] * fy + cy
    in_img = (u_proj >= 0) & (u_proj < W) & (v_proj >= 0) & (v_proj < H)

    pts_ego_vis = pts_ego[front][in_img].astype(np.float32)
    u_vis       = u_proj[in_img].astype(np.float32)
    v_vis       = v_proj[in_img].astype(np.float32)
    Z_vis       = pts_cam[front][in_img][:, 2].astype(np.float32)

    return pts_ego_vis, u_vis, v_vis, Z_vis, H, W
