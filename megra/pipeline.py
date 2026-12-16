"""
MeGRA pipeline orchestrator: stage-batched model loading with per-frame checkpoints.

Per camera (stages 1-4 run for every camera first, because stage 5 reads the neighbour cameras' SAM3 masks):
  1. SAM3 segmentation        text prompts per class; cross-class dedup by mask IoU
  2. SAM3 window masks        'window' / 'car window' (glass handling of the object evidence)
  3. TerraSeg ground masks    per sweep, in the sweep's own ego frame: the anchor sweep, and the window of
                              neighbouring sweeps (the fallback of objects without anchor-sweep returns)
  4. SAM 3D Body              one person per SAM3 pedestrian mask (mask prompt), the model's own placement
Then per camera:
  5. SAM 3D Objects + fit     LDCM point map, SAM 3D Objects, post-hoc fit to the LiDAR and masks (models/posthoc_fit.py)
  6. person depth             projective ICP of each body mesh along its own camera ray onto its LiDAR returns
  7. boxes                    pedestrians: box along the body's facing direction; objects: gravity-aligned PCA box of
                              the mesh; rider merge (a person inside a bicycle / motorcycle footprint)
Finally:
  8. cross-camera merge       duplicates of one object in two adjacent cameras: the one with the smaller mask is dropped

Checkpoints: <cache_dir>/<camera>/<stage>__<hash>/<sample_token>.pkl.gz, TerraSeg masks in
<cache_dir>/_lidar/ngmask__<hash>/<sample_token>.npy. Each stage folder name carries a hash of the settings it depends
on, so a changed setting recomputes that stage; a resumed run skips everything already done.
"""
import gzip
import hashlib
import json
import os
import pickle
import time
import zlib
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Optional

import numpy as np
import torch

from .fitting.obb import compute_obb_gravity_aligned, compute_obb_pedestrian, disambiguate_yaw
from .fitting.person_icp import icp_translate
from .models.posthoc_fit import MEGRAObjects, window_segmentor
from .models.sam3_segmentor import SAM3Segmentor
from .models.sam3d_body import SAM3DBodyModel
from .models.sam3d_objects import SAM3DObjectsModel
from .orientation.pedestrian import facing_direction
from .utils.lidar import load_lidar_pts_aggregated, nonground_mask_aggregated, project_lidar_to_camera, select_dbscan_xy
from .utils.meshes import attach_full_obbs, slim_object_results
from .utils.terraseg import TerraSegGroundFilter


class _LogProgress:
    """One log line per finished item (instead of a tqdm bar, which becomes one long line in a job log)."""

    def __init__(self, iterable, desc=''):
        self.it, self.desc = list(iterable), desc

    def __iter__(self):
        if not self.it:
            return
        t_all = []
        for k, x in enumerate(self.it, 1):
            t0 = time.time()
            yield x
            t_all.append(time.time() - t0)
            left = (len(self.it) - k) * (sum(t_all) / len(t_all))
            print(f'    {self.desc} {k}/{len(self.it)}  {t_all[-1]:.0f} s'
                  + (f'  (about {left / 60:.0f} min left)' if k < len(self.it) else '  (done)'), flush=True)


# ── config / checkpoint helpers ────────────────────────────────────────────────────────────────────────────────────

def _to_plain(x):
    if isinstance(x, SimpleNamespace):
        return {k: _to_plain(v) for k, v in vars(x).items()}
    if isinstance(x, dict):
        return {str(k): _to_plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_to_plain(v) for v in x]
    return x


def _hash(*parts) -> str:
    return hashlib.md5(json.dumps([_to_plain(p) for p in parts], sort_keys=True, default=str).encode()).hexdigest()[:8]


def _save(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.name}.tmp{os.getpid()}')       # atomic: parallel jobs may share the cache
    with gzip.open(tmp, 'wb', compresslevel=3) as f:
        pickle.dump(data, f, protocol=4)
    os.replace(tmp, path)


def _load(path: Path):
    try:
        with gzip.open(path, 'rb') as f:
            return pickle.load(f)
    except (EOFError, OSError, pickle.UnpicklingError, zlib.error) as e:
        print(f'  [warn] corrupt checkpoint {path} ({e}): deleted, recomputed')
        path.unlink(missing_ok=True)
        return None


def _save_npy(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.name}.tmp{os.getpid()}')
    with open(tmp, 'wb') as f:
        np.save(f, arr)
    os.replace(tmp, path)


def _mask_sparse(mask: np.ndarray) -> dict:
    return {'idx': np.where(mask.ravel())[0].astype(np.uint32), 'shape': mask.shape}


def _mask_dense(sparse: dict) -> np.ndarray:
    out = np.zeros(sparse['shape'][0] * sparse['shape'][1], dtype=bool)
    out[sparse['idx']] = True
    return out.reshape(sparse['shape'])


def _sam3_to_ckpt(res: dict) -> dict:
    return {p: [{'mask_sparse': _mask_sparse(d['binary_mask']), 'score': d['score'], 'prompt': d['prompt']}
                for d in dets] for p, dets in res.items()}


def _sam3_from_ckpt(ck: dict) -> dict:
    return {p: [{'binary_mask': _mask_dense(d['mask_sparse']), 'score': d['score'], 'prompt': d['prompt']}
                for d in dets] for p, dets in ck.items()}


def _body_to_ckpt(body: list) -> dict:
    if not body:
        return {'faces': None, 'people': []}
    return {'faces': body[0]['faces'],
            'people': [{'vertices': r['vertices'], 'joints_3d': r['joints_3d'], 'cam_t': r['cam_t'],
                        'score': r['score'], 'sam3_mask_idx': r.get('sam3_mask_idx'),
                        'mask_sparse': _mask_sparse(r['binary_mask'])} for r in body]}


def _body_from_ckpt(ck: dict) -> list:
    return [{'vertices': p['vertices'], 'faces': ck['faces'], 'joints_3d': p['joints_3d'], 'cam_t': p['cam_t'],
             'score': p['score'], 'sam3_mask_idx': p.get('sam3_mask_idx'), 'binary_mask': _mask_dense(p['mask_sparse'])}
            for p in ck['people']]


_OBJ_KEYS = ('vertices', 'faces', 'obb_raw', 'score', 'prompt', 'o3_mode', 'sam3_index', 'fit')


def _obj_to_ckpt(objs: list) -> list:
    return [{**{k: r.get(k) for k in _OBJ_KEYS}, 'mask_sparse': _mask_sparse(r['binary_mask'])} for r in objs]


def _obj_from_ckpt(ck: list) -> list:
    return [{**{k: r.get(k) for k in _OBJ_KEYS}, 'binary_mask': _mask_dense(r['mask_sparse'])} for r in ck]


class _Stage:
    """Checkpoint folder of one stage of one camera: <cam_dir>/<name>/<sample_token>.pkl.gz."""

    def __init__(self, cam_dir: Path, name: str):
        self.dir, self.name = Path(cam_dir) / name, name

    def path(self, frame) -> Path:
        return self.dir / f'{frame.sample_token}.pkl.gz'

    def get(self, frame):
        p = self.path(frame)
        return _load(p) if p.exists() else None

    def todo(self, frames) -> list:
        return [f for f in frames if self.get(f) is None]

    def put(self, frame, data) -> None:
        _save(self.path(frame), data)


# ── settings ───────────────────────────────────────────────────────────────────────────────────────────────────────

class Settings:
    """Everything the stages need, read once from the config namespace (see configs/megra_nuscenes.yaml)."""

    def __init__(self, cfg, nusc, cache_dir: Path, device: Optional[str] = None):
        self.cfg, self.nusc, self.cache_dir = cfg, nusc, Path(cache_dir)
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        ds, m = cfg.dataset, cfg.models
        self.cameras = list(ds.cameras)
        self.nb_cams_of = {k: list(v) for k, v in vars(getattr(ds, 'neighbour_cameras', SimpleNamespace())).items()}
        self.window = (int(ds.lidar_window), int(ds.lidar_window))       # sweeps before / after (fallback)
        eb = cfg.lidar.ego_box
        self.ego_kw = dict(use_ego_body_filter=bool(cfg.lidar.ego_body_filter), ego_box_half_x=float(eb.half_x),
                           ego_box_half_y=float(eb.half_y), ego_box_z_min=float(eb.z_min), ego_box_z_max=float(eb.z_max))
        self.prompts = dict(vars(cfg.prompts))
        self.sel_eps = {k: float(v) for k, v in vars(cfg.selection.eps).items()}
        self.sel_ms = int(cfg.selection.min_samples)
        self.erode_px = int(cfg.selection.mask_erode_px)
        self.grow_eps = float(cfg.selection.growth_eps)
        missing = {p for p, t in self.prompts.items()} - set(self.sel_eps)
        if missing:
            raise ValueError(f'selection.eps: no eps for {sorted(missing)}')
        self.fit_classes = tuple(cfg.objects.fit_classes)
        self.mesh_points = int(cfg.objects.mesh_points or 0)
        self.seed = int(cfg.objects.seed)
        self.person_dc = bool(cfg.persons.depth_correction)
        self.rider_margin = float(cfg.rider_merge.footprint_margin)
        self.m = m
        sg = cfg.segmentation
        h_sam3 = _hash(self.prompts, _to_plain(sg))
        h_lidar = _hash(0, 0, self.ego_kw, m.terraseg_ckpt, 'ng_mask')
        h_win = _hash(*self.window, self.ego_kw, m.terraseg_ckpt, 'ng_mask')
        self.st_sam3 = f'sam3__{h_sam3}'
        self.st_win = f'windows__{_hash(h_sam3, "window_prompts_v1")}'
        self.st_body = f'body__{_hash(h_sam3, "sam3d_body_mask_prompt_v1")}'
        self.st_obj = f'objects__{_hash(h_sam3, h_lidar, h_win, self.sel_eps, self.sel_ms, self.erode_px, self.grow_eps, self.fit_classes, self.seed, "megra_v1")}'
        self.ng_dir = self.cache_dir / '_lidar' / f'ngmask__{h_lidar}'
        self.ng_dir_win = self.cache_dir / '_lidar' / f'ngmask__{h_win}'

    def stage(self, cam, name) -> _Stage:
        return _Stage(self.cache_dir / cam, name)

    # -- LiDAR --
    def full_cloud(self, frame, window=False) -> Optional[np.ndarray]:
        """Full cloud (ground included) in the camera's ego pose: the anchor sweep, or the window of sweeps."""
        if frame.lidar_path is None:
            return None
        nb, na = self.window if window else (0, 0)
        return load_lidar_pts_aggregated(self.nusc, frame, nb, na, **self.ego_kw)

    def ground_free(self, frame, full=None, window=False) -> Optional[np.ndarray]:
        """The same cloud with TerraSeg's ground removed (None without LiDAR or without the cached mask)."""
        full = self.full_cloud(frame, window) if full is None else full
        p = (self.ng_dir_win if window else self.ng_dir) / f'{frame.sample_token}.npy'
        if full is None or not p.exists():
            return None
        mask = np.load(p)
        return full[mask] if len(mask) == len(full) else None


# ── stages ─────────────────────────────────────────────────────────────────────────────────────────────────────────

def _sam3_stage(S: Settings, cam, frames):
    st = S.stage(cam, S.st_sam3)
    todo = st.todo(frames)
    print(f'\n[SAM3 segmentation] {cam}: {len(todo)} of {len(frames)} frame(s) to do')
    if todo:
        sg = S.cfg.segmentation
        seg = SAM3Segmentor(checkpoint_path=S.m.sam3_ckpt, prompts=S.prompts, score_thresh=float(sg.score_thresh),
                            min_mask_px=int(sg.min_mask_px), device=S.device,
                            cross_class_iou_thresh=float(sg.dedup_iou), cross_class_priority=dict(vars(sg.dedup_priority)))
        seg.load()
        for f in _LogProgress(todo, 'SAM3'):
            st.put(f, _sam3_to_ckpt(seg.run_frame(f)))
        seg.unload()
    st = S.stage(cam, S.st_win)
    todo = st.todo(frames)
    print(f'[SAM3 window masks] {cam}: {len(todo)} of {len(frames)} frame(s) to do')
    if todo:
        seg = window_segmentor(S.m.sam3_ckpt, S.device)
        seg.load()
        for f in _LogProgress(todo, 'SAM3 windows'):
            st.put(f, _sam3_to_ckpt(seg.run_frame(f)))
        seg.unload()


def _terraseg_stage(S: Settings, frames):
    """TerraSeg non-ground masks of the anchor sweep and of the window, per keyframe (shared by all cameras)."""
    todo = [(f, w) for f in frames if f.lidar_path is not None for w in (False, True)
            if not ((S.ng_dir_win if w else S.ng_dir) / f'{f.sample_token}.npy').exists()]
    print(f'\n[TerraSeg ground removal] {len(todo)} cloud(s) to do')
    if not todo:
        return
    ts = TerraSegGroundFilter(S.m.terraseg_repo, ckpt_path=S.m.terraseg_ckpt)
    for f, w in _LogProgress(todo, 'TerraSeg'):
        nb, na = S.window if w else (0, 0)
        mask = nonground_mask_aggregated(S.nusc, f, nb, na, ts, **S.ego_kw)
        if mask is not None:
            _save_npy((S.ng_dir_win if w else S.ng_dir) / f'{f.sample_token}.npy', mask.astype(bool))
    ts.unload()


def _body_stage(S: Settings, cam, frames):
    st = S.stage(cam, S.st_body)
    todo = st.todo(frames)
    print(f'\n[SAM 3D Body] {cam}: {len(todo)} of {len(frames)} frame(s) to do')
    if not todo:
        return
    body = SAM3DBodyModel(repo_path=S.m.sam3d_body_repo, checkpoint_path=S.m.sam3d_body_ckpt,
                          mhr_path=S.m.sam3d_body_mhr, device=S.device)
    body.load()
    sam3 = S.stage(cam, S.st_sam3)
    for f in _LogProgress(todo, 'SAM 3D Body'):
        st.put(f, _body_to_ckpt(body.run_frame(f, _sam3_from_ckpt(sam3.get(f)).get('pedestrian', []))))
    body.unload()


def _objects_stage(S: Settings, cam, frames, frames_per_cam):
    st = S.stage(cam, S.st_obj)
    todo = st.todo(frames)
    print(f'\n[SAM 3D Objects + post-hoc fit] {cam}: {len(todo)} of {len(frames)} frame(s) to do')
    if not todo:
        return
    model = SAM3DObjectsModel(
        repo_path=S.m.sam3d_objects_repo, config_path=S.m.sam3d_objects_config, prompts=S.prompts,
        selection_eps=S.sel_eps, selection_min_samples=S.sel_ms, ldcm_repo=S.m.ldcm_repo, ldcm_ckpt=S.m.ldcm_ckpt,
        ldcm_moge_ckpt=S.m.ldcm_moge_ckpt, ldcm_utils3d_vendor=getattr(S.m, 'ldcm_utils3d_vendor', None),
        device=S.device, seed=S.seed)
    model.load()
    megra = MEGRAObjects(model, S.fit_classes)
    nb_cams = [n for n in S.nb_cams_of.get(cam, []) if n in frames_per_cam]
    nb_by_tok = {n: {f.sample_token: f for f in frames_per_cam[n]} for n in nb_cams}
    sam3, win = S.stage(cam, S.st_sam3), S.stage(cam, S.st_win)
    for f in _LogProgress(todo, 'SAM 3D Objects'):
        frame_sam3 = _sam3_from_ckpt(sam3.get(f))
        full = S.full_cloud(f)
        pts_ng = S.ground_free(f, full) if full is not None else None
        nb_frames, nb_sam3 = {}, {}
        for n in nb_cams:
            fn = nb_by_tok[n].get(f.sample_token)
            d = S.stage(n, S.st_sam3).get(fn) if fn is not None else None
            if d is not None:
                nb_frames[n], nb_sam3[n] = fn, _sam3_from_ckpt(d)
        res = megra.run_frame(f, frame_sam3, pts_ng, full, nusc=S.nusc, ego_kw=S.ego_kw,
                              windows=_sam3_from_ckpt(win.get(f)), nb_frames=nb_frames, nb_sam3=nb_sam3,
                              nb_cams_of=S.nb_cams_of, sel_eps=S.sel_eps, sel_min_samples=S.sel_ms,
                              erode_px=S.erode_px, grow_eps=S.grow_eps,
                              pts_fb_fn=lambda _f=f: S.ground_free(_f, window=True))
        attach_full_obbs(res, f)                         # box from the FULL mesh, kept in the checkpoint
        st.put(f, _obj_to_ckpt(slim_object_results(res, S.mesh_points)))
    model.unload()


# ── persons: depth correction ──────────────────────────────────────────────────────────────────────────────────────

def _correct_person_depth(S: Settings, frame, people: list) -> None:
    """
    Move each body mesh along SAM 3D Body's own camera ray (the direction of its cam_t) to its LiDAR returns, size and
    pose fixed. Returns: the ground-free in-mask returns of the anchor sweep, DBSCAN on x, y (pedestrian eps), the
    biggest cluster; none in the mask -> the same on the window's returns. Then the projective ICP (fitting/person_icp.py)
    from the median camera depth of the returns. No returns at all: the model's own depth stays.
    """
    pts_ng = S.ground_free(frame)
    if pts_ng is None:
        return
    P_all, u, v, _, H, W = project_lidar_to_camera(frame, pts_ng)
    ui, vi = np.round(u).astype(int).clip(0, W - 1), np.round(v).astype(int).clip(0, H - 1)
    eps, win = S.sel_eps['pedestrian'], None
    for i, r in enumerate(people):
        mask = r['binary_mask']
        P = P_all[mask[vi, ui]]
        keep, src = select_dbscan_xy(P, eps, S.sel_ms), 'anchor'
        if keep is None:                                 # window fallback
            if win is None:
                w = S.ground_free(frame, window=True)
                win = project_lidar_to_camera(frame, w)[:3] if w is not None and len(w) else ()
            if win:
                P_w, u_w, v_w = win
                P = P_w[mask[np.round(v_w).astype(int).clip(0, H - 1), np.round(u_w).astype(int).clip(0, W - 1)]]
                keep, src = select_dbscan_xy(P, eps, S.sel_ms), 'window'
        if keep is None:
            continue
        Pc = (frame.R_c2e.T @ (P[keep].astype(np.float64) - frame.t_c2e).T).T          # camera frame
        c = r['cam_t'].astype(np.float64)
        ray = c / c[2]
        t, info = icp_translate(r['vertices'].astype(np.float64) - c, ray, float(np.median(Pc[:, 2])), Pc, frame.K, H, W)
        r['vertices'] = (r['vertices'].astype(np.float64) + ray * t - c).astype(np.float32)
        r['cam_t'] = (ray * t).astype(np.float32)
        print(f'    [person {i}] depth {c[2]:.2f} -> {t:.2f} m ({src}, {int(keep.sum())} returns)')


# ── boxes ──────────────────────────────────────────────────────────────────────────────────────────────────────────

def _boxes(frame, people: list, objs: list) -> None:
    """Pedestrians: box along the facing direction (camera frame). Objects: gravity-aligned PCA box of the full mesh
    (ego frame), yaw ambiguous by 180 deg (resolved at export, writers/submission.py orient_to_travel)."""
    ego_fwd = frame.R_e2g @ np.array([1.0, 0.0, 0.0])
    ego_heading = float(np.arctan2(ego_fwd[1], ego_fwd[0]))
    for r in people:
        fwd = facing_direction(r['joints_3d'])
        r['orientation_fwd'] = fwd
        r['obb_corners'], r['obb_center'], r['obb_dims'] = compute_obb_pedestrian(r['vertices'], fwd)
        r['obb_yaw'] = float(np.arctan2(fwd[0], fwd[2]))
    for r in objs:
        raw = r.get('obb_raw')
        if raw is not None:
            corners, center, dims, yaw = raw['corners'], raw['center'], raw['dims'], raw['yaw']
        else:
            corners, center, dims, yaw = compute_obb_gravity_aligned(r['vertices'], frame.R_c2e, frame.t_c2e)
        r['obb_corners'], r['obb_center'], r['obb_dims'] = corners, center, dims
        r['obb_yaw'] = disambiguate_yaw(yaw, ego_heading)


_RIDER_CLASSES = {'bicycle', 'motorcycle'}


def _merge_riders(frame, people: list, objs: list, margin: float) -> list:
    """
    A person whose body centre lies inside a bicycle / motorcycle BEV footprint grown by `margin` (along / across the
    bike's long axis; height ignored) is its rider: one box from both meshes, with the bike's label; the person is
    removed. Closest pairs first, one-to-one. -> the remaining people.
    """
    cands = []
    for bi, br in enumerate(people):
        bc = frame.R_c2e @ np.asarray(br['obb_center'], np.float64) + frame.t_c2e
        for oi, o in enumerate(objs):
            if o['prompt'] not in _RIDER_CLASSES:
                continue
            d = bc[:2] - np.asarray(o['obb_center'], np.float64)[:2]
            ux = np.array([np.cos(o['obb_yaw']), np.sin(o['obb_yaw'])])
            along, across = float(d @ ux), float(d @ np.array([-ux[1], ux[0]]))
            if abs(along) <= float(o['obb_dims'][0]) / 2 + margin and abs(across) <= float(o['obb_dims'][1]) / 2 + margin:
                cands.append((float(np.hypot(*d)), bi, oi))
    used_b, used_o = set(), set()
    for _, bi, oi in sorted(cands):
        if bi in used_b or oi in used_o:
            continue
        o = objs[oi]
        combined = np.concatenate([people[bi]['vertices'], o['vertices']], axis=0).astype(np.float32)
        o['obb_corners'], o['obb_center'], o['obb_dims'], o['obb_yaw'] = \
            compute_obb_gravity_aligned(combined, frame.R_c2e, frame.t_c2e)
        used_b.add(bi)
        used_o.add(oi)
    return [br for bi, br in enumerate(people) if bi not in used_b]


# ── main entry ─────────────────────────────────────────────────────────────────────────────────────────────────────

def run_megra(cfg, frames_per_cam: Dict[str, list], nusc, cache_dir: Path, device: Optional[str] = None):
    """
    Run MeGRA on {camera: [FrameRecord]} (same keyframes, same order, for every camera).
    -> (people {cam: {sample_token: [dicts]}}, objects {cam: {sample_token: [dicts]}}) with boxes, after the
    cross-camera merge.
    """
    S = Settings(cfg, nusc, cache_dir, device)
    t0 = time.time()
    cams = list(frames_per_cam)
    all_frames = frames_per_cam[cams[0]]
    print(f'\n{"#" * 100}\n# STEP 1/3  per camera: SAM3, window masks, SAM 3D Body; per keyframe: TerraSeg\n{"#" * 100}')
    for cam in cams:
        _sam3_stage(S, cam, frames_per_cam[cam])
    _terraseg_stage(S, all_frames)
    for cam in cams:
        _body_stage(S, cam, frames_per_cam[cam])
    print(f'\n{"#" * 100}\n# STEP 2/3  per camera: SAM 3D Objects + post-hoc fit, person depth, boxes\n{"#" * 100}')
    people_all, objs_all = {}, {}
    for cam in cams:
        _objects_stage(S, cam, frames_per_cam[cam], frames_per_cam)
        people_all[cam], objs_all[cam] = {}, {}
        body_st, obj_st = S.stage(cam, S.st_body), S.stage(cam, S.st_obj)
        for f in frames_per_cam[cam]:
            people = _body_from_ckpt(body_st.get(f))
            objs = slim_object_results(_obj_from_ckpt(obj_st.get(f)), S.mesh_points)
            if S.person_dc and people and f.lidar_path is not None:
                _correct_person_depth(S, f, people)
            _boxes(f, people, objs)
            people = _merge_riders(f, people, objs, S.rider_margin)
            people_all[cam][f.sample_token], objs_all[cam][f.sample_token] = people, objs
    print(f'\n{"#" * 100}\n# STEP 3/3  cross-camera merge\n{"#" * 100}')
    xc = getattr(cfg, 'cross_camera_merge', None)
    if xc is not None and getattr(xc, 'enabled', False) and len(cams) > 1:
        from .cross_camera_merge import cross_camera_merge
        people_all, objs_all = cross_camera_merge(people_all, objs_all, frames_per_cam, xc)
    peak = f', peak GPU memory {torch.cuda.max_memory_allocated() / 1024 ** 3:.1f} GB' if S.device == 'cuda' else ''
    print(f'\nMEGRA done in {(time.time() - t0) / 60:.1f} min{peak}.')
    return people_all, objs_all
