"""
Write pipeline detections to the nuScenes submission JSON format.

Any nuScenes-format dataset: boxes in the GLOBAL frame, keyed by sample token, as the nuScenes detection devkit
expects.

Submission schema
-----------------
{
    "split":        "train",
    "mapping_name": "8class",
    "meta":         {"use_camera": true, ...},
    "results": {
        "<sample_token>": [
            {
                "sample_token":    "<sample_token>",
                "translation":     [x, y, z],          # global frame, box center
                "size":            [width, length, height],  # metres (nuScenes convention)
                "rotation":        [w, x, y, z],        # quaternion, global frame
                "velocity":        [0.0, 0.0],
                "detection_name":  "pedestrian",
                "detection_score": 0.87,
                "attribute_name":  ""
            }
        ]
    }
}

Size convention
---------------
nuScenes [width, length, height]:
  - width  = lateral dimension (y in box-local frame)
  - length = longitudinal dimension (x in box-local frame)
  - height = vertical dimension (z)

Pedestrian OBB dims [W, H, D] (camera-space right/up/fwd axes):
  → [width=W, length=D, height=H]

Object OBB dims [length, width, height] (ego-frame PCA axes):
  → [width=dims[1], length=dims[0], height=dims[2]]

Rotation quaternion
-------------------
For a box with yaw θ in ego frame (rotation around z-up axis):
  Quaternion [w, x, y, z] = [cos(θ/2), 0, 0, sin(θ/2)]
"""
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import yaml
from pyquaternion import Quaternion

from ..utils.geometry import cam_to_ego, ego_to_global

# submission.py -> writers -> megra (package) -> repository root -> configs/class_mapping
_CLASS_MAPPING_DIR = Path(__file__).resolve().parent.parent.parent / 'configs' / 'class_mapping'

# Maps SAM3 text prompt → nuScenes 8class detection name
PROMPT_TO_CLASS = {
    'pedestrian':           'pedestrian',
    'car':                  'car',
    'bicycle':              'bicycle',
    'motorcycle':           'motorcycle',
    'bus':                  'bus',
    'truck':                'truck',
    'construction vehicle': 'construction_vehicle',
    'trailer':              'trailer',
}

_META = {
    'use_camera':   True,
    'use_lidar':    False,
    'use_radar':    False,
    'use_map':      False,
    'use_external': False,
}


def _yaw_to_quat(yaw_rad: float) -> List[float]:
    """Convert a yaw angle (rotation around z-up) to [w, x, y, z] quaternion."""
    q = Quaternion(axis=[0.0, 0.0, 1.0], angle=float(yaw_rad))
    return [q.w, q.x, q.y, q.z]


def _pedestrian_box(r: dict, R_c2e: np.ndarray, t_c2e: np.ndarray,
                    R_e2g: np.ndarray, t_e2g: np.ndarray, sample_token: str) -> dict:
    """
    Convert a pedestrian body result to a nuScenes submission box.

    OBB and orientation are in camera space → ego → global.
    nuScenes evaluation expects translations in global frame.
    """
    # Center: camera → ego → global
    center_cam = r['obb_center'].reshape(1, 3).astype(np.float64)
    center_ego = cam_to_ego(center_cam, R_c2e, t_c2e)
    center_global = ego_to_global(center_ego, R_e2g, t_e2g)[0]

    # Dims: [W, H, D] (right, up, fwd in camera) → [width, length, height]
    dims = r['obb_dims'].astype(np.float64)
    width, height, depth = dims[0], dims[1], dims[2]
    size = [float(width), float(depth), float(height)]

    # Yaw: camera → ego → global, then arctan2 in global XY plane
    fwd_cam = r['orientation_fwd'].astype(np.float64)
    fwd_ego = R_c2e @ fwd_cam
    fwd_global = R_e2g @ fwd_ego
    yaw_global = float(np.arctan2(fwd_global[1], fwd_global[0]))
    rotation = _yaw_to_quat(yaw_global)

    velocity = [0.0, 0.0]                              # single-frame labels: no velocity

    return {
        'sample_token':    sample_token,
        'translation':     center_global.tolist(),
        'size':            size,
        'rotation':        rotation,
        'velocity':        velocity,
        'detection_name':  'pedestrian',
        'detection_score': float(r.get('score', 1.0)),
        'attribute_name':  '',
    }


def _object_box(r: dict, R_e2g: np.ndarray, t_e2g: np.ndarray, sample_token: str) -> dict:
    """
    Convert an object result to a nuScenes submission box.

    Object OBB center and yaw are in ego frame → transformed to global.
    """
    # Center: ego → global
    center_ego = r['obb_center'].reshape(1, 3).astype(np.float64)
    center_global = ego_to_global(center_ego, R_e2g, t_e2g)[0]

    # Dims: [length, width, height] → [width, length, height]
    dims = r['obb_dims'].astype(np.float64)
    size = [float(dims[1]), float(dims[0]), float(dims[2])]

    # Yaw: ego → global (rotate the forward direction, recompute yaw)
    yaw_ego = float(r['obb_yaw'])
    fwd_ego = np.array([np.cos(yaw_ego), np.sin(yaw_ego), 0.0])
    fwd_global = R_e2g @ fwd_ego
    yaw_global = float(np.arctan2(fwd_global[1], fwd_global[0]))
    rotation = _yaw_to_quat(yaw_global)

    det_name = PROMPT_TO_CLASS.get(r['prompt'], r['prompt'])

    velocity = [0.0, 0.0]

    return {
        'sample_token':    sample_token,
        'translation':     center_global.tolist(),
        'size':            size,
        'rotation':        rotation,
        'velocity':        velocity,
        'detection_name':  det_name,
        'detection_score': float(r.get('score', 1.0)),
        'attribute_name':  '',
    }


def build_submission(frames_per_cam: Dict[str, list], people_all: Dict[str, dict], objs_all: Dict[str, dict],
                     split: str, config: dict = None) -> dict:
    """
    8-class submission from the pipeline results. frames_per_cam: {cam: [FrameRecord]} (same keyframes for every
    camera); people_all / objs_all: {cam: {sample_token: [result dicts with boxes]}}. Every keyframe gets an entry
    (possibly empty), with the boxes of all cameras.
    """
    results = {}
    for cam, frames in frames_per_cam.items():
        for frame in frames:
            tok = frame.sample_token
            boxes = results.setdefault(tok, [])
            for r in people_all.get(cam, {}).get(tok, []):
                boxes.append(_pedestrian_box(r, frame.R_c2e, frame.t_c2e, frame.R_e2g, frame.t_e2g, tok))
            for r in objs_all.get(cam, {}).get(tok, []):
                boxes.append(_object_box(r, frame.R_e2g, frame.t_e2g, tok))
    out = {'split': split, 'mapping_name': '8class', 'meta': _META, 'results': results}
    if config is not None:
        out['config'] = config
    return out


# ── Heading towards the direction of travel (export) ──
# The yaw of a vehicle / two-wheeler box is the PCA long axis of its mesh: ambiguous by pi. At export, every
# non-pedestrian box (vehicles, two-wheelers, rider-merged ones) gets yaw or yaw + pi, whichever points within 90 deg
# of the ego's direction of travel: the heading of the ego pose of the sample's LIDAR_TOP keyframe (the same reference
# for every camera of the sample). Exactly 90 deg: kept. Idempotent. Pedestrians (heading from the body) are untouched.
ORIENT_CLASSES = frozenset(PROMPT_TO_CLASS.values()) - {'pedestrian'}


def ego_headings(nusc, sample_tokens) -> Dict[str, float]:
    """{sample_token: global yaw [rad] of the ego pose of the sample's LIDAR_TOP keyframe}."""
    out = {}
    for t in sample_tokens:
        sd = nusc.get('sample_data', nusc.get('sample', t)['data']['LIDAR_TOP'])
        q = Quaternion(nusc.get('ego_pose', sd['ego_pose_token'])['rotation'])
        fwd = q.rotation_matrix @ np.array([1.0, 0.0, 0.0])
        out[t] = float(np.arctan2(fwd[1], fwd[0]))
    return out


def orient_to_travel(submission_8class: dict, headings: Dict[str, float]) -> dict:
    """8class submission -> the same with every ORIENT_CLASSES box turned by pi where its heading points more than
    90 deg away from the ego heading of its sample (`headings`, ego_headings). Marks heading_to_travel: true."""
    assert submission_8class['mapping_name'] == '8class', 'orient on the 8class submission, then remap'
    results = {}
    for token, boxes in submission_8class['results'].items():
        h, out = headings[token], []
        for b in boxes:
            if b['detection_name'] in ORIENT_CLASSES:
                w, x, y, z = b['rotation']
                assert abs(x) < 1e-9 and abs(y) < 1e-9, 'yaw-only rotation expected'
                yaw = 2.0 * np.arctan2(z, w)
                d = (yaw - h + np.pi) % (2 * np.pi) - np.pi
                if abs(d) > np.pi / 2:
                    yaw2 = (yaw + 2 * np.pi) % (2 * np.pi) - np.pi      # yaw + pi, wrapped to [-pi, pi)
                    b = {**b, 'rotation': _yaw_to_quat(yaw2)}
            out.append(b)
        results[token] = out
    return {**submission_8class, 'results': results, 'heading_to_travel': True}


def remap_submission(submission_8class: dict, target_mapping: str) -> dict:
    """
    Derive a coarser submission from an 8class one by remapping detection_name
    values using configs/class_mapping/<target_mapping>.yaml.

    Boxes whose 8class name is not present in the remap table are dropped
    (shouldn't happen with the current prompt set, but safe to guard).
    """
    remap_path = _CLASS_MAPPING_DIR / f'{target_mapping}.yaml'
    with open(remap_path, encoding='utf-8') as f:
        remap = yaml.safe_load(f)['remap']

    new_results = {}
    for token, boxes in submission_8class['results'].items():
        remapped = []
        for box in boxes:
            new_name = remap.get(box['detection_name'])
            if new_name is not None:
                remapped.append({**box, 'detection_name': new_name})
        new_results[token] = remapped

    return {**submission_8class, 'results': new_results, 'mapping_name': target_mapping}


def write_submission(
    submission: dict,
    output_path: Path,
) -> None:
    """Write a submission dict to disk as JSON."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(submission, f)
    n_frames = len(submission['results'])
    n_boxes  = sum(len(v) for v in submission['results'].values())
    print(f'Submission written: {output_path}  ({n_frames} frames, {n_boxes} boxes)')
