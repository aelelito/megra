"""
Loader for any dataset in nuScenes format (read with the nuScenes devkit).

Requirements on the dataset: tables of the devkit (scene, sample, sample_data, calibrated_sensor, ego_pose, ...);
camera images; a LiDAR channel named LIDAR_TOP with .pcd.bin files (5 float32 per point) and its sweeps linked by
prev / next; camera intrinsics in calibrated_sensor.camera_intrinsic.

Only keyframes (samples) are processed: they are what a nuScenes submission is keyed by. Images are not loaded at
collection time (FrameRecord.load_images()).
"""
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from nuscenes.nuscenes import NuScenes
from pyquaternion import Quaternion


@dataclass
class FrameRecord:
    """
    Lightweight metadata record for one camera keyframe.

    Images are loaded on demand via load_images() to avoid holding all frames
    in RAM simultaneously.
    """
    sample_token: str          # nuScenes sample (keyframe) token
    img_path: str
    K: np.ndarray              # (3, 3) float64  camera intrinsics
    R_c2e: np.ndarray          # (3, 3) float64  rotation camera → ego
    t_c2e: np.ndarray          # (3,)   float64  translation camera → ego
    R_e2g: np.ndarray          # (3, 3) float64  rotation ego → global
    t_e2g: np.ndarray          # (3,)   float64  translation ego → global
    scene_name: str
    frame_idx: int             # keyframe index within scene (0-based)
    camera_name: str = 'CAM_FRONT'  # camera channel name (e.g. 'CAM_FRONT')
    img_width: int = 0               # image width in pixels (from sensor calibration)
    img_height: int = 0              # image height in pixels (from sensor calibration)
    # LiDAR fields — None when the dataset has no LIDAR_TOP channel
    lidar_path: Optional[str] = None
    R_l2e: Optional[np.ndarray] = None      # (3, 3) float64  rotation LiDAR → ego
    t_l2e: Optional[np.ndarray] = None      # (3,)   float64  translation LiDAR → ego
    lidar_sd_token: Optional[str] = None    # sample_data token for LIDAR_TOP anchor sweep (enables multi-sweep aggregation)

    def load_images(self) -> Tuple[np.ndarray, np.ndarray]:
        """Load and return (img_rgb, img_bgr) as uint8 arrays. Called per-frame during inference."""
        img_bgr = cv2.imread(self.img_path)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        return img_rgb, img_bgr


def _load_frame(nusc: NuScenes, sample_token: str, camera: str, frame_idx: int) -> FrameRecord:
    sample   = nusc.get('sample', sample_token)
    sd_token = sample['data'][camera]
    sd       = nusc.get('sample_data', sd_token)
    cal      = nusc.get('calibrated_sensor', sd['calibrated_sensor_token'])
    scene    = nusc.get('scene', sample['scene_token'])
    img_w    = int(sd.get('width',  0) or 0)
    img_h    = int(sd.get('height', 0) or 0)
    if not img_w or not img_h:                     # tables without image sizes: read them from the file
        from PIL import Image
        with Image.open(nusc.get_sample_data_path(sd_token)) as im:
            img_w, img_h = im.size

    ego_pose = nusc.get('ego_pose', sd['ego_pose_token'])

    K     = np.array(cal['camera_intrinsic'], dtype=np.float64)
    R_c2e = Quaternion(cal['rotation']).rotation_matrix.astype(np.float64)
    t_c2e = np.array(cal['translation'], dtype=np.float64)
    R_e2g = Quaternion(ego_pose['rotation']).rotation_matrix.astype(np.float64)
    t_e2g = np.array(ego_pose['translation'], dtype=np.float64)

    # LiDAR calibration — only available when the dataset has LIDAR_TOP
    lidar_path     = None
    R_l2e          = None
    t_l2e          = None
    lidar_sd_token = None
    if 'LIDAR_TOP' in sample['data']:
        lidar_sd_token = sample['data']['LIDAR_TOP']
        lidar_sd       = nusc.get('sample_data', lidar_sd_token)
        lidar_cal      = nusc.get('calibrated_sensor', lidar_sd['calibrated_sensor_token'])
        lidar_path     = nusc.get_sample_data_path(lidar_sd_token)
        R_l2e          = Quaternion(lidar_cal['rotation']).rotation_matrix.astype(np.float64)
        t_l2e          = np.array(lidar_cal['translation'], dtype=np.float64)

    return FrameRecord(
        sample_token=sample_token,
        img_path=nusc.get_sample_data_path(sd_token),
        K=K,
        R_c2e=R_c2e,
        t_c2e=t_c2e,
        R_e2g=R_e2g,
        t_e2g=t_e2g,
        scene_name=scene['name'],
        frame_idx=frame_idx,
        camera_name=camera,
        img_width=img_w,
        img_height=img_h,
        lidar_path=lidar_path,
        R_l2e=R_l2e,
        t_l2e=t_l2e,
        lidar_sd_token=lidar_sd_token,
    )


def scene_keyframes(nusc: NuScenes, scene_name: str) -> List[str]:
    """Sample tokens of a scene's keyframes in time order."""
    scene = next((s for s in nusc.scene if s['name'] == scene_name), None)
    if scene is None:
        raise ValueError(f'scene not found: {scene_name}')
    out, tok = [], scene['first_sample_token']
    while tok:
        out.append(tok)
        tok = nusc.get('sample', tok)['next']
    return out


def collect_frames(nusc: NuScenes, scene_names: List[str], cameras: List[str], frame_start: int = 0,
                   frame_end: Optional[int] = None, annotated_only: bool = False) -> Dict[str, List[FrameRecord]]:
    """
    {camera: [FrameRecord]} for the keyframes [frame_start, frame_end) of every scene (per-scene keyframe indices),
    the same keyframes in the same order for every camera. annotated_only: only keyframes with at least one
    sample_annotation (for datasets that annotate a subset of their keyframes).
    """
    annotated = {a['sample_token'] for a in nusc.sample_annotation} if annotated_only else None
    picked = []                                                  # (sample_token, keyframe index, scene)
    for name in scene_names:
        toks = scene_keyframes(nusc, name)
        sel = [(t, i) for i, t in enumerate(toks)
               if i >= frame_start and (frame_end is None or i < frame_end) and (annotated is None or t in annotated)]
        print(f'  {name}: {len(sel)} keyframe(s)')
        picked.extend(sel)
    return {cam: [_load_frame(nusc, t, cam, i) for t, i in picked] for cam in cameras}
