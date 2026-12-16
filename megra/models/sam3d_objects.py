"""
SAM 3D Objects wrapper with an LDCM point map.

SAM 3D Objects reconstructs one object (mesh + pose) from the image, the object's SAM3 mask and a metric point map of
the whole image. The point map is LDCM depth completion (a MoGe-2 prior fused with sparse LiDAR anchors), computed
once per camera frame and shared by every object of that frame:

  anchors = the selected in-mask returns of every object mask (ground-free cloud, DBSCAN selection, see
            utils.lidar.select_dbscan_xy)
          + every return of the FULL cloud (ground included) outside all object masks (background depth)

This module is the plain path (used for objects whose fitted run fails, and for frames without LiDAR). The main path
(models/posthoc_fit.py) swaps in its own anchor set (the same selection + the growth beyond the image + the window
fallback) through `_build_completion_anchors`.
"""
import gc
import os
import sys
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch

from ..utils.lidar import select_dbscan_xy
from ..utils.logging_utils import suppress_output


class SAM3DObjectsModel:
    def __init__(
        self,
        repo_path: str,                  # clone of github.com/facebookresearch/sam-3d-objects
        config_path: str,                # its checkpoints/hf/pipeline.yaml
        prompts: Dict[str, str],         # {SAM3 text prompt: 'objects' | 'body'}
        selection_eps: Dict[str, float],  # DBSCAN eps [m] (x, y) per class for the in-mask return selection
        selection_min_samples: int,
        ldcm_repo: str,                  # clone of github.com/aigc3d/LDCM (contains the `ldcm` package)
        ldcm_ckpt: str,                  # LDCM checkpoint (dir with ldcm.pt, a .pt file, or an HF repo id)
        ldcm_moge_ckpt: str,             # LDCM's MoGe-2 prior: the .pt FILE (or an HF repo id)
        ldcm_utils3d_vendor: Optional[str] = None,   # dir holding `ldcm_utils3d` (see third_party/README.md)
        device: Optional[str] = None,
        seed: int = 42,
    ):
        self.repo_path = str(repo_path)
        self.config_path = str(config_path)
        self.prompts = prompts
        self.selection_eps = {k: float(v) for k, v in selection_eps.items()}
        self.selection_min_samples = int(selection_min_samples)
        self.ldcm_repo = str(ldcm_repo)
        self.ldcm_ckpt = str(ldcm_ckpt)
        self.ldcm_moge_ckpt = str(ldcm_moge_ckpt)
        self.ldcm_utils3d_vendor = str(ldcm_utils3d_vendor) if ldcm_utils3d_vendor else None
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.seed = int(seed)
        self._inference = None
        self._ldcm = None

    # ── loading ──────────────────────────────────────────────────────────────────────────────────────────────────────

    def load(self) -> None:
        # SAM 3D Objects skips hardware-specific driver imports with LIDRA_SKIP_INIT (must be set before importing it);
        # its notebook/inference.py sets CUDA_HOME = $CONDA_PREFIX and fails without it (set outside conda / containers)
        os.environ['LIDRA_SKIP_INIT'] = 'true'
        os.environ.setdefault('CONDA_PREFIX', sys.prefix)
        for p in (str(Path(self.repo_path) / 'notebook'), self.repo_path):
            if p not in sys.path:
                sys.path.insert(0, p)
        from inference import Inference as SAM3DObjectsInference
        with suppress_output():
            self._inference = SAM3DObjectsInference(self.config_path, compile=False)
        print('  SAM 3D Objects loaded.')
        self._load_ldcm()

    def _load_ldcm(self) -> None:
        """
        LDCM (github.com/aigc3d/LDCM): frozen MoGe-2 prior + learned LiDAR fusion. Its MoGe code expects `utils3d.pt`,
        a newer utils3d than the one SAM 3D needs; the patched LDCM (third_party/patches/LDCM.patch) falls back to a
        renamed copy `ldcm_utils3d` whose parent directory is `ldcm_utils3d_vendor`.
        """
        for p in (self.ldcm_repo, self.ldcm_utils3d_vendor):
            if p and p not in sys.path:
                sys.path.insert(0, p)
        from ldcm import LDCMModel
        self._ldcm = LDCMModel.from_pretrained(self.ldcm_ckpt, moge_path=self.ldcm_moge_ckpt).to(self.device).eval()
        print(f'  LDCM loaded ({sum(p.numel() for p in self._ldcm.parameters()) / 1e6:.1f} M params).')

    def unload(self) -> None:
        self._inference = None
        self._ldcm = None
        gc.collect()
        torch.cuda.empty_cache()
        print('  SAM 3D Objects unloaded.')

    # ── point map ────────────────────────────────────────────────────────────────────────────────────────────────────

    def _compute_moge_pointmap(self, img_rgb: np.ndarray, K: np.ndarray):
        """SAM 3D's own MoGe point map (relative depth): only for a frame without any LiDAR."""
        H, W = img_rgb.shape[:2]
        rgba = np.concatenate([img_rgb, np.full((H, W, 1), 255, dtype=np.uint8)], axis=-1)
        with self._inference._pipeline.device, suppress_output():
            ptmap_dict = self._inference._pipeline.compute_pointmap(rgba)
        ptmap_p3d = ptmap_dict['pointmap'].cpu().permute(1, 2, 0).numpy().astype(np.float32)
        Z = ptmap_p3d[..., 2]
        u, v = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
        X, Y = (u - K[0, 2]) * Z / K[0, 0], (v - K[1, 2]) * Z / K[1, 1]
        return np.stack([-X, -Y, Z], axis=-1).astype(np.float32), Z

    @staticmethod
    def _project_lidar(frame, img_rgb: np.ndarray, pts_ego: np.ndarray = None):
        """Ego-frame points -> (u, v, Z [m], ego xyz) of those in front of the camera and inside the image, or Nones."""
        if pts_ego is None:
            return None, None, None, None
        H, W = img_rgb.shape[:2]
        K = frame.K
        pts_cam = (frame.R_c2e.T @ (pts_ego - frame.t_c2e).T).T
        Z = pts_cam[:, 2]
        front = Z > 0
        u = pts_cam[front, 0] / Z[front] * K[0, 0] + K[0, 2]
        v = pts_cam[front, 1] / Z[front] * K[1, 1] + K[1, 2]
        ok = (u >= -0.5) & (u < W - 0.5) & (v >= -0.5) & (v < H - 0.5)
        return (u[ok].astype(np.float32), v[ok].astype(np.float32), Z[front][ok].astype(np.float32),
                pts_ego[front][ok].astype(np.float32))

    def _compute_dense_ldcm_pointmap(self, img_rgb: np.ndarray, K: np.ndarray, u_vis, v_vis, Z_vis):
        """Sparse anchors (min depth per pixel) -> LDCM dense metric depth -> (point map (H, W, 3) in SAM 3D's
        PyTorch3D convention (-X, -Y, Z), depth (H, W) [m])."""
        H, W = img_rgb.shape[:2]
        u_int = np.clip(np.round(u_vis).astype(int), 0, W - 1)
        v_int = np.clip(np.round(v_vis).astype(int), 0, H - 1)
        tmp = np.full((H, W), np.inf, dtype=np.float32)
        np.minimum.at(tmp, (v_int, u_int), Z_vis.astype(np.float32))
        sparse = np.where(tmp < np.inf, tmp, 0.0).astype(np.float32)
        rgb_t = torch.from_numpy(img_rgb.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(self.device)
        dep_t = torch.from_numpy(sparse).unsqueeze(0).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            depth = self._ldcm.infer(rgb_t, dep_t)['depth_pred'][0, 0].detach().cpu().float().numpy()
        return self._depth_to_ptmap(depth, K, H, W), depth

    @staticmethod
    def _depth_to_ptmap(depth: np.ndarray, K: np.ndarray, H: int, W: int) -> np.ndarray:
        v, u = np.mgrid[0:H, 0:W]
        Z = depth.astype(np.float64)
        X, Y = (u - K[0, 2]) / K[0, 0] * Z, (v - K[1, 2]) / K[1, 1] * Z
        return np.stack([-X, -Y, Z], axis=-1).astype(np.float32)

    def _any_mask_image(self, frame_sam3, H: int, W: int) -> np.ndarray:
        """Union of every object detection mask of the frame (not pedestrians)."""
        any_mask = np.zeros((H, W), dtype=bool)
        for prompt, kind in self.prompts.items():
            if kind == 'objects':
                for d in frame_sam3.get(prompt, []):
                    any_mask |= d['binary_mask']
        return any_mask

    def _build_completion_anchors(self, frame, img_rgb, pts_ego, pts_ego_full, frame_sam3):
        """LDCM anchors of the plain path: per object mask the DBSCAN-selected in-mask returns of the ground-free cloud,
        plus the full-cloud returns outside every object mask. -> (u, v, Z, label); u is None without LiDAR."""
        u_gf, v_gf, Z_gf, P_gf = self._project_lidar(frame, img_rgb, pts_ego)
        if u_gf is None:
            return None, None, None, 'moge_no_lidar_fallback'
        H, W = img_rgb.shape[:2]
        u_int, v_int = np.round(u_gf).astype(int).clip(0, W - 1), np.round(v_gf).astype(int).clip(0, H - 1)
        keep, in_any = np.ones(len(u_gf), bool), np.zeros(len(u_gf), bool)
        for prompt, kind in self.prompts.items():
            if kind != 'objects':
                continue
            for d in frame_sam3.get(prompt, []):
                idx = np.flatnonzero(d['binary_mask'][v_int, u_int])
                if not len(idx):
                    continue
                in_any[idx] = True
                k = select_dbscan_xy(P_gf[idx], self.selection_eps[prompt], self.selection_min_samples)
                keep[idx[~k]] = False
        keep &= in_any
        full = pts_ego_full if pts_ego_full is not None else pts_ego
        u_f, v_f, Z_f, _ = self._project_lidar(frame, img_rgb, full)
        bg = ~self._any_mask_image(frame_sam3, H, W)[np.round(v_f).astype(int).clip(0, H - 1),
                                                     np.round(u_f).astype(int).clip(0, W - 1)]
        return (np.concatenate([u_gf[keep], u_f[bg]]), np.concatenate([v_gf[keep], v_f[bg]]),
                np.concatenate([Z_gf[keep], Z_f[bg]]), 'ldcm_full')

    @staticmethod
    def _mesh_to_r3(output):
        """SAM 3D output (object-local mesh + pose) -> vertices in the camera frame (OpenCV axes), faces."""
        from pytorch3d.renderer import look_at_view_transform
        from pytorch3d.transforms import Transform3d, quaternion_to_matrix
        from sam3d_objects.data.dataset.tdfy.transforms_3d import compose_transform

        def _sq(t):
            while t.dim() > 2:
                t = t.squeeze(0)
            return t

        quat = _sq(output['rotation'].detach().cpu().float())
        trans = _sq(output['translation'].detach().cpu().float())
        scale = _sq(output['scale'].detach().cpu().float())
        if quat.dim() == 1:
            quat = quat.unsqueeze(0)
        l2c = compose_transform(scale=scale, rotation=quaternion_to_matrix(quat), translation=trans)
        R_r3_to_p3d, _ = look_at_view_transform(eye=torch.tensor([[0., 0., -1.]]), at=torch.tensor([[0., 0., 0.]]),
                                                up=torch.tensor([[0., -1., 0.]]))
        t_p3d_to_r3 = Transform3d().rotate(R_r3_to_p3d).inverse()
        mesh = output['mesh'][0]
        xyz_p3d = l2c.transform_points(mesh.vertices.float().cpu().unsqueeze(0)).squeeze(0)
        verts = t_p3d_to_r3.transform_points(xyz_p3d.unsqueeze(0)).squeeze(0).numpy().astype(np.float32)
        return verts, mesh.faces.long().cpu().numpy().astype(np.int32)

    # ── inference ────────────────────────────────────────────────────────────────────────────────────────────────────

    def run_frame(self, frame, frame_sam3: Dict[str, list], pts_ego: np.ndarray = None,
                  only: Optional[set] = None, pts_ego_full: np.ndarray = None) -> list:
        """
        One LDCM point map for the frame, then SAM 3D Objects for every object detection (or only the
        (prompt, index) pairs in `only`). pts_ego: ground-free cloud (None = no LiDAR: SAM 3D's own MoGe point map);
        pts_ego_full: the full cloud (background anchors). -> list of result dicts in SAM3 order.
        """
        img_rgb, _ = frame.load_images()
        u, v, Z, label = self._build_completion_anchors(frame, img_rgb, pts_ego, pts_ego_full, frame_sam3)
        if u is None:
            print(f'    [warn] no LiDAR for {frame.scene_name} frame {frame.frame_idx}: SAM 3D\'s own point map')
            ptmap, _ = self._compute_moge_pointmap(img_rgb, frame.K)
        else:
            ptmap, _ = self._compute_dense_ldcm_pointmap(img_rgb, frame.K, u, v, Z)
        ptmap_t = torch.tensor(ptmap, dtype=torch.float32)

        results = []
        for prompt, kind in self.prompts.items():
            if kind != 'objects':
                continue
            for di, d in enumerate(frame_sam3.get(prompt, [])):
                if only is not None and (prompt, di) not in only:
                    continue
                try:
                    with suppress_output():
                        out = self._inference(img_rgb, d['binary_mask'], seed=self.seed, pointmap=ptmap_t)
                    verts, faces = self._mesh_to_r3(out)
                    results.append({'vertices': verts, 'faces': faces, 'binary_mask': d['binary_mask'],
                                    'score': d['score'], 'prompt': prompt, 'o3_mode': label, 'sam3_index': di})
                except Exception as e:
                    print(f'    [warn] SAM 3D Objects failed for "{prompt}" #{di}: {e}')
        return results
