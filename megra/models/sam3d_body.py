"""
SAM3D Body inference wrapper.

One person per SAM3 pedestrian mask. The mask's box is the crop, the mask
itself goes in as SAM 3D Body's dense mask prompt (added to the image features; a conditioning input, not a
constraint). The output is the model's own placement (vertices = mesh + cam_t); the depth correction is applied
afterwards in the pipeline (fitting/person_icp.py).

SAM3 loading leaves torch.autocast globally enabled (BF16), which causes
`addmm_sparse_cuda` errors in SAM3D Body. Autocast is explicitly disabled
before loading and kept disabled during inference.
"""
import gc
import sys
from typing import Optional

import numpy as np
import torch

from ..utils.logging_utils import suppress_output


class SAM3DBodyModel:
    def __init__(self, repo_path: str, checkpoint_path: str, mhr_path: str, device: Optional[str] = None):
        self.repo_path        = str(repo_path)
        self.checkpoint_path  = str(checkpoint_path)
        self.mhr_path         = str(mhr_path)
        self.device           = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self._estimator       = None

    def load(self) -> None:
        # SAM3 loading leaves autocast(BF16) globally enabled — disable it here
        # so model init and all inference run in the correct dtype.
        if torch.is_autocast_enabled():
            torch.autocast('cuda', enabled=False).__enter__()
            print('  SAM3D Body: disabled inherited BF16 autocast.')

        if self.repo_path not in sys.path:
            sys.path.insert(0, self.repo_path)

        from sam_3d_body import load_sam_3d_body, SAM3DBodyEstimator

        with suppress_output():
            model, cfg = load_sam_3d_body(
                self.checkpoint_path, device=self.device, mhr_path=self.mhr_path
            )
            self._estimator = SAM3DBodyEstimator(
                sam_3d_body_model=model,
                model_cfg=cfg,
                human_detector=None,            # the boxes come from the SAM3 masks
                human_segmentor=None,
                fov_estimator=None,
            )
        print('  SAM3D Body loaded.')

    def unload(self) -> None:
        del self._estimator
        self._estimator = None
        gc.collect()
        torch.cuda.empty_cache()
        print('  SAM3D Body unloaded.')

    def run_frame(self, frame, ped_dets: list) -> list:
        """Run SAM3D Body on a single frame. Returns list of pedestrian result dicts."""
        K_t = torch.tensor(frame.K, dtype=torch.float32).unsqueeze(0)

        # SAM3 masks → pixel xyxy boxes
        # sam3_mask_indices[j] = index into ped_dets for the j-th SAM3 box
        # (some ped_dets entries may be skipped when the mask is empty)
        sam3_boxes = []
        sam3_mask_indices = []
        for det_idx, d in enumerate(ped_dets):
            ys, xs = np.where(d['binary_mask'])
            if len(xs) == 0:
                continue
            sam3_boxes.append([xs.min(), ys.min(), xs.max(), ys.max()])
            sam3_mask_indices.append(det_idx)
        sam3_boxes = (np.array(sam3_boxes, dtype=np.float32)
                      if sam3_boxes else np.empty((0, 4), dtype=np.float32))

        if len(sam3_boxes) == 0:
            return []

        # mask prompt: one SAM3 mask per box, in the box order (passing masks= switches the model's mask input on)
        masks = np.stack([ped_dets[i]['binary_mask'] for i in sam3_mask_indices]).astype(np.uint8)
        with torch.autocast('cuda', enabled=False), suppress_output():
            outputs = self._estimator.process_one_image(
                frame.img_path, bboxes=sam3_boxes,  # img_path used internally by process_one_image
                masks=masks, use_mask=True, cam_int=K_t,
            )

        faces = self._estimator.faces
        if hasattr(faces, 'cpu'):
            faces = faces.detach().cpu().numpy()
        faces = faces.astype(np.int32)

        results = []
        for j, o in enumerate(outputs):
            verts  = np.asarray(o['pred_vertices'],     dtype=np.float32)
            joints = np.asarray(o['pred_keypoints_3d'], dtype=np.float32)
            cam_t  = np.asarray(o['pred_cam_t'],        dtype=np.float32)
            sam3_mask_idx = sam3_mask_indices[j]
            results.append({
                'vertices':      verts + cam_t[None, :],
                'faces':         faces,
                'joints_3d':     joints,
                'cam_t':         cam_t,
                'bbox':          sam3_boxes[j],
                'score':         ped_dets[sam3_mask_idx]['score'],     # the SAM3 mask probability
                'sam3_mask_idx': sam3_mask_idx,
                'binary_mask':   ped_dets[sam3_mask_idx]['binary_mask'],
            })
        return results
