# MeGRA: Reconstruction-First 3D Autolabeling of Driving Scenes with Generative Foundation Models

Software of the MSc thesis of Leander Khang Le Ba (TU Delft, 2026) [[0]](#ref-0) ([thesis](https://resolver.tudelft.nl/uuid:7046c9a6-1f10-4fcf-a87d-02d129fff820)). MeGRA (Measurement-Grounded Reconstruction for
Autolabeling) produces 3D bounding-box pseudo-labels for a driving dataset in
**nuScenes format** [[9]](#ref-9) from its camera images and LiDAR, without any 3D annotation. Instead of fitting boxes to sparse
LiDAR points, it reconstructs every detected object completely with generative 3D models (SAM 3D Objects / SAM 3D
Body) and then fits the reconstruction to the LiDAR measurements. The output is a nuScenes detection submission
(`.json`) per class scheme, which can be scored with the official nuScenes metrics or used to train a 3D detector.

**Results.** A CenterPoint detector trained only on MeGRA's labels of the 700 nuScenes train scenes (no human 3D
labels), evaluated on nuScenes val against the human annotations (mean of 3 training runs, AP in %):

| class scheme | trained on MeGRA's labels | trained on VESPA's labels (from the VESPA paper [[1]](#ref-1)) |
|---|---|---|
| 1 class (all objects) | **58.1** ± 0.7 | 53.0 |
| 3 classes (vehicle, pedestrian, bicycle) | **57.8** ± 0.4 | 46.5 |
| 8 classes | **33.4** ± 0.1 | 24.8 |

VESPA [[1]](#ref-1) ([code](https://github.com/TUMFTM/VESPA)) is the strongest competing autolabeling method in the thesis; its
numbers are those reported in its paper, obtained with the same CenterPoint training. Per-class APs, TP errors, how
the detector was trained and the quality of the labels themselves are in
[section 10](#10-results-of-the-thesis-for-reference).

## 1. Method in brief

Per keyframe and camera:

| stage | model / rule |
|---|---|
| 1. segmentation | **SAM 3** [[2]](#ref-2) text prompts (car, truck, bus, trailer, construction vehicle, bicycle, motorcycle, pedestrian), score ≥ 0.5; cross-class duplicates removed by mask IoU |
| 2. LiDAR | the keyframe sweep, motion-compensated to the camera's timestamp; ego-vehicle returns removed; ground removed by **TerraSeg** [[7]](#ref-7) (per sweep) |
| 3. return selection | per mask (eroded 3 px): DBSCAN on the returns' ego x, y with a per-class radius, the biggest cluster; vehicles / two-wheelers cut off at the image border are grown beyond it (region growing over the LiDAR returns outside the image, 0.3 m steps, up to a per-class maximum length); glass handled with SAM 3 window masks. No returns: the neighbouring sweeps (±3) instead |
| 4. vehicles, two-wheelers | **SAM 3D Objects** [[3]](#ref-3) (seed 42) on a metric point map from **LDCM** [[5]](#ref-5) depth completion (a MoGe-2 [[6]](#ref-6) depth prior fused with the LiDAR) (image + the selected LiDAR returns); then a **post-hoc fit**: one transform of SAM 3D's object (per-axis scale 0.85–1.6, shift, turn about the vertical) to the LiDAR returns, the free space along the LiDAR beams and the mask (main and neighbouring camera) |
| 5. pedestrians | **SAM 3D Body** [[4]](#ref-4) (the SAM 3 mask as prompt), moved along its own camera ray onto its LiDAR returns (projective ICP) |
| 6. boxes | gravity-aligned box of each mesh; riders merged into their bicycle / motorcycle box; duplicates across adjacent cameras removed; vehicle heading towards the ego's direction of travel |

Every final setting is in `configs/megra_nuscenes.yaml`; the constants of the post-hoc fit are at the top of
`megra/models/posthoc_fit.py`.

## 2. Repository layout

```
run_pipeline.py                 entry point: run MeGRA on scenes of a dataset -> submission JSONs
configs/megra_nuscenes.yaml     the final configuration (data paths, model paths, all hyperparameters)
configs/class_mapping/          8class / 3class / 1class schemes (output remapping + evaluation classes)
megra/
  pipeline.py                   stage orchestration, checkpoints, person depth, boxes, rider merge
  models/sam3_segmentor.py      SAM 3 wrapper
  models/sam3d_objects.py       SAM 3D Objects + LDCM point map
  models/posthoc_fit.py         object evidence (returns, free space, masks) and the post-hoc fit
  models/sam3d_body.py          SAM 3D Body wrapper
  fitting/                      box fitting, person ICP
  data/nuscenes_loader.py       keyframe / camera / LiDAR records of a nuScenes-format dataset
  utils/                        LiDAR loading + ground masks, TerraSeg wrapper, ...
  cross_camera_merge.py         duplicate suppression between adjacent cameras
  writers/submission.py         nuScenes submission format, heading at export
evaluation/evaluate_nuscenes.py official nuScenes detection metrics on a submission
tools/merge_submissions.py      merge the submissions of several runs (e.g. one job per scene)
scripts/setup_models.sh         download model code (pinned commits + patches) and checkpoints
scripts/check_setup.py          check environment, GPU kernels, caches, models and data before a run
scripts/models_manifest.txt     expected model files (size, SHA-256)
third_party/patches/            the small patches applied to the model repositories
docker/                         Dockerfile, Apptainer recipe, exact package lock
example/                        an example run (nuScenes v1.0-mini scene-0061): output, metrics, log
```

## 3. Requirements

- Linux, an NVIDIA GPU with **48 GB** memory (all thesis runs: A40 / L40 48 GB) and a driver for CUDA 12.8 (≥ 570).
  The example run (3 keyframes, every stage) peaks at 39.1 GB; single SAM 3D Objects runs of earlier pipeline variants
  needed up to ~44 GB. An object that runs out of GPU memory is skipped with a warning, so smaller
  GPUs run but may lose objects.
- ~64 GB RAM (the 3-keyframe test used 32 GB).
- GPU compute capability 8.0–9.0 (Ampere, Ada, Hopper): the compiled extensions are built for these only. A V100 fails
  with "no kernel image is available"; for other GPUs rebuild with `--build-arg TORCH_CUDA_ARCH_LIST=...`.
- Docker with the NVIDIA Container Toolkit, or Apptainer / Singularity.
- ~25 GB for models, plus the dataset.
- Hugging Face account with access to the gated models **facebook/sam3**, **facebook/sam-3d-objects** and
  **facebook/sam-3d-body-dinov3**: access has to be requested on their model pages first (section 5).
- Runtime: about **7 GPU-minutes per keyframe** with six cameras on an A40 (3 keyframes of scene-0061: 25.7 min including
  model loading; a nuScenes scene of ~40 keyframes: ≈ 5 GPU-h), dominated by SAM 3D Objects (one run per object).

## 4. Installation

### 4a. Docker

```bash
git clone <this repository> megra && cd megra
docker build -t megra -f docker/Dockerfile .          # ~1 h (compiles pytorch3d, detectron2, gsplat, ...)
```

The image contains the exact Python environment of the thesis runs (Python 3.11, PyTorch 2.7.1 + CUDA 12.8, the
package versions in `docker/requirements.lock`). Compiled extensions are built for GPU architectures 8.0, 8.6, 8.9,
9.0 (A100, RTX 30xx / A40, RTX 40xx / L40, H100); change `TORCH_CUDA_ARCH_LIST` in the Dockerfile for other GPUs.

Start a container with the repository, the models folder and the data mounted:

```bash
docker run --gpus all -it --rm --shm-size 16g \
    -v $PWD:/workspace/megra \
    -v /path/to/megra_models:/models \
    -v /path/to/datasets:/data \
    megra bash
```

Inside the container `MEGRA_MODELS=/models`, `MEGRA_DATA=/data`, `TORCH_HOME` / `HF_HOME` under `/models/cache` are
already set.

### 4b. Apptainer / Singularity (clusters without Docker)

```bash
apptainer build --fakeroot megra.sif docker/megra.def      # or: apptainer build megra.sif docker-daemon://megra:latest
apptainer exec --nv --cleanenv --bind /path/to/megra_models:/models --bind /path/to/datasets:/data \
    --env MEGRA_MODELS=/models,MEGRA_DATA=/data,TORCH_HOME=/models/cache/torch,HF_HOME=/models/cache/huggingface,PYTHONPATH=$PWD \
    megra.sif bash
```

## 5. Models

Three of the checkpoints are **gated** on Hugging Face: they can only be downloaded by an account that has been granted
access. Before the first setup:

1. **Request access** (logged in to Hugging Face) on each model page, with the form there; the approval can take some
   time. Wait until each page says that you have access:
   - https://huggingface.co/facebook/sam3
   - https://huggingface.co/facebook/sam-3d-objects
   - https://huggingface.co/facebook/sam-3d-body-dinov3
2. **Create an access token** of type *Read*: https://huggingface.co/settings/tokens
3. **Log in** once, inside the container (the token is stored in `$HF_HOME`, i.e. in the mounted models folder):
   ```bash
   hf auth login                     # paste the token; "n" to adding it as a git credential
   ```
   (or `export HF_TOKEN=<token>` for the setup run only)

Then, inside the container:

```bash
bash scripts/setup_models.sh          # into $MEGRA_MODELS (/models in the container); idempotent; ~25 GB
```

A `403` / `GatedRepoError` during the setup means the access to that model has not been granted (yet).

Then check the whole setup (GPU and compiled extensions, cache folders, every model file, the dataset):

```bash
python scripts/check_setup.py --config configs/megra_nuscenes.yaml              # ~1 min; READY / NOT READY + fixes
python scripts/check_setup.py --config configs/megra_nuscenes.yaml --checksums  # + SHA-256 of every model file
```

It clones the model code at the commits the thesis used, applies `third_party/patches/` (local torch-hub clones
instead of contacting GitHub at every load; SAM 3D Body's detector also returns scores; LDCM's MoGe imports a
renamed newer `utils3d`), downloads the checkpoints and pre-fills the torch-hub / Hugging Face caches (the DINOv2 / DINOv3 [[8]](#ref-8) image
encoders that SAM 3D Objects, LDCM and SAM 3D Body load at start-up, and MoGe):

```
$MEGRA_MODELS/
  sam3/sam3.pt, bpe_simple_vocab_16e6.txt.gz                facebook/sam3 (gated)
  sam-3d-objects/  (+ checkpoints/hf/pipeline.yaml ...)     github facebookresearch/sam-3d-objects, facebook/sam-3d-objects (gated)
  sam-3d-body/     (+ checkpoints/sam-3d-body-dinov3/)       github facebookresearch/sam-3d-body, facebook/sam-3d-body-dinov3 (gated)
  LDCM/            (+ checkpoints/LDCM/ldcm.pt, checkpoints/moge-2-vits-normal/model.pt)
  TerraSeg/        (+ checkpoints/terraseg_s.pth)
  ldcm_utils3d_vendor/
  cache/torch, cache/huggingface                            DINOv2 / DINOv3 hub code + weights, MoGe
```

The paths are set in the `models:` section of the config; change them there if you keep the models elsewhere.

## 6. Data

Any dataset in **nuScenes format** works: the nuScenes devkit tables (`scene`, `sample`, `sample_data`,
`calibrated_sensor`, `ego_pose`, ...), camera images, and a LiDAR channel `LIDAR_TOP` with `.pcd.bin` sweeps (5
float32 per point) linked by `prev` / `next`. Ground-truth annotations are only needed for the evaluation.

**nuScenes v1.0-mini** (for the example; 10 scenes, ~4 GB): download "Mini" from https://www.nuscenes.org/download
(free registration; CC BY-NC-SA 4.0) and unpack it so that

```
$MEGRA_DATA/nuscenes/v1.0-mini/  samples/  sweeps/  maps/
```

For the full dataset use `version: v1.0-trainval` (same folder).

**Where to set paths / what to change for another dataset** (`configs/megra_nuscenes.yaml`, copy it for a new
dataset):

| key | meaning |
|---|---|
| `dataset.data_root`, `dataset.version` | dataset folder and its table folder name |
| `dataset.cameras` | camera channels to label (e.g. 3 front cameras) |
| `dataset.neighbour_cameras` | which cameras overlap at each camera's left / right image border |
| `cross_camera_merge.adjacent_cam_pairs` | pairs of cameras that share an image border (left camera first) |
| `dataset.lidar_window` | sweeps before / after the keyframe for objects without returns in the keyframe sweep (nuScenes: 3; ECP: 2) |
| `output_dir` | where submissions and the cache go |
| `models.*` | model paths (default: `${MEGRA_MODELS}/...`) |

`configs/megra_ecp.yaml` is the same pipeline for a converted dataset with three front cameras (EuroCity Persons
2.0 [[12]](#ref-12) in the thesis). All other keys are the method's final hyperparameters, used unchanged on both datasets.

## 7. Running

Before the first run: `python scripts/check_setup.py --config configs/megra_nuscenes.yaml` (section 5).

```bash
# one scene (all its keyframes, all configured cameras)
python run_pipeline.py --config configs/megra_nuscenes.yaml --scenes scene-0061

# an official split of the devkit, or a list of scenes
python run_pipeline.py --config configs/megra_nuscenes.yaml --split mini_val
python run_pipeline.py --config configs/megra_nuscenes.yaml --scene-file my_scenes.txt --run-name part1

# a few keyframes (per-scene keyframe indices), or only annotated keyframes
python run_pipeline.py --config configs/megra_nuscenes.yaml --scenes scene-0061 --frame-end 5
python run_pipeline.py --config configs/megra_nuscenes.yaml --annotated-only
```

Output in `output_dir` (default `./output`):

- `megra_<scene|split>_8class.json`, `_3class.json`, `_1class.json`: nuScenes detection submissions (global frame;
  `detection_score` = the SAM 3 mask score; velocity 0).
- `cache/`: every stage's per-frame results, keyed by sample token. A stopped run resumes where it stopped; a changed
  setting recomputes only the affected stages. Several processes (e.g. one cluster job per scene) can share one
  `output_dir`; merge their submissions with
  `python tools/merge_submissions.py --out output/megra_all output/megra_scene-0061 output/megra_scene-0103 ...`.

The log prints the stages per camera (SAM 3, windows, TerraSeg, SAM 3D Body, then SAM 3D Objects + fit per object).

**Where everything lands** (defaults; `output_dir` in the config, or `--output-dir` / `--cache-dir` on the command line):

| what | where | created by |
|---|---|---|
| submissions | `output/megra_<scene or split>_{8class,3class,1class}.json` (`--run-name` sets the stem) | `run_pipeline.py` |
| stage cache | `output/cache/<camera>/<stage>__<settings hash>/<sample token>.pkl.gz`, TerraSeg masks in `output/cache/_lidar/` | `run_pipeline.py`, built during the first run, reused by every later run |
| evaluation | `output/megra_<...>_8class_eval/` (`_eval_scores1/` with `--scores-one`): `metrics_summary.json`, `metrics_details.json`, `plots/`; `--out-dir` sets it | `evaluation/evaluate_nuscenes.py` |
| models | `models/` (= `$MEGRA_MODELS`) | `scripts/setup_models.sh` |

The stage cache is part of how the pipeline works (later stages read earlier stages' results from it), so it is always
written; delete `output/cache/` to recompute everything. A rerun with the same settings skips every finished stage
(the log shows `0 of N frame(s) to do`).

## 8. Evaluation (nuScenes protocol)

```bash
python evaluation/evaluate_nuscenes.py --config configs/megra_nuscenes.yaml --submission output/megra_scene-0061_8class.json
python evaluation/evaluate_nuscenes.py --config configs/megra_nuscenes.yaml --submission output/megra_scene-0061_3class.json --scores-one
```

The nuScenes devkit's detection evaluation (mAP over centre-distance thresholds 0.5 / 1 / 2 / 4 m, TP errors
mATE / mASE / mAOE at 2 m, nuScenes class ranges, NDS) on exactly the keyframes in the submission, with the classes of
its scheme (`configs/class_mapping/`). `--scores-one` sets every score to 1 (the protocol for comparing with
pseudo-labellers without confidences, e.g. VESPA). Results: next to the submission, in `<submission stem>_eval/` (`_eval_scores1/`):
`metrics_summary.json`, `metrics_details.json`, `plots/`. Velocity is not estimated, so mAVE (and with it NDS) is not meaningful: report mAP
and mATE / mASE / mAOE.

For a dataset whose annotations use other category names, add them to `gt_categories` in
`configs/class_mapping/*.yaml`.

## 9. Example run

`example/` holds a complete run on **nuScenes v1.0-mini, scene-0061, first 3 keyframes** (every stage from scratch,
six cameras): the three submissions, their official metrics and the log, with the commands to reproduce it
(`example/README.md`):

```bash
python run_pipeline.py --config configs/megra_nuscenes.yaml --scenes scene-0061 --frame-end 3 --output-dir output/example
python evaluation/evaluate_nuscenes.py --config configs/megra_nuscenes.yaml --submission output/example/megra_scene-0061_8class.json
```

Expected (A40, 25.7 min, 98 boxes): 8class mAP 0.1637, 3class 0.3473, 1class 0.5103; reruns from scratch
vary by up to ~0.01 mAP (see the note in `example/README.md`). Three keyframes only test that everything works; the method's quality is in
section 10.

## 10. Results of the thesis (for reference)

Pseudo-label quality on nuScenes v1.0-mini (all 10 scenes, 404 keyframes, real scores; scores = 1 in brackets):

| scheme | mAP | mATE [m] | mASE |
|---|---|---|---|
| 1class | 0.497 (0.399) | 0.329 (0.423) | 0.308 (0.385) |
| 3class | 0.470 (0.404) | 0.288 (0.400) | 0.395 (0.445) |
| 8class | 0.331 (0.268) | 0.513 (0.648) | 0.483 (0.520) |

Reproduced with this repository (fresh clone, models from `scripts/setup_models.sh`, the image from `docker/megra.def`,
NVIDIA A40 / L40 GPUs; the mini run split into 40 jobs of 10 keyframes and merged with `tools/merge_submissions.py`):

| scheme | mAP | mATE [m] | mASE |
|---|---|---|---|
| 1class | 0.494 (0.396) | 0.331 (0.424) | 0.309 (0.385) |
| 3class | 0.465 (0.397) | 0.283 (0.392) | 0.395 (0.447) |
| 8class | 0.323 (0.260) | 0.511 (0.637) | 0.484 (0.523) |

13295 boxes (thesis 13279). The differences are of the size of a change of random seed (the thesis pipeline without
the post-hoc fit, seeds 42 / 43: 8class mAP 0.324 / 0.327); see the note in `example/README.md`.

CenterPoint trained on MeGRA's labels of all 700 nuScenes train scenes, evaluated on nuScenes val (mean ± sd of 3
training runs; AP in %). MeGRA's labels have no velocity (0), so mAVE and NDS are not comparable with VESPA's.

| scheme | labels | mAP | mATE [m] | mASE | mAOE |
|---|---|---|---|---|---|
| 1class | MeGRA | **58.1** ± 0.7 | 0.268 | 0.314 | 1.100 |
| | VESPA (paper) | 53.0 | 0.351 | 0.350 | 0.765 |
| 3class | MeGRA | **57.8** ± 0.4 | 0.224 | 0.377 | 1.068 |
| | VESPA (paper) | 46.5 | 0.384 | 0.365 | 0.868 |
| 8class | MeGRA | **33.4** ± 0.1 | 0.498 | 0.372 | 1.322 |
| | VESPA (paper) | 24.8 | 0.600 | 0.375 | 1.079 |

Per class (3class): bicycle 39.1 (VESPA 15.6), pedestrian 80.7 (75.1), vehicle 53.5 (49.0).
Per class (8class): car 59.8 (52.2), truck 23.2 (18.0), bus 29.1 (27.6), trailer 0.3 (0.0), construction vehicle
6.1 (2.3), pedestrian 80.7 (74.0), motorcycle 43.2 (20.1), bicycle 25.1 (4.4).

Persons on EuroCity Persons 2.0 [[12]](#ref-12) (ECP, converted to nuScenes format; three front cameras), with the
settings of `configs/megra_ecp.yaml`: MeGRA's pedestrian boxes on the 1652 annotated val keyframes of the 172 ECP
scenes labelled in the thesis (4831 annotated pedestrians), compared with ECP's 3D person
annotations. These give the 3D position of each person but no box size, so boxes are matched by centre distance in bird's-eye view only (as in the nuScenes protocol,
without a size or IoU criterion), within CAM_FRONT's field of view up to 40 m:

| class | AP@0.5 m | AP@1 m | AP@2 m | AP@4 m | mean AP | centre error of the matches at 2 m [m] (mean / median) |
|---|---|---|---|---|---|---|
| pedestrian | 0.596 | 0.640 | 0.678 | 0.719 | 0.658 | 0.25 / 0.14 |

The conversion of ECP to nuScenes format and this evaluation are not part of this repository.

**How the detector was trained** (not part of this repository): with VESPA's training and evaluation code
([TUMFTM/VESPA](https://github.com/TUMFTM/VESPA) at commit `32dc22b`, CenterPoint [[10]](#ref-10) in OpenPCDet [[11]](#ref-11)) and its
config `configs_train/nuscenes/cbgs_voxel0075_res3d_centerpoint.yaml`, unchanged except the velocity code weights
(the last two entries of `code_weights`) set to 0, because MeGRA's boxes carry no velocity. Training data: MeGRA's
`_8class` / `_3class` / `_1class` submission of all 700 train scenes (`run_pipeline.py --split train`, merged with
`tools/merge_submissions.py`). VESPA's info creation expects `"split": "all"` in the file and an entry for every
nuScenes sample, so the split field was set to `"all"` and an empty list added for every sample without labels (the
val samples; they are not used: evaluation reads the real val annotations). Evaluation on nuScenes val with VESPA's
evaluation; 3 training runs per scheme without a fixed seed, as in VESPA.

## 11. Troubleshooting

Run `python scripts/check_setup.py --config configs/megra_nuscenes.yaml` first: it finds most of the problems below in
about a minute. All scripts can simply be rerun after a fix: `setup_models.sh` and `run_pipeline.py` skip what is done.

| message | cause | fix |
|---|---|---|
| `CUDA error: no kernel image is available for execution on the device` | the GPU's architecture is not among those the image was built for (8.0-9.0; e.g. a V100 is 7.0) | rebuild with `--build-arg TORCH_CUDA_ARCH_LIST="<x.y>"` (Docker) / edit it in `docker/megra.def`, or use an Ampere / Ada / Hopper GPU |
| `CUDA GPU visible` fails, `CUDA driver not available` | the container has no GPU | `docker run --gpus all` (needs the NVIDIA Container Toolkit), `apptainer exec --nv` |
| `Disk quota exceeded` / `Permission denied` for `~/.triton`, `~/.cache`, `~/.nv` | Triton, Warp, CUDA and matplotlib write run-time caches into the home folder, which is small or read-only on many clusters | point them to a writable folder, e.g. Apptainer: `--env XDG_CACHE_HOME=$PWD/output/.cache,TRITON_HOME=$PWD/output/.cache,MPLCONFIGDIR=$PWD/output/.cache/matplotlib,CUDA_CACHE_PATH=$PWD/output/.cache/nv` (Docker: the same with `-e`) |
| `GatedRepoError`, `401` / `403` in `setup_models.sh` | no access to a gated model, or not logged in | section 5: request access, wait until it is granted, `hf auth login` (or `HF_TOKEN`), rerun |
| `Disk quota exceeded` during `hf auth login` | the token is saved in `$HF_HOME`, by default in the home folder | inside the container `HF_HOME` is in the models folder; or skip the login and give the token for the setup run only: `export HF_TOKEN=...` |
| `[warn] SAM 3D Objects failed ... CUDA out of memory` | the GPU has less memory than that object needs | the object is skipped (labels lose it); use a 48 GB GPU |
| `FileNotFoundError` in `ssl` / `httpx` at start-up | a certificate path of the host system leaks into the container | `run_pipeline.py` ignores it; for other scripts start Apptainer with `--cleanenv` |
| `config: unresolved environment variable` | `MEGRA_DATA` (or `MEGRA_MODELS`) is not set | set it, or write the path into the config |
| `[warn] corrupt checkpoint ... deleted, recomputed` | a run was killed while writing that file | nothing to do: it is recomputed |
| `apptainer build`: `chmod ... operation not permitted` / `permission denied` | the build's temporary folder is on a network file system (NFS) that refuses permission changes | build with a node-local temporary folder: `APPTAINER_TMPDIR=/tmp apptainer build --fakeroot megra.sif docker/megra.def` (~20 GB free needed there) |
| Docker build: `Killed` / `c++: fatal error: Killed signal` | not enough RAM for the parallel compile jobs | `docker build --build-arg MAX_JOBS=2 ...` (rerun: finished build steps are cached) |
| Docker fills the system disk although `data-root` points to another disk | Docker's containerd image store (default in recent Docker versions) ignores `data-root` | add `"features": {"containerd-snapshotter": false}` to `/etc/docker/daemon.json`; Docker's data folder must be on a Linux file system (ext4), not NTFS / exFAT |

## 12. Notes

- **Determinism.** SAM 3D Objects samples with a fixed seed (42), but TerraSeg's ground segmentation is not
  deterministic on the GPU (about 0.4 % of a sweep's labels change between passes), so a run from scratch differs
  slightly from the previous one: some vehicles with few LiDAR returns get other poses, at the scale of a change of
  seed (section 10, `example/README.md`). Reruns on the same stage cache are byte-identical.
- **Licenses.** The MeGRA code: MIT (`LICENSE`); the patches in `third_party/patches/` modify the respective model repositories and fall under their licenses. The models keep their own licenses (SAM 3 / SAM 3D: SAM License;
  MoGe-2 weights: CC BY-NC-SA 4.0; LDCM, TerraSeg, DINOv2 / v3: see their repositories); nuScenes data: CC BY-NC-SA 4.0.

## 13. References

0. <a name="ref-0"></a>L. K. Le Ba. *MeGRA: Reconstruction-First 3D Autolabeling of Driving Scenes with Generative Foundation Models.*
   MSc thesis, Delft University of Technology, 2026. https://resolver.tudelft.nl/uuid:7046c9a6-1f10-4fcf-a87d-02d129fff820
1. <a name="ref-1"></a>L. Tempfli, E. Rivera, M. Lienkamp. *VESPA: Open-World Auto-Labeling for 3D Object Detection in Autonomous
   Driving.* CVPR Findings 2026. https://github.com/TUMFTM/VESPA
2. <a name="ref-2"></a>N. Carion et al. *SAM 3: Segment Anything with Concepts.* ICLR 2026. https://github.com/facebookresearch/sam3
3. <a name="ref-3"></a>X. Chen et al. *SAM 3D: 3Dfy Anything in Images.* CVPR 2026. https://github.com/facebookresearch/sam-3d-objects
4. <a name="ref-4"></a>X. Yang et al. *SAM 3D Body: Robust Full-Body Human Mesh Recovery.* CVPR 2026.
   https://github.com/facebookresearch/sam-3d-body
5. <a name="ref-5"></a>Z. Yu et al. *Large Depth Completion Model from Sparse Observations.* ICLR 2026. https://github.com/aigc3d/LDCM
6. <a name="ref-6"></a>R. Wang et al. *MoGe-2: Accurate Monocular Geometry with Metric Scale and Sharp Details.* NeurIPS 2025 (the
   depth model inside LDCM). https://github.com/microsoft/MoGe
7. <a name="ref-7"></a>T. Lentsch, S. Montiel-Marín, H. Caesar, D. M. Gavrila. *TerraSeg: Self-Supervised Ground Segmentation for Any
   LiDAR.* CVPR 2026. https://github.com/TedLentsch/TerraSeg
8. <a name="ref-8"></a>M. Oquab et al. *DINOv2: Learning Robust Visual Features without Supervision.* TMLR 2024; O. Siméoni et al.
   *DINOv3.* arXiv:2508.10104, 2025 (image encoders inside SAM 3D Objects, LDCM and SAM 3D Body).
9. <a name="ref-9"></a>H. Caesar et al. *nuScenes: A Multimodal Dataset for Autonomous Driving.* CVPR 2020. https://www.nuscenes.org
10. <a name="ref-10"></a>T. Yin, X. Zhou, P. Krähenbühl. *Center-Based 3D Object Detection and Tracking.* CVPR 2021.
11. <a name="ref-11"></a>OpenPCDet Development Team. *OpenPCDet: An Open-source Toolbox for 3D Object Detection from Point Clouds.* 2020.
    https://github.com/open-mmlab/OpenPCDet
12. <a name="ref-12"></a>S. Krebs, M. Braun, D. M. Gavrila. *EuroCity Persons 2.0: A Large and Diverse Dataset of Persons in Traffic.*
    IEEE TPAMI 46(12), 2024.
