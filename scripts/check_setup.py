#!/usr/bin/env python3
"""
Check the environment, the models and the dataset before a (long) MeGRA run. Takes about a minute; every problem is
reported with its fix. Run it inside the container, with the same config and environment variables as the pipeline:

    python scripts/check_setup.py --config configs/megra_nuscenes.yaml
    python scripts/check_setup.py --config configs/megra_nuscenes.yaml --scene scene-0061 --checksums

Checks: GPU (type, memory) and every compiled extension on it (a tiny computation each); writable cache folders;
every model file (present, size; --checksums: SHA-256 against scripts/models_manifest.txt); the dataset (tables,
cameras, the images and the LiDAR sweep of one keyframe, annotations); the output folder. Exit code 1 if a check fails.
"""
import argparse
import hashlib
import os
import shutil
import sys
import tempfile
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

RESULTS = []                                         # (status, what, detail)
SUPPORTED_CC = {(8, 0), (8, 6), (8, 9), (9, 0)}      # TORCH_CUDA_ARCH_LIST of docker/Dockerfile and docker/megra.def


def report(status, what, detail=''):
    RESULTS.append((status, what, detail))
    print(f'  [{status:4}] {what}' + (f'\n         {detail}' if detail else ''), flush=True)


def check(what, fn, hint):
    """Run fn(); -> its result, or None after reporting FAIL with the hint."""
    try:
        out = fn()
        report('OK', what, out if isinstance(out, str) else '')
        return True
    except Exception as e:
        msg = str(e).splitlines()[0][:200] if str(e) else ''
        if any(k in msg for k in ('Disk quota', 'Errno 122', 'Errno 13', 'Errno 30', 'Read-only', 'No space left')):
            hint = ('a cache folder (home folder by default) is not writable or full: point the caches to a writable '
                    'folder (README section 11, Troubleshooting)')
        report('FAIL', what, f'{type(e).__name__}: {msg}\n         fix: {hint}')
        return None


# ── 1. GPU and compiled extensions ─────────────────────────────────────────────────────────────────────────────────
def check_gpu():
    print('\n1. GPU and compiled extensions')
    import torch
    print(f'  torch {torch.__version__}, CUDA {torch.version.cuda}, Python {sys.version.split()[0]}')
    if not torch.cuda.is_available():
        report('FAIL', 'CUDA GPU visible', 'fix: start the container with GPU access (docker run --gpus all ... / '
                                            'apptainer exec --nv ...) on a machine with an NVIDIA GPU and driver')
        return False
    p = torch.cuda.get_device_properties(0)
    cc, gb = (p.major, p.minor), p.total_memory / 1024 ** 3
    name = f'{p.name}, compute capability {cc[0]}.{cc[1]}, {gb:.0f} GB'
    if cc in SUPPORTED_CC:
        report('OK', 'GPU type', name)
    elif cc > max(SUPPORTED_CC):
        report('WARN', 'GPU type', f'{name}: newer than the built architectures (runs through PTX, untested); for '
                                   f'native kernels rebuild with --build-arg TORCH_CUDA_ARCH_LIST="{cc[0]}.{cc[1]}"')
    else:
        report('FAIL', 'GPU type', f'{name}: older than the built architectures (8.0-9.0); fix: rebuild with '
                                   f'--build-arg TORCH_CUDA_ARCH_LIST="{cc[0]}.{cc[1]}" (untested) or use an '
                                   f'Ampere / Ada / Hopper GPU')
    if gb < 24:
        report('FAIL', 'GPU memory', f'{gb:.0f} GB < 24 GB: SAM 3D Objects does not fit')
    elif gb < 44:
        report('WARN', 'GPU memory', f'{gb:.0f} GB: objects needing more GPU memory are skipped with a warning '
                                     f'(all thesis runs: 48 GB)')
    else:
        report('OK', 'GPU memory', f'{gb:.0f} GB')
    dev = 'cuda'
    hint = ('the image was built for other GPU architectures or the build is broken: rebuild the image '
            '(docker/Dockerfile or docker/megra.def) for this GPU')

    def p3d():
        from pytorch3d.ops import knn_points
        a = torch.rand(1, 64, 3, device=dev)
        knn_points(a, a, K=2)
    check('pytorch3d (CUDA kernel)', p3d, hint)

    def scatter():
        from torch_scatter import scatter_add
        scatter_add(torch.ones(8, device=dev), torch.zeros(8, dtype=torch.long, device=dev))
    check('torch_scatter (CUDA kernel)', scatter, hint)

    def sp():
        import spconv.pytorch as spconv
        idx = torch.tensor([[0, 1, 1, 1], [0, 2, 2, 2]], dtype=torch.int32, device=dev)
        x = spconv.SparseConvTensor(torch.rand(2, 4, device=dev), idx, [4, 4, 4], 1)
        spconv.SubMConv3d(4, 4, 3).to(dev)(x)
    check('spconv (CUDA kernel, TerraSeg)', sp, hint)

    def fa():
        from flash_attn import flash_attn_func
        q = torch.rand(1, 16, 2, 32, device=dev, dtype=torch.float16)
        flash_attn_func(q, q, q)
    check('flash_attn (CUDA kernel; SAM 3D Objects\' attention backend)', fa, hint)

    def gs():
        from gsplat.cuda._backend import _C
        if _C is None:
            raise RuntimeError('gsplat CUDA backend not built')
    check('gsplat (CUDA backend)', gs, hint)

    for mod in ('detectron2._C', 'xformers', 'kaolin', 'sam3', 'moge', 'utils3d', 'nuscenes', 'open3d', 'sklearn', 'shapely', 'cv2'):
        check(f'import {mod}', lambda m=mod: __import__(m), 'the environment is incomplete: rebuild the image '
                                                          '(README section 4)')
    return True


# ── 2. cache folders ───────────────────────────────────────────────────────────────────────────────────────────────
def check_caches():
    print('\n2. writable cache folders (run-time caches of Triton, Warp, CUDA, matplotlib)')
    home = Path.home()
    xdg = Path(os.environ.get('XDG_CACHE_HOME', home / '.cache'))
    dirs = {'Triton': Path(os.environ.get('TRITON_CACHE_DIR', Path(os.environ.get('TRITON_HOME', home)) / '.triton')),
            'Warp / XDG cache': Path(os.environ.get('WARP_CACHE_PATH', xdg)),
            'CUDA kernels': Path(os.environ.get('CUDA_CACHE_PATH', home / '.nv')),
            'matplotlib': Path(os.environ.get('MPLCONFIGDIR', home / '.config' / 'matplotlib'))}
    for what, d in dirs.items():
        def w(d=d):
            d.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=d) as f:       # a quota shows up when writing, not at mkdir
                f.write(b'0' * (1 << 20))
                f.flush()
                os.fsync(f.fileno())
            return str(d)
        check(what, w, 'this folder is not writable or its disk / quota is full: point it to a writable folder '
                       '(README section 11, Troubleshooting)')


# ── 3. models ──────────────────────────────────────────────────────────────────────────────────────────────────────
def sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


def check_models(cfg, checksums):
    print(f'\n3. models (MEGRA_MODELS = {os.environ.get("MEGRA_MODELS")})')
    hint = 'run scripts/setup_models.sh (README section 5); it skips what is already there'
    for k, v in vars(cfg.models).items():
        if not Path(v).exists():
            report('FAIL', f'models.{k}', f'missing: {v}\n         fix: {hint}, or correct the path in the config')
    M = Path(os.environ['MEGRA_MODELS'])
    n_ok, missing, wrong = 0, [], []
    for line in (REPO / 'scripts' / 'models_manifest.txt').read_text().splitlines():
        if not line.strip() or line.startswith('#'):
            continue
        digest, size, rel = line.split(None, 2)
        f = M / rel
        if not f.exists():
            missing.append(rel)
        elif f.stat().st_size != int(size):
            wrong.append(f'{rel} (size {f.stat().st_size}, expected {size}: an interrupted download?)')
        elif checksums and sha256(f) != digest:
            wrong.append(f'{rel} (checksum differs)')
        else:
            n_ok += 1
    if missing:
        report('FAIL', 'model files', f'{len(missing)} missing, e.g. {missing[0]}\n         fix: {hint}')
    if wrong:
        report('FAIL', 'model files', f'{len(wrong)} wrong, e.g. {wrong[0]}\n         fix: delete these files and '
                                      f'rerun scripts/setup_models.sh')
    if not missing and not wrong:
        report('OK', 'model files', f'{n_ok} files, sizes{" and SHA-256 checksums" if checksums else ""} as expected')
    for d in ('sam-3d-objects', 'sam-3d-body', 'LDCM', 'TerraSeg'):
        if not (M / d / '.megra_setup_done').exists():
            report('FAIL', f'model code {d}', f'not set up (commit + patch)\n         fix: {hint}')
    torch_home = Path(os.environ.get('TORCH_HOME', Path.home() / '.cache' / 'torch'))
    hf_home = Path(os.environ.get('HF_HOME', Path.home() / '.cache' / 'huggingface'))
    if not (torch_home / 'hub' / 'facebookresearch_dinov2_main' / 'hubconf.py').exists():
        report('FAIL', 'TORCH_HOME', f'{torch_home} has no DINOv2 hub code\n         fix: export TORCH_HOME='
                                     f'$MEGRA_MODELS/cache/torch (preset in the container)')
    else:
        report('OK', 'TORCH_HOME', str(torch_home))
    if not (hf_home / 'hub' / 'models--Ruicheng--moge-vitl' / 'refs' / 'main').exists():
        report('FAIL', 'HF_HOME', f'{hf_home} has no MoGe cache\n         fix: export HF_HOME=$MEGRA_MODELS/cache/'
                                  f'huggingface (preset in the container), or rerun scripts/setup_models.sh')
    else:
        report('OK', 'HF_HOME', str(hf_home))


# ── 4. dataset ─────────────────────────────────────────────────────────────────────────────────────────────────────
def check_data(cfg, scene_name):
    ds = cfg.dataset
    print(f'\n4. dataset ({ds.data_root}, {ds.version})')
    tables = Path(ds.data_root) / ds.version
    if not tables.is_dir():
        report('FAIL', 'dataset tables', f'{tables} not found\n         fix: set dataset.data_root / version in the '
                                         f'config or MEGRA_DATA (README section 6)')
        return
    from nuscenes.nuscenes import NuScenes
    try:
        nusc = NuScenes(version=ds.version, dataroot=ds.data_root, verbose=False)
    except Exception as e:
        report('FAIL', 'dataset tables', f'{type(e).__name__}: {e}\n         fix: a complete nuScenes-format table '
                                         f'folder is needed (README section 6)')
        return
    report('OK', 'dataset tables', f'{len(nusc.scene)} scenes, {len(nusc.sample)} keyframes')
    channels = {s['channel'] for s in nusc.sensor}
    for c in list(ds.cameras) + ['LIDAR_TOP']:
        if c not in channels:
            report('FAIL', f'sensor {c}', f'not in the dataset (sensors: {sorted(channels)})\n         fix: set '
                                          f'dataset.cameras in the config')
    scenes = {s['name']: s for s in nusc.scene}
    if scene_name and scene_name not in scenes:
        report('FAIL', f'scene {scene_name}', 'not in the dataset')
        return
    sc = scenes[scene_name] if scene_name else nusc.scene[0]
    smp = nusc.get('sample', sc['first_sample_token'])
    from PIL import Image
    for c in ds.cameras:
        def img(c=c):
            p = nusc.get_sample_data_path(smp['data'][c])
            with Image.open(p) as im:
                im.load()
                return f'{Path(p).name} {im.size[0]}x{im.size[1]}'
        check(f'{sc["name"]} keyframe 0: {c} image', img, 'image file missing or unreadable: is samples/ complete?')

    def lid():
        p = Path(nusc.get_sample_data_path(smp['data']['LIDAR_TOP']))
        if p.stat().st_size % 20:
            raise ValueError(f'{p.name}: size not a multiple of 5 float32 per point')
        return f'{p.name}, {p.stat().st_size // 20} points'
    check(f'{sc["name"]} keyframe 0: LIDAR_TOP sweep', lid, 'LiDAR file missing or unreadable: is samples/ complete?')
    if len(nusc.sample_annotation):
        report('OK', 'annotations', f'{len(nusc.sample_annotation)} boxes (needed only for the evaluation)')
    else:
        report('WARN', 'annotations', 'none: the pipeline runs, the evaluation needs annotations')


def check_output(cfg):
    print('\n5. output folder')
    out = Path(cfg.output_dir)

    def w():
        out.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=out):
            pass
        free = shutil.disk_usage(out).free / 1024 ** 3
        if free < 20:
            raise OSError(f'only {free:.0f} GB free (the cache of a nuScenes scene is ~2 GB, trainval: hundreds)')
        return f'{out.resolve()} ({free:.0f} GB free)'
    check('output_dir writable', w, 'set output_dir in the config or --output-dir to a writable folder with space')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', required=True)
    ap.add_argument('--scene', default=None, help='scene whose first keyframe is read (default: the first scene)')
    ap.add_argument('--checksums', action='store_true', help='SHA-256 of every model file (~2 min for ~23 GB)')
    a = ap.parse_args()
    from run_pipeline import load_config
    cfg, _ = load_config(a.config)
    for step in (check_gpu, check_caches, lambda: check_models(cfg, a.checksums), lambda: check_data(cfg, a.scene),
                 lambda: check_output(cfg)):
        try:
            step()
        except Exception:
            report('FAIL', 'check crashed', traceback.format_exc().strip().splitlines()[-1])
    n_fail = sum(s == 'FAIL' for s, _, _ in RESULTS)
    n_warn = sum(s == 'WARN' for s, _, _ in RESULTS)
    print(f'\n{"READY" if not n_fail else "NOT READY"}: {n_fail} failed, {n_warn} warning(s), '
          f'{len(RESULTS) - n_fail - n_warn} ok.')
    sys.exit(1 if n_fail else 0)


if __name__ == '__main__':
    main()
