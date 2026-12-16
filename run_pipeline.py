#!/usr/bin/env python3
"""
MeGRA: 3D pseudo-labels (boxes) for a nuScenes-format dataset from camera images + LiDAR.

    python run_pipeline.py --config configs/megra_nuscenes.yaml --scenes scene-0061
    python run_pipeline.py --config configs/megra_nuscenes.yaml --split mini_val
    python run_pipeline.py --config configs/megra_nuscenes.yaml --scene-file my_scenes.txt --run-name part1

Writes <output_dir>/<run_name>_{8class,3class,1class}.json (nuScenes detection submission format, global frame) and
keeps every stage's per-frame results in <output_dir>/cache (a rerun resumes; several processes may share the cache
when they work on different scenes). Paths in the config may use environment variables, e.g. ${MEGRA_MODELS}
(default: <repository>/models) and ${MEGRA_DATA}.
"""
import argparse
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import yaml

REPO = Path(__file__).resolve().parent


def _ns(d):
    if isinstance(d, dict):
        return SimpleNamespace(**{k: _ns(v) for k, v in d.items()})
    return d


def _expand(d):
    if isinstance(d, dict):
        return {k: _expand(v) for k, v in d.items()}
    if isinstance(d, list):
        return [_expand(v) for v in d]
    if isinstance(d, str) and '$' in d:
        out = os.path.expandvars(d)
        if '$' in out:
            sys.exit(f'config: unresolved environment variable in {d!r} (set it or edit the config)')
        return out
    return d


def load_config(path):
    os.environ.setdefault('MEGRA_MODELS', str(REPO / 'models'))
    # every model file comes from scripts/setup_models.sh (pinned revisions): never fetch newer ones at run time
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    # a host CA-bundle path leaked into the container (e.g. RHEL's SSL_CERT_FILE) breaks httpx / gradio at import
    for k in ('SSL_CERT_FILE', 'REQUESTS_CA_BUNDLE'):
        if os.environ.get(k) and not os.path.exists(os.environ[k]):
            del os.environ[k]
    with open(path) as f:
        raw = _expand(yaml.safe_load(f))
    return _ns(raw), raw


def parse_args():
    ap = argparse.ArgumentParser(description='MeGRA pseudo-labelling', formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__)
    ap.add_argument('--config', required=True, help='YAML config (e.g. configs/megra_nuscenes.yaml)')
    sel = ap.add_mutually_exclusive_group()
    sel.add_argument('--scenes', nargs='+', help='scene names')
    sel.add_argument('--scene-file', type=Path, help='text file with one scene name per line')
    sel.add_argument('--split', help='an official nuScenes split of the devkit (train, val, mini_train, mini_val, ...)')
    ap.add_argument('--frame-start', type=int, default=0, help='first keyframe index per scene (0-based)')
    ap.add_argument('--frame-end', type=int, default=None, help='keyframe index per scene to stop before')
    ap.add_argument('--annotated-only', action='store_true',
                    help='only keyframes with ground-truth annotations (datasets that annotate a subset)')
    ap.add_argument('--output-dir', type=Path, default=None, help='overrides output_dir of the config')
    ap.add_argument('--cache-dir', type=Path, default=None, help='stage checkpoints (default <output_dir>/cache)')
    ap.add_argument('--run-name', default=None, help='file stem of the submissions (default megra_<scene or split>)')
    return ap.parse_args()


def main():
    a = parse_args()
    cfg, cfg_raw = load_config(a.config)
    out_dir = Path(a.output_dir or cfg.output_dir)
    cache_dir = Path(a.cache_dir or out_dir / 'cache')
    out_dir.mkdir(parents=True, exist_ok=True)

    from nuscenes.nuscenes import NuScenes
    ds = cfg.dataset
    print(f'Loading {ds.version} from {ds.data_root} ...')
    nusc = NuScenes(version=ds.version, dataroot=ds.data_root, verbose=False)

    if a.scenes:
        scenes = a.scenes
    elif a.scene_file:
        scenes = [s.strip() for s in a.scene_file.read_text().splitlines() if s.strip() and not s.startswith('#')]
    elif a.split:
        from nuscenes.utils.splits import create_splits_scenes
        scenes = create_splits_scenes()[a.split]
    else:
        scenes = [s['name'] for s in nusc.scene]
    known = {s['name'] for s in nusc.scene}
    missing = [s for s in scenes if s not in known]
    if missing:
        sys.exit(f'scenes not in {ds.version}: {missing[:5]}{" ..." if len(missing) > 5 else ""}')
    run_name = a.run_name or ('megra_' + (scenes[0] if len(scenes) == 1 else a.split or f'{len(scenes)}scenes'))

    from megra.data.nuscenes_loader import collect_frames
    print(f'Collecting keyframes of {len(scenes)} scene(s), cameras {list(ds.cameras)} ...')
    frames_per_cam = collect_frames(nusc, scenes, list(ds.cameras), a.frame_start, a.frame_end, a.annotated_only)
    n = len(next(iter(frames_per_cam.values())))
    print(f'{n} keyframe(s) x {len(ds.cameras)} camera(s)\n')
    if not n:
        sys.exit('no keyframes selected')

    from megra.pipeline import run_megra
    from megra.writers.submission import (build_submission, ego_headings, orient_to_travel, remap_submission,
                                          write_submission)
    people, objs = run_megra(cfg, frames_per_cam, nusc, cache_dir)
    sub = build_submission(frames_per_cam, people, objs, split=str(getattr(ds, 'split', 'val')), config=cfg_raw)
    if getattr(getattr(cfg, 'export', None), 'heading_to_travel', True):
        sub = orient_to_travel(sub, ego_headings(nusc, sub['results']))
    for mapping in ('8class', '3class', '1class'):
        write_submission(sub if mapping == '8class' else remap_submission(sub, mapping),
                         out_dir / f'{run_name}_{mapping}.json')
    print(f'\nEvaluate with:\n  python evaluation/evaluate_nuscenes.py --config {a.config} '
          f'--submission {out_dir / f"{run_name}_8class.json"}')


if __name__ == '__main__':
    main()
