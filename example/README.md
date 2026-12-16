# Example run: nuScenes v1.0-mini, scene-0061, first 3 keyframes

A complete run of the final pipeline (all six cameras, every stage from scratch) with its evaluation. Use it as the
expected output: after installing (README sections 4-6), the same commands should give the same numbers.

**Input:** nuScenes v1.0-mini (README section 6), scene-0061, keyframes 0-2 (sample tokens `ca9a282c...`,
`39586f9d...`, `356d81f3...`).

**Commands** (inside the container, from the repository root):

```bash
python run_pipeline.py --config configs/megra_nuscenes.yaml --scenes scene-0061 --frame-end 3 --output-dir output/example
python evaluation/evaluate_nuscenes.py --config configs/megra_nuscenes.yaml --submission output/example/megra_scene-0061_8class.json
python evaluation/evaluate_nuscenes.py --config configs/megra_nuscenes.yaml --submission output/example/megra_scene-0061_3class.json
python evaluation/evaluate_nuscenes.py --config configs/megra_nuscenes.yaml --submission output/example/megra_scene-0061_1class.json
```

**Run:** NVIDIA A40, 25.7 min (model loading included), peak GPU memory 39.1 GB, 98 boxes over the 3 keyframes.

**Files:**

| file | content |
|---|---|
| `megra_scene-0061_{8class,3class,1class}.json` | the submissions (nuScenes detection format, global frame) |
| `megra_scene-0061_*_eval/metrics_summary.json`, `metrics_details.json`, `plots/` | official nuScenes metrics on these 3 keyframes |
| `megra_example.log` | the full log of the run and the evaluations |

**Expected metrics** (real scores; 3 keyframes only, so they say little about the quality of the method; for that see
the README, section 10):

| scheme | mAP | mATE [m] | mASE | mAOE | AP per class |
|---|---|---|---|---|---|
| 8class | 0.1637 | 0.777 | 0.770 | 0.764 | car 0.532, truck 0.192, pedestrian 0.586, others 0 |
| 3class | 0.3473 | 0.603 | 0.597 | 0.595 | vehicle 0.456, pedestrian 0.586, bicycle 0 |
| 1class | 0.5103 | 0.315 | 0.463 | 0.313 | vehicle 0.510 |

**Expect small differences, not identical numbers.** TerraSeg's ground segmentation is not deterministic on the
GPU: the same sweep gives about 0.4 % different labels from one pass to the next, even in the same process (measured).
The post-hoc fit turns that into different poses for some vehicles with few LiDAR returns. Two complete reruns of
this example from scratch (fresh clone, image newly built from `docker/megra.def`, NVIDIA A40):

| | this folder | rerun 1 | rerun 2 |
|---|---|---|---|
| boxes | 98 | 98 | 97 (one car fewer) |
| boxes within 1 mm of this folder | | 83 | 87 |
| 8class mAP | 0.1637 | 0.1637 | 0.1604 |
| 3class mAP | 0.3473 | 0.3492 | 0.3413 |
| 1class mAP | 0.5103 | 0.5135 | 0.4986 |

Pedestrians come out the same in every run; the differences are vehicles. Expect your numbers in about this range.
On another GPU type SAM 3 masks also change by a few pixels. Over all of nuScenes-mini the differences are of the
size of a change of random seed (README, section 10). A rerun that reuses the stage cache (`output/example/cache/`)
gives byte-identical submissions (tested).
