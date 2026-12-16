#!/usr/bin/env python3
"""
Evaluate a MeGRA submission with the official nuScenes detection metrics (mAP, mATE, mASE, mAOE, NDS) of the nuScenes
devkit, on exactly the keyframes the submission contains (so a run over a few scenes or keyframes is evaluated on
those), with the class scheme of the submission (8class / 3class / 1class, configs/class_mapping/).

    python evaluation/evaluate_nuscenes.py --config configs/megra_nuscenes.yaml --submission output/megra_scene-0061_3class.json
    python evaluation/evaluate_nuscenes.py ... --scores-one         # every detection_score = 1 (comparison with
                                                                    # pseudo-labellers without scores, e.g. VESPA)

Writes <out_dir>/metrics_summary.json, metrics_details.json, plots/ (default out_dir: next to the submission,
<submission stem>_eval[_scores1]/) and prints the summary.

Changes to the devkit's behaviour (monkey-patched for the duration of the call only):
  - ground-truth category names -> classes from configs/class_mapping/<scheme>.yaml (gt_categories)
  - the evaluated samples are the submission's sample tokens (devkit "custom split" path)
  - class names such as 'vehicle' are accepted (DETECTION_NAMES extended)
  - TP-error interpolation when all scores are equal (otherwise np.interp gets a flat x-axis and mATE / mASE / mAOE
    are garbage); one-class plots
Everything else (matching by centre distance 0.5 / 1 / 2 / 4 m, TP errors at 2 m, class ranges, the GT filter by
LiDAR / radar points and bike racks, NDS) is the devkit's.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))


def _detection_config(scheme: dict):
    from nuscenes.eval.common.config import config_factory
    cfg = config_factory('detection_cvpr_2019')
    ranges = {k: v for k, v in scheme['class_ranges'].items()}
    cfg.class_range = {k: ranges[k] for k in scheme['classes']}
    cfg.class_names = list(cfg.class_range)
    return cfg


def _accumulate_equal_scores():
    """The devkit's accumulate, with TP-error interpolation by match index when all scores are equal."""
    from nuscenes.eval.common.utils import attr_acc, center_distance, cummean, scale_iou, velocity_l2, yaw_diff
    from nuscenes.eval.detection.data_classes import DetectionMetricData

    def accumulate(gt_boxes, pred_boxes, class_name, dist_fcn, dist_th, verbose=False):
        npos = len([1 for b in gt_boxes.all if b.detection_name == class_name])
        if npos == 0:
            return DetectionMetricData.no_predictions()
        preds = [b for b in pred_boxes.all if b.detection_name == class_name]
        confs = [b.detection_score for b in preds]
        order = [i for (v, i) in sorted((v, i) for (i, v) in enumerate(confs))][::-1]
        tp, fp, conf = [], [], []
        md = {'trans_err': [], 'vel_err': [], 'scale_err': [], 'orient_err': [], 'attr_err': [], 'conf': [], 'idx': []}
        taken = set()
        for ind in order:
            pb = preds[ind]
            min_dist, match = np.inf, None
            for gi, gb in enumerate(gt_boxes[pb.sample_token]):
                if gb.detection_name == class_name and (pb.sample_token, gi) not in taken:
                    d = dist_fcn(gb, pb)
                    if d < min_dist:
                        min_dist, match = d, gi
            conf.append(pb.detection_score)
            if min_dist < dist_th:
                taken.add((pb.sample_token, match))
                tp.append(1); fp.append(0)
                gb = gt_boxes[pb.sample_token][match]
                md['trans_err'].append(center_distance(gb, pb))
                md['vel_err'].append(velocity_l2(gb, pb))
                md['scale_err'].append(1 - scale_iou(gb, pb))
                md['orient_err'].append(yaw_diff(gb, pb, period=np.pi if class_name == 'barrier' else 2 * np.pi))
                md['attr_err'].append(1 - attr_acc(gb, pb))
                md['conf'].append(pb.detection_score)
                md['idx'].append(len(tp) - 1)
            else:
                tp.append(0); fp.append(1)
        if not md['trans_err']:
            return DetectionMetricData.no_predictions()
        tp, fp, conf = np.cumsum(tp).astype(float), np.cumsum(fp).astype(float), np.array(conf)
        prec, rec = tp / (fp + tp), tp / float(npos)
        rec_i = np.linspace(0, 1, DetectionMetricData.nelem)
        prec = np.interp(rec_i, rec, prec, right=0)
        conf = np.interp(rec_i, rec, conf, right=0)
        idx = np.interp(rec_i, rec, list(range(len(rec))), right=0)
        conf_ref = np.array(md['conf'])
        for key in ('trans_err', 'vel_err', 'scale_err', 'orient_err', 'attr_err'):
            tmp = cummean(np.array(md[key]))
            if np.ptp(conf_ref) < 1e-9:              # all scores equal: interpolate by match index
                md[key] = np.interp(idx, md['idx'], tmp)
            else:                                    # the devkit's interpolation by score
                md[key] = np.interp(conf[::-1], conf_ref[::-1], tmp[::-1])[::-1]
        return DetectionMetricData(recall=rec_i, precision=prec, confidence=conf, trans_err=md['trans_err'],
                                   vel_err=md['vel_err'], scale_err=md['scale_err'], orient_err=md['orient_err'],
                                   attr_err=md['attr_err'])
    return accumulate


def _summary_plot_one_class():
    """The devkit's summary plot with squeeze=False (a one-class scheme otherwise crashes)."""
    import matplotlib.pyplot as plt
    import nuscenes.eval.detection.render as R

    def summary_plot(md_list, metrics, min_precision, min_recall, dist_th_tp, savepath=None):
        n = len(R.DETECTION_NAMES)
        _, axes = plt.subplots(nrows=n, ncols=2, figsize=(15, 5 * n), squeeze=False)
        for i, name in enumerate(R.DETECTION_NAMES):
            t1, t2 = ('Recall vs Precision', 'Recall vs Error') if i == 0 else (None, None)
            ax1 = R.setup_axis(xlim=1, ylim=1, title=t1, min_precision=min_precision, min_recall=min_recall, ax=axes[i, 0])
            ax1.set_ylabel(f'{R.PRETTY_DETECTION_NAMES[name]} \n \n Precision', size=20)
            ax2 = R.setup_axis(xlim=1, title=t2, min_recall=min_recall, ax=axes[i, 1])
            if i == n - 1:
                ax1.set_xlabel('Recall', size=20)
                ax2.set_xlabel('Recall', size=20)
            R.class_pr_curve(md_list, metrics, name, min_precision, min_recall, ax=ax1)
            R.class_tp_curve(md_list, metrics, name, min_recall, dist_th_tp=dist_th_tp, ax=ax2)
        plt.tight_layout()
        if savepath is not None:
            plt.savefig(savepath)
            plt.close()
    return summary_plot


def evaluate(nusc, submission_path: Path, out_dir: Path, scores_one: bool = False, render: bool = True) -> dict:
    import nuscenes.eval.common.loaders as L
    import nuscenes.eval.detection.constants as C
    import nuscenes.eval.detection.evaluate as E
    import nuscenes.eval.detection.render as R

    sub = json.loads(Path(submission_path).read_text())
    scheme_name = sub['mapping_name']
    scheme = yaml.safe_load((REPO / 'configs' / 'class_mapping' / f'{scheme_name}.yaml').read_text())
    cfg = _detection_config(scheme)
    tokens = list(sub['results'])
    out_dir.mkdir(parents=True, exist_ok=True)
    if scores_one:
        for boxes in sub['results'].values():
            for b in boxes:
                b['detection_score'] = 1.0
    sub_path = out_dir / 'submission_evaluated.json'
    sub_path.write_text(json.dumps({k: sub[k] for k in ('meta', 'results')}))

    gt_map = scheme['gt_categories']
    saved = dict(cat=L.category_to_detection_name, predef=E.is_predefined_split, custom=E.get_samples_of_custom_split,
                 acc=E.accumulate, plot_e=E.summary_plot, plot_r=R.summary_plot, names=list(C.DETECTION_NAMES),
                 pretty=dict(C.PRETTY_DETECTION_NAMES), colors=dict(C.DETECTION_COLORS),
                 r_names=R.DETECTION_NAMES, r_pretty=R.PRETTY_DETECTION_NAMES)
    try:
        L.category_to_detection_name = lambda name: gt_map.get(name)
        E.is_predefined_split = lambda split_name: False
        E.get_samples_of_custom_split = lambda split_name, nusc: tokens
        E.accumulate = _accumulate_equal_scores()
        E.summary_plot = R.summary_plot = _summary_plot_one_class()
        for d, v in ((C.DETECTION_NAMES, cfg.class_names),):
            d.clear(); d.extend(v)
        C.PRETTY_DETECTION_NAMES.clear(); C.PRETTY_DETECTION_NAMES.update({k: k for k in cfg.class_names})
        C.DETECTION_COLORS.clear(); C.DETECTION_COLORS.update({k: f'C{i}' for i, k in enumerate(cfg.class_names)})
        R.DETECTION_NAMES, R.PRETTY_DETECTION_NAMES = list(cfg.class_names), {k: k for k in cfg.class_names}
        ev = E.DetectionEval(nusc, config=cfg, result_path=str(sub_path), eval_set='megra_submission',
                             output_dir=str(out_dir), verbose=True)
        metrics = ev.main(plot_examples=0, render_curves=render)
    finally:
        L.category_to_detection_name, E.is_predefined_split = saved['cat'], saved['predef']
        E.get_samples_of_custom_split, E.accumulate = saved['custom'], saved['acc']
        E.summary_plot, R.summary_plot = saved['plot_e'], saved['plot_r']
        C.DETECTION_NAMES.clear(); C.DETECTION_NAMES.extend(saved['names'])
        C.PRETTY_DETECTION_NAMES.clear(); C.PRETTY_DETECTION_NAMES.update(saved['pretty'])
        C.DETECTION_COLORS.clear(); C.DETECTION_COLORS.update(saved['colors'])
        R.DETECTION_NAMES, R.PRETTY_DETECTION_NAMES = saved['r_names'], saved['r_pretty']
        sub_path.unlink(missing_ok=True)
    return metrics


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', required=True, help='the pipeline config (dataset.data_root / version are used)')
    ap.add_argument('--submission', required=True, type=Path, help='a <run>_{8,3,1}class.json of run_pipeline.py')
    ap.add_argument('--out-dir', type=Path, default=None)
    ap.add_argument('--scores-one', action='store_true', help='set every detection_score to 1 before evaluating')
    ap.add_argument('--no-plots', action='store_true')
    a = ap.parse_args()
    from run_pipeline import load_config
    cfg, _ = load_config(a.config)
    from nuscenes.nuscenes import NuScenes
    nusc = NuScenes(version=cfg.dataset.version, dataroot=cfg.dataset.data_root, verbose=False)
    out_dir = a.out_dir or a.submission.with_name(a.submission.stem + ('_eval_scores1' if a.scores_one else '_eval'))
    evaluate(nusc, a.submission, out_dir, scores_one=a.scores_one, render=not a.no_plots)
    s = json.loads((out_dir / 'metrics_summary.json').read_text())
    print(f'\n{a.submission.name}{" (scores 1)" if a.scores_one else ""}: mAP {s["mean_ap"]:.4f}  NDS {s["nd_score"]:.4f}  '
          + '  '.join(f'{k} {v:.4f}' for k, v in s['tp_errors'].items() if k in ('trans_err', 'scale_err', 'orient_err')))
    print('per class AP: ' + '  '.join(f'{k} {v:.3f}' for k, v in s['mean_dist_aps'].items()))
    print(f'-> {out_dir}')


if __name__ == '__main__':
    main()
