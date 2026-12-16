#!/usr/bin/env python3
"""
Merge submissions of several runs (e.g. one job per scene) into one file per class scheme.

    python tools/merge_submissions.py --out output/megra_all output/megra_scene-0061 output/megra_scene-0103 ...

Each input is a run stem: <stem>_8class.json, <stem>_3class.json, <stem>_1class.json are merged into
<out>_8class.json etc. A sample token found in two inputs is an error (the runs overlap).
"""
import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True, help='output stem')
    ap.add_argument('stems', nargs='+', help='input run stems')
    a = ap.parse_args()
    for scheme in ('8class', '3class', '1class'):
        merged = None
        for stem in a.stems:
            sub = json.loads(Path(f'{stem}_{scheme}.json').read_text())
            if merged is None:
                merged = {k: v for k, v in sub.items() if k != 'results'}
                merged['results'] = {}
            dup = set(sub['results']) & set(merged['results'])
            if dup:
                raise SystemExit(f'{stem}_{scheme}.json: {len(dup)} sample token(s) already merged from another input')
            merged['results'].update(sub['results'])
        out = Path(f'{a.out}_{scheme}.json')
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(merged))
        print(f'{out}: {len(merged["results"])} samples, {sum(len(v) for v in merged["results"].values())} boxes')


if __name__ == '__main__':
    main()
